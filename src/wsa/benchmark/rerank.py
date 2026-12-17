"""LLM rerank selector: qwen3-reranker-4b on Innkube over the union of candidate runs.

API (checked 2026-12-10): Innkube serves the model behind a vLLM-style `POST /v1/rerank`
({model, query, documents, instruction} -> {results: [{index, relevance_score}]}). The server applies
the Qwen3-Reranker chat template itself (system text, `<Instruct>`, `<Query>`, `<Document>`, yes/no
logits; huggingface.co/Qwen/Qwen3-Reranker-4B), so the client sends plain query and document text;
pre-formatted input would be wrapped twice. The top-level `instruction` field replaces the default
instruction ("Given a web search query, retrieve relevant passages that answer the query");
`chat_template_kwargs` is ignored. `relevance_score` is P(yes). Repeated calls can differ in the
third decimal (server-side batching), so a restart may not reproduce scores exactly.

Documents are the same `text` the BM25 and dense selectors index, cut to MAX_CHARS.
Resumable: rows are appended per query; queries already in the output file are skipped.
"""

from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

from wsa.benchmark.io import load_resumable
from wsa.benchmark.selectors import Selector
from wsa.endpoints import resolve_endpoint

RERANK_MODEL = "qwen3-reranker-4b"
# Task instruction (English, as the model card recommends). Sites are ranked as places to search.
INSTRUCTION = "Given a user's information need, retrieve websites whose content can satisfy it"
MAX_WORKERS = 4  # the cluster is shared with annotation jobs
MAX_CHARS = 4000  # per document; the 95th percentile of docs_core text is ~1,300 chars
BATCH_DOCS = 32  # documents per request


class RerankClient:
    """Minimal HTTP client for `POST /v1/rerank`; returns one score per document, in input order."""

    def __init__(self, endpoint: Optional[str] = "innkube", timeout: float = 120.0,
                 api_key: Optional[str] = None, base_url: Optional[str] = None):
        key, url = resolve_endpoint(endpoint, api_key=api_key, base_url=base_url)
        if not key or not url:
            raise RuntimeError(f"no API key or base URL for endpoint {endpoint!r}; set it in .env")
        base = url.rstrip("/")
        self.url = (base if base.endswith("/v1") else base + "/v1") + "/rerank"
        self._key, self.timeout = key, timeout

    def rerank(self, model: str, query: str, documents: List[str], instruction: Optional[str]) -> List[float]:
        import httpx

        body: Dict[str, Any] = {"model": model, "query": query, "documents": documents}
        if instruction:
            body["instruction"] = instruction
        r = httpx.post(self.url, json=body, timeout=self.timeout,
                       headers={"Authorization": f"Bearer {self._key}"})
        if r.status_code != 200:
            err = RuntimeError(f"rerank HTTP {r.status_code}: {r.text[:200]}")
            err.status_code = r.status_code  # type: ignore[attr-defined]
            raise err
        scores = [0.0] * len(documents)
        seen = set()
        for item in r.json()["results"]:
            scores[item["index"]] = float(item["relevance_score"])
            seen.add(item["index"])
        if len(seen) != len(documents):
            raise RuntimeError(f"rerank returned {len(seen)} scores for {len(documents)} documents")
        return scores


def _retryable(exc: Exception) -> bool:
    status = getattr(exc, "status_code", None)
    if isinstance(status, int):
        return status == 429 or status >= 500
    return type(exc).__name__ in ("ConnectError", "ReadTimeout", "ConnectTimeout", "RemoteProtocolError",
                                  "ReadError", "WriteError", "PoolTimeout", "TimeoutError")


def candidate_union(runs: Sequence[Mapping[str, Sequence[str]]], depth: int = 50) -> Dict[str, List[str]]:
    """Per query: union of the top-`depth` sites of every run, in first-seen order."""
    out: Dict[str, List[str]] = {}
    for run in runs:
        for qid, sites in run.items():
            lst = out.setdefault(qid, [])
            have = set(lst)
            for s in sites[:depth]:
                if s not in have:
                    lst.append(s)
                    have.add(s)
    return out


class RerankSelector(Selector):
    name = "rerank"

    def __init__(self, docs: Sequence[Dict[str, Any]], candidates: Mapping[str, Sequence[str]], client=None,
                 model: str = RERANK_MODEL, instruction: str = INSTRUCTION, workers: int = MAX_WORKERS,
                 batch_docs: int = BATCH_DOCS, max_retries: int = 6, sleep=time.sleep):
        self.index_domains(docs)
        self.text = {d["site_id"]: d["text"][:MAX_CHARS] for d in docs}
        self.candidates = candidates
        self.model, self.instruction = model, instruction
        self.workers = max(1, min(workers, MAX_WORKERS))
        self.batch_docs = max(1, batch_docs)
        self.max_retries, self._sleep = max_retries, sleep
        self._client = client

    @property
    def client(self):
        if self._client is None:
            self._client = RerankClient()
        return self._client

    def _call(self, query: str, texts: List[str]) -> List[float]:
        for attempt in range(self.max_retries + 1):
            try:
                return self.client.rerank(self.model, query, texts, self.instruction)
            except Exception as exc:
                if not _retryable(exc) or attempt == self.max_retries:
                    raise
                self._sleep(min(60.0, 2.0**attempt))
        raise AssertionError("unreachable")

    def rank_one(self, q: Dict[str, Any], k: int) -> List[Dict[str, Any]]:
        skip = self.excluded(q)
        cands = [s for s in self.candidates.get(q["query_id"], ()) if s not in skip and s in self.text]
        scores: Dict[str, float] = {}
        for i in range(0, len(cands), self.batch_docs):
            part = cands[i:i + self.batch_docs]
            scores.update(zip(part, self._call(q["text"], [self.text[s] for s in part]), strict=True))
        ranked = sorted(cands, key=lambda s: (-scores[s], s))[:k]
        return [{"query_id": q["query_id"], "site_id": s, "rank": r, "score": round(scores[s], 6),
                 "selector": self.name, "model": self.model} for r, s in enumerate(ranked, 1)]

    def rank(self, queries, k):
        rows: List[Dict[str, Any]] = []
        for q in queries:
            rows.extend(self.rank_one(q, k))
        return rows

    def rank_to_file(self, queries: Sequence[Dict[str, Any]], k: int, out: str) -> Dict[str, Any]:
        """Append rows per query to `out`; skip queries already there. Returns counters."""
        done = load_resumable(out, lambda r: r["query_id"])
        todo = [q for q in queries if q["query_id"] not in done]
        t0, n_rows, n_q = time.time(), 0, 0
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        with open(out, "a", encoding="utf-8") as f, ThreadPoolExecutor(max_workers=self.workers) as ex:
            futs = {ex.submit(self.rank_one, q, k): q for q in todo}
            for fut in as_completed(futs):
                rows = fut.result()
                f.write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
                f.flush()
                n_rows += len(rows)
                n_q += 1
                if n_q % 10 == 0:
                    rate = n_q / max(time.time() - t0, 1e-9)
                    print(f"rerank: {n_q}/{len(todo)} queries, {rate:.2f} q/s", file=sys.stderr, flush=True)
        return {"skipped_done": len(queries) - len(todo), "queries": n_q, "rows": n_rows,
                "seconds": round(time.time() - t0, 2)}
