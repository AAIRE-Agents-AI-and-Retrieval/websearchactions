"""Dense selector: Innkube embeddings (OpenAI-compatible), cosine top-k, on-disk document cache."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from wsa.benchmark.selectors import Selector
from wsa.endpoints import resolve_endpoint

EMBEDDING_MODEL = "octen-embedding-8b"
# The model card (huggingface.co/Octen/Octen-Embedding-8B) and the endpoint docs name no query
# instruction; queries and documents are embedded as plain text.
QUERY_PREFIX = ""
MAX_WORKERS = 4  # the cluster is shared with annotation jobs
MAX_CHARS = 8000  # per document; keeps requests small
CHUNK_DOCS = 2048  # documents per resumable cache chunk


def _atomic_save(path: Path, arr: np.ndarray) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.save(f, arr)
    os.replace(tmp, path)


REQUEST_TIMEOUT = 120.0  # seconds per embedding call; a hung call is retried (APITimeoutError)


def make_client(endpoint: str = "innkube"):
    from openai import OpenAI

    key, url = resolve_endpoint(endpoint)
    if not key:
        raise RuntimeError(f"no API key for endpoint {endpoint!r}; set it in .env")
    base = url.rstrip("/")
    return OpenAI(api_key=key, base_url=base if base.endswith("/v1") else base + "/v1", max_retries=0,
                  timeout=REQUEST_TIMEOUT)


def docs_hash(docs: Sequence[Dict[str, Any]], model: str = EMBEDDING_MODEL) -> str:
    h = hashlib.sha256(model.encode())
    for d in docs:
        h.update(json.dumps([d["site_id"], d["text"]], ensure_ascii=False).encode())
    return h.hexdigest()[:16]


class DenseSelector(Selector):
    name = "dense"

    def __init__(self, docs: Sequence[Dict[str, Any]], cache_dir: Optional[str] = None, client=None,
                 model: str = EMBEDDING_MODEL, batch_size: int = 32, workers: int = MAX_WORKERS,
                 max_retries: int = 6, sleep=time.sleep, chunk_docs: int = CHUNK_DOCS):
        self.model, self.batch_size = model, batch_size
        self.chunk_docs = max(1, chunk_docs)
        self.workers = max(1, min(workers, MAX_WORKERS))
        self.max_retries, self._sleep = max_retries, sleep
        self._client = client
        self.index_domains(docs)
        self.ids = [d["site_id"] for d in docs]
        self.docs_key = docs_hash(docs, model)
        self.cached = False
        self.embed_seconds = 0.0
        self.matrix = self._load_or_embed([d["text"][:MAX_CHARS] for d in docs], cache_dir)

    @property
    def client(self):
        if self._client is None:
            self._client = make_client()
        return self._client

    def _embed_batch(self, texts: List[str]) -> np.ndarray:
        for attempt in range(self.max_retries + 1):
            try:
                resp = self.client.embeddings.create(model=self.model, input=texts)
                data = sorted(resp.data, key=lambda e: e.index)
                return np.asarray([e.embedding for e in data], dtype=np.float32)
            except Exception as exc:  # retry only on rate limit / server errors
                status = getattr(exc, "status_code", None)
                retryable = status == 429 or (isinstance(status, int) and status >= 500) or (
                    status is None and type(exc).__name__ in ("APIConnectionError", "APITimeoutError"))
                if not retryable or attempt == self.max_retries:
                    raise
                self._sleep(min(60.0, 2.0**attempt))
        raise AssertionError("unreachable")

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        """L2-normalised embeddings, in input order."""
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        batches = [list(texts[i:i + self.batch_size]) for i in range(0, len(texts), self.batch_size)]
        with ThreadPoolExecutor(max_workers=self.workers) as ex:
            parts = list(ex.map(self._embed_batch, batches))
        m = np.vstack(parts)
        norms = np.linalg.norm(m, axis=1, keepdims=True)
        return m / np.where(norms == 0, 1, norms)

    def _load_or_embed(self, texts: List[str], cache_dir: Optional[str]) -> np.ndarray:
        paths = None
        if cache_dir:
            d = Path(cache_dir)
            stem = f"{self.model}-{self.docs_key}"
            paths = (d / f"{stem}.npy", d / f"{stem}.ids.json")
            if paths[0].exists() and paths[1].exists():
                if json.loads(paths[1].read_text()) == self.ids:
                    self.cached = True
                    return np.load(paths[0])
        t0 = time.time()
        if not paths:  # no cache: plain in-memory embedding, no chunk files
            m = self.embed(texts)
            self.embed_seconds = time.time() - t0
            return m
        n, cs = len(texts), self.chunk_docs
        total = (n + cs - 1) // cs
        chunk_dir = paths[0].parent / f"{self.docs_key}-c{cs}"  # chunk size in the name: a restart with another size starts fresh
        chunk_dir.mkdir(parents=True, exist_ok=True)
        done = embedded = 0
        for c in range(total):
            cp = chunk_dir / f"chunk_{c:05d}.npy"
            lo, hi = c * cs, min(n, (c + 1) * cs)
            if cp.exists():
                done += 1
                continue
            _atomic_save(cp, self.embed(texts[lo:hi]))
            done += 1
            embedded += hi - lo
            rate = embedded / max(time.time() - t0, 1e-9)
            print(f"dense: chunk {done}/{total} done, {rate:.1f} docs/s", file=sys.stderr, flush=True)
        m = None
        for c in range(total):  # fill one preallocated matrix; one chunk in memory at a time
            part = np.load(chunk_dir / f"chunk_{c:05d}.npy")
            if m is None:
                m = np.empty((n, part.shape[1]), dtype=np.float32)
            m[c * cs:c * cs + len(part)] = part
        if m is None:
            m = np.zeros((0, 0), dtype=np.float32)
        self.embed_seconds = time.time() - t0
        paths[1].write_text(json.dumps(self.ids))
        _atomic_save(paths[0], m)
        shutil.rmtree(chunk_dir, ignore_errors=True)
        return m

    def rank(self, queries, k):
        if not queries:
            return []
        qm = self.embed([QUERY_PREFIX + q["text"] for q in queries])
        sims = qm @ self.matrix.T
        order = sorted(range(len(self.ids)), key=lambda i: self.ids[i])  # tie-break by site_id
        rows = []
        for qi, q in enumerate(queries):
            skip = self.excluded(q)
            # stable sort over id-ordered indices: equal scores keep site_id order
            ranked = sorted(order, key=lambda i: -float(sims[qi, i]))
            top = [i for i in ranked if self.ids[i] not in skip][:k]
            for r, i in enumerate(top, 1):
                rows.append({"query_id": q["query_id"], "site_id": self.ids[i], "rank": r,
                             "score": round(float(sims[qi, i]), 6), "selector": self.name,
                             "model": self.model})
        return rows
