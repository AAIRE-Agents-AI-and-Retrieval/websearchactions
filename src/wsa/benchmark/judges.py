"""Judge runner: graded relevance labels (0-3) for pooled (query, site) pairs from three LLM judges.

Judges: gpt-oss-120b, DeepSeek-V4-Flash-0731 and Mistral-Medium-3.5-128B on the
FAU endpoint, temperature 0, one fixed prompt (JUDGE_PROMPT; its sha256 goes into `<out>.meta.json`;
a resume with a different prompt or judge set is refused). The judge sees the query text and the site
document (domain, title, meta description, genre, topics, items, annotation description; these fields
are the selectors' `text`, so the text is not shown twice). It never sees `source_site_id`, the
query source or which selector found the site.

Files (append-only, resumable):
- `<out>`: one judgment per pair, written once all judges have a label:
  {query_id, site_id, label, judge: "ensemble-majority", raw: {judge: label}}.
  `label` = the label at least two judges give; if all differ, the median.
- `<out>.raw.jsonl`: one row per (pair, judge) with a parsed label; a restart skips these calls.
- `<out>.failures.jsonl`: one row per (pair, judge) that did not give a label after retries
  (API error or parse failure). Such a pair gets no judgment row; it is retried on the next run.
  It is never counted as label 0 here (note: `wsa bench eval` treats unjudged pairs as 0).
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from wsa.benchmark.io import load_resumable, read_jsonl

# raw key (as in docs/spec.md) -> (endpoint, served model id)
JUDGES: Dict[str, Tuple[str, str]] = {
    "gpt-oss-120b": ("fau", "gpt-oss-120b"),
    "DeepSeek-V4-Flash-0731": ("fau", "deepseek-ai/DeepSeek-V4-Flash-0731"),
    "Mistral-Medium-3.5-128B": ("fau", "mistralai/Mistral-Medium-3.5-128B"),
}
ENSEMBLE = "ensemble-majority"
TEMPERATURE = 0.0
MAX_TOKENS = 4096  # room for reasoning models; the answer itself is a few tokens
DESC_CHARS = 1500
META_CHARS = 500
TITLE_CHARS = 200
LIST_ITEMS = 15

JUDGE_PROMPT = """You assess websites as search targets for an AI agent. The agent has a user's information need and can send a query to the website's own site search. Judge how well this website's content can satisfy the need.

Information need:
{query}

Website:
Domain: {domain}
Title: {title}
Meta description: {meta_description}
Genre: {genre}
Topics: {topics}
Items: {items}
Description: {description}

Labels:
3 = excellent: one of the best sites for this need; its site search very likely returns content that satisfies it.
2 = good: the site clearly covers the topic of the need and likely has relevant content.
1 = marginal: the site is related to the need, but unlikely to have content that satisfies it.
0 = not relevant: the site does not cover the need.

The need and the website can be in any language; judge the meaning, not the language. Base the label only on the information above.
Answer with JSON only, no other text: {{"label": <0, 1, 2 or 3>}}"""

PROMPT_SHA256 = hashlib.sha256(JUDGE_PROMPT.encode("utf-8")).hexdigest()


def _cut(s: Any, n: int) -> str:
    s = " ".join(str(s or "").split())
    return s if len(s) <= n else s[:n].rstrip() + " ..."


def site_fields(doc: Mapping[str, Any]) -> Dict[str, str]:
    """The site fields the judge prompt shows, formatted and truncated."""
    lst = lambda xs: "; ".join(str(x) for x in (xs or [])[:LIST_ITEMS]) or "-"  # noqa: E731
    return dict(
        domain=doc.get("domain") or "-",
        title=_cut(doc.get("title"), TITLE_CHARS) or "-",
        meta_description=_cut(doc.get("meta_description"), META_CHARS) or "-",
        genre=doc.get("genre") or "-",
        topics=lst(doc.get("topics")),
        items=lst(doc.get("items")),
        description=_cut(doc.get("description"), DESC_CHARS) or "-",
    )


def render_prompt(query_text: str, doc: Mapping[str, Any]) -> str:
    """The judge prompt for one pair. Uses only the query text and the site document fields."""
    return JUDGE_PROMPT.format(query=_cut(query_text, 500), **site_fields(doc))


# Pieces of JUDGE_PROMPT shown to the human labeller, cut from the prompt so the text cannot drift.
_SITE_BLOCK = JUDGE_PROMPT.split("Website:\n", 1)[1].split("\n\nLabels:", 1)[0]
LABEL_DEFINITIONS = JUDGE_PROMPT.split("Labels:\n", 1)[1].split("\n\nThe need", 1)[0]


def render_site(doc: Mapping[str, Any]) -> str:
    """The site block of the judge prompt (Domain ... Description), same fields and truncation."""
    return _SITE_BLOCK.format(**site_fields(doc))


def render_query(query_text: str) -> str:
    """The query text as the judge sees it (truncated to 500 characters)."""
    return _cut(query_text, 500)


_JSON_LABEL = re.compile(r'"label"\s*:\s*"?([0-3])"?\s*[,}]')
_ANY_JSON = re.compile(r"\{[^{}]*\}")


def parse_label(text: Optional[str]) -> Optional[int]:
    """Label 0-3 from a judge answer, or None. Accepts JSON (optionally fenced) or a bare digit."""
    if not text:
        return None
    t = text.strip()
    candidates = _ANY_JSON.findall(t)
    for c in reversed(candidates):  # the last JSON object is the answer
        try:
            v = json.loads(c).get("label")
        except (json.JSONDecodeError, AttributeError):
            continue
        if isinstance(v, str) and v.strip().isdigit():
            v = int(v.strip())
        if isinstance(v, int) and not isinstance(v, bool) and 0 <= v <= 3:
            return v
        return None
    m = _JSON_LABEL.findall(t)
    if m:
        return int(m[-1])
    if re.fullmatch(r"[0-3]", t):
        return int(t)
    return None


def vote(labels: Sequence[int]) -> int:
    """Majority label; if no label has a strict majority, the (lower) median."""
    if not labels:
        raise ValueError("no labels")
    lab, n = Counter(labels).most_common(1)[0]
    if 2 * n > len(labels):
        return lab
    return sorted(labels)[(len(labels) - 1) // 2]


def _retryable(exc: Exception) -> bool:
    status = getattr(exc, "status_code", None)
    if isinstance(status, int):
        return status in (408, 409, 429) or status >= 500
    return type(exc).__name__ in ("APIConnectionError", "APITimeoutError", "TimeoutError", "ConnectionError")


def run_pairs(run_path, depth: int) -> List[Tuple[str, str]]:
    """(query_id, site_id) pairs of a run file with rank <= depth, in file order, without duplicates."""
    return list(dict.fromkeys((r["query_id"], r["site_id"]) for r in read_jsonl(run_path) if r["rank"] <= depth))


def unjudged(pairs: Sequence[Tuple[str, str]], out) -> List[Tuple[str, str]]:
    """Pairs without a final judgment in `out` (read-only; unlike the runner, never repairs the file)."""
    p = Path(out)
    done = {(r["query_id"], r["site_id"]) for r in read_jsonl(p)} if p.exists() else set()
    return [x for x in dict.fromkeys(pairs) if x not in done]


def check_prompt(out) -> None:
    """Raise if `<out>.meta.json` exists and was written with another judge prompt (no write)."""
    meta_p = Path(str(out) + ".meta.json")
    if meta_p.exists() and json.loads(meta_p.read_text()).get("prompt_sha256") != PROMPT_SHA256:
        raise RuntimeError(f"{meta_p} has another prompt_sha256; use a new --out to change the judge setup")


class ParseFailure(Exception):
    def __init__(self, content: str):
        super().__init__("no label in answer")
        self.content = content


class JudgeRunner:
    """Run the judges over pairs. `clients` maps endpoint name -> OpenAI-compatible client."""

    def __init__(self, docs: Mapping[str, Mapping[str, Any]], queries: Mapping[str, Mapping[str, Any]],
                 clients: Optional[Mapping[str, Any]] = None, judges: Mapping[str, Tuple[str, str]] = JUDGES,
                 workers: int = 8, max_retries: int = 5, parse_retries: int = 1, sleep=time.sleep,
                 client_factory: Optional[Callable[[str], Any]] = None):
        self.docs, self.queries, self.judges = docs, queries, dict(judges)
        self.workers = max(1, workers)
        self.max_retries, self.parse_retries, self._sleep = max_retries, parse_retries, sleep
        self._clients: Dict[str, Any] = dict(clients or {})
        self._factory = client_factory
        self._lock = threading.Lock()
        self.usage = Counter()

    def client(self, endpoint: str):
        with self._lock:
            if endpoint not in self._clients:
                if self._factory is None:
                    from wsa.benchmark.dense import make_client

                    self._factory = make_client
                self._clients[endpoint] = self._factory(endpoint)
            return self._clients[endpoint]

    def _ask(self, judge: str, prompt: str) -> Tuple[int, str]:
        endpoint, model = self.judges[judge]
        parse_left = self.parse_retries
        attempt = 0
        while True:
            try:
                resp = self.client(endpoint).chat.completions.create(
                    model=model, messages=[{"role": "user", "content": prompt}],
                    temperature=TEMPERATURE, max_tokens=MAX_TOKENS)
            except Exception as exc:
                if not _retryable(exc) or attempt >= self.max_retries:
                    raise
                self._sleep(min(60.0, 2.0**attempt))
                attempt += 1
                continue
            u = getattr(resp, "usage", None)
            with self._lock:
                self.usage[f"{judge}:calls"] += 1
                if u is not None:
                    self.usage[f"{judge}:input_tokens"] += getattr(u, "prompt_tokens", 0) or 0
                    self.usage[f"{judge}:output_tokens"] += getattr(u, "completion_tokens", 0) or 0
            content = resp.choices[0].message.content or ""
            label = parse_label(content)
            if label is not None:
                return label, content
            if parse_left <= 0:
                raise ParseFailure(content)
            parse_left -= 1

    def _task(self, qid: str, sid: str, judge: str) -> Dict[str, Any]:
        prompt = render_prompt(self.queries[qid]["text"], self.docs[sid])
        t0 = time.time()
        try:
            label, content = self._ask(judge, prompt)
        except ParseFailure as exc:
            return {"ok": False, "query_id": qid, "site_id": sid, "judge": judge, "error": "parse",
                    "response": exc.content[:500]}
        except Exception as exc:  # API error after retries: log, do not stop the run
            return {"ok": False, "query_id": qid, "site_id": sid, "judge": judge,
                    "error": f"{type(exc).__name__}: {str(exc)[:300]}"}
        return {"ok": True, "query_id": qid, "site_id": sid, "judge": judge, "label": label,
                "response": content[:200], "seconds": round(time.time() - t0, 3)}

    def run(self, pairs: Sequence[Tuple[str, str]], out: str, meta: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        out_p = Path(out)
        raw_p = out_p.with_name(out_p.name + ".raw.jsonl")
        fail_p = out_p.with_name(out_p.name + ".failures.jsonl")
        meta_p = out_p.with_name(out_p.name + ".meta.json")
        out_p.parent.mkdir(parents=True, exist_ok=True)
        self._check_meta(meta_p, meta or {})

        for qid, sid in pairs:
            if qid not in self.queries or sid not in self.docs:
                raise KeyError(f"pair ({qid}, {sid}) has no query or site document")
        done = load_resumable(out_p, lambda r: (r["query_id"], r["site_id"]))
        raw_rows: List[Dict[str, Any]] = []
        load_resumable(raw_p, lambda r: None, rows=raw_rows)
        labels: Dict[Tuple[str, str], Dict[str, int]] = {}
        for r in raw_rows:
            labels.setdefault((r["query_id"], r["site_id"]), {})[r["judge"]] = int(r["label"])

        todo_pairs = [p for p in dict.fromkeys(pairs) if p not in done]
        tasks = [(q, s, j) for q, s in todo_pairs for j in self.judges if j not in labels.get((q, s), {})]
        stats = Counter(pairs=len(todo_pairs), skipped_done=len(set(pairs)) - len(todo_pairs),
                        calls_cached=sum(len(self.judges) for _ in todo_pairs) - len(tasks))
        t0 = time.time()
        with open(out_p, "a", encoding="utf-8") as fo, open(raw_p, "a", encoding="utf-8") as fr, \
                open(fail_p, "a", encoding="utf-8") as ff:

            def write(f, row):
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()

            def finish(pair):
                got = labels.get(pair, {})
                if all(j in got for j in self.judges):
                    raw = {j: got[j] for j in self.judges}
                    write(fo, {"query_id": pair[0], "site_id": pair[1], "label": vote(list(raw.values())),
                               "judge": ENSEMBLE, "raw": raw})
                    stats["judged"] += 1

            for pair in todo_pairs:  # pairs whose judge labels were all cached
                if all(j in labels.get(pair, {}) for j in self.judges):
                    finish(pair)
            # one bounded pool per endpoint (shared clusters)
            endpoints = sorted({self.judges[j][0] for j in self.judges})
            pools = {e: ThreadPoolExecutor(max_workers=self.workers) for e in endpoints}
            try:
                futs = [pools[self.judges[j][0]].submit(self._task, q, s, j) for q, s, j in tasks]
                n = 0
                for fut in as_completed(futs):
                    res = fut.result()
                    n += 1
                    pair = (res["query_id"], res["site_id"])
                    if res.pop("ok"):
                        write(fr, res)
                        labels.setdefault(pair, {})[res["judge"]] = res["label"]
                        stats["calls_ok"] += 1
                        finish(pair)
                    else:
                        res["prompt_sha256"] = PROMPT_SHA256
                        write(ff, res)
                        stats[f"failed_{res['error'].split(':')[0]}"] += 1
                    if n % 50 == 0:
                        rate = stats["judged"] / max(time.time() - t0, 1e-9)
                        print(f"judge: {n}/{len(tasks)} calls, {stats['judged']} pairs, {rate:.2f} pairs/s",
                              file=sys.stderr, flush=True)
            finally:
                for p in pools.values():
                    p.shutdown(wait=True)
        stats["seconds"] = round(time.time() - t0, 2)
        return dict(stats)

    def _check_meta(self, meta_p: Path, extra: Dict[str, Any]) -> None:
        meta = {"prompt_sha256": PROMPT_SHA256, "judges": {k: list(v) for k, v in self.judges.items()},
                "temperature": TEMPERATURE, "max_tokens": MAX_TOKENS, "vote": "majority, median if all differ",
                "doc_fields": ["domain", "title", "meta_description", "genre", "topics", "items", "description"],
                "limits": {"desc_chars": DESC_CHARS, "meta_chars": META_CHARS, "title_chars": TITLE_CHARS,
                           "list_items": LIST_ITEMS}}
        if meta_p.exists():
            old = json.loads(meta_p.read_text())
            for key in ("prompt_sha256", "judges", "temperature", "limits"):
                if old.get(key) != meta[key]:
                    raise RuntimeError(f"{meta_p} has another {key}; use a new --out to change the judge setup")
            return
        meta.update(extra)
        meta_p.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n")
