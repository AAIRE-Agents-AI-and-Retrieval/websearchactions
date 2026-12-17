"""JSONL helpers and run/judgment/query file formats (see docs/spec.md, phase 9)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional


def read_jsonl(path) -> Iterator[Dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_jsonl(path, rows: Iterable[Dict[str, Any]]) -> int:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    return n


def load_resumable(path, key: Callable[[Dict[str, Any]], Any], rows: Optional[List[Dict[str, Any]]] = None) -> set:
    """Keys of the rows already in an append-only JSONL file. A last line cut by a crash (no newline
    or not valid JSON) is removed from the file, so appending can continue. If `rows` is given, the
    parsed rows are appended to it."""
    p = Path(path)
    if not p.exists():
        return set()
    data = p.read_bytes()
    keys, good_end, pos = set(), 0, 0
    while pos < len(data):
        nl = data.find(b"\n", pos)
        if nl < 0:
            break  # unterminated last line
        line = data[pos:nl].strip()
        if line:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                break
            keys.add(key(row))
            if rows is not None:
                rows.append(row)
        pos = good_end = nl + 1
    if good_end < len(data):
        with open(p, "r+b") as f:
            f.truncate(good_end)
    return keys


def read_queries(path) -> List[Dict[str, Any]]:
    """Read queries as JSONL ({query_id, text, ...}) or plain text (one query per line)."""
    path = str(path)
    if path.endswith(".jsonl"):
        return list(read_jsonl(path))
    with open(path, encoding="utf-8") as f:
        texts = [ln.strip() for ln in f if ln.strip()]
    return [{"query_id": f"q{i + 1}", "text": t, "source": "real"} for i, t in enumerate(texts)]


def read_judgments(path) -> Dict[str, Dict[str, int]]:
    """Return {query_id: {site_id: label}}."""
    out: Dict[str, Dict[str, int]] = {}
    for row in read_jsonl(path):
        out.setdefault(row["query_id"], {})[row["site_id"]] = int(row["label"])
    return out


def read_run(path) -> Dict[str, List[str]]:
    """Return {query_id: [site_id, ...]} ordered by rank."""
    rows: Dict[str, List[Dict[str, Any]]] = {}
    for row in read_jsonl(path):
        rows.setdefault(row["query_id"], []).append(row)
    return {q: [r["site_id"] for r in sorted(rs, key=lambda r: r["rank"])] for q, rs in rows.items()}
