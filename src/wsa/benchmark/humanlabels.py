"""Human labels for judge validation (docs/spec.md, "Human labels"): sample, label loop, kappa.

The human labels ~200 (query, site) pairs alone, blind: the loop shows the query text, the site
fields the judges see (same formatting and truncation, from `judges.render_site`) plus the site URL,
and the four label definitions from the judge prompt. It never shows LLM labels, the selector, the
source site or whether the query is real or generated. Output rows: {query_id, site_id, label,
judge: "human"}. The file is append-only; a relabel (key `b`) appends a new row and the last row of
a pair wins. Judge trust bar: Cohen's kappa >= 0.6 (human vs. pooled LLM label).
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from wsa.benchmark.io import load_resumable
from wsa.benchmark.judges import LABEL_DEFINITIONS, render_query, render_site

HUMAN = "human"
Pair = Tuple[str, str]


def sha256_file(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ---------------------------------------------------------------- sampling

def draw_sample(pool: Sequence[Mapping[str, Any]], queries: Mapping[str, Mapping[str, Any]], n: int,
                seed: int) -> Tuple[List[Pair], Dict[str, int]]:
    """n pairs, half from real and half from generated queries, at most one pair per query.

    Deterministic for the same pool, queries, n and seed. Returned order is shuffled (real and
    generated mixed). A stratum with too few queries gives fewer pairs (see the returned counts)."""
    by_query: Dict[str, List[str]] = defaultdict(list)
    for r in pool:
        by_query[r["query_id"]].append(r["site_id"])
    strata: Dict[str, List[str]] = {"real": [], "generated": []}
    for qid in sorted(by_query):
        q = queries.get(qid)
        if q is not None:
            strata["real" if q.get("source", "real") == "real" else "generated"].append(qid)
    rng = random.Random(seed)
    want = {"real": n - n // 2, "generated": n // 2}
    pairs: List[Pair] = []
    got: Dict[str, int] = {}
    for stratum in ("real", "generated"):
        qids = strata[stratum]
        chosen = rng.sample(qids, min(want[stratum], len(qids)))
        got[stratum] = len(chosen)
        for qid in chosen:
            pairs.append((qid, rng.choice(sorted(set(by_query[qid])))))
    rng.shuffle(pairs)
    return pairs, got


# ---------------------------------------------------------------- label loop

KEYS_HELP = "[0-3] label   s skip   b back (relabel previous)   q quit"


def _read_human(path) -> Dict[Pair, int]:
    rows: List[Dict[str, Any]] = []
    load_resumable(path, lambda r: (r["query_id"], r["site_id"]), rows=rows)
    return {(r["query_id"], r["site_id"]): int(r["label"]) for r in rows}  # last row wins


def render_pair(query: Mapping[str, Any], doc: Mapping[str, Any]) -> str:
    """Blind view of one pair: query text(s), site fields as the judges see them, site URL."""
    text = query.get("text") or ""
    lines = [f"Query: {render_query(text)}"]
    en = query.get("text_en")
    if en and en.strip() != text.strip():
        lines.append(f"Query (English): {render_query(en)}")
    lines += ["", "Website:", render_site(doc), f"URL: {doc.get('url') or '-'}"]
    return "\n".join(lines)


def label_loop(pairs: Sequence[Pair], docs: Mapping[str, Mapping[str, Any]],
               queries: Mapping[str, Mapping[str, Any]], out: str,
               input_fn: Callable[[str], str] = input, output_fn: Callable[[str], None] = print) -> Dict[str, int]:
    """Ask for a label for each unlabelled pair; append each label to `out` at once.

    Skipped pairs are not written; they are asked again on the next run."""
    for qid, sid in pairs:
        if qid not in queries or sid not in docs:
            raise KeyError(f"pair ({qid}, {sid}) has no query or site document")
    out_p = Path(out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    labels = _read_human(out_p)
    total = len(pairs)
    pending = deque(p for p in pairs if p not in labels)
    history: List[Pair] = []
    stats = {"labelled": 0, "skipped": 0}

    def n_done() -> int:
        return sum(1 for p in pairs if p in labels)

    output_fn("Label definitions:\n" + LABEL_DEFINITIONS + "\n")
    with open(out_p, "a", encoding="utf-8") as f:
        current: Optional[Pair] = pending.popleft() if pending else None
        while current is not None:
            qid, sid = current
            output_fn(f"\n=== {n_done() + (current not in labels)}/{total} ({n_done()} labelled) ===")
            output_fn(render_pair(queries[qid], docs[sid]))
            if current in labels:
                output_fn(f"(your earlier label: {labels[current]})")
            while True:
                try:
                    ans = input_fn(f"{KEYS_HELP} > ").strip().lower()
                except EOFError:
                    ans = "q"
                if ans in ("0", "1", "2", "3"):
                    row = {"query_id": qid, "site_id": sid, "label": int(ans), "judge": HUMAN}
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    f.flush()
                    labels[current] = int(ans)
                    stats["labelled"] += 1
                    history.append(current)
                    current = pending.popleft() if pending else None
                    break
                if ans == "s":
                    stats["skipped"] += 1
                    history.append(current)
                    current = pending.popleft() if pending else None
                    break
                if ans == "b":
                    if not history:
                        output_fn("Nothing to go back to.")
                        continue
                    if current not in labels:
                        pending.appendleft(current)
                    current = history.pop()
                    break
                if ans == "q":
                    output_fn(f"Stopped: {n_done()}/{total} labelled -> {out}")
                    return stats
                output_fn("Unknown key.")
    output_fn(f"All asked: {n_done()}/{total} labelled -> {out}")
    return stats


# ---------------------------------------------------------------- kappa

def cohen_kappa(a: Sequence[int], b: Sequence[int], categories: Sequence[int], weights: str = "none") -> float:
    """Cohen's kappa; weights 'none' or 'quadratic'. NaN if chance agreement is perfect or no pairs."""
    n = len(a)
    cats = list(categories)
    k = len(cats)
    if n == 0:
        return math.nan
    idx = {c: i for i, c in enumerate(cats)}
    obs = [[0.0] * k for _ in range(k)]
    for x, y in zip(a, b, strict=True):
        obs[idx[x]][idx[y]] += 1
    ra = [sum(r) for r in obs]
    rb = [sum(obs[i][j] for i in range(k)) for j in range(k)]
    num = den = 0.0
    for i in range(k):
        for j in range(k):
            w = float(i != j) if weights == "none" else ((i - j) / (k - 1)) ** 2
            num += w * obs[i][j]
            den += w * ra[i] * rb[j] / n
    return math.nan if den == 0 else 1.0 - num / den


def kappa_with_ci(a: Sequence[int], b: Sequence[int], categories: Sequence[int], weights: str = "none",
                  n_boot: int = 1000, seed: int = 0) -> Dict[str, Any]:
    """Kappa and 95% percentile bootstrap CI over pairs (resamples with undefined kappa are dropped)."""
    est = cohen_kappa(a, b, categories, weights)
    rng = random.Random(seed)
    n = len(a)
    vals = []
    for _ in range(n_boot):
        ix = [rng.randrange(n) for _ in range(n)]
        v = cohen_kappa([a[i] for i in ix], [b[i] for i in ix], categories, weights)
        if not math.isnan(v):
            vals.append(v)
    vals.sort()
    lo = vals[int(0.025 * (len(vals) - 1))] if vals else math.nan
    hi = vals[int(math.ceil(0.975 * (len(vals) - 1)))] if vals else math.nan
    return {"kappa": est, "ci_lo": lo, "ci_hi": hi, "n": n}


def kappa_report(human_rows: Sequence[Mapping[str, Any]], judgment_rows: Sequence[Mapping[str, Any]],
                 n_boot: int = 1000, seed: int = 0) -> Dict[str, Any]:
    """Human vs. pooled label, and human vs. each judge's `raw` label, on pairs in both files."""
    human = {(r["query_id"], r["site_id"]): int(r["label"]) for r in human_rows}  # last row wins
    jud = {(r["query_id"], r["site_id"]): r for r in judgment_rows}
    common = sorted(set(human) & set(jud))
    report: Dict[str, Any] = {"n_human": len(human), "n_judgments": len(jud), "n_common": len(common)}

    def measures(h: List[int], j: List[int]) -> Dict[str, Any]:
        hb, jb = [int(x >= 1) for x in h], [int(x >= 1) for x in j]
        return {
            "graded_unweighted": kappa_with_ci(h, j, range(4), "none", n_boot, seed),
            "graded_quadratic": kappa_with_ci(h, j, range(4), "quadratic", n_boot, seed),
            "binary": kappa_with_ci(hb, jb, (0, 1), "none", n_boot, seed),
        }

    report["pooled"] = measures([human[p] for p in common], [int(jud[p]["label"]) for p in common])
    judges = sorted({name for p in common for name in (jud[p].get("raw") or {})})
    report["judges"] = {}
    for name in judges:
        ps = [p for p in common if name in (jud[p].get("raw") or {})]
        report["judges"][name] = measures([human[p] for p in ps], [int(jud[p]["raw"][name]) for p in ps])
    return report


def format_report(report: Mapping[str, Any]) -> str:
    def cell(m):
        return f"{m['kappa']:.3f} [{m['ci_lo']:.3f}, {m['ci_hi']:.3f}]"

    lines = [f"human labels {report['n_human']}, judgments {report['n_judgments']}, pairs in both {report['n_common']}",
             "kappa (95% bootstrap CI, 1000 resamples, seed 0); bar >= 0.6", ""]
    lines.append(f"{'':<27} {'n':>4}  {'graded 0-3':<22} {'graded quadratic':<22} binary (>=1)")
    rows = [("pooled (ensemble-majority)", report["pooled"])] + sorted(report["judges"].items())
    for name, m in rows:
        lines.append(f"{name:<27} {m['binary']['n']:>4}  {cell(m['graded_unweighted']):<22} "
                     f"{cell(m['graded_quadratic']):<22} {cell(m['binary'])}")
    return "\n".join(lines)
