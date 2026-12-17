"""Pooling, nDCG@10, recall@k and bootstrap CIs over queries."""

from __future__ import annotations

import math
import random
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

Run = Mapping[str, Sequence[str]]  # query_id -> site_ids in rank order
Judgments = Mapping[str, Mapping[str, int]]  # query_id -> site_id -> graded label


def pool(runs: Sequence[Run], k: int) -> Dict[str, List[str]]:
    """Union of the top-k sites of every run, per query (sorted, deterministic)."""
    pooled: Dict[str, set] = {}
    for run in runs:
        for qid, sites in run.items():
            pooled.setdefault(qid, set()).update(sites[:k])
    return {q: sorted(s) for q, s in pooled.items()}


def _gain(label: int) -> float:
    return 2.0**label - 1.0  # ASSUMED exponential gain


def ndcg_at_k(ranked: Sequence[str], labels: Mapping[str, int], k: int = 10) -> float:
    """Unjudged sites count as label 0."""
    dcg = sum(_gain(labels.get(s, 0)) / math.log2(i + 2) for i, s in enumerate(ranked[:k]))
    ideal = sorted((_gain(v) for v in labels.values() if v > 0), reverse=True)[:k]
    idcg = sum(g / math.log2(i + 2) for i, g in enumerate(ideal))
    return dcg / idcg if idcg > 0 else 0.0


def recall_at_k(ranked: Sequence[str], labels: Mapping[str, int], k: int, min_label: int = 1) -> float:
    relevant = {s for s, v in labels.items() if v >= min_label}
    if not relevant:
        return 0.0
    return len(relevant & set(ranked[:k])) / len(relevant)


def per_query(run: Run, judgments: Judgments, metric: str, k: int) -> Dict[str, float]:
    """Metric per query, for queries with at least one relevant site (others are skipped)."""
    out = {}
    for qid, labels in judgments.items():
        if not any(v > 0 for v in labels.values()):
            continue
        ranked = run.get(qid, [])
        out[qid] = ndcg_at_k(ranked, labels, k) if metric == "ndcg" else recall_at_k(ranked, labels, k)
    return out


def bootstrap_ci(
    values: Sequence[float], n_boot: int = 1000, alpha: float = 0.05, seed: int = 0
) -> Tuple[float, float, float]:
    """Mean and percentile bootstrap CI over queries."""
    vals = list(values)
    if not vals:
        return (0.0, 0.0, 0.0)
    rng = random.Random(seed)
    n = len(vals)
    means = sorted(sum(vals[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    lo = means[int(alpha / 2 * n_boot)]
    hi = means[min(n_boot - 1, int((1 - alpha / 2) * n_boot))]
    return (sum(vals) / n, lo, hi)


def evaluate_run(
    run: Run, judgments: Judgments, ks: Sequence[int] = (10, 50), seed: int = 0, n_boot: int = 1000
) -> Dict[str, Dict[str, Optional[float]]]:
    """nDCG@10 and recall@k with 95% CIs. Keys: 'ndcg@10', 'recall@50', ..."""
    result = {}
    spec = [("ndcg", 10)] + [("recall", k) for k in ks]
    for metric, k in spec:
        vals = list(per_query(run, judgments, metric, k).values())
        mean, lo, hi = bootstrap_ci(vals, n_boot=n_boot, seed=seed)
        result[f"{metric}@{k}"] = {"mean": mean, "ci_lo": lo, "ci_hi": hi, "n_queries": len(vals)}
    return result


def paired_randomization(a: Mapping[str, float], b: Mapping[str, float], n: int = 10000, seed: int = 0) -> float:
    """Two-sided paired randomization (sign-flip) test on the mean difference over common queries."""
    qids = sorted(set(a) & set(b))
    diffs = [a[q] - b[q] for q in qids]
    if not diffs or all(d == 0 for d in diffs):
        return 1.0
    observed = abs(sum(diffs))
    rng = random.Random(seed)
    hits = 0
    for _ in range(n):
        s = sum(d if rng.getrandbits(1) else -d for d in diffs)
        if abs(s) >= observed - 1e-12:
            hits += 1
    return (hits + 1) / (n + 1)


def holm(pvalues: Mapping[str, float], alpha: float = 0.05) -> Dict[str, Tuple[float, bool]]:
    """Holm-Bonferroni step-down: name -> (adjusted p, reject)."""
    items = sorted(pvalues.items(), key=lambda kv: (kv[1], kv[0]))
    m = len(items)
    out: Dict[str, Tuple[float, bool]] = {}
    running = 0.0
    for i, (name, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[name] = (running, running <= alpha)
    return out
