"""BM25 error analysis: where does BM25 lose against the reranker, and why?

Per query nDCG@10 (same judged pool as results/bench_rq2.md), grouped by query source,
language (en vs other), query length and BM25 hit count; plus the worst examples.

Usage (from datasets/part/bench):
    uv run python ../../../scripts/bench_bm25_errors.py > ../../../results/bench_bm25_errors.md
"""

import collections
import json
import statistics

from wsa.benchmark.evaluation import per_query


def load_run(path: str) -> dict:
    run = collections.defaultdict(list)
    with open(path, encoding="utf-8") as fh:
        for r in sorted(map(json.loads, fh), key=lambda r: (r["query_id"], r["rank"])):
            run[r["query_id"]].append(r["site_id"])
    return run


def main() -> None:
    queries = {q["query_id"]: q for q in map(json.loads, open("queries.jsonl", encoding="utf-8"))}
    judg = collections.defaultdict(dict)
    for r in map(json.loads, open("judgments.jsonl", encoding="utf-8")):
        judg[r["query_id"]][r["site_id"]] = r["label"]
    runs = {s: load_run(f"runs/{s}_queries.jsonl") for s in ("bm25", "rerank")}
    nd = {s: per_query(run, judg, "ndcg", 10) for s, run in runs.items()}
    qids = sorted(nd["bm25"])

    def n_words(q: dict) -> int:
        return len(q["text"].split())

    groups = {
        "source": lambda q: q["source"],
        "language": lambda q: "en" if q["language"] == "en" else "non-en",
        "words": lambda q: "1-2" if n_words(q) <= 2 else ("3-5" if n_words(q) <= 5 else "6+"),
        "bm25 hits": lambda q: (
            "0"
            if not runs["bm25"].get(q["query_id"])
            else ("1-9" if len(runs["bm25"][q["query_id"]]) < 10 else "10+")
        ),
    }
    print("# BM25 error analysis (nDCG@10 per query, judged queries only)\n")
    print(
        f"Queries: {len(qids)}. Mean nDCG@10 bm25 {statistics.mean(nd['bm25'][q] for q in qids):.3f}, "
        f"rerank {statistics.mean(nd['rerank'][q] for q in qids):.3f}.\n"
    )
    for name, key in groups.items():
        print(f"## By {name}\n")
        print("| group | queries | bm25 | rerank | gap | bm25 = 0 |")
        print("|---|---|---|---|---|---|")
        by = collections.defaultdict(list)
        for q in qids:
            by[key(queries[q])].append(q)
        for g in sorted(by):
            qs = by[g]
            b = statistics.mean(nd["bm25"][q] for q in qs)
            r = statistics.mean(nd["rerank"][q] for q in qs)
            zero = sum(1 for q in qs if nd["bm25"][q] == 0)
            print(
                f"| {g} | {len(qs)} | {b:.3f} | {r:.3f} | {r - b:.3f} | {zero} ({100 * zero / len(qs):.0f}%) |"
            )
        print()
    print("## 15 largest gaps (rerank - bm25)\n")
    print("| query_id | lang | query | bm25 | rerank | bm25 hits |")
    print("|---|---|---|---|---|---|")
    worst = sorted(qids, key=lambda q: nd["rerank"][q] - nd["bm25"][q], reverse=True)[:15]
    for q in worst:
        t = queries[q]["text"].replace("|", "/")[:70]
        print(
            f"| {q} | {queries[q]['language']} | {t} | {nd['bm25'][q]:.3f} | {nd['rerank'][q]:.3f} | "
            f"{len(runs['bm25'].get(q, []))} |"
        )


if __name__ == "__main__":
    main()
