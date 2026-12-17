"""Popularity baseline run: the BM25 top 50 per query, re-ordered by Tranco rank.

Sites without a Tranco rank (most random-sample sites) come after ranked sites; ties keep the
BM25 order. Answers: does a selector beat "pick the biggest matching site"?

Usage (from datasets/part/bench):
    uv run python ../../../scripts/bench_popularity_run.py > runs/popularity_queries.jsonl
"""

import collections
import json


def main() -> None:
    tranco = {}
    with open("docs_core.jsonl", encoding="utf-8") as fh:
        for line in fh:
            d = json.loads(line)
            tranco[d["site_id"]] = d.get("tranco_rank")
    run = collections.defaultdict(list)
    with open("runs/bm25_queries.jsonl", encoding="utf-8") as fh:
        for r in map(json.loads, fh):
            run[r["query_id"]].append(r)
    for qid in sorted(run):
        rows = sorted(run[qid], key=lambda r: r["rank"])

        def key(r: dict) -> tuple:
            t = tranco.get(r["site_id"])
            return (t is None, t or 0, r["rank"])

        for i, r in enumerate(sorted(rows, key=key), start=1):
            t = tranco.get(r["site_id"])
            out = {
                "query_id": qid,
                "site_id": r["site_id"],
                "rank": i,
                "score": -float(t) if t is not None else None,
                "selector": "popularity",
            }
            print(json.dumps(out))


if __name__ == "__main__":
    main()
