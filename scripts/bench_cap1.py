"""Cap-1 sensitivity check: does the RQ2 order hold with one site per registrable domain?

The core caps popular (Tranco) sites at 3 per registrable domain. This check keeps the
best-ranked popular site per domain and removes the other popular-only sites from the
runs and the judgments; random-sample sites stay. Variant "strict" keeps one site per
domain for all sites. Two ways to score the shortened lists:
  - "unjudged = 0": removed sites leave gaps that deeper, possibly unjudged sites fill;
  - "condensed": unjudged sites are dropped from the ranked list (Sakai 2007).

Usage (from datasets/part/bench):
    uv run python ../../../scripts/bench_cap1.py bm25 dense rerank > ../../../results/bench_cap1.md
"""

import collections
import json
import sys

from wsa.benchmark.evaluation import bootstrap_ci, holm, paired_randomization, per_query


def load_run(path: str) -> dict:
    run = collections.defaultdict(list)
    with open(path, encoding="utf-8") as fh:
        for r in sorted(map(json.loads, fh), key=lambda r: (r["query_id"], r["rank"])):
            run[r["query_id"]].append(r["site_id"])
    return run


def keep_sets(docs: list) -> dict:
    by_dom = collections.defaultdict(list)
    for d in docs:
        by_dom[d["domain"]].append(d)
    rank = lambda d: (d.get("tranco_rank") or 10**9, d["site_id"])  # noqa: E731
    popular_cap1, strict = set(), set()
    for ds in by_dom.values():
        strict.add(min(ds, key=rank)["site_id"])
        pop_only = [d for d in ds if "random" not in (d.get("core_reasons") or [])]
        if pop_only:
            popular_cap1.add(min(pop_only, key=rank)["site_id"])
        popular_cap1.update(d["site_id"] for d in ds if d not in pop_only)
    return {
        "full core": {d["site_id"] for d in docs},
        "popular cap 1": popular_cap1,
        "strict cap 1": strict,
    }


def main(selectors: list) -> None:
    with open("docs_core.jsonl", encoding="utf-8") as fh:
        docs = [json.loads(line) for line in fh]
    judg_all = collections.defaultdict(dict)
    with open("judgments.jsonl", encoding="utf-8") as fh:
        for r in map(json.loads, fh):
            judg_all[r["query_id"]][r["site_id"]] = r["label"]
    runs = {s: load_run(f"runs/{s}_queries.jsonl") for s in selectors}
    print(
        "# Cap-1 sensitivity check (nDCG@10, 95% CI; paired randomization of each selector vs the next, Holm)\n"
    )
    print("| subset | sites | scoring | " + " | ".join(selectors) + " | order holds | max p_holm |")
    print("|---|---|---|" + "---|" * len(selectors) + "---|---|")
    for name, keep in keep_sets(docs).items():
        judg = {q: {s: v for s, v in ls.items() if s in keep} for q, ls in judg_all.items()}
        for scoring in ("unjudged = 0", "condensed"):
            scores = {}
            for s, run in runs.items():
                sub = {
                    q: [
                        x
                        for x in sites
                        if x in keep and (scoring == "unjudged = 0" or x in judg.get(q, {}))
                    ]
                    for q, sites in run.items()
                }
                scores[s] = per_query(sub, judg, "ndcg", 10)
            cells = [bootstrap_ci(list(scores[s].values())) for s in selectors]
            means = [c[0] for c in cells]
            pv = holm(
                {
                    f"{a}>{b}": paired_randomization(scores[b], scores[a])
                    for a, b in zip(selectors, selectors[1:], strict=False)
                }
            )
            order = all(x < y for x, y in zip(means, means[1:], strict=False))
            print(
                f"| {name} | {len(keep)} | {scoring} | "
                + " | ".join(f"{m:.3f} [{lo:.3f}, {hi:.3f}]" for m, lo, hi in cells)
                + f" | {'yes' if order else 'no'} | {max(p for p, _ in pv.values()):.4f} |"
            )
    print(f"\nQueries with a relevant site: {len(scores[selectors[0]])} (last row).")


if __name__ == "__main__":
    main(sys.argv[1:])
