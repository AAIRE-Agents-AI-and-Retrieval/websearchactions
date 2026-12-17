"""RQ2 robustness checks on the judged pool: does the selector order hold
(1) under each single judge instead of the 3-judge majority, and
(2) when a run is left out of the pool (leave-one-run-out pool bias)?

Usage (from datasets/part/bench):
    uv run python ../../../scripts/bench_robustness.py bm25 dense rerank > ../../../results/bench_rq2_robustness.md
"""

import json
import os
import subprocess
import sys
import tempfile

DEPTH = 10


def ndcg(run: str, judgments: str) -> dict:
    cmd = ["wsa", "bench", "eval", "--run", run, "--judgments", judgments]
    out = subprocess.run(cmd, check=True, capture_output=True, text=True).stdout
    return json.loads(out)["all"]["ndcg@10"]


def write(rows: list, path: str) -> str:
    with open(path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    return path


def top_pairs(selector: str) -> set:
    with open(f"runs/{selector}_queries.jsonl", encoding="utf-8") as fh:
        return {(r["query_id"], r["site_id"]) for r in map(json.loads, fh) if r["rank"] <= DEPTH}


def cell(m: dict) -> str:
    return f"{m['mean']:.3f} [{m['ci_lo']:.3f}, {m['ci_hi']:.3f}]"


def main(selectors: list) -> None:
    with open("judgments.jsonl", encoding="utf-8") as fh:
        judg = [json.loads(line) for line in fh]
    judges = sorted({j for r in judg for j in r["raw"]})
    with tempfile.TemporaryDirectory() as tmp:
        print("## Single judge vs majority (nDCG@10, 95% CI)\n")
        print("| labels | " + " | ".join(selectors) + " |")
        print("|---|" + "---|" * len(selectors))
        variants = {"majority": write(judg, os.path.join(tmp, "maj.jsonl"))}
        for j in judges:
            rows = [{**r, "label": r["raw"][j]} for r in judg if r["raw"].get(j) is not None]
            variants[j] = write(rows, os.path.join(tmp, f"{j}.jsonl"))
        for name, path in variants.items():
            print(
                f"| {name} | "
                + " | ".join(cell(ndcg(f"runs/{s}_queries.jsonl", path)) for s in selectors)
                + " |"
            )

        print("\n## Leave-one-run-out pool (nDCG@10 of the left-out run, unjudged = 0)\n")
        print("| left-out run | full pool | pool without it | drop |")
        print("|---|---|---|---|")
        tops = {s: top_pairs(s) for s in selectors}
        for s in selectors:
            keep = set().union(*(tops[o] for o in selectors if o != s))
            rows = [r for r in judg if (r["query_id"], r["site_id"]) in keep]
            full = ndcg(f"runs/{s}_queries.jsonl", variants["majority"])
            loo = ndcg(f"runs/{s}_queries.jsonl", write(rows, os.path.join(tmp, f"loo_{s}.jsonl")))
            print(f"| {s} | {cell(full)} | {cell(loo)} | {full['mean'] - loo['mean']:.3f} |")


if __name__ == "__main__":
    main(sys.argv[1:])
