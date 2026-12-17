"""RQ2 results table: nDCG@10 and recall@10 (95% bootstrap CI) per selector, for all queries,
per core set (popular / random sites) and per query source (real / generated).

Usage (from datasets/part/bench):
    uv run python ../../../scripts/bench_results_table.py bm25 dense rerank > ../../../results/bench_rq2.md
"""

import json
import os
import subprocess
import sys
import tempfile


def eval_json(run: str, judgments: str, docs: str | None = None) -> dict:
    cmd = ["wsa", "bench", "eval", "--run", run, "--judgments", judgments]
    if docs:
        cmd += ["--docs", docs]
    out = subprocess.run(cmd, check=True, capture_output=True, text=True).stdout
    return json.loads(out)


def filtered(path: str, qids: set, tmp: str) -> str:
    out = os.path.join(tmp, os.path.basename(path))
    with open(path, encoding="utf-8") as src, open(out, "w", encoding="utf-8") as dst:
        for line in src:
            if json.loads(line)["query_id"] in qids:
                dst.write(line)
    return out


def cell(m: dict) -> str:
    return f"{m['mean']:.3f} [{m['ci_lo']:.3f}, {m['ci_hi']:.3f}]"


def main(selectors: list) -> None:
    source = {}
    with open("queries.jsonl", encoding="utf-8") as fh:
        for line in fh:
            q = json.loads(line)
            source[q["query_id"]] = q["source"]
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for s in selectors:
            run = f"runs/{s}_queries.jsonl"
            res = eval_json(run, "judgments.jsonl", "docs_core.jsonl")
            slices = {"all": res["all"], "popular sites": res["core:popular"], "random sites": res["core:random"]}
            for src in ("real", "generated"):
                qids = {q for q, v in source.items() if v == src}
                sub = os.path.join(tmp, src)
                os.makedirs(sub, exist_ok=True)
                slices[f"{src} queries"] = eval_json(filtered(run, qids, sub), filtered("judgments.jsonl", qids, sub))["all"]
            for name, m in slices.items():
                rows.append((s, name, m["ndcg@10"]["n_queries"], cell(m["ndcg@10"]), cell(m["recall@10"])))
    print("| selector | slice | queries | nDCG@10 [95% CI] | recall@10 [95% CI] |")
    print("|---|---|---|---|---|")
    for r in rows:
        print("| " + " | ".join(str(x) for x in r) + " |")


if __name__ == "__main__":
    main(sys.argv[1:])
