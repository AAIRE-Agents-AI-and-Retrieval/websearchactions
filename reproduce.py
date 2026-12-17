"""Reproduce the paper's benchmark tables from the released dataset.

    python reproduce.py --list                       # experiments, paper item, what each needs
    python reproduce.py rq2 --data websearchactions-data
    python reproduce.py all --data websearchactions-data

--data is a local copy of the Hugging Face dataset (only benchmark/ is needed):

    huggingface-cli download aaire/websearchactions --repo-type dataset \\
        --include "benchmark/*" --local-dir websearchactions-data

Each experiment converts the Parquet files into the JSONL layout that the scripts read
(work dir, default ./reproduce_work), runs the scripts there and writes its output to
--out (default ./reproduce_results). Experiments marked "offline" use only released files.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, List

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE / "scripts"
MAIN_RUNS = ["popularity", "bm25", "dense", "rerank"]
ALL_RUNS = MAIN_RUNS + [f"{s}_{v}" for v in ("homepage", "qbs") for s in ("bm25", "dense", "rerank")]
# Paper Table 2, nDCG@10 over all 583 judged queries.
PAPER_RQ2 = {"popularity": 0.193, "bm25": 0.276, "dense": 0.503, "rerank": 0.669}


# ---------------------------------------------------------------- data


def _rows(path: Path) -> List[dict]:
    import pyarrow.parquet as pq

    out = []
    for r in pq.read_table(path).to_pylist():
        r = {k: v for k, v in r.items() if v is not None}
        if isinstance(r.get("raw"), list):  # list of {key, value} -> dict
            r["raw"] = {kv["key"]: kv["value"] for kv in r["raw"]}
        out.append(r)
    return out


def _write(path: Path, rows: List[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def materialise(data: Path, work: Path) -> None:
    """Parquet -> queries.jsonl, judgments.jsonl, docs_core.jsonl, *_labels.jsonl, runs/<run>_queries.jsonl."""
    bench = data / "benchmark"
    if not (bench / "runs.parquet").is_file():
        sys.exit(f"no benchmark/runs.parquet under {data}; download the dataset first (see --help)")
    stamp = work / ".materialised"
    if stamp.is_file() and stamp.read_text() == str(bench.resolve()):
        return
    work.mkdir(parents=True, exist_ok=True)
    queries = _rows(bench / "queries.parquet")
    if not (work / "queries.jsonl").is_file() or not _has_texts(work / "queries.jsonl"):
        _write(work / "queries.jsonl", queries)
    _write(work / "judgments.jsonl", _rows(bench / "judgments.parquet"))
    _write(work / "opus_labels.jsonl", _rows(bench / "opus_labels.parquet"))
    _write(work / "human_labels.jsonl", _rows(bench / "human_labels.parquet"))
    _write(work / "docs_core.jsonl", _rows(bench / "site_documents.parquet"))
    by_run: Dict[str, List[dict]] = {}
    for r in _rows(bench / "runs.parquet"):
        by_run.setdefault(r.pop("run"), []).append(r)
    for name, rows in by_run.items():
        _write(work / "runs" / f"{name}_queries.jsonl", rows)
    stamp.write_text(str(bench.resolve()))


def _has_texts(path: Path) -> bool:
    with open(path, encoding="utf-8") as f:
        return all(json.loads(line).get("text") for line in f if line.strip())


def fill_query_texts(work: Path, raw_dir: Path, fetch: bool) -> None:
    """Fill the 300 real query texts from the original TREC FedWeb 2014 / ORCAS-I files."""
    if _has_texts(work / "queries.jsonl"):
        return
    rq = [sys.executable, "-I", str(SCRIPTS / "release_queries.py")]
    if fetch:
        subprocess.run(rq + ["fetch", "--raw-dir", str(raw_dir)], check=True)
    tmp = work / "queries_filled.jsonl"
    subprocess.run(rq + ["fill", "--in", str(work / "queries.jsonl"), "--raw-dir", str(raw_dir),
                         "--out", str(tmp)], check=True)
    tmp.replace(work / "queries.jsonl")


# ---------------------------------------------------------------- experiments


def _env() -> dict:
    env = dict(os.environ)
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env.get("PATH", "")
    return env


def _run(cmd: List[str], work: Path) -> str:
    return subprocess.run(cmd, cwd=work, check=True, capture_output=True, text=True, env=_env()).stdout


def _script(name: str, *args: str) -> List[str]:
    return [sys.executable, str(SCRIPTS / f"{name}.py"), *args]


def _compare(runs: List[str]) -> List[str]:
    return ["wsa", "bench", "compare", *[f"runs/{r}_queries.jsonl" for r in runs],
            "--judgments", "judgments.jsonl", "--docs", "docs_core.jsonl"]


def exp_rq2(work: Path) -> str:
    out = _run(_script("bench_results_table", *MAIN_RUNS), work)
    got = {}
    for line in out.splitlines():
        cells = [c.strip() for c in line.strip("|").split("|")]
        if len(cells) == 5 and cells[1] == "all":
            got[cells[0]] = float(cells[3].split()[0])
    check = ["", "Check against the paper (Table 2, nDCG@10, all queries):"]
    for s, v in PAPER_RQ2.items():
        check.append(f"  {s:10s} paper {v:.3f}  reproduced {got.get(s, float('nan')):.3f}  "
                     + ("ok" if got.get(s) == v else "DIFFERENT"))
    return out + "\n".join(check) + "\n"


def exp_steps(work: Path) -> str:
    return "".join(_run(_compare([a, b]), work) for a, b in zip(MAIN_RUNS, MAIN_RUNS[1:], strict=False))


def exp_robustness(work: Path) -> str:
    return _run(_script("bench_robustness", *MAIN_RUNS), work)


def exp_cap1(work: Path) -> str:
    return _run(_script("bench_cap1", *MAIN_RUNS), work)


def exp_representation(work: Path) -> str:
    head = "# Site representation: annotation vs homepage text vs query-based sampling\n"
    return head + "".join(_run(_compare([s, f"{s}_homepage", f"{s}_qbs"]), work) for s in ("bm25", "dense", "rerank"))


def exp_agreement(work: Path) -> str:
    parts = []
    for title, human, judg in (("Judges vs Opus", "opus_labels.jsonl", "judgments.jsonl"),
                               ("Judges vs human", "human_labels.jsonl", "judgments.jsonl"),
                               ("Opus vs human", "human_labels.jsonl", "opus_labels.jsonl")):
        out = _run(["wsa", "bench", "kappa", "--human", human, "--judgments", judg], work)
        parts.append(f"## {title}\n```\n{out}```\n")
    return "\n".join(parts)


def exp_bm25_errors(work: Path) -> str:
    return _run(_script("bench_bm25_errors"), work)


EXPERIMENTS: Dict[str, dict] = {
    "rq2": dict(fn=exp_rq2, out="bench_rq2.md", item="Table 2: nDCG@10 and recall@10 per selector and slice",
                needs="queries, runs (4 main), judgments, site_documents; offline"),
    "steps": dict(fn=exp_steps, out="bench_rq2_steps.txt",
                  item="Sec. 6 text: each step popularity < BM25 < dense < rerank, paired tests (Holm)",
                  needs="runs (4 main), judgments, site_documents; offline"),
    "robustness": dict(fn=exp_robustness, out="bench_rq2_robustness.md",
                       item="Sec. 6 text: single-judge labels and leave-one-run-out pool",
                       needs="runs (4 main), judgments (per-judge labels); offline"),
    "cap1": dict(fn=exp_cap1, out="bench_cap1.md", item="Sec. 6 text: one site per registrable domain",
                 needs="runs (4 main), judgments, site_documents; offline"),
    "representation": dict(fn=exp_representation, out="bench_representation.txt",
                           item="Sec. 6 ablation: annotation vs homepage text vs query-based sampling",
                           needs="runs (all 10), judgments, site_documents; offline"),
    "agreement": dict(fn=exp_agreement, out="bench_judge_agreement.md",
                      item="Sec. 6 text: judge agreement with Claude Opus 5.5 and an expert (kappa)",
                      needs="judgments, opus_labels, human_labels; offline"),
    "bm25_errors": dict(fn=exp_bm25_errors, out="bench_bm25_errors.md", text=True,
                        item="Sec. 6 text: where BM25 loses against the reranker",
                        needs="queries with real texts (TREC FedWeb 2014, ORCAS-I files: --raw-dir, "
                              "or --fetch to download them), runs, judgments"),
}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("experiment", nargs="?", help="experiment name, or 'all' (offline ones)")
    ap.add_argument("--list", action="store_true", help="list the experiments")
    ap.add_argument("--data", type=Path, default=Path("websearchactions-data"))
    ap.add_argument("--work", type=Path, default=Path("reproduce_work"))
    ap.add_argument("--out", type=Path, default=Path("reproduce_results"))
    ap.add_argument("--raw-dir", type=Path, default=None, help="raw query files (default: <work>/raw)")
    ap.add_argument("--fetch", action="store_true", help="download the raw query files (network)")
    args = ap.parse_args(argv)

    if args.list or not args.experiment:
        print(f"{'name':16s} {'output':26s} paper item / needs")
        for name, e in EXPERIMENTS.items():
            print(f"{name:16s} {e['out']:26s} {e['item']}\n{'':43s} needs: {e['needs']}")
        return 0
    if args.experiment == "all":
        names = [n for n, e in EXPERIMENTS.items() if not e.get("text")]
    elif args.experiment in EXPERIMENTS:
        names = [args.experiment]
    else:
        ap.error(f"unknown experiment {args.experiment!r}; see --list")
    work, out = args.work.resolve(), args.out.resolve()
    materialise(args.data, work)
    out.mkdir(parents=True, exist_ok=True)
    for name in names:
        e = EXPERIMENTS[name]
        if e.get("text"):
            fill_query_texts(work, (args.raw_dir or work / "raw").resolve(), args.fetch)
        print(f"== {name}: {e['item']}", flush=True)
        text = e["fn"](work)
        (out / e["out"]).write_text(text, encoding="utf-8")
        print(text)
        print(f"-> {out / e['out']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
