"""Homepage check: compare labels from the homepage view with labels from the annotation view.

Inputs (from datasets/part/bench): homepage_check/labels_{annotation,homepage}_*.jsonl
(in-session Opus labeller, one view per labeller), opus_labels.jsonl (Opus via API,
annotation view), judgments.jsonl (FAU judge majority, annotation view), human_labels.jsonl.

Usage (from datasets/part/bench):
    uv run python ../../../scripts/bench_homepage_compare.py > ../../../results/bench_homepage_check.md
"""

import glob
import json

from wsa.benchmark.humanlabels import format_report, kappa_report


def rows(pattern: str) -> list:
    out = []
    for path in sorted(glob.glob(pattern)):
        with open(path, encoding="utf-8") as fh:
            out += [json.loads(line) for line in fh if line.strip()]
    return out


def as_judge(labels: list, name: str) -> list:
    return [{**r, "raw": {name: r["label"]}} for r in labels]


def main() -> None:
    home = rows("homepage_check/labels_homepage_*.jsonl")
    ann = rows("homepage_check/labels_annotation_*.jsonl")
    pairs = {(r["query_id"], r["site_id"]) for r in home}
    keep = lambda rs: [r for r in rs if (r["query_id"], r["site_id"]) in pairs]  # noqa: E731
    others = {
        "session Opus, annotation view": ann,
        "Opus API, annotation view": keep(rows("opus_labels.jsonl")),
        "FAU judges, annotation view": keep(rows("judgments.jsonl")),
        "human (n=100), annotation view": keep(rows("human_labels.jsonl")),
    }
    print("# Homepage check: do judgments depend on the annotation text?\n")
    print(
        f"Pairs: {len(pairs)} (first 100 of data/bench_human_sample.jsonl). The homepage view "
        "shows the raw homepage title, meta description and main text (1,500 chars); it has "
        "no LLM genre, topics, items or description. Labeller: Opus in session, blind, one "
        "view per labeller, same judge prompt.\n"
    )
    for name, other in others.items():
        print(f"## Homepage view vs {name}\n")
        print(format_report(kappa_report(other, as_judge(home, "session Opus, homepage view"))))
        print()
    print("## Reproducibility: session Opus vs Opus API (both annotation view)\n")
    print(
        format_report(kappa_report(others["Opus API, annotation view"], as_judge(ann, "session")))
    )


if __name__ == "__main__":
    main()
