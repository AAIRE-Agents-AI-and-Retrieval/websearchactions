"""Homepage check: build judge prompts for sampled pairs in two site views.

View "annotation": the normal judge prompt (title, meta, genre, topics, items, LLM description).
View "homepage": the same prompt, but genre/topics/items are "-" and the description is the
raw homepage main text (website_main_content), so no LLM annotation reaches the labeller.
Both views go to the same in-session labeller (blind, one view per labeller), and
`wsa bench kappa` compares the labels. If the labels agree, the judgments do not depend
on the annotation text that the reranker also reads.

Usage (from the repo root):
    uv run python scripts/bench_homepage_view.py --sample data/bench_human_sample.jsonl \
        --limit 100 --out-dir datasets/part/bench/homepage_check
"""

import glob
import json
import os

import click

from wsa.benchmark.judges import render_prompt


def load(path: str) -> list:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


@click.command()
@click.option("--sample", required=True)
@click.option("--limit", type=int, default=100, show_default=True)
@click.option(
    "--docs", default="datasets/part/bench/label_kit/docs_sample.jsonl", show_default=True
)
@click.option(
    "--queries", default="datasets/part/bench/label_kit/queries_sample.jsonl", show_default=True
)
@click.option(
    "--shards",
    default="datasets/part/llm_annotated_core/shard_*/search_actions.jsonl",
    show_default=True,
)
@click.option("--out-dir", required=True)
@click.option("--chunk", type=int, default=50, show_default=True, help="Pairs per prompt file.")
def main(sample, limit, docs, queries, shards, out_dir, chunk):
    pairs = [(r["query_id"], r["site_id"]) for r in load(sample)][:limit]
    need = {s for _, s in pairs}
    d = {r["site_id"]: r for r in load(docs)}
    q = {r["query_id"]: r for r in load(queries)}
    raw = {}
    for path in sorted(glob.glob(shards)):
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                if not any(s in line[:200] for s in need):
                    continue
                r = json.loads(line)
                if r["site_id"] in need:
                    raw[r["site_id"]] = r
    missing = need - raw.keys()
    if missing:
        raise click.ClickException(f"{len(missing)} sites without a raw record")
    views = {
        "annotation": lambda s: d[s],
        "homepage": lambda s: {
            "domain": d[s]["domain"],
            "title": raw[s].get("website_title"),
            "meta_description": raw[s].get("website_description"),
            "description": raw[s].get("website_main_content"),
        },
    }
    os.makedirs(out_dir, exist_ok=True)
    empty = sum(1 for s in need if not (raw[s].get("website_main_content") or "").strip())
    for view, doc in views.items():
        for start in range(0, len(pairs), chunk):
            part = pairs[start : start + chunk]
            path = os.path.join(out_dir, f"prompts_{view}_{start // chunk}.txt")
            with open(path, "w", encoding="utf-8") as fh:
                for qid, sid in part:
                    fh.write(f"### PAIR {qid} {sid}\n{render_prompt(q[qid]['text'], doc(sid))}\n\n")
            click.echo(f"{path}: {len(part)} pairs", err=True)
    click.echo(f"sites {len(need)}; homepage text empty for {empty}", err=True)


if __name__ == "__main__":
    main()
