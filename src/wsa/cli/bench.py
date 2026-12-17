"""`wsa bench`: site-selection benchmark tools (docs, run, rerank, pool, judge, eval, compare)."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import click

from wsa.benchmark import evaluation
from wsa.benchmark.docs import iter_site_documents
from wsa.benchmark.io import read_jsonl, read_judgments, read_queries, read_run, write_jsonl
from wsa.benchmark.selectors import BM25Selector

DEFAULT_SHARDS = "datasets/part/llm_annotated_core/shard_*/search_actions.jsonl"


@click.group()
def bench():
    """Site-selection benchmark (RQ2)."""


@bench.command()
@click.option("--shards", default=DEFAULT_SHARDS, show_default=True, help="Glob of annotated JSONL files.")
@click.option("--out", required=True, type=click.Path(), help="Output site documents JSONL.")
@click.option("--representation", type=click.Choice(["annotation", "homepage", "qbs"]), default="annotation",
              show_default=True, help="homepage: title + meta + first 1,500 chars of the raw main text; "
              "qbs: title + meta + sampled site-search results (--qbs).")
@click.option("--base", "base_path", type=click.Path(exists=True),
              help="homepage, qbs: site documents whose sites, order and metadata are kept.")
@click.option("--qbs", "qbs_path", type=click.Path(exists=True), help="qbs: output of `wsa bench qbs`.")
@click.option("--chars", default=1500, show_default=True, help="homepage: main-text characters.")
def docs(shards, out, representation, base_path, chars, qbs_path):
    """Build site documents from annotated shards."""
    if representation == "qbs":
        if not (base_path and qbs_path):
            raise click.UsageError("--representation qbs needs --base and --qbs")
        from wsa.benchmark.docs import iter_qbs_documents

        rows = list(iter_qbs_documents(read_jsonl(base_path), read_jsonl(qbs_path)))
        empty = sum(1 for r in rows if r["sampled_chars"] == 0)
        n = write_jsonl(out, rows)
        click.echo(f"{n} site documents -> {out} ({empty} without sampled text)")
        return
    if representation == "homepage":
        if not base_path:
            raise click.UsageError("--representation homepage needs --base")
        from wsa.benchmark.docs import iter_homepage_documents

        rows = list(iter_homepage_documents(read_jsonl(base_path), shards, chars))
        empty = sum(1 for r in rows if r["main_content_chars"] == 0)
        n = write_jsonl(out, rows)
        click.echo(f"{n} site documents -> {out} ({empty} with empty main text)")
        return
    n = write_jsonl(out, iter_site_documents(shards))
    click.echo(f"{n} site documents -> {out}")


@bench.command()
@click.option("--selector", "selector_name", type=click.Choice(["bm25", "dense"]), required=True)
@click.option("--docs", "docs_path", required=True, type=click.Path(exists=True))
@click.option("--queries", "queries_path", required=True, type=click.Path(exists=True),
              help="JSONL (query_id, text, ...) or text file, one query per line.")
@click.option("--k", default=50, show_default=True)
@click.option("--out", required=True, type=click.Path())
@click.option("--cache-dir", type=click.Path(), help="Dense: where document embeddings are cached.")
def run(selector_name, docs_path, queries_path, k, out, cache_dir):
    """Rank sites for queries and write a run file (JSONL)."""
    docs_ = list(read_jsonl(docs_path))
    if selector_name == "dense":
        from wsa.benchmark.dense import DenseSelector

        selector = DenseSelector(docs_, cache_dir=cache_dir)
        state = "cache hit" if selector.cached else f"{selector.embed_seconds:.1f}s embedding"
        click.echo(f"dense index: {len(docs_)} docs, {state}, model {selector.model}", err=True)
    else:
        selector = BM25Selector(docs_)
    n = write_jsonl(out, selector.rank(read_queries(queries_path), k))
    click.echo(f"{n} run rows ({selector.name}, {len(docs_)} docs) -> {out}")


@bench.command()
@click.option("--run", "run_paths", multiple=True, required=True, type=click.Path(exists=True))
@click.option("--k", default=10, show_default=True)
@click.option("--out", required=True, type=click.Path())
def pool(run_paths, k, out):
    """Union of the top-k of several runs: (query_id, site_id) pairs to judge."""
    pooled = evaluation.pool([read_run(p) for p in run_paths], k)
    n = write_jsonl(out, ({"query_id": q, "site_id": s} for q, ss in sorted(pooled.items()) for s in ss))
    click.echo(f"{n} pairs to judge -> {out}")


@bench.command("eval")
@click.option("--run", "run_path", required=True, type=click.Path(exists=True))
@click.option("--judgments", required=True, type=click.Path(exists=True))
@click.option("--docs", "docs_path", type=click.Path(exists=True),
              help="With site documents, also report per core_reasons set.")
def eval_cmd(run_path, judgments, docs_path):
    """nDCG@10 and recall@k with bootstrap CIs; per core set if --docs is given."""
    run_ = read_run(run_path)
    judg = read_judgments(judgments)
    out = {"all": evaluation.evaluate_run(run_, judg)}
    for name, (r_, j_) in _core_splits(docs_path, run_, judg).items():
        out[name] = evaluation.evaluate_run(r_, j_)
    click.echo(json.dumps(out, indent=2))


def _core_splits(docs_path, run_, judg):
    """{'core:<reason>': (run, judgments)} restricted to sites of that core set."""
    if not docs_path:
        return {}
    sets = defaultdict(set)
    for d in read_jsonl(docs_path):
        for r in d["core_reasons"]:
            sets[r].add(d["site_id"])
    out = {}
    for name, ids in sorted(sets.items()):
        r_ = {q: [s for s in ss if s in ids] for q, ss in run_.items()}
        j_ = {q: {s: v for s, v in lab.items() if s in ids} for q, lab in judg.items()}
        out[f"core:{name}"] = (r_, j_)
    return out


METRICS = (("ndcg", 10), ("recall", 10), ("recall", 50))


def compare_runs(names, runs, judg, n_perm=10000, alpha=0.05):
    """Per-metric means with CIs, and Holm-adjusted paired p of each run against the first."""
    table = {}
    for metric, k in METRICS:
        key = f"{metric}@{k}"
        pq = {n: evaluation.per_query(r, judg, metric, k) for n, r in zip(names, runs, strict=True)}
        row = {}
        for n in names:
            mean, lo, hi = evaluation.bootstrap_ci(list(pq[n].values()))
            row[n] = {"mean": mean, "ci_lo": lo, "ci_hi": hi, "n_queries": len(pq[n])}
        raw = {n: evaluation.paired_randomization(pq[n], pq[names[0]], n=n_perm) for n in names[1:]}
        for n, (adj, rej) in evaluation.holm(raw, alpha).items():
            row[n].update(p_raw=raw[n], p_holm=adj, significant=rej,
                          diff=row[n]["mean"] - row[names[0]]["mean"])
        table[key] = row
    return table


@bench.command()
@click.argument("run_paths", nargs=-1, required=True, type=click.Path(exists=True))
@click.option("--judgments", required=True, type=click.Path(exists=True))
@click.option("--docs", "docs_path", type=click.Path(exists=True),
              help="With site documents, also compare per core_reasons set.")
@click.option("--n-perm", default=10000, show_default=True)
@click.option("--alpha", default=0.05, show_default=True)
def compare(run_paths, judgments, docs_path, n_perm, alpha):
    """Compare runs against the first (baseline): means, 95% CIs, Holm-adjusted paired p."""
    names = [Path(p).stem for p in run_paths]
    if len(set(names)) != len(names):
        raise click.UsageError("run file names (without extension) must be unique")
    runs = [read_run(p) for p in run_paths]
    judg = read_judgments(judgments)
    sections = {"all": (runs, judg)}
    splits = [_core_splits(docs_path, r, judg) for r in runs]
    for key in (splits[0] if splits else {}):
        sections[key] = ([sp[key][0] for sp in splits], splits[0][key][1])
    for title, (rs, j_) in sections.items():
        click.echo(f"== {title} (baseline: {names[0]}; Holm over {len(names) - 1} comparisons)")
        for metric, row in compare_runs(names, rs, j_, n_perm, alpha).items():
            click.echo(f"{metric}")
            for n, v in row.items():
                line = f"  {n:<20} {v['mean']:.4f} [{v['ci_lo']:.4f}, {v['ci_hi']:.4f}] n={v['n_queries']}"
                if "p_holm" in v:
                    flag = "*" if v["significant"] else ""
                    line += f"  diff={v['diff']:+.4f} p_holm={v['p_holm']:.4f}{flag}"
                click.echo(line)


DEFAULT_ENV = ".env"


@bench.command()
@click.option("--run", "run_paths", multiple=True, required=True, type=click.Path(exists=True),
              help="Candidate run (repeat); the union of their top --depth sites per query is reranked.")
@click.option("--docs", "docs_path", required=True, type=click.Path(exists=True))
@click.option("--queries", "queries_path", required=True, type=click.Path(exists=True))
@click.option("--depth", default=50, show_default=True, help="Candidates taken from each run.")
@click.option("--k", default=50, show_default=True, help="Rows written per query.")
@click.option("--out", required=True, type=click.Path(), help="Run file; appended, done queries are skipped.")
@click.option("--limit", type=int, help="Only the first N queries of --queries (pilot).")
@click.option("--workers", default=4, show_default=True, help="Parallel requests (capped at 4).")
@click.option("--env-file", default=DEFAULT_ENV, show_default=True)
def rerank(run_paths, docs_path, queries_path, depth, k, out, limit, workers, env_file):
    """LLM rerank selector (qwen3-reranker-4b on Innkube) over the union of candidate runs."""
    from wsa.benchmark.rerank import RerankSelector, candidate_union
    from wsa.env import load_env_file

    load_env_file(env_file)
    queries = read_queries(queries_path)
    queries = queries[:limit] if limit else queries
    cands = candidate_union([read_run(p) for p in run_paths], depth)
    selector = RerankSelector(list(read_jsonl(docs_path)), cands, workers=workers)
    stats = selector.rank_to_file(queries, k, out)
    click.echo(f"rerank ({selector.model}): {json.dumps(stats)} -> {out}")


@bench.command()
@click.option("--pool", "pool_path", type=click.Path(exists=True), help="Pool from `wsa bench pool`.")
@click.option("--run", "run_path", type=click.Path(exists=True),
              help="Instead of --pool: a new run; judge its top --depth pairs that are not yet in --out.")
@click.option("--depth", default=10, show_default=True, help="With --run: ranks taken from the run.")
@click.option("--docs", "docs_path", required=True, type=click.Path(exists=True))
@click.option("--queries", "queries_path", required=True, type=click.Path(exists=True))
@click.option("--out", required=True, type=click.Path(),
              help="Judgments JSONL; also writes <out>.raw.jsonl, .failures.jsonl, .meta.json.")
@click.option("--sample", type=int, help="Judge a random sample of N pool pairs (pilot).")
@click.option("--seed", default=0, show_default=True, help="Seed for --sample.")
@click.option("--workers", default=8, show_default=True, help="Parallel requests per endpoint.")
@click.option("--dry-run", is_flag=True, help="Only print how many pairs would be judged; no network.")
@click.option("--env-file", default=DEFAULT_ENV, show_default=True)
def judge(pool_path, run_path, depth, docs_path, queries_path, out, sample, seed, workers, dry_run, env_file):
    """Graded labels 0-3 from the three FAU judges for pooled pairs; majority vote.

    New selector run: `--run runs/new.jsonl --out judgments.jsonl` judges only its unjudged top-10 pairs
    with the same prompt and judges, appended to the existing judgments (a prompt change is refused).
    """
    import random

    from wsa.benchmark.judges import JUDGES, JudgeRunner, check_prompt, run_pairs, unjudged
    from wsa.env import load_env_file

    if bool(pool_path) == bool(run_path):
        raise click.UsageError("give exactly one of --pool and --run")
    if run_path and sample:
        raise click.UsageError("--sample works with --pool only")
    if pool_path:
        pairs = [(r["query_id"], r["site_id"]) for r in read_jsonl(pool_path)]
        source = Path(pool_path).name
    else:
        pairs = run_pairs(run_path, depth)
        source = Path(run_path).name
    if run_path or dry_run:
        n_all = len(pairs)
        try:
            check_prompt(out)
        except RuntimeError as exc:
            raise click.ClickException(str(exc)) from exc
        pairs = unjudged(pairs, out)
        click.echo(f"{source}: {n_all} pairs, {len(pairs)} not yet judged in {out}")
    if sample:
        pairs = sorted(random.Random(seed).sample(pairs, min(sample, len(pairs))))
    if dry_run:
        calls = len(JUDGES) * len(pairs)
        click.echo(f"dry run: {len(pairs)} new pairs would be judged ({calls} judge calls), nothing sent")
        return
    load_env_file(env_file)
    need = {s for _, s in pairs}
    docs_ = {d["site_id"]: d for d in read_jsonl(docs_path) if d["site_id"] in need}
    queries = {q["query_id"]: q for q in read_queries(queries_path)}
    runner = JudgeRunner(docs_, queries, workers=workers)
    meta = {"pool": source, "sample": sample, "seed": seed if sample else None}
    stats = runner.run(pairs, out, meta=meta)
    stats.update(runner.usage)
    click.echo(f"judge: {json.dumps(stats)} -> {out}")


@bench.command("label-sample")
@click.option("--pool", "pool_path", required=True, type=click.Path(exists=True), help="Pool from `wsa bench pool`.")
@click.option("--queries", "queries_path", required=True, type=click.Path(exists=True))
@click.option("--n", default=200, show_default=True, help="Pairs; half real, half generated queries.")
@click.option("--seed", required=True, type=int)
@click.option("--out", required=True, type=click.Path(), help="Frozen sample JSONL; also writes <out>.meta.json.")
def label_sample(pool_path, queries_path, n, seed, out):
    """Freeze a stratified sample of pool pairs for human labelling (one pair per query)."""
    from wsa.benchmark.humanlabels import draw_sample, sha256_file

    queries = {q["query_id"]: q for q in read_queries(queries_path)}
    pairs, got = draw_sample(list(read_jsonl(pool_path)), queries, n, seed)
    write_jsonl(out, ({"query_id": q, "site_id": s} for q, s in pairs))
    command = (f"wsa bench label-sample --pool {Path(pool_path).name} --queries {Path(queries_path).name} "
               f"--n {n} --seed {seed} --out {Path(out).name}")
    meta = {"seed": seed, "n": n, "n_written": len(pairs), "per_stratum": got, "pool": Path(pool_path).name,
            "pool_sha256": sha256_file(pool_path), "queries": Path(queries_path).name, "command": command}
    Path(out + ".meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    if len(pairs) < n:
        click.echo(f"warning: only {len(pairs)} of {n} pairs available {got}", err=True)
    click.echo(f"{len(pairs)} pairs {got} -> {out}")


@bench.command("label")
@click.option("--sample", "sample_path", required=True, type=click.Path(exists=True))
@click.option("--docs", "docs_path", required=True, type=click.Path(exists=True))
@click.option("--queries", "queries_path", required=True, type=click.Path(exists=True))
@click.option("--out", required=True, type=click.Path(), help="Human labels JSONL; appended, resumable.")
def label_cmd(sample_path, docs_path, queries_path, out):
    """Label sampled pairs by hand in the terminal (blind: 0-3, s skip, b back, q quit)."""
    from wsa.benchmark.humanlabels import label_loop

    pairs = [(r["query_id"], r["site_id"]) for r in read_jsonl(sample_path)]
    need = {s for _, s in pairs}
    docs_ = {d["site_id"]: d for d in read_jsonl(docs_path) if d["site_id"] in need}
    queries = {q["query_id"]: q for q in read_queries(queries_path)}
    label_loop(pairs, docs_, queries, out)


@bench.command()
@click.option("--human", required=True, type=click.Path(exists=True))
@click.option("--judgments", required=True, type=click.Path(exists=True))
def kappa(human, judgments):
    """Cohen's kappa of human vs. LLM labels (pooled and per judge), with bootstrap CIs."""
    from wsa.benchmark.humanlabels import format_report, kappa_report

    click.echo(format_report(kappa_report(list(read_jsonl(human)), list(read_jsonl(judgments)))))


from wsa.cli.qbs import qbs  # noqa: E402

bench.add_command(qbs)
