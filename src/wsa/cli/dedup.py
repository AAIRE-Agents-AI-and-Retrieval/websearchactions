"""``wsa dedup``: group extraction records globally into sites.

A site is one (registrable domain, normalized URL template) pair, see ``wsa.sites``.
The command works in two passes so memory stays bounded:

1. Stream every ``results/*/search_actions.jsonl`` file (worker pool) and append a compact
   line per record to ``<out>/_tmp/shard_NNN/<pid>.jsonl``. The shard is a hash of the
   registrable domain, so all records of a domain land in one shard.
2. Group each shard in memory (worker pool), write ``<out>/shards/sites_NNN.jsonl``, then
   concatenate the shards into ``<out>/sites.jsonl`` and write ``<out>/summary.json``.
"""

from __future__ import annotations

import json
import multiprocessing
import os
import shutil
import time
from collections import Counter, defaultdict
from typing import Any, Dict, Iterable, List, Optional, Tuple

import click

from wsa.config import DATASETS_FOLDER
from wsa.sites import normalize_template, registrable_domain, shard_of, site_id

DEFAULT_NUM_SHARDS = 256
DEFAULT_WORKERS = 8
MAX_TEMPLATES = 10
MAX_HOSTS = 10
MAX_SAMPLE_URLS = 5
MAX_SOURCE_IDS = 20
MAX_QUERY_PARAMETERS = 10
MAX_DISTRIBUTION = 5
TOP_DOMAINS = 50

# Compact pass-1 tuple positions.
_DOMAIN, _NORM, _ORIG, _HOST, _WEBSITE, _ID, _LANG, _INLANG, _QPARAMS, _QREQ = range(10)


# ---------------------------------------------------------------- pass 1


def record_to_compact(record: Dict[str, Any]) -> Tuple[Optional[list], Optional[str]]:
    """Return (compact row, None) or (None, skip reason) for one extraction record."""
    template = record.get("target_url_template")
    if not template:
        return None, "no_template"
    normalized = normalize_template(template, record.get("website_url"))
    if normalized is None:
        return None, "invalid_template"
    domain = registrable_domain(normalized.host)
    if not domain:
        return None, "no_domain"
    return [
        domain,
        normalized.template,
        template,
        normalized.raw_host,
        record.get("website_url"),
        record.get("id"),
        record.get("language"),
        record.get("in_language"),
        record.get("query_parameters") or [],
        record.get("query_required"),
    ], None


def _partition_file(args: Tuple[str, str, int]) -> Dict[str, int]:
    input_path, tmp_root, num_shards = args
    buffers: Dict[int, List[str]] = defaultdict(list)
    stats: Counter = Counter()
    with open(input_path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                stats["skipped_unparseable"] += 1
                continue
            stats["input_records"] += 1
            row, reason = record_to_compact(record)
            if row is None:
                stats[f"skipped_{reason}"] += 1
                continue
            buffers[shard_of(row[_DOMAIN], num_shards)].append(json.dumps(row, ensure_ascii=False))
    pid = os.getpid()
    for shard, lines in buffers.items():
        shard_dir = os.path.join(tmp_root, f"shard_{shard:03d}")
        os.makedirs(shard_dir, exist_ok=True)
        with open(os.path.join(shard_dir, f"{pid}.jsonl"), "a", encoding="utf-8") as out:
            out.write("\n".join(lines) + "\n")
    stats["input_files"] += 1
    return dict(stats)


# ---------------------------------------------------------------- pass 2


def _top(counter: Counter, n: int) -> List[Any]:
    """Keys by count desc, then by key, capped at n (deterministic)."""
    return [key for key, _ in sorted(counter.items(), key=lambda kv: (-kv[1], str(kv[0])))[:n]]


def _majority(counter: Counter) -> Any:
    top = _top(counter, 1)
    return top[0] if top else None


def group_rows(rows: Iterable[list]) -> List[Dict[str, Any]]:
    """Group compact rows into site records, sorted by site_id."""
    groups: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for row in rows:
        key = (row[_DOMAIN], row[_NORM])
        group = groups.get(key)
        if group is None:
            group = groups[key] = {
                "count": 0,
                "templates": Counter(),
                "hosts": Counter(),
                "websites": Counter(),
                "ids": set(),
                "language": Counter(),
                "in_language": Counter(),
                "qparams": Counter(),
                "qreq": Counter(),
            }
        group["count"] += 1
        group["templates"][row[_ORIG]] += 1
        group["hosts"][row[_HOST]] += 1
        if row[_WEBSITE]:
            group["websites"][row[_WEBSITE]] += 1
        if row[_ID]:
            group["ids"].add(row[_ID])
        if row[_LANG]:
            group["language"][row[_LANG]] += 1
        if row[_INLANG]:
            group["in_language"][row[_INLANG]] += 1
        for name in row[_QPARAMS]:
            group["qparams"][name] += 1
        if row[_QREQ] is not None:
            group["qreq"][bool(row[_QREQ])] += 1

    sites = []
    for (domain, normalized), group in groups.items():
        sid = site_id(domain, normalized)
        ids = sorted(group["ids"])
        sites.append(
            {
                "site_id": sid,
                "id": sid,
                "registrable_domain": domain,
                "normalized_template": normalized,
                "target_url_template": _majority(group["templates"]),
                "target_url_templates": _top(group["templates"], MAX_TEMPLATES),
                "target_url_templates_total": len(group["templates"]),
                "hosts": sorted(_top(group["hosts"], MAX_HOSTS)),
                "website_url": _majority(group["websites"]),
                "sample_website_urls": _top(group["websites"], MAX_SAMPLE_URLS),
                "website_urls_total": len(group["websites"]),
                "record_count": group["count"],
                "source_record_ids": ids[:MAX_SOURCE_IDS],
                "source_record_ids_total": len(ids),
                "language": _majority(group["language"]),
                "language_distribution": {
                    k: group["language"][k] for k in _top(group["language"], MAX_DISTRIBUTION)
                },
                "in_language": _majority(group["in_language"]),
                "in_language_distribution": {
                    k: group["in_language"][k] for k in _top(group["in_language"], MAX_DISTRIBUTION)
                },
                "query_parameter": _majority(group["qparams"]),
                "query_parameters": sorted(_top(group["qparams"], MAX_QUERY_PARAMETERS)),
                "query_required": _majority(group["qreq"]),
            }
        )
    sites.sort(key=lambda site: site["site_id"])
    return sites


def _read_shard_rows(shard_dir: str) -> Iterable[list]:
    for name in sorted(os.listdir(shard_dir)):
        with open(os.path.join(shard_dir, name), encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    yield json.loads(line)


def _group_shard(args: Tuple[str, str]) -> Dict[str, Any]:
    shard_dir, output_path = args
    sites = group_rows(_read_shard_rows(shard_dir))
    domain_records: Counter = Counter()
    domain_sites: Counter = Counter()
    with open(output_path, "w", encoding="utf-8") as out:
        for site in sites:
            out.write(json.dumps(site, ensure_ascii=False) + "\n")
            domain_records[site["registrable_domain"]] += site["record_count"]
            domain_sites[site["registrable_domain"]] += 1
    return {
        "sites": len(sites),
        "domains": len(domain_records),
        "records": sum(domain_records.values()),
        "top_domains": [
            [d, domain_records[d], domain_sites[d]] for d in _top(domain_records, TOP_DOMAINS)
        ],
        "sites_per_domain_hist": dict(Counter(min(n, 10) for n in domain_sites.values())),
    }


# ---------------------------------------------------------------- command


def find_result_files(results_root: str) -> List[str]:
    paths = []
    for root, _, files in os.walk(results_root):
        for filename in files:
            if filename == "search_actions.jsonl":
                path = os.path.join(root, filename)
                if os.path.getsize(path) > 0:
                    paths.append(path)
    return sorted(paths)


@click.command(name="dedup")
@click.argument("prefix", type=str)
@click.option("--output-dir", type=str, default=None, help="Default: datasets/<prefix>/sites")
@click.option("--num-shards", type=int, default=DEFAULT_NUM_SHARDS, show_default=True)
@click.option("--workers", type=int, default=DEFAULT_WORKERS, show_default=True)
@click.option(
    "--keep-tmp", is_flag=True, default=False, help="Keep _tmp/ (pass 1) and shards/ (pass 2)."
)
@click.option("--overwrite", is_flag=True, default=False)
def dedup(
    prefix: str,
    output_dir: Optional[str],
    num_shards: int,
    workers: int,
    keep_tmp: bool,
    overwrite: bool,
) -> None:
    """
    Group extraction records globally into sites (registrable domain, normalized template).
    """
    started = time.time()
    results_root = os.path.join(DATASETS_FOLDER, prefix, "results")
    if not os.path.isdir(results_root):
        raise click.ClickException(f"Results directory not found: {results_root}")
    output_dir = output_dir or os.path.join(DATASETS_FOLDER, prefix, "sites")
    sites_path = os.path.join(output_dir, "sites.jsonl")
    if os.path.exists(sites_path) and not overwrite:
        raise click.ClickException(f"{sites_path} exists; pass --overwrite to rebuild it")

    tmp_root = os.path.join(output_dir, "_tmp")
    shards_root = os.path.join(output_dir, "shards")
    for path in (tmp_root, shards_root):
        if os.path.isdir(path):
            shutil.rmtree(path)
        os.makedirs(path)

    input_files = find_result_files(results_root)
    click.echo(f"Pass 1: partitioning {len(input_files)} non-empty result files")
    stats: Counter = Counter()
    with multiprocessing.get_context("spawn").Pool(workers) as pool:
        tasks = [(path, tmp_root, num_shards) for path in input_files]
        for done, file_stats in enumerate(pool.imap_unordered(_partition_file, tasks), 1):
            stats.update(file_stats)
            if done % 100 == 0 or done == len(tasks):
                click.echo(f"  {done}/{len(tasks)} files, {stats['input_records']:,} records")

    click.echo(f"Pass 2: grouping {num_shards} shards")
    shard_tasks = []
    for shard in range(num_shards):
        shard_dir = os.path.join(tmp_root, f"shard_{shard:03d}")
        if os.path.isdir(shard_dir):
            shard_tasks.append((shard_dir, os.path.join(shards_root, f"sites_{shard:03d}.jsonl")))
    shard_results = []
    with multiprocessing.get_context("spawn").Pool(workers) as pool:
        shard_results = pool.map(_group_shard, shard_tasks, chunksize=1)

    tmp_sites_path = sites_path + ".tmp"
    with open(tmp_sites_path, "wb") as out:
        for _, shard_output in shard_tasks:
            with open(shard_output, "rb") as handle:
                shutil.copyfileobj(handle, out)
    os.replace(tmp_sites_path, sites_path)
    if not keep_tmp:
        shutil.rmtree(tmp_root)
        shutil.rmtree(shards_root)

    top_domains = sorted(
        (entry for result in shard_results for entry in result["top_domains"]),
        key=lambda entry: (-entry[1], entry[0]),
    )[:TOP_DOMAINS]
    hist: Counter = Counter()
    for result in shard_results:
        hist.update({int(k): v for k, v in result["sites_per_domain_hist"].items()})
    summary = {
        "prefix": prefix,
        "input_files": stats["input_files"],
        "input_records": stats["input_records"],
        "skipped": {
            k[len("skipped_") :]: v for k, v in sorted(stats.items()) if k.startswith("skipped_")
        },
        "grouped_records": sum(r["records"] for r in shard_results),
        "sites": sum(r["sites"] for r in shard_results),
        "registrable_domains": sum(r["domains"] for r in shard_results),
        "sites_per_domain_hist_10_is_10plus": {str(k): hist[k] for k in sorted(hist)},
        "top_domains_by_record_count": [
            {"registrable_domain": d, "record_count": n, "sites": s} for d, n, s in top_domains
        ],
        "num_shards": num_shards,
        "runtime_seconds": round(time.time() - started, 1),
    }
    with open(os.path.join(output_dir, "summary.json"), "w", encoding="utf-8") as out:
        json.dump(summary, out, indent=2, ensure_ascii=False)
        out.write("\n")

    click.echo(f"Input records:       {summary['input_records']:,}")
    click.echo(f"Skipped records:     {summary['skipped']}")
    click.echo(f"Sites:               {summary['sites']:,}")
    click.echo(f"Registrable domains: {summary['registrable_domains']:,}")
    click.echo(f"Runtime:             {summary['runtime_seconds']} s")
    click.echo(f"Wrote {sites_path}")
