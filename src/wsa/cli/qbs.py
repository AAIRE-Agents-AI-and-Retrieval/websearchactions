"""``wsa bench qbs``: query-based sampling of each core site's own search endpoint.

Method rules (probe terms, requests, result text, output row) are in
``src/wsa/benchmark/qbs.py``. Crawl rules (spec 11): robots.txt, research User-Agent with
``WSA_CONTACT_URL``, >= 1 s between requests to one host, one site per registrable domain
in flight, every non-``ok`` site logged in ``<output>.skipped.jsonl``.

Output is append-only and resumable: ``--resume`` skips site_ids already in the output (a
last line cut by a crash is removed first). Without ``--resume`` an existing non-empty output
is an error. Each run appends one line to ``<output>.runs.jsonl`` (wall-clock, sites/s, peak
RSS, stop reason) and rewrites ``<output>.summary.json`` over the whole output file.

Memory guard: the run stops taking new sites (in-flight sites finish) when the process RSS
passes ``--max-rss-gb`` (4) or MemAvailable falls below ``--min-available-gb`` (3).
"""

from __future__ import annotations

import json
import os
import resource
import threading
import time
from datetime import UTC, datetime
from typing import Any, Callable, Dict, Iterator, List, Optional, Set

import click

from wsa.benchmark.io import load_resumable, read_jsonl
from wsa.benchmark.qbs import (
    document_frequencies,
    draw_stratified,
    read_benchmark_queries,
    sample_site,
    seed_terms,
    summarize_rows,
)
from wsa.cli.fetch import (
    _decode_content,
    _normalize_fetch_url,
    _replace_template_variables,
    _resolve_template_url,
)
from wsa.cli.fetch_sites import PoliteFetcher, ProgressReporter, run_fetch
from wsa.coverage import iter_fetched_records
from wsa.env import load_env_file
from wsa.polite import UserAgentError, resolve_user_agent

DEFAULT_DOCS = "datasets/part/bench/docs_core.jsonl"
DEFAULT_FETCHED_DIR = "datasets/part/fetched_sites_core"
DEFAULT_QUERIES = "datasets/part/bench/queries.jsonl"
DEFAULT_OUTPUT = "datasets/part/bench/qbs/qbs_core.jsonl"
DEFAULT_CONCURRENCY = 64
SITE_FIELDS = ("site_id", "registrable_domain", "target_url_template", "website_url",
               "website_url_redirected")


# ---------------------------------------------------------------- memory guard


def read_rss_bytes(path: str = "/proc/self/status") -> Optional[int]:
    try:
        with open(path, encoding="ascii") as handle:
            for line in handle:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        return None
    return None


def read_mem_available_bytes(path: str = "/proc/meminfo") -> Optional[int]:
    try:
        with open(path, encoding="ascii") as handle:
            for line in handle:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        return None
    return None


class MemoryGuard:
    """Says stop when RSS > max_rss or MemAvailable < min_available (checked at most every
    ``every`` seconds). Readers and clock are injectable for tests."""

    def __init__(
        self,
        max_rss_bytes: float,
        min_available_bytes: float,
        *,
        every: float = 1.0,
        rss: Callable[[], Optional[int]] = read_rss_bytes,
        available: Callable[[], Optional[int]] = read_mem_available_bytes,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.max_rss = max_rss_bytes
        self.min_available = min_available_bytes
        self.every = every
        self._rss = rss
        self._available = available
        self._clock = clock
        self._last = -float("inf")
        self.reason: Optional[str] = None
        self.peak_rss = 0
        self.min_seen_available: Optional[int] = None
        self._lock = threading.Lock()

    def check(self) -> Optional[str]:
        with self._lock:
            if self.reason is not None:
                return self.reason
            now = self._clock()
            if now - self._last < self.every:
                return None
            self._last = now
            rss = self._rss()
            available = self._available()
            if rss is not None:
                self.peak_rss = max(self.peak_rss, rss)
                if rss > self.max_rss:
                    self.reason = f"RSS {rss / 1e9:.2f} GB > {self.max_rss / 1e9:.2f} GB"
            if available is not None:
                if self.min_seen_available is None or available < self.min_seen_available:
                    self.min_seen_available = available
                if available < self.min_available and self.reason is None:
                    self.reason = (
                        f"MemAvailable {available / 1e9:.2f} GB < {self.min_available / 1e9:.2f} GB"
                    )
            return self.reason


def guarded(sites: Iterator[Dict[str, Any]], guard: MemoryGuard) -> Iterator[Dict[str, Any]]:
    """Yield sites until the memory guard says stop."""
    for site in sites:
        if guard.check():
            return
        yield site


# ---------------------------------------------------------------- input


def read_site_id_file(path: str) -> List[str]:
    """First tab-separated field per line; ``#`` comments and blank lines skipped."""
    ids = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            field = line.split("#", 1)[0].split("\t", 1)[0].strip()
            if field:
                ids.append(field)
    return ids


def load_sites(
    docs_path: str, fetched_dir: str, wanted: Optional[Set[str]] = None
) -> tuple[List[Dict[str, Any]], Any, int]:
    """(sites in docs order with seed fields + fetch fields, df, n_docs).

    df covers all docs (so seed terms do not depend on the sample). Only the docs in
    ``wanted`` (all if None) are returned.
    """
    docs: Dict[str, Dict[str, Any]] = {}
    order: List[str] = []

    def all_docs() -> Iterator[Dict[str, Any]]:
        for doc in read_jsonl(docs_path):
            if wanted is None or doc["site_id"] in wanted:
                docs[doc["site_id"]] = {
                    key: doc.get(key)
                    for key in ("site_id", "domain", "title", "meta_description",
                                "core_reasons", "language")
                }
                order.append(doc["site_id"])
            yield doc

    df, n_docs = document_frequencies(all_docs())
    for record in iter_fetched_records(fetched_dir):
        site = docs.get(str(record.get("site_id")))
        if site is None or record.get("fetch_status") != "ok":
            continue
        for key in SITE_FIELDS:
            value = record.get(key)
            site[key] = value if value not in ("None", "") else None
    sites = [docs[s] for s in order if docs[s].get("target_url_template")]
    return sites, df, n_docs


def search_url(site: Dict[str, Any], query: str) -> str:
    base = site.get("website_url_redirected") or site.get("website_url")
    return _normalize_fetch_url(
        _replace_template_variables(_resolve_template_url(site["target_url_template"], base), query)
    )


def make_fetch_page(fetcher: PoliteFetcher) -> Callable[[str], Dict[str, Any]]:
    def fetch_page(url: str) -> Dict[str, Any]:
        result = fetcher.get(url)
        html = None
        if result["status"] == "ok":
            html = _decode_content(result["content_bytes"], result["headers"])
        return {
            "status": result["status"],
            "status_code": result["status_code"],
            "final_url": result["final_url"],
            "reason": result.get("reason"),
            "html": html,
        }

    return fetch_page


def safe_sample_site(site, seeds, fetch_page, exclude) -> Dict[str, Any]:
    try:
        row = sample_site(site, seeds, fetch_page, search_url, exclude=exclude)
    except Exception as exc:  # noqa: BLE001
        row = {
            "site_id": site["site_id"],
            "registrable_domain": site.get("registrable_domain"),
            "core_reasons": site.get("core_reasons"),
            "language": site.get("language"),
            "site_status": "error",
            "error": f"{type(exc).__name__}: {exc}"[:300],
            "reference_status": None,
            "probes": [],
            "n_results": 0,
            "sampled_text": "",
        }
    row["fetched_at"] = datetime.now(UTC).isoformat(timespec="seconds")
    return row


# ---------------------------------------------------------------- command


@click.command("qbs")
@click.option("--docs", "docs_path", default=DEFAULT_DOCS, show_default=True,
              type=click.Path(exists=True), help="Core site documents (title, meta, core_reasons).")
@click.option("--fetched-dir", default=DEFAULT_FETCHED_DIR, show_default=True,
              help="wsa fetch-sites output with the URL templates.")
@click.option("--queries", "queries_path", default=DEFAULT_QUERIES, show_default=True,
              help="Benchmark queries; probe terms equal to one of them are not used.")
@click.option("--out", "output", default=DEFAULT_OUTPUT, show_default=True, type=click.Path())
@click.option("--site-ids", "site_ids_file", type=click.Path(exists=True),
              help="Only these site_ids (one per line, first tab field), in file order.")
@click.option("--draw-pilot", type=int, default=None,
              help="Write a stratified sample (half random, half popular) of N site_ids to "
              "--site-ids-out and exit.")
@click.option("--site-ids-out", type=click.Path(), help="Target file for --draw-pilot.")
@click.option("--seed", type=int, default=0, show_default=True, help="Seed for --draw-pilot.")
@click.option("--limit", type=int, default=None, help="Sample at most N new sites.")
@click.option("--concurrency", type=int, default=DEFAULT_CONCURRENCY, show_default=True)
@click.option("--resume", is_flag=True, help="Append to an existing output, skip done site_ids.")
@click.option("--min-interval", type=float, default=1.0, show_default=True,
              help="Seconds between requests to one host (>= 1).")
@click.option("--max-rss-gb", type=float, default=4.0, show_default=True)
@click.option("--min-available-gb", type=float, default=3.0, show_default=True)
@click.option("--progress-seconds", type=float, default=60.0, show_default=True)
def qbs(docs_path, fetched_dir, queries_path, output, site_ids_file, draw_pilot, site_ids_out,
        seed, limit, concurrency, resume, min_interval, max_rss_gb, min_available_gb,
        progress_seconds):
    """Query-based sampling of the core sites' own search endpoints (polite crawl)."""
    if draw_pilot:
        if not site_ids_out:
            raise click.ClickException("--draw-pilot needs --site-ids-out")
        drawn = draw_stratified(read_jsonl(docs_path), draw_pilot, seed)
        os.makedirs(os.path.dirname(site_ids_out) or ".", exist_ok=True)
        with open(site_ids_out, "w", encoding="utf-8") as handle:
            handle.write(f"# wsa bench qbs --draw-pilot {draw_pilot} --seed {seed}; "
                         "site_id<TAB>stratum\n")
            for site_id, stratum in drawn:
                handle.write(f"{site_id}\t{stratum}\n")
        click.echo(f"{len(drawn)} site_ids -> {site_ids_out}")
        return

    load_env_file()
    try:
        user_agent = resolve_user_agent()
    except UserAgentError as exc:
        raise click.ClickException(str(exc))
    if min_interval < 1.0:
        raise click.ClickException("--min-interval must be >= 1.0 (crawl rule)")
    if os.path.exists(output) and os.path.getsize(output) > 0 and not resume:
        raise click.ClickException(f"{output} exists; pass --resume to continue it")

    os.makedirs(os.path.dirname(output) or ".", exist_ok=True)
    done = load_resumable(output, key=lambda r: r["site_id"])
    click.echo(f"Resuming: {len(done):,} sites already in {output}")
    wanted = set(read_site_id_file(site_ids_file)) if site_ids_file else None
    t_load = time.time()
    sites, df, n_docs = load_sites(docs_path, fetched_dir, wanted)
    if site_ids_file:
        position = {s: i for i, s in enumerate(read_site_id_file(site_ids_file))}
        sites.sort(key=lambda s: position[s["site_id"]])
    exclude = read_benchmark_queries(queries_path if os.path.exists(queries_path) else None)
    todo = [s for s in sites if s["site_id"] not in done]
    if limit is not None:
        todo = todo[:limit]
    click.echo(f"Loaded {len(sites):,} sites with a template ({n_docs:,} docs for IDF, "
               f"{len(exclude)} benchmark queries excluded) in {time.time() - t_load:.0f} s; "
               f"{len(todo):,} to sample.")
    click.echo("User-Agent and contact URL taken from the environment.")

    fetcher = PoliteFetcher(user_agent, min_interval=min_interval, dns_threads=max(64, concurrency))
    fetch_page = make_fetch_page(fetcher)
    guard = MemoryGuard(max_rss_gb * 1e9, min_available_gb * 1e9)
    progress = ProgressReporter(progress_seconds, label="qbs")
    skipped_path = output + ".skipped.jsonl"
    started = datetime.now(UTC)
    t0 = time.time()
    n_new = 0

    def work(site: Dict[str, Any]) -> Dict[str, Any]:
        seeds = seed_terms(site, df, n_docs, exclude)
        return safe_sample_site(site, seeds, fetch_page, exclude)

    with open(output, "a", encoding="utf-8") as out, \
            open(skipped_path, "a", encoding="utf-8") as skipped, progress:

        def on_result(row: Dict[str, Any]) -> None:
            nonlocal n_new
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()
            n_new += 1
            progress.record(row["site_status"])
            guard.check()
            if row["site_status"] != "ok":
                reason = row.get("error")
                if reason is None and row["probes"]:
                    reason = row["probes"][0].get("note") or row["probes"][0].get("status")
                skipped.write(json.dumps({
                    "site_id": row["site_id"],
                    "registrable_domain": row["registrable_domain"],
                    "status": row["site_status"],
                    "reason": reason,
                    "fetched_at": row["fetched_at"],
                }, ensure_ascii=False) + "\n")
                skipped.flush()

        run_fetch(guarded(iter(todo), guard), work, on_result, concurrency=concurrency)

    wall = time.time() - t0
    peak_rss = max(guard.peak_rss, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)
    run = {
        "started_at": started.isoformat(timespec="seconds"),
        "finished_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "sites_planned": len(todo),
        "sites_done": n_new,
        "wall_clock_seconds": round(wall, 1),
        "sites_per_second": round(n_new / wall, 3) if wall > 0 else None,
        "concurrency": concurrency,
        "min_interval": min_interval,
        "peak_rss_gb": round(peak_rss / 1e9, 3),
        "min_mem_available_gb": (round(guard.min_seen_available / 1e9, 2)
                                 if guard.min_seen_available is not None else None),
        "stop_reason": guard.reason,
        "site_ids_file": site_ids_file,
        "status": dict(sorted(progress.counts.items())),
    }
    with open(output + ".runs.jsonl", "a", encoding="utf-8") as handle:
        handle.write(json.dumps(run) + "\n")
    summary = summarize_rows(read_jsonl(output))
    with open(output + ".summary.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
        handle.write("\n")
    click.echo(progress.line(), err=True)
    if guard.reason:
        click.echo(f"Stopped early by the memory guard: {guard.reason}")
    click.echo(json.dumps(run))
    click.echo(f"Summary over {summary['sites']:,} sites -> {output}.summary.json")
