"""``wsa coverage``: share of a site's own search results that Brave web search misses (RQ3).

Rules (sites, queries, result extraction, URL normalization, metrics) are documented in
``src/wsa/coverage.py``. Brave is paid: the command estimates uncached calls first, refuses
over the per-run ($20) or remaining daily ($30, from the ledger) budget, stops at the limit
mid-run, and appends one ledger row to ``docs/costs.csv`` after any run with paid calls.
"""

from __future__ import annotations

import json
import os
import time
from datetime import UTC, datetime
from typing import Any, Dict, List, Optional, Tuple

import click

from wsa.brave import BRAVE_MAX_COUNT, BraveCache, BraveClient, BraveError, resolve_api_key
from wsa.brave import resolve_cache_path as resolve_brave_cache_path
from wsa.cli.fetch import (
    _decode_content,
    _normalize_fetch_url,
    _replace_template_variables,
    _resolve_template_url,
)
from wsa.cli.fetch_sites import PoliteFetcher, run_fetch
from wsa.config import DATASETS_FOLDER
from wsa.coverage import (
    BRAVE_TOP_K,
    DEFAULT_PRICE_PER_CALL,
    PER_DAY_LIMIT_USD,
    PER_RUN_LIMIT_USD,
    REFERENCE_QUERY,
    SITE_TOP_K,
    BudgetExceeded,
    BudgetGuard,
    append_ledger_row,
    bootstrap_mean_ci,
    brave_queries_for,
    candidate_keys,
    chrome_keys,
    count_uncached_calls,
    domain_of,
    extract_result_urls,
    html_sha256,
    iter_fetched_records,
    ledger_spend_on,
    ok_sites,
    overlap_metrics,
    page_link_keys,
    per_site_means,
    plan_queries,
    read_query_rule_label,
    read_site_ids,
    sample_sites,
    select_sites_by_id,
    utc_today,
)
from wsa.env import load_env_file
from wsa.polite import UserAgentError, resolve_user_agent

EXPERIMENT = "site-vs-web-coverage"
DEFAULT_INPUT_DIR = os.path.join(DATASETS_FOLDER, "part", "fetched_sites_pilot")
DEFAULT_PAIRS_OUTPUT = os.path.join(
    DATASETS_FOLDER, "part", "coverage", "site_vs_web_coverage_pairs.jsonl"
)
DEFAULT_RESULTS_STEM = os.path.join("results", "site_vs_web_coverage")
DEFAULT_LEDGER = os.path.join("docs", "costs.csv")
METRIC_FIELDS = [
    "recall_site_op",
    "recall_plain",
    "recall_any",
    "precision_site_op",
    "precision_plain",
]


def _search_url(site: Dict[str, Any], query: str) -> str:
    template = site["target_url_template"]
    base = site.get("website_url_redirected") or site.get("website_url")
    return _normalize_fetch_url(
        _replace_template_variables(_resolve_template_url(template, base), query)
    )


def _fetch_page(fetcher: PoliteFetcher, url: str) -> Dict[str, Any]:
    result = fetcher.get(url)
    page: Dict[str, Any] = {
        "url": url,
        "status": result["status"],
        "status_code": result["status_code"],
        "final_url": result["final_url"],
        "html_sha256": None,
        "html": None,
    }
    if result["status"] == "ok":
        body = result["content_bytes"]
        page["html_sha256"] = html_sha256(body)
        page["html"] = _decode_content(body, result["headers"])
    return page


def site_search(
    site: Dict[str, Any], queries: List[Dict[str, str]], fetcher: PoliteFetcher
) -> List[Dict[str, Any]]:
    """Fetch the reference page and one result page per query; return one pair per query."""
    domain = site["registrable_domain"]
    reference = _fetch_page(fetcher, _search_url(site, REFERENCE_QUERY))
    reference_keys = (
        page_link_keys(reference["html"], reference["final_url"]) if reference["html"] else set()
    )
    reference_content_keys = (
        page_link_keys(reference["html"], reference["final_url"], content_only=True)
        if reference["html"]
        else set()
    )
    reference_candidates = (
        candidate_keys(
            reference["html"],
            reference["final_url"],
            domain,
            search_url=_search_url(site, REFERENCE_QUERY),
        )
        if reference["html"]
        else []
    )
    fetched = []
    for item in queries:
        url = _search_url(site, item["query"])
        fetched.append((item, url, _fetch_page(fetcher, url)))
    chrome = chrome_keys(
        reference_content_keys,
        [
            page_link_keys(page["html"], page["final_url"]) if page["html"] else set()
            for _, _, page in fetched
        ],
    )
    pairs = []
    for item, url, page in fetched:
        site_urls: List[str] = []
        same_as_reference = False
        if page["html"]:
            final_domain = domain_of(page["final_url"])
            same_as_reference = bool(reference_candidates) and (
                candidate_keys(page["html"], page["final_url"], domain, search_url=url)
                == reference_candidates
            )
            if not same_as_reference:
                site_urls = extract_result_urls(
                    page["html"],
                    page["final_url"],
                    domain,
                    reference_keys=chrome,
                    search_url=url,
                    top_k=SITE_TOP_K,
                )
            if final_domain and final_domain != domain:
                site_urls = []  # search redirected off-site
        pairs.append(
            {
                "site_id": site.get("site_id"),
                "registrable_domain": domain,
                "language": site.get("language"),
                "target_url_template": site.get("target_url_template"),
                "query": item["query"],
                "query_rule": item["rule"],
                "search_url": url,
                "search_status": page["status"],
                "search_status_code": page["status_code"],
                "search_final_url": page["final_url"],
                "search_html_sha256": page["html_sha256"],
                "reference_status": reference["status"],
                "reference_html_sha256": reference["html_sha256"],
                "reference_link_count": len(reference_keys),
                "chrome_link_count": len(chrome),
                "same_as_reference": same_as_reference,
                "site_urls": site_urls,
            }
        )
    return pairs


def _brave_side(client: BraveClient, brave_query: str) -> Dict[str, Any]:
    try:
        entry, hit = client.search(brave_query, BRAVE_MAX_COUNT)
    except BraveError as exc:
        return {"query": brave_query, "error": str(exc), "urls": [], "cache_hit": False}
    urls = [r.get("url") for r in entry.get("results") or [] if r.get("url")][:BRAVE_TOP_K]
    return {"query": brave_query, "error": None, "urls": urls, "cache_hit": hit}


def add_metrics(pair: Dict[str, Any]) -> None:
    site_urls = pair["site_urls"]
    a = pair.get("brave_site_op") or {}
    b = pair.get("brave_plain") or {}
    ma = overlap_metrics(site_urls, a.get("urls") or [])
    mb = overlap_metrics(site_urls, b.get("urls") or [])
    mab = overlap_metrics(site_urls, (a.get("urls") or []) + (b.get("urls") or []))
    ok = bool(site_urls) and not a.get("error") and not b.get("error") and a and b
    pair["n_site_results"] = ma["n_site"]
    pair["n_brave_site_op"] = ma["n_brave"]
    pair["n_brave_plain"] = mb["n_brave"]
    pair["n_brave_plain_on_domain"] = sum(
        1
        for url in (b.get("urls") or [])
        if domain_of(url) == pair["registrable_domain"]
    )
    pair["n_found_site_op"] = ma["n_found"]
    pair["n_found_plain"] = mb["n_found"]
    pair["recall_site_op"] = ma["recall"] if ok else None
    pair["recall_plain"] = mb["recall"] if ok else None
    pair["recall_any"] = mab["recall"] if ok else None
    pair["precision_site_op"] = ma["precision"] if ok else None
    pair["precision_plain"] = mb["precision"] if ok else None


def summarize(pairs: List[Dict[str, Any]], seed: int) -> Dict[str, Any]:
    scored = [p for p in pairs if p.get("recall_site_op") is not None]
    summary: Dict[str, Any] = {
        "pairs_total": len(pairs),
        "pairs_scored": len(scored),
        "sites_total": len({p["site_id"] for p in pairs}),
        "sites_scored": len({p["site_id"] for p in scored}),
        "pairs_search_not_ok": sum(1 for p in pairs if p["search_status"] != "ok"),
        "pairs_search_ok_zero_results": sum(
            1 for p in pairs if p["search_status"] == "ok" and not p["site_urls"]
        ),
        "pairs_same_as_reference": sum(1 for p in pairs if p.get("same_as_reference")),
        "pairs_brave_error": sum(
            1
            for p in pairs
            if (p.get("brave_site_op") or {}).get("error") or (p.get("brave_plain") or {}).get("error")
        ),
        "mean_site_results_per_scored_pair": (
            sum(p["n_site_results"] for p in scored) / len(scored) if scored else None
        ),
        "metrics_over_sites": {},
        "metrics_by_query_rule": {},
    }
    for field in METRIC_FIELDS:
        summary["metrics_over_sites"][field] = bootstrap_mean_ci(
            per_site_means(scored, field), seed=seed
        )
    for rule in sorted({p["query_rule"] for p in scored}):
        subset = [p for p in scored if p["query_rule"] == rule]
        summary["metrics_by_query_rule"][rule] = {
            field: bootstrap_mean_ci(per_site_means(subset, field), seed=seed)
            for field in ("recall_site_op", "recall_plain")
        }
    return summary


def _fmt_ci(stat: Dict[str, Any]) -> str:
    if stat.get("mean") is None:
        return "n/a"
    return f"{stat['mean']:.3f} [{stat['ci_low']:.3f}, {stat['ci_high']:.3f}] (n={stat['n']})"


def _missing(stat: Dict[str, Any]) -> str:
    if stat.get("mean") is None:
        return "n/a"
    return f"{1 - stat['mean']:.3f} [{1 - stat['ci_high']:.3f}, {1 - stat['ci_low']:.3f}]"


def render_markdown(report: Dict[str, Any], examples: List[Dict[str, Any]]) -> str:
    s = report["summary"]
    m = s["metrics_over_sites"]
    run = report["run"]
    lines = [
        "# Site search vs. web search coverage (E4 pilot)",
        "",
        f"Generated {run['finished_at']} by `wsa coverage` ("
        + (f"sites from `{run['site_ids_file']}`"
           + (f", query rule `{run['query_rule_label']}`" if run.get("query_rule_label") else "")
           if run.get("site_ids_file")
           else f"seed {run['seed']}")
        + "). "
        f"Input: {run['ok_sites_available']} ok sites (one per registrable domain) from "
        f"`{run['input_dir_name']}`; {run['eligible_sites']} eligible (>= {run['queries_per_site']} "
        f"query terms); {run['sampled_sites']} sampled.",
        "",
        "RQ3: for the same query, what share of a site's own top-10 search results is not in "
        "the Brave top 20? Rules: `src/wsa/coverage.py` docstring. Means over sites (site "
        "mean over its queries), 95% percentile bootstrap CI over sites.",
        "",
        "## Headline",
        "",
        "| Metric | Mean [95% CI] |",
        "|---|---|",
        f"| Share of site results missing from Brave `q site:domain` | {_missing(m['recall_site_op'])} |",
        f"| Share of site results missing from plain Brave `q` | {_missing(m['recall_plain'])} |",
        f"| Share found in Brave `site:` (recall) | {_fmt_ci(m['recall_site_op'])} |",
        f"| Share found in plain Brave (recall) | {_fmt_ci(m['recall_plain'])} |",
        f"| Share found in either | {_fmt_ci(m['recall_any'])} |",
        f"| Reverse: Brave `site:` results also in site results | {_fmt_ci(m['precision_site_op'])} |",
        f"| Reverse: plain Brave results also in site results | {_fmt_ci(m['precision_plain'])} |",
        "",
        "## By query rule (recall)",
        "",
        "| Rule | Brave `site:` | Plain Brave |",
        "|---|---|---|",
    ]
    for rule, stats in s["metrics_by_query_rule"].items():
        lines.append(f"| {rule} | {_fmt_ci(stats['recall_site_op'])} | {_fmt_ci(stats['recall_plain'])} |")
    lines += [
        "",
        "## Coverage of the run",
        "",
        f"- (site, query) pairs: {s['pairs_total']} on {s['sites_total']} sites; scored "
        f"(>= 1 site result, both Brave calls ok): {s['pairs_scored']} on {s['sites_scored']} sites.",
        f"- Site search page not fetched ok: {s['pairs_search_not_ok']} pairs; fetched ok but 0 "
        f"result links extracted: {s['pairs_search_ok_zero_results']} pairs (of which "
        f"{s['pairs_same_as_reference']} looked like the nonsense-query page).",
        f"- Brave errors: {s['pairs_brave_error']} pairs. Mean site results per scored pair: "
        + (f"{s['mean_site_results_per_scored_pair']:.2f}" if s["mean_site_results_per_scored_pair"] is not None else "n/a")
        + ".",
        f"- Brave: {run['brave_paid_calls']} paid calls, {run['brave_cache_hits']} cache hits, "
        f"estimated ${run['brave_usd']:.3f} (price ${run['price_per_call']} per call, "
        f"{run['usd_kind']}). Brave is called only for pairs with >= 1 site result.",
        "",
        "## Examples",
        "",
    ]
    for ex in examples:
        lines += [
            f"- `{ex['registrable_domain']}`, query `{ex['query']}` ({ex['query_rule']}): "
            f"{ex['n_site_results']} site results; found in Brave `site:` "
            f"{ex['n_found_site_op']} / {ex['n_brave_site_op']} returned, in plain Brave "
            f"{ex['n_found_plain']} / {ex['n_brave_plain']} returned "
            f"({ex['n_brave_plain_on_domain']} plain results on the domain).",
        ]
    lines += [
        "",
        "## Caveats",
        "",
        "- Result extraction is heuristic (link filters + chrome subtraction via a nonsense-query page);"
        "JS-rendered result pages give 0 links and are not scored.",
        "- Queries are one or two distinctive homepage terms, not real user queries.",
        "- A site result missing from the Brave top 20 can still be in the Brave index; "
        "this measures top-k overlap for the same query, not index coverage.",
        "",
    ]
    return "\n".join(lines)


def _pick_examples(pairs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    scored = [p for p in pairs if p.get("recall_site_op") is not None]
    picks: List[Dict[str, Any]] = []
    for predicate in (
        lambda p: p["n_found_site_op"] == 0,
        lambda p: 0 < p["recall_site_op"] < 1,
        lambda p: p["n_found_plain"] > 0,
        lambda p: True,
    ):
        for pair in scored:
            if pair not in picks and predicate(pair):
                picks.append(pair)
                break
        if len(picks) >= 3:
            break
    return picks[:3]


@click.command(name="coverage")
@click.option("--input-dir", type=str, default=DEFAULT_INPUT_DIR, show_default=True,
              help="wsa fetch-sites output directory (shard_*/search_actions.jsonl[.part]).")
@click.option("--sites", "n_sites", type=int, default=50, show_default=True)
@click.option("--queries-per-site", type=int, default=2, show_default=True)
@click.option("--seed", type=int, default=13, show_default=True)
@click.option("--site-ids", "site_ids_file", type=str, default=None,
              help="File with site IDs (one per line, '#' comments; optional frozen queries after "
              "the ID, tab-separated). Use exactly these sites instead of the seeded sample "
              "(--sites and --seed are then not used for sampling).")
@click.option("--min-sites", type=int, default=20, show_default=True,
              help="Refuse to run with fewer eligible sites.")
@click.option("--pairs-output", type=str, default=DEFAULT_PAIRS_OUTPUT, show_default=True)
@click.option("--results-stem", type=str, default=DEFAULT_RESULTS_STEM, show_default=True,
              help="Writes <stem>.json and <stem>.md.")
@click.option("--brave-cache", type=str, default=None,
              help="Default: $BRAVE_SEARCH_CACHE_PATH or evaluation/cache/brave_search.json.")
@click.option("--ledger", type=str, default=DEFAULT_LEDGER, show_default=True)
@click.option("--extra-ledger", "extra_ledgers", type=str, multiple=True,
              help="More ledgers whose rows count toward today's spend (read only).")
@click.option("--price-per-call", type=float, default=DEFAULT_PRICE_PER_CALL, show_default=True)
@click.option("--usd-kind", type=str, default="estimated", show_default=True)
@click.option("--per-run-limit", type=float, default=PER_RUN_LIMIT_USD, show_default=True)
@click.option("--per-day-limit", type=float, default=PER_DAY_LIMIT_USD, show_default=True)
@click.option("--concurrency", type=int, default=8, show_default=True,
              help="Sites searched in parallel (one in flight per domain, >= 1 s per host).")
@click.option("--brave-interval", type=float, default=1.1, show_default=True)
@click.option("--env-file", type=str, default=".env", show_default=True)
@click.option("--dry-run", is_flag=True, help="Print planned and uncached Brave calls; no requests.")
@click.option("--site-search-only", is_flag=True,
              help="Fetch site search pages and write the pairs file; no Brave calls, no results.")
def coverage(
    input_dir: str,
    n_sites: int,
    queries_per_site: int,
    seed: int,
    site_ids_file: Optional[str],
    min_sites: int,
    pairs_output: str,
    results_stem: str,
    brave_cache: Optional[str],
    ledger: str,
    extra_ledgers: Tuple[str, ...],
    price_per_call: float,
    usd_kind: str,
    per_run_limit: float,
    per_day_limit: float,
    concurrency: int,
    brave_interval: float,
    env_file: str,
    dry_run: bool,
    site_search_only: bool,
) -> None:
    """Measure how many of a site's own search results Brave web search returns (RQ3)."""
    load_env_file(env_file)
    sites = ok_sites(iter_fetched_records(input_dir))
    query_rule_label: Optional[str] = None
    planned = plan_queries(sites, queries_per_site)
    eligible = sum(1 for _, q in planned if len(q) >= queries_per_site)
    if site_ids_file:
        wanted = read_site_ids(site_ids_file)
        query_rule_label = read_query_rule_label(site_ids_file)
        sampled, missing_ids, ineligible_ids = select_sites_by_id(
            planned, wanted, queries_per_site, query_rule_label
        )
        if query_rule_label:
            click.echo(f"query rule label from file header: {query_rule_label}")
        click.echo(
            f"site IDs from {site_ids_file}: {len(wanted)} "
            f"({sum(1 for _, q in wanted if q)} with frozen queries); "
            f"not in input: {len(missing_ids)}; "
            f"ineligible (< {queries_per_site} queries): {len(ineligible_ids)}"
        )
        for site_id in missing_ids:
            click.echo(f"  skipped (not an ok site in input): {site_id}")
        for site_id in ineligible_ids:
            click.echo(f"  skipped (ineligible): {site_id}")
    else:
        sampled = sample_sites(planned, n_sites, queries_per_site, seed)
    click.echo(
        f"ok sites (one per domain): {len(sites)}; eligible: {eligible}; sampled: {len(sampled)}"
    )
    if len(sampled) < min_sites:
        raise click.ClickException(f"only {len(sampled)} eligible sites (< --min-sites {min_sites})")

    cache = BraveCache(brave_cache or resolve_brave_cache_path())
    uncached, total = count_uncached_calls(sampled, cache.has, BRAVE_MAX_COUNT)
    today = utc_today()
    spent_today = ledger_spend_on([ledger, *extra_ledgers], today)
    guard = BudgetGuard(
        price_per_call, spent_today, per_run_limit=per_run_limit, per_day_limit=per_day_limit
    )
    estimate = uncached * price_per_call
    click.echo(
        f"Brave requests planned: {total} (upper bound; only pairs with site results are sent); "
        f"uncached: {uncached}; estimate ${estimate:.2f} at ${price_per_call}/call; "
        f"ledger spend today ({today} UTC): ${spent_today:.2f}; "
        f"limits ${per_run_limit:.2f}/run, ${per_day_limit:.2f}/day"
    )
    try:
        guard.check_plan(uncached)
    except BudgetExceeded as exc:
        raise click.ClickException(f"budget guard: {exc}")
    if dry_run:
        for site, queries in sampled[:5]:
            click.echo(f"  e.g. {site['registrable_domain']}: {[q['query'] for q in queries]}")
        return

    api_key = resolve_api_key()
    if uncached and not api_key and not site_search_only:
        raise click.ClickException("BRAVE_API_KEY is not set (needed for uncached calls)")
    try:
        user_agent = resolve_user_agent()
    except UserAgentError as exc:
        raise click.ClickException(str(exc))
    click.echo("User-Agent and contact URL taken from the environment.")

    started = datetime.now(UTC)
    client = BraveClient(api_key, cache, on_paid_call=guard.charge, min_interval=brave_interval)
    pairs: List[Dict[str, Any]] = []
    stopped_reason: Optional[str] = None
    try:
        fetcher = PoliteFetcher(user_agent)
        queries_by_site = {site["site_id"]: queries for site, queries in sampled}
        t0 = time.time()

        def on_result(site_pairs: List[Dict[str, Any]]) -> None:
            pairs.extend(site_pairs)
            done = len({p["site_id"] for p in pairs})
            if done % 10 == 0:
                click.echo(f"  site search: {done}/{len(sampled)} sites ({time.time() - t0:.0f} s)")

        def work(site: Dict[str, Any]) -> List[Dict[str, Any]]:
            try:
                return site_search(site, queries_by_site[site["site_id"]], fetcher)
            except Exception as exc:  # noqa: BLE001
                return [
                    {
                        "site_id": site.get("site_id"),
                        "registrable_domain": site["registrable_domain"],
                        "language": site.get("language"),
                        "target_url_template": site.get("target_url_template"),
                        "query": q["query"],
                        "query_rule": q["rule"],
                        "search_status": "error",
                        "search_error": f"{type(exc).__name__}: {exc}"[:200],
                        "site_urls": [],
                    }
                    for q in queries_by_site[site["site_id"]]
                ]

        run_fetch(iter([s for s, _ in sampled]), work, on_result, concurrency=concurrency)
        pairs.sort(key=lambda p: (str(p["site_id"]), p["query_rule"]))
        click.echo(
            f"Site search done: {sum(1 for p in pairs if p['site_urls'])}/{len(pairs)} pairs "
            "with >= 1 result."
        )
        for pair in pairs:
            if site_search_only or not pair["site_urls"]:
                continue
            brave_queries = brave_queries_for(pair["query"], pair["registrable_domain"])
            try:
                pair["brave_site_op"] = _brave_side(client, brave_queries["site_op"])
                pair["brave_plain"] = _brave_side(client, brave_queries["plain"])
            except BudgetExceeded as exc:
                stopped_reason = f"budget guard: {exc}"
                click.echo(f"Stopping Brave calls: {stopped_reason}")
                break
    finally:
        paid = client.paid_calls
        usd = round(paid * price_per_call, 4)
        if paid:
            append_ledger_row(
                ledger,
                {
                    "date": today,
                    "experiment": EXPERIMENT,
                    "service": "brave",
                    "model": "web-search",
                    "calls": paid,
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "usd": f"{usd:.4f}",
                    "usd_kind": usd_kind,
                    "output_path": results_stem + ".json",
                },
            )
            click.echo(f"Ledger row written: {paid} Brave calls, ${usd:.4f} ({usd_kind}).")

    if site_search_only:
        os.makedirs(os.path.dirname(pairs_output) or ".", exist_ok=True)
        with open(pairs_output, "w", encoding="utf-8") as handle:
            for pair in pairs:
                handle.write(json.dumps(pair, ensure_ascii=False) + "\n")
        click.echo(f"Wrote {pairs_output} (site search only)")
        return
    for pair in pairs:
        add_metrics(pair)
    summary = summarize(pairs, seed)
    report = {
        "experiment": EXPERIMENT,
        "run": {
            "started_at": started.isoformat(timespec="seconds"),
            "finished_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "input_dir_name": os.path.basename(os.path.normpath(input_dir)),
            "ok_sites_available": len(sites),
            "eligible_sites": eligible,
            "sampled_sites": len(sampled),
            "sampled_site_ids": [s["site_id"] for s, _ in sampled],
            "queries_per_site": queries_per_site,
            "seed": seed,
            "site_ids_file": os.path.basename(site_ids_file) if site_ids_file else None,
            "query_rule_label": query_rule_label,
            "site_top_k": SITE_TOP_K,
            "brave_top_k": BRAVE_TOP_K,
            "reference_query": REFERENCE_QUERY,
            "brave_planned_requests": total,
            "brave_uncached_before_run": uncached,
            "brave_paid_calls": client.paid_calls,
            "brave_cache_hits": client.cache_hits,
            "brave_usd": round(client.paid_calls * price_per_call, 4),
            "price_per_call": price_per_call,
            "usd_kind": usd_kind,
            "stopped_reason": stopped_reason,
        },
        "summary": summary,
    }
    examples = _pick_examples(pairs)
    report["examples"] = [
        {k: ex.get(k) for k in (
            "registrable_domain", "query", "query_rule", "site_urls", "n_site_results",
            "n_found_site_op", "n_brave_site_op", "n_found_plain", "n_brave_plain",
            "n_brave_plain_on_domain",
        )}
        for ex in examples
    ]

    os.makedirs(os.path.dirname(pairs_output) or ".", exist_ok=True)
    with open(pairs_output, "w", encoding="utf-8") as handle:
        for pair in pairs:
            handle.write(json.dumps(pair, ensure_ascii=False) + "\n")
    os.makedirs(os.path.dirname(results_stem) or ".", exist_ok=True)
    with open(results_stem + ".json", "w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    with open(results_stem + ".md", "w", encoding="utf-8") as handle:
        handle.write(render_markdown(report, examples))
    m = summary["metrics_over_sites"]
    click.echo(f"recall site: {_fmt_ci(m['recall_site_op'])}; plain: {_fmt_ci(m['recall_plain'])}")
    click.echo(f"Wrote {pairs_output}, {results_stem}.json, {results_stem}.md")
