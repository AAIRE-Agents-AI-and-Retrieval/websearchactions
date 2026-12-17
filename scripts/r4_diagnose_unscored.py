"""Diagnose why R4 (``wsa coverage``) sites gave no parsable site-search results.

Two steps:

``fetch``     For every site in a pairs file whose pairs all have 0 ``site_urls``, fetch the
              reference (nonsense-query) page and the query pages again with
              ``PoliteFetcher`` (robots.txt, research UA from ``WSA_CONTACT_URL``, >= 1 s per
              host). The pilot pairs file stores only HTML hashes, so this is the evidence.
              Raw HTML goes to ``<html-dir>/<site_id>/{ref,q1,q2}.html`` plus ``meta.json``
              (status, final URL). Data only; not in git.
``classify``  Offline. One cause per site, first rule that fires:

    fetch_failed     a page was not fetched ok (robots, HTTP error, timeout)
    blocked          challenge / bot-wall markers (Cloudflare "Just a moment", captcha, ...)
    template_broken  the template does not put the query into the URL as a parameter or path
                     (e.g. ``?lang=bzh?s={q}``)
    redirect_off_site
                     the search page redirects to another registrable domain (results there
                     are not the site's own; ``wsa coverage`` drops them)
    search_ignored   the reference page never shows the nonsense query: the site serves its
                     home page and ignores the search parameter
    extractor_miss_fixed
                     the current extractor (``wsa.coverage``, chrome subtraction as
                     ``wsa coverage`` runs it) finds >= 1 result; the pilot extractor found 0
    js_rendered      the query pages have almost no links / text, or an app shell
                     (``id="root"``, ``__NEXT_DATA__``, ...)
    zero_results     every query page is a "no results" page: WordPress body class
                     ``search-no-results``; without that class, a "no results" phrase
                     (multilingual list) or candidates equal to the reference page's
    results_filtered_by_rules
                     WordPress says ``search-results`` but every result link is dropped by
                     a candidate rule (home page, off-site link, utility path)
    other            none of the above

``classify`` prints a table with counts and writes ``<html-dir>/diagnosis.jsonl``.

Usage:
    uv run python scripts/r4_diagnose_unscored.py fetch --pairs P --html-dir D [--env-file .env]
        [--domain D ...]   # fetch these sites instead of the unscored ones (audit)
    uv run python scripts/r4_diagnose_unscored.py classify --pairs P --html-dir D
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter, defaultdict
from html.parser import HTMLParser
from typing import Any, Dict, List, Optional
from urllib.parse import urlsplit

from wsa.coverage import (
    REFERENCE_QUERY,
    candidate_keys,
    chrome_keys,
    domain_of,
    extract_result_urls,
    page_link_keys,
    raw_links,
)

CAUSES = [
    "fetch_failed",
    "blocked",
    "template_broken",
    "redirect_off_site",
    "search_ignored",
    "extractor_miss_fixed",
    "js_rendered",
    "zero_results",
    "results_filtered_by_rules",
    "other",
]

# Challenge / bot-wall pages only (a captcha widget in a contact form is not a block).
BLOCK_RE = re.compile(
    r"just a moment\.\.\.|cf-chl-|/cdn-cgi/challenge-platform/|attention required! \| cloudflare|"
    r"ddos-guard|are you a robot|verify you are human|checking your browser|"
    r"request unsuccessful\. incapsula|access denied</title>",
    re.IGNORECASE,
)
APP_SHELL_RE = re.compile(
    r'id=["\'](root|app|__next|__nuxt|svelte)["\']\s*>\s*</div>|__NEXT_DATA__|__NUXT__|'
    r"ng-version=|data-reactroot",
    re.IGNORECASE,
)
NO_RESULTS_RE = re.compile(
    r"nothing found|no results|no result found|no posts found|no products were found|"
    r"did not match any|didn't match any|sorry, but nothing|nothing matched|"
    r"keine ergebnisse|nichts gefunden|keine treffer|leider nichts|"
    r"aucun résultat|aucun r&eacute;sultat|rien trouvé|rien n'a été trouvé|aucun article|"
    r"ningún resultado|no se encontr|sin resultados|no hay resultados|"
    r"nessun risultato|nessun prodotto|niente trovato|"
    r"geen resultaten|niets gevonden|"
    r"nenhum resultado|não encontr|"
    r"inga resultat|ingenting hittades|hittade inget|"
    r"ingen resultater|ingen treff|fant ingen|ingenting funnet|"
    r"nebyly nalezeny|nic nenalezeno|žádné výsledky|"
    r"ei tuloksia|ei löytynyt|"
    r"δεν βρέθηκαν|"
    r"nie znaleziono|brak wyników",
    re.IGNORECASE,
)


class _TextCollector(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.skip = 0
        self.parts: List[str] = []

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style", "noscript", "template"):
            self.skip += 1

    def handle_endtag(self, tag):
        if tag in ("script", "style", "noscript", "template") and self.skip:
            self.skip -= 1

    def handle_data(self, data):
        if not self.skip:
            self.parts.append(data)


def visible_text(html: str) -> str:
    parser = _TextCollector()
    try:
        parser.feed(html)
        parser.close()
    except Exception:  # noqa: BLE001
        pass
    return re.sub(r"\s+", " ", " ".join(parser.parts)).strip()


_BODY_RE = re.compile(r"<body\b[^>]*\bclass=[\"']([^\"']*)[\"']", re.IGNORECASE)


def wp_search_state(html: str) -> Optional[str]:
    """WordPress marks search pages with body class ``search-results`` or ``search-no-results``."""
    match = _BODY_RE.search(html)
    if not match:
        return None
    classes = set(match.group(1).split())
    for name in ("search-no-results", "search-results"):
        if name in classes:
            return name
    return None


def unscored_sites(
    pairs_path: str, domains: Optional[List[str]] = None
) -> Dict[str, List[Dict[str, Any]]]:
    """Sites of the pairs file with no site result (or, with ``domains``, exactly those)."""
    by_site: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    with open(pairs_path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                pair = json.loads(line)
                by_site[pair["site_id"]].append(pair)
    return {
        sid: sorted(ps, key=lambda p: p["query_rule"])
        for sid, ps in sorted(by_site.items())
        if (ps[0]["registrable_domain"] in domains if domains
            else not any(p.get("site_urls") for p in ps))
    }


# ---------------------------------------------------------------- fetch


def cmd_fetch(args) -> None:
    from wsa.cli.coverage import _fetch_page, _search_url
    from wsa.cli.fetch_sites import PoliteFetcher
    from wsa.env import load_env_file
    from wsa.polite import resolve_user_agent

    load_env_file(args.env_file)  # values are never printed
    fetcher = PoliteFetcher(resolve_user_agent())
    sites = unscored_sites(args.pairs, args.domains)
    for n, (sid, pairs) in enumerate(sites.items(), 1):
        out = os.path.join(args.html_dir, sid)
        if os.path.isfile(os.path.join(out, "meta.json")) and not args.force:
            continue
        os.makedirs(out, exist_ok=True)
        site = {
            "site_id": sid,
            "registrable_domain": pairs[0]["registrable_domain"],
            "target_url_template": pairs[0]["target_url_template"],
            "website_url": "https://" + pairs[0]["registrable_domain"] + "/",
        }
        pages = [("ref", REFERENCE_QUERY)] + [
            (f"q{i}", p["query"]) for i, p in enumerate(pairs, 1)
        ]
        meta = {"site_id": sid, "registrable_domain": site["registrable_domain"],
                "target_url_template": site["target_url_template"], "pages": {}}
        for name, query in pages:
            url = _search_url(site, query)
            try:
                page = _fetch_page(fetcher, url)
            except Exception as exc:  # noqa: BLE001
                page = {"url": url, "status": "error", "status_code": None,
                        "final_url": None, "html": None, "error": str(exc)[:200]}
            if page.get("html") is not None:
                with open(os.path.join(out, f"{name}.html"), "w", encoding="utf-8") as fh:
                    fh.write(page["html"])
            meta["pages"][name] = {
                "query": query,
                "url": url,
                "status": page["status"],
                "status_code": page["status_code"],
                "final_url": page["final_url"],
            }
        with open(os.path.join(out, "meta.json"), "w", encoding="utf-8") as fh:
            json.dump(meta, fh, ensure_ascii=False, indent=1)
        print(f"[{n}/{len(sites)}] {site['registrable_domain']}: "
              + ", ".join(f"{k}={v['status']}" for k, v in meta["pages"].items()), flush=True)


# ---------------------------------------------------------------- classify


def _read(path: str) -> Optional[str]:
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as fh:
        return fh.read()


def _template_has_query_slot(template: str) -> bool:
    parts = urlsplit(template.replace("{", "").replace("}", ""))
    # A second "?" inside the query string means the query is glued into another value.
    return "?" not in parts.query


def classify_site(meta: Dict[str, Any], html_dir: str) -> Dict[str, Any]:
    sid = meta["site_id"]
    domain = meta["registrable_domain"]
    pages = meta["pages"]
    html = {name: _read(os.path.join(html_dir, sid, f"{name}.html")) for name in pages}
    qnames = [n for n in pages if n != "ref"]
    evidence: Dict[str, Any] = {}

    def result(cause: str) -> Dict[str, Any]:
        return {"site_id": sid, "registrable_domain": domain, "cause": cause, **evidence}

    if any(pages[n]["status"] != "ok" or html[n] is None for n in ["ref", *qnames]):
        evidence["statuses"] = {n: (pages[n]["status"], pages[n]["status_code"]) for n in pages}
        return result("fetch_failed")
    texts = {n: visible_text(html[n]) for n in pages}
    if any(BLOCK_RE.search(texts[n][:3000]) or BLOCK_RE.search(html[n][:5000]) for n in qnames):
        return result("blocked")
    final_domains = {domain_of(pages[n]["final_url"]) for n in qnames}
    if not _template_has_query_slot(meta["target_url_template"]):
        return result("template_broken")
    if final_domains != {domain}:
        evidence["final_urls"] = [pages[n]["final_url"] for n in qnames]
        return result("redirect_off_site")
    # A search page echoes the query (title, input value, "results for ..."). A page that
    # never shows the nonsense query is the home page: the site ignores the parameter.
    # (URL echoes such as canonical / og:url do not count: visible text or an input value.)
    if REFERENCE_QUERY not in texts["ref"] and not re.search(
        r"value=[\"']" + REFERENCE_QUERY, html["ref"]
    ):
        return result("search_ignored")

    # Re-run the extractor exactly like wsa coverage does.
    ref_url = pages["ref"]["final_url"]
    reference_keys = page_link_keys(html["ref"], ref_url)
    reference_candidates = candidate_keys(html["ref"], ref_url, domain, search_url=pages["ref"]["url"])
    reference_content = page_link_keys(html["ref"], ref_url, content_only=True)
    chrome = chrome_keys(reference_content, [page_link_keys(html[n], pages[n]["final_url"]) for n in qnames])
    found = {}
    same = {}
    for n in qnames:
        cands = candidate_keys(html[n], pages[n]["final_url"], domain, search_url=pages[n]["url"])
        same[n] = bool(reference_candidates) and cands == reference_candidates
        found[n] = [] if same[n] else extract_result_urls(
            html[n], pages[n]["final_url"], domain, reference_keys=chrome, search_url=pages[n]["url"]
        )
    evidence["n_found_now"] = {n: len(found[n]) for n in qnames}
    evidence["same_as_reference"] = same
    n_links = {n: len(raw_links(html[n], pages[n]["final_url"])) for n in qnames}
    evidence["n_links"] = n_links
    evidence["text_len"] = {n: len(texts[n]) for n in qnames}
    wp = {n: wp_search_state(html[n]) for n in qnames}
    evidence["wp_body_class"] = wp
    no_results = {n: bool(NO_RESULTS_RE.search(texts[n])) for n in qnames}
    evidence["no_results_phrase"] = no_results
    if any(found.values()):
        return result("extractor_miss_fixed")
    if all(n_links[n] < 5 or len(texts[n]) < 200 for n in qnames) or any(
        APP_SHELL_RE.search(html[n]) for n in qnames
    ):
        return result("js_rendered")
    zero = {
        n: wp[n] == "search-no-results" or (wp[n] is None and (no_results[n] or same[n]))
        for n in qnames
    }
    if all(zero.values()):
        return result("zero_results")
    # The page has results (WordPress says so, or no "no results" signal), but every
    # result link is dropped by a rule (home page, utility path such as /datenschutz).
    evidence["filtered_same_site_links"] = {
        n: sorted(
            k for k in page_link_keys(html[n], pages[n]["final_url"], content_only=True)
            - reference_keys
            if domain_of("https://" + k) == domain and REFERENCE_QUERY not in k
        )[:5]
        for n in qnames
    }
    if any(wp[n] == "search-results" for n in qnames):
        return result("results_filtered_by_rules")
    return result("other")


def cmd_classify(args) -> None:
    sites = unscored_sites(args.pairs)
    rows = []
    for sid in sites:
        meta_path = os.path.join(args.html_dir, sid, "meta.json")
        if not os.path.isfile(meta_path):
            rows.append({"site_id": sid, "registrable_domain": sites[sid][0]["registrable_domain"],
                         "cause": "not_fetched"})
            continue
        with open(meta_path, encoding="utf-8") as fh:
            rows.append(classify_site(json.load(fh), args.html_dir))
    with open(os.path.join(args.html_dir, "diagnosis.jsonl"), "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    if args.verbose:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False))
    counts = Counter(r["cause"] for r in rows)
    print(f"unscored sites: {len(rows)}")
    print("| cause | sites |")
    print("|---|---|")
    for cause in [*CAUSES, "not_fetched"]:
        if counts.get(cause):
            print(f"| {cause} | {counts[cause]} |")
    for row in rows:
        print(f"  {row['cause']:<16} {row['registrable_domain']}")


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("fetch", "classify"):
        p = sub.add_parser(name)
        p.add_argument("--pairs", required=True)
        p.add_argument("--html-dir", required=True)
        p.add_argument("--force", action="store_true")
        p.add_argument("--verbose", action="store_true")
        p.add_argument("--env-file", default=".env")
        p.add_argument("--domain", dest="domains", action="append",
                       help="fetch: these registrable domains instead of the unscored sites")
    args = parser.parse_args(argv)
    {"fetch": cmd_fetch, "classify": cmd_classify}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
