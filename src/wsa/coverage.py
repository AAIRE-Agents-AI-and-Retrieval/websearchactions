"""Site search vs. web search coverage (RQ3): pure logic for ``wsa coverage``.

Rules (keep README in sync):

Input sites
    Records with ``fetch_status == "ok"`` from ``wsa fetch-sites`` output shards. Finished
    shards (``search_actions.jsonl``) and the complete lines of a running shard
    (``search_actions.jsonl.part``, lines that end with a newline) are read. One site per
    registrable domain (first by ``site_id``). Sites without two usable query terms are not
    eligible. N eligible sites are sampled with ``random.Random(seed)``. With
    ``--site-ids FILE`` exactly the listed sites are used instead (frozen sample; missing or
    ineligible IDs are reported). A line may also freeze the queries
    (``site_id<TAB>query 1<TAB>query 2``); without them the queries are generated as below,
    so they depend on all ok sites of the input directory (IDF).

Query generation (no LLM)
    Text = website title + meta description + main content (stage-1 homepage fetch).
    Tokens = runs of letters (``[^\\W\\d_]``), 4-25 characters, lowercased. Dropped: a small
    multilingual stopword / web-boilerplate list, and site-name tokens (any token that is a
    substring of the registrable domain's first label, or contains that label).
    A term needs tf >= 2 in the site text. Score = tf * log((1 + N) / (1 + df)), with df the
    number of candidate sites (all ok sites in the input) whose text contains the term.
    Query 1 = best term (one word). Query 2 = best two terms joined ("t1 t2", two words).

Site search result extraction
    Fill the template with the query, fetch with ``PoliteFetcher`` (robots.txt, research UA,
    >= 1 s per host). Also fetch a reference page for a nonsense query (``REFERENCE_QUERY``).
    Page chrome = links found in the content area (outside header/nav/footer/aside) of the
    reference page AND on every query page of the site; chrome links are dropped. (Dropping
    every reference link is wrong: many sites show popular items on a "no results" page,
    and the same items are real results elsewhere. Links that the reference page has only
    in its menu are not chrome: small sites often return their menu pages as results.)
    A query page whose ordered candidate list equals the reference page's candidate list
    is a "no results" page and gives 0 results.
    A link is a result candidate when: it is http(s), on the site's registrable domain, not
    inside header/nav/footer/aside (tag or exact class/id token such as ``menu``, ``nav``,
    ``sidebar``, ``widget``, ``pagination``; a header/footer tag inside
    article/main/section is content, e.g. the title of a result article, but class/id
    tokens still count there), not the home page, not a search page, not a
    nav/utility path (tag, category, author, page/N, login, cart, account, feed, contact,
    privacy, imprint, terms, cookies, wp-admin/json, cdn-cgi, home/inicio/accueil slugs,
    ...), not a
    static file, and not
    page chrome. Kept in document order, de-duplicated after normalization, top 10.
    Only the SHA-256 of the raw HTML is stored.

URL normalization (for matching)
    Lowercase host without ``www.``, drop scheme, port 80/443, fragment, tracking params
    (``utm_*``, ``gclid``, ``fbclid``, ...), trailing slash and ``index.(html|php)``; sort
    the remaining query params; percent-decoding of the path.

Metrics per (site, query), only for pairs with >= 1 site result
    recall_site_op = |S & B_site| / |S| (Brave ``q site:<domain>``, top 20)
    recall_plain   = |S & B_plain| / |S| (Brave ``q``, top 20)
    precision_*    = |S & B| / |B| ("reverse share": Brave results that the site also lists)
    missing share  = 1 - recall. Site mean over its queries, then mean over sites with a 95%
    percentile bootstrap CI (resampling sites).
"""

from __future__ import annotations

import csv
import hashlib
import math
import os
import random
import re
import unicodedata
from collections import Counter
from datetime import UTC, datetime
from html.parser import HTMLParser
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Set, Tuple
from urllib.parse import parse_qsl, unquote, urlencode, urljoin, urlsplit

from wsa.sites import registrable_domain

REFERENCE_QUERY = "qxzvjkwplmr"
SITE_TOP_K = 10
BRAVE_TOP_K = 20
DEFAULT_PRICE_PER_CALL = 0.009
PER_RUN_LIMIT_USD = 20.0
PER_DAY_LIMIT_USD = 30.0
LEDGER_FIELDS = [
    "date",
    "experiment",
    "service",
    "model",
    "calls",
    "input_tokens",
    "output_tokens",
    "usd",
    "usd_kind",
    "output_path",
]

# ---------------------------------------------------------------- input


def iter_fetched_records(root: str) -> Iterator[Dict[str, Any]]:
    """Yield records from finished shards and complete lines of ``.part`` shards."""
    import json

    if not os.path.isdir(root):
        return
    for name in sorted(os.listdir(root)):
        shard = os.path.join(root, name)
        if not (name.startswith("shard_") and os.path.isdir(shard)):
            continue
        for filename in ("search_actions.jsonl", "search_actions.jsonl.part"):
            path = os.path.join(shard, filename)
            if not os.path.isfile(path):
                continue
            with open(path, encoding="utf-8") as handle:
                for line in handle:
                    if not line.endswith("\n") or not line.strip():
                        continue
                    try:
                        yield json.loads(line)
                    except ValueError:
                        continue


def ok_sites(records: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """``fetch_status == ok`` sites, one per registrable domain (lowest site_id), sorted."""
    best: Dict[str, Dict[str, Any]] = {}
    for record in records:
        if record.get("fetch_status") != "ok":
            continue
        domain = record.get("registrable_domain") or ""
        if not domain or not record.get("target_url_template"):
            continue
        current = best.get(domain)
        if current is None or str(record.get("site_id")) < str(current.get("site_id")):
            best[domain] = record
    return sorted(best.values(), key=lambda r: str(r.get("site_id")))


# ---------------------------------------------------------------- query generation

STOPWORDS = frozenset(
    """
    about above after again also always among another because been before being below
    between both cannot could does doing down during each even every from further have
    having here into just like made make many more most much must only other over same
    should some such than that their them then there these they this those through under
    until upon very want were what when where which while will with within without would
    your yours ours shall since thus though whose
    aber alle allem allen aller alles also auch dass denn dies diese diesem diesen dieser
    dieses doch dort durch eine einem einen einer eines etwa euch haben hier ihre ihren
    immer jetzt kann keine mehr mein meine mich nach nicht noch oder ohne sehr seine sich
    sind sowie über unser unter viel vom weil wenn werden wird wurde zum zur zwischen
    avec dans elle elles leur leurs mais nous notre nos pour sans sont sous tous tout toute
    toutes votre vous cette ces être plus aussi comme
    como para pero porque sobre todo todos esta este esto estos estas desde entre hasta
    nuestro nuestra puede pueden tiene tienen también cada donde muy más
    alla anche come della delle degli dello nella nelle negli sono questo questa quello
    quella tutti tutto ogni loro nostro nostra essere
    voor zijn niet maar ook naar door onze deze wordt worden heeft hebben meer andere
    para pelo pela mais como seus suas esta este isso
    home page pages menu search login logout account cart checkout privacy policy cookie
    cookies terms contact contacts copyright rights reserved click read more next previous
    newsletter subscribe email phone share facebook twitter instagram youtube linkedin
    pinterest whatsapp tiktok website site online welcome skip content main navigation
    toggle close open view details learn shop blog news post posts category categories
    tags archive archives sitemap info information free best support help services service
    products product price prices order orders shipping delivery returns english deutsch
    français español italiano janvier february january march april june july august
    september october november december monday tuesday wednesday thursday friday
    saturday sunday today year years http https html full adding contactez ihnen unsere
    unseren unserer unserem euer eure deren dessen welche welcher welches bitte gerne
    için içerisinde olan gibi daha koji koja koje jouw onze uw zijn hun ons
    """.split()
)

_TOKEN_RE = re.compile(r"[^\W\d_]{4,25}")


def site_text(record: Dict[str, Any]) -> str:
    parts = [
        record.get("website_title"),
        record.get("website_description"),
        record.get("website_main_content"),
    ]
    return " ".join(str(part) for part in parts if part)


def domain_label(domain: str) -> str:
    return (domain or "").lower().split(".", 1)[0]


def _ascii_fold(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def is_site_name_token(token: str, domain: str) -> bool:
    """True if the token is part of the site name (first label of the registrable domain)."""
    label = domain_label(domain).replace("-", "")
    if not label:
        return False
    folded = _ascii_fold(token)
    return folded in label or (len(label) >= 4 and label in folded)


def candidate_terms(record: Dict[str, Any]) -> Counter:
    """tf of usable tokens in the site text (stopwords and site-name tokens removed)."""
    domain = record.get("registrable_domain") or ""
    counts: Counter = Counter()
    for token in _TOKEN_RE.findall(site_text(record).lower()):
        if token in STOPWORDS or is_site_name_token(token, domain):
            continue
        counts[token] += 1
    return counts


def document_frequencies(term_counts: Sequence[Counter]) -> Counter:
    df: Counter = Counter()
    for counts in term_counts:
        df.update(counts.keys())
    return df


def rank_terms(counts: Counter, df: Counter, n_docs: int, min_tf: int = 2) -> List[str]:
    scored = [
        (tf * math.log((1 + n_docs) / (1 + df.get(term, 0))), term)
        for term, tf in counts.items()
        if tf >= min_tf
    ]
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [term for _, term in scored]


def make_queries(ranked_terms: Sequence[str], n_queries: int = 2) -> List[Dict[str, str]]:
    """Query 1 = top term; query 2 = top two terms; further queries = next single terms."""
    queries: List[Dict[str, str]] = []
    if not ranked_terms:
        return queries
    queries.append({"query": ranked_terms[0], "rule": "top1_term"})
    if n_queries >= 2 and len(ranked_terms) >= 2:
        queries.append({"query": f"{ranked_terms[0]} {ranked_terms[1]}", "rule": "top2_terms"})
    index = 1
    while len(queries) < n_queries and index < len(ranked_terms):
        queries.append({"query": ranked_terms[index], "rule": f"term_rank{index + 1}"})
        index += 1
    return queries[:n_queries]


def plan_queries(
    sites: Sequence[Dict[str, Any]], n_queries: int = 2
) -> List[Tuple[Dict[str, Any], List[Dict[str, str]]]]:
    """Queries for every site; IDF is computed over all given sites."""
    counts = [candidate_terms(site) for site in sites]
    df = document_frequencies(counts)
    planned = []
    for site, tf in zip(sites, counts, strict=True):
        planned.append((site, make_queries(rank_terms(tf, df, len(sites)), n_queries)))
    return planned


def sample_sites(
    planned: Sequence[Tuple[Dict[str, Any], List[Dict[str, str]]]],
    n_sites: int,
    n_queries: int,
    seed: int,
) -> List[Tuple[Dict[str, Any], List[Dict[str, str]]]]:
    eligible = [item for item in planned if len(item[1]) >= n_queries]
    rng = random.Random(seed)
    if len(eligible) <= n_sites:
        return list(eligible)
    return rng.sample(list(eligible), n_sites)


def frozen_query_rule(position: int) -> str:
    """Rule name of the query at ``position`` (0-based), as ``make_queries`` names it."""
    if position == 0:
        return "top1_term"
    if position == 1:
        return "top2_terms"
    return f"term_rank{position}"


def read_site_ids(path: str) -> List[Tuple[str, Optional[List[str]]]]:
    """(site_id, frozen queries or None) per line of a site-list file.

    Line format: ``site_id`` or ``site_id<TAB>query 1<TAB>query 2...``. Text after ``#`` is a
    comment; blank lines and repeated site IDs are skipped.
    """
    entries: List[Tuple[str, Optional[List[str]]]] = []
    seen: Set[str] = set()
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            fields = [f.strip() for f in line.split("#", 1)[0].split("\t")]
            fields = [f for f in fields if f]
            if not fields or fields[0] in seen:
                continue
            seen.add(fields[0])
            entries.append((fields[0], fields[1:] or None))
    return entries


def read_query_rule_label(path: str) -> Optional[str]:
    """Value of a ``# query_rule: <label>`` header line of a site-list file, else None.

    With a label, frozen queries get the rule names ``<label>_1``, ``<label>_2``, ... instead of
    the IDF names (``top1_term``, ``top2_terms``); the label shows up in the pairs output and
    the report. Only leading ``#`` lines are searched.
    """
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip() and not line.lstrip().startswith("#"):
                break
            match = re.match(r"\s*#\s*query_rule:\s*(\S+)", line)
            if match:
                return match.group(1)
    return None


def select_sites_by_id(
    planned: Sequence[Tuple[Dict[str, Any], List[Dict[str, str]]]],
    entries: Sequence[Tuple[str, Optional[List[str]]]],
    n_queries: int,
    rule_label: Optional[str] = None,
) -> Tuple[List[Tuple[Dict[str, Any], List[Dict[str, str]]]], List[str], List[str]]:
    """(selected in file order, IDs not among the input sites, IDs without enough queries).

    Frozen queries from the file replace the generated ones (first ``n_queries``).
    """
    by_id = {str(site.get("site_id")): (site, queries) for site, queries in planned}
    selected, missing, ineligible = [], [], []
    for site_id, frozen in entries:
        item = by_id.get(site_id)
        if item is None:
            missing.append(site_id)
            continue
        site, queries = item
        if frozen is not None:
            queries = [
                {
                    "query": query,
                    "rule": f"{rule_label}_{i + 1}" if rule_label else frozen_query_rule(i),
                }
                for i, query in enumerate(frozen)
            ]
        if len(queries) < n_queries:
            ineligible.append(site_id)
        else:
            selected.append((site, queries[:n_queries]))
    return selected, missing, ineligible


# ---------------------------------------------------------------- URL normalization

TRACKING_PARAMS = frozenset(
    {
        "gclid",
        "dclid",
        "fbclid",
        "msclkid",
        "yclid",
        "igshid",
        "mc_cid",
        "mc_eid",
        "_ga",
        "_gl",
        "ref",
        "ref_src",
        "spm",
        "srsltid",
        "_hsenc",
        "_hsmi",
        "_pos",
        "_sid",
        "_ss",
        "_psq",
        "_v",
    }
)


def normalize_url(url: str) -> Optional[str]:
    """Matching key for a URL: host (no www, lowercase) + path + sorted non-tracking query."""
    try:
        parts = urlsplit(str(url).strip())
        port = parts.port
    except ValueError:
        return None
    if parts.scheme.lower() not in ("http", "https", ""):
        return None
    host = (parts.hostname or "").lower().rstrip(".")
    if not host:
        return None
    if host.startswith("www."):
        host = host[4:]
    if port and port not in (80, 443):
        host = f"{host}:{port}"
    path = unquote(parts.path or "/")
    path = re.sub(r"/+", "/", path)
    path = re.sub(r"/index\.(html?|php)$", "/", path, flags=re.IGNORECASE)
    path = path.rstrip("/")
    params = [
        (key, value)
        for key, value in parse_qsl(parts.query, keep_blank_values=True)
        if not key.lower().startswith("utm_") and key.lower() not in TRACKING_PARAMS
    ]
    query = urlencode(sorted(params))
    return host + path + (f"?{query}" if query else "")


# ---------------------------------------------------------------- result-link extraction

BOILERPLATE_TAGS = frozenset({"header", "nav", "footer", "aside"})
BOILERPLATE_TOKENS = frozenset(
    {
        "menu",
        "nav",
        "navbar",
        "navigation",
        "main-navigation",
        "main-menu",
        "header",
        "site-header",
        "footer",
        "site-footer",
        "sidebar",
        "widget",
        "widget-area",
        "breadcrumb",
        "breadcrumbs",
        "pagination",
        "nav-links",
        "page-numbers",
        "cookie-notice",
        "skip-link",
    }
)
VOID_TAGS = frozenset(
    {
        "area",
        "base",
        "br",
        "col",
        "embed",
        "hr",
        "img",
        "input",
        "link",
        "meta",
        "param",
        "source",
        "track",
        "wbr",
    }
)
NAV_PATH_RE = re.compile(
    r"/(tag|tags|category|categories|product-category|product-tag|collections?|author|"
    r"page/\d+|search|suche|recherche|buscar|cerca|login|log-in|signin|sign-in|register|"
    r"signup|cart|basket|warenkorb|panier|checkout|kasse|account|my-account|konto|"
    r"wishlist|compare|feed|rss|wp-admin|wp-login\.php|wp-json|xmlrpc\.php|contact|"
    r"contacts|kontakt|contatti|contacto|privacy|privacy-policy|datenschutz|"
    r"datenschutzerklaerung|impressum|imprint|legal|terms|agb|cookies?|cookie-policy|"
    r"sitemap|comments|home|homepage|inicio(-\d+)?|accueil|startseite|cdn-cgi)(/|$|\.)",
    re.IGNORECASE,
)
NAV_QUERY_KEYS = frozenset(
    {"s", "q", "search", "query", "keyword", "keywords", "page", "paged", "add-to-cart",
     "replytocom", "currency", "orderby", "filter", "sort", "share", "action"}
)
STATIC_EXT_RE = re.compile(
    r"\.(jpe?g|png|gif|webp|svg|ico|css|js|xml|json|zip|mp[34]|woff2?|ttf|avif)$", re.I
)


# A <header>/<footer> inside these elements belongs to that content (e.g. the title of a
# result <article>), not to the page chrome (HTML-AAM: banner/contentinfo role only at
# page level).
SECTIONING_TAGS = frozenset({"article", "main", "section"})


class _LinkCollector(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.stack: List[Tuple[str, bool]] = []
        self.links: List[Tuple[str, bool]] = []  # (href, inside boilerplate)
        self.texts: List[str] = []  # anchor text, parallel to ``links``
        self._open: Optional[int] = None  # index of the anchor being read

    def _inside_boilerplate(self) -> bool:
        return any(flag for _, flag in self.stack)

    def _inside_sectioning(self) -> bool:
        return any(tag in SECTIONING_TAGS for tag, _ in self.stack)

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        attributes = {key: (value or "") for key, value in attrs}
        if tag == "a" and attributes.get("href"):
            self.links.append((attributes["href"], self._inside_boilerplate()))
            self.texts.append("")
            self._open = len(self.links) - 1
        if tag in VOID_TAGS:
            return
        tokens = set(attributes.get("class", "").lower().split())
        tokens.add(attributes.get("id", "").lower())
        role = attributes.get("role", "").lower()
        if tag in ("header", "footer"):
            tag_is_chrome = not self._inside_sectioning()
        else:
            tag_is_chrome = tag in BOILERPLATE_TAGS
        flag = (
            tag_is_chrome
            or bool(tokens & BOILERPLATE_TOKENS)
            or role in ("navigation", "banner", "contentinfo")
        )
        self.stack.append((tag, flag))

    def handle_startendtag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        attributes = {key: (value or "") for key, value in attrs}
        if tag == "a" and attributes.get("href"):
            self.links.append((attributes["href"], self._inside_boilerplate()))
            self.texts.append("")

    def handle_data(self, data: str) -> None:
        if self._open is not None:
            self.texts[self._open] += data

    def handle_endtag(self, tag: str) -> None:
        if tag == "a":
            self._open = None
        for index in range(len(self.stack) - 1, -1, -1):
            if self.stack[index][0] == tag:
                del self.stack[index:]
                return


def raw_links(html_text: str, base_url: str) -> List[Tuple[str, bool]]:
    """All ``<a href>`` links resolved against ``base_url`` with their boilerplate flag."""
    parser = _LinkCollector()
    try:
        parser.feed(html_text)
        parser.close()
    except Exception:  # noqa: BLE001 - html.parser is lenient; keep what we have
        pass
    resolved = []
    for href, flag in parser.links:
        url = resolve_href(href, base_url)
        if url is not None:
            resolved.append((url, flag))
    return resolved


def raw_links_with_text(html_text: str, base_url: str) -> List[Tuple[str, bool, str]]:
    """Like ``raw_links`` plus the anchor text (whitespace collapsed, at most 200 characters)."""
    parser = _LinkCollector()
    try:
        parser.feed(html_text)
        parser.close()
    except Exception:  # noqa: BLE001
        pass
    resolved = []
    for (href, flag), text in zip(parser.links, parser.texts, strict=True):
        url = resolve_href(href, base_url)
        if url is not None:
            resolved.append((url, flag, " ".join(text.split())[:200]))
    return resolved


def extract_result_links(
    html_text: str,
    base_url: str,
    domain: str,
    *,
    reference_keys: Optional[Set[str]] = None,
    search_url: Optional[str] = None,
    top_k: int = SITE_TOP_K,
) -> List[Tuple[str, str]]:
    """(URL, anchor text) of the result links; the URLs equal ``extract_result_urls``."""
    triples = raw_links_with_text(html_text, base_url)
    kept = filter_result_links(
        [(u, f) for u, f, _ in triples],
        base_url,
        domain,
        reference_keys=reference_keys,
        search_url=search_url,
        top_k=top_k,
    )
    return [(url, triples[position][2]) for position, url in kept]


def resolve_href(href: str, base_url: str) -> Optional[str]:
    """Absolute URL of an ``href`` or None for fragments, mailto/tel/javascript/data links."""
    href = href.strip()
    if not href or href.startswith(("#", "mailto:", "tel:", "javascript:", "data:")):
        return None
    try:
        return urljoin(base_url, href)
    except ValueError:
        return None


def is_result_candidate(url: str, domain: str, search_paths: Set[str]) -> bool:
    try:
        parts = urlsplit(url)
    except ValueError:
        return False
    if parts.scheme.lower() not in ("http", "https"):
        return False
    if registrable_domain(parts.hostname) != domain:
        return False
    path = parts.path or "/"
    if "{" in url or "%7b" in url.lower():
        return False  # unrendered template placeholder such as "{{ link }}"
    if path.rstrip("/") == "":
        query_keys = {k.lower() for k, _ in parse_qsl(parts.query)}
        if not query_keys or query_keys & NAV_QUERY_KEYS:
            return False
    if path.rstrip("/") in search_paths and path.rstrip("/") != "":
        return False
    if NAV_PATH_RE.search(path) or STATIC_EXT_RE.search(path):
        return False
    query_keys = {k.lower() for k, _ in parse_qsl(parts.query, keep_blank_values=True)}
    if query_keys & NAV_QUERY_KEYS:
        return False
    return True


def extract_result_urls(
    html_text: str,
    base_url: str,
    domain: str,
    *,
    reference_keys: Optional[Set[str]] = None,
    search_url: Optional[str] = None,
    top_k: int = SITE_TOP_K,
) -> List[str]:
    """Result URLs (original form) of one site-search result page; see module docstring."""
    return [
        url
        for _, url in filter_result_links(
            raw_links(html_text, base_url),
            base_url,
            domain,
            reference_keys=reference_keys,
            search_url=search_url,
            top_k=top_k,
        )
    ]


def filter_result_links(
    links: Sequence[Tuple[str, bool]],
    base_url: str,
    domain: str,
    *,
    reference_keys: Optional[Set[str]] = None,
    search_url: Optional[str] = None,
    top_k: int = SITE_TOP_K,
) -> List[Tuple[int, str]]:
    """(position in ``links``, URL without fragment) of the result links, in page order.

    ``links`` are resolved (URL, inside boilerplate) pairs as ``raw_links`` returns them.
    """
    reference_keys = reference_keys or set()
    search_paths: Set[str] = set()
    for value in (base_url, search_url):
        if value:
            path = (urlsplit(value).path or "/").rstrip("/")
            if path:
                search_paths.add(path)
    kept: List[Tuple[int, str]] = []
    seen: Set[str] = set()
    for position, (url, in_boilerplate) in enumerate(links):
        if in_boilerplate or not is_result_candidate(url, domain, search_paths):
            continue
        key = normalize_url(url)
        if key is None or key in seen or key in reference_keys:
            continue
        seen.add(key)
        kept.append((position, url.split("#", 1)[0]))
        if len(kept) >= top_k:
            break
    return kept


def candidate_keys(
    html_text: str, base_url: str, domain: str, *, search_url: Optional[str] = None
) -> List[str]:
    """Ordered normalized keys of all result candidates of a page (no chrome subtraction)."""
    return [
        k
        for k in (
            normalize_url(u)
            for u in extract_result_urls(
                html_text, base_url, domain, search_url=search_url, top_k=10**9
            )
        )
        if k
    ]


def chrome_keys(reference_keys: Set[str], query_page_keys: List[Set[str]]) -> Set[str]:
    """Links on the reference page and on every query page (empty without a reference)."""
    chrome = set(reference_keys)
    if not chrome:
        return set()
    for keys in query_page_keys:
        chrome &= keys
    return chrome


def page_link_keys(html_text: str, base_url: str, *, content_only: bool = False) -> Set[str]:
    """Normalized keys of the links on a page.

    ``content_only``: only links outside header/nav/footer/aside (for the reference page:
    a link that the reference page shows only in its menu is not chrome when a query page
    lists it as a result in the content area).
    """
    keys = set()
    for url, in_boilerplate in raw_links(html_text, base_url):
        if content_only and in_boilerplate:
            continue
        key = normalize_url(url)
        if key:
            keys.add(key)
    return keys


def domain_of(url: Optional[str]) -> Optional[str]:
    try:
        return registrable_domain(urlsplit(url or "").hostname)
    except ValueError:
        return None


def html_sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


# ---------------------------------------------------------------- metrics


def overlap_metrics(site_urls: Sequence[str], brave_urls: Sequence[str]) -> Dict[str, Any]:
    site_keys = [k for k in (normalize_url(u) for u in site_urls) if k]
    brave_keys = [k for k in (normalize_url(u) for u in brave_urls) if k]
    site_set, brave_set = set(site_keys), set(brave_keys)
    found = site_set & brave_set
    return {
        "n_site": len(site_set),
        "n_brave": len(brave_set),
        "n_found": len(found),
        "recall": (len(found) / len(site_set)) if site_set else None,
        "precision": (len(found) / len(brave_set)) if brave_set else None,
    }


def bootstrap_mean_ci(
    values: Sequence[float], *, n_resamples: int = 10_000, seed: int = 0, alpha: float = 0.05
) -> Dict[str, Any]:
    values = [float(v) for v in values if v is not None]
    if not values:
        return {"n": 0, "mean": None, "ci_low": None, "ci_high": None}
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(rng.choice(values) for _ in range(n)) / n for _ in range(n_resamples))
    low = means[int(math.floor((alpha / 2) * (n_resamples - 1)))]
    high = means[int(math.ceil((1 - alpha / 2) * (n_resamples - 1)))]
    return {"n": n, "mean": sum(values) / n, "ci_low": low, "ci_high": high}


def per_site_means(pairs: Sequence[Dict[str, Any]], field: str) -> List[float]:
    """Mean of ``field`` over each site's pairs (pairs with value None are skipped)."""
    by_site: Dict[str, List[float]] = {}
    for pair in pairs:
        value = pair.get(field)
        if value is None:
            continue
        by_site.setdefault(pair["site_id"], []).append(float(value))
    return [sum(v) / len(v) for _, v in sorted(by_site.items())]


# ---------------------------------------------------------------- budget guard


class BudgetExceeded(RuntimeError):
    pass


def utc_today() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%d")


def ledger_spend_on(paths: Iterable[str], date: str) -> float:
    """Sum of ``usd`` over ledger rows whose ``date`` starts with ``date`` (UTC, YYYY-MM-DD)."""
    total = 0.0
    seen: Set[str] = set()
    for path in paths:
        real = os.path.realpath(path)
        if real in seen or not os.path.isfile(path):
            continue
        seen.add(real)
        with open(path, encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                if not str(row.get("date") or "").startswith(date):
                    continue
                try:
                    total += float(row.get("usd") or 0)
                except ValueError:
                    continue
    return total


def append_ledger_row(path: str, row: Dict[str, Any]) -> None:
    exists = os.path.isfile(path) and os.path.getsize(path) > 0
    with open(path, "a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=LEDGER_FIELDS, lineterminator="\n")
        if not exists:
            writer.writeheader()
        writer.writerow({key: row.get(key, "") for key in LEDGER_FIELDS})


class BudgetGuard:
    """Allow paid calls while ``calls * price`` stays within the run and day limits."""

    def __init__(
        self,
        price_per_call: float,
        spent_today: float,
        *,
        per_run_limit: float = PER_RUN_LIMIT_USD,
        per_day_limit: float = PER_DAY_LIMIT_USD,
    ) -> None:
        self.price = price_per_call
        self.spent_today = spent_today
        self.per_run_limit = per_run_limit
        self.per_day_limit = per_day_limit
        self.calls = 0

    @property
    def limit(self) -> float:
        return min(self.per_run_limit, self.per_day_limit - self.spent_today)

    @property
    def spent(self) -> float:
        return self.calls * self.price

    def check_plan(self, planned_calls: int) -> float:
        """Raise BudgetExceeded if the planned calls would pass a limit; return the estimate."""
        estimate = planned_calls * self.price
        if estimate > self.per_run_limit:
            raise BudgetExceeded(
                f"estimated ${estimate:.2f} > per-run limit ${self.per_run_limit:.2f}"
            )
        if estimate > self.per_day_limit - self.spent_today:
            raise BudgetExceeded(
                f"estimated ${estimate:.2f} > remaining daily budget "
                f"${self.per_day_limit - self.spent_today:.2f}"
            )
        return estimate

    def charge(self) -> None:
        """Call before every paid request; raises when one more call would pass the limit."""
        if (self.calls + 1) * self.price > self.limit + 1e-9:
            raise BudgetExceeded(f"budget limit reached after {self.calls} calls")
        self.calls += 1


def brave_queries_for(query: str, domain: str) -> Dict[str, str]:
    return {"site_op": f"{query} site:{domain}", "plain": query}


def count_uncached_calls(
    sampled: Sequence[Tuple[Dict[str, Any], List[Dict[str, str]]]],
    has_cached,
    count: int = BRAVE_TOP_K,
) -> Tuple[int, int]:
    """(uncached, total) Brave requests for the sampled (site, queries)."""
    total = uncached = 0
    seen: Set[str] = set()
    for site, queries in sampled:
        for item in queries:
            for brave_query in brave_queries_for(item["query"], site["registrable_domain"]).values():
                if brave_query in seen:
                    continue
                seen.add(brave_query)
                total += 1
                if not has_cached(brave_query, count):
                    uncached += 1
    return uncached, total
