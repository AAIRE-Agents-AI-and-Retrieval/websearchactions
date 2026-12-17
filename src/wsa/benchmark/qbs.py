"""Query-based sampling (QBS) of site search results: pure logic for ``wsa bench qbs``.

Purpose (site representation ablation): build a site document from the
site's OWN search results, as in federated search (Callan and Connell 2001, "Query-based
sampling of text databases"), so a selector can index sampled result text instead of the
LLM annotation.

Rules (keep README in sync):

Input sites
    The core site documents (``datasets/part/bench/docs_core.jsonl``: site_id, domain,
    title, meta_description, core_reasons, language) joined on ``site_id`` with the
    ``fetch_status == ok`` records of ``datasets/part/fetched_sites_core`` (template,
    website URL, redirected website URL). Only these few fields are kept in memory.

Probe queries (no LLM, no benchmark text)
    Per site at most 2 probes, each a single term:
    1. ``seed1``: a seed term from the site's own title + meta description (stage-1
       homepage fetch; NOT from the LLM annotation). Tokens as in ``wsa coverage``
       (runs of letters, 4-25 characters, lowercased; stopword / boilerplate list and
       site-name tokens dropped). Rank: term frequency in title + meta, then IDF over
       the title + meta of all core sites (more specific first), then alphabetical.
       Why tf first: the most repeated content word names what the site is about, so the
       site's own search engine is likely to match it. IDF only breaks ties (mostly tf=1).
    2. ``sampled``: classic QBS step: a term drawn uniformly at random (RNG seeded with
       the site_id, so runs repeat) from the distinct tokens of the probe-1 result titles
       and snippets (same token filter, probe-1 term excluded). Callan and Connell found
       uniform random selection from the sampled vocabulary as good as frequency-based
       choices. If probe 1 gave no results (or no usable token), probe 2 uses the next
       seed term (``seed2``), so a bad first term does not lose the site.
    Leakage guard: a term is never used if it equals a benchmark query text
    (``queries.jsonl``, lowercased, whitespace-collapsed). Benchmark queries are never a
    source of probe terms.
    Why 2 probes and top 5: a QBS site description converges slowly (Callan used ~300
    documents), but here the budget is one polite crawl of 130k sites at 1 request/s per
    host. 2 probes x 5 results gives up to 10 documents (title + snippet), about the size
    of the current annotation document; more probes cost one extra second per site each.

Requests per site (all through ``PoliteFetcher``: robots.txt per origin and hop,
research User-Agent with the contact URL, >= 1 s between requests to one host)
    reference page (nonsense query ``REFERENCE_QUERY``), probe 1, probe 2.
    The reference page is needed to drop page chrome and to detect "no results" pages
    that show popular items (same rules as ``wsa coverage``, E12). If robots.txt
    disallows the search URL or is unreachable, the site stops (no further requests).
    If probe 1 times out or has a network error, probe 2 is not sent.

Result extraction (same rules as ``wsa coverage``, see ``src/wsa/coverage.py``)
    Result links = same-domain links outside header/nav/footer/aside, not nav/utility
    paths, not static files, not page chrome (links on the reference page AND on every
    probe page). A page whose candidate list equals the reference page's list gives 0
    results; a search redirected off the registrable domain gives 0 results.
    Each HTML page is parsed once. Top ``TOP_K`` (5) results per probe:
    - ``title``: the anchor text of the link; among several anchors to the same URL, an
      anchor inside or around a heading (h1-h6) wins, then the longest non-generic text
      ("read more" etc. are generic); an image-only link uses the img ``alt``/``title``.
    - ``snippet``: text of the largest element around the anchor that holds no other
      result candidate link (the result "card"), title removed, at most 300 characters;
      empty if there is no such text.
    No raw HTML is stored.

Output row per site (append-only JSONL, resumable by ``site_id``)
    ``{site_id, registrable_domain, core_reasons, language, site_status,
    reference_status, probes: [{query, rule, status, status_code, search_url, final_url,
    note, n_results, results: [{title, url, snippet}]}], n_results, sampled_text,
    fetched_at}``. ``site_status``: ``ok`` (>= 1 result), ``no_results`` (a probe page
    was fetched but gave no result), ``no_seed_term``, or the failing fetch status
    (``robots_disallowed``, ``robots_unavailable``, ``timeout``, ``http_error``, ...).
    ``sampled_text``: one line per distinct result URL over both probes,
    ``title - snippet``, at most ``SAMPLED_TEXT_MAX_CHARS`` characters.
"""

from __future__ import annotations

import json
import math
import random
import re
from collections import Counter
from dataclasses import dataclass, field
from html.parser import HTMLParser
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from wsa.coverage import (
    _TOKEN_RE,
    BOILERPLATE_TAGS,
    BOILERPLATE_TOKENS,
    REFERENCE_QUERY,
    SECTIONING_TAGS,
    STOPWORDS,
    VOID_TAGS,
    chrome_keys,
    domain_of,
    filter_result_links,
    is_site_name_token,
    normalize_url,
    resolve_href,
)

TOP_K = 5
N_PROBES = 2
N_SEED_TERMS = 3
TITLE_MAX_CHARS = 200
SNIPPET_MAX_CHARS = 300
SPAN_MAX_CHARS = 2000
SAMPLED_TEXT_MAX_CHARS = 3000
SKIP_TEXT_TAGS = frozenset({"script", "style", "noscript", "template", "svg"})
HEADING_TAGS = frozenset({"h1", "h2", "h3", "h4", "h5", "h6"})
GENERIC_ANCHOR_TEXTS = frozenset(
    """
    read more|more|weiterlesen|mehr|mehr erfahren|lire la suite|en savoir plus|leer más|
    leer mas|ver más|continue reading|continue|details|view|view more|view details|
    learn more|more info|click here|here|hier|leggi tutto|leggi di più|lees meer|
    meer|ler mais|saiba mais|read article|read post|show more
    """.replace("\n", "").split("|")
)
GENERIC_ANCHOR_TEXTS = frozenset(t.strip() for t in GENERIC_ANCHOR_TEXTS if t.strip())

# Fetch status values that end a site (no further requests).
STOP_STATUSES = frozenset({"robots_disallowed", "robots_unavailable"})
# Probe-1 statuses after which probe 2 is not sent (endpoint down).
NO_RETRY_STATUSES = STOP_STATUSES | {"timeout", "network_error", "invalid_url"}


def normalize_space(text: Optional[str]) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def normalize_query(text: str) -> str:
    return normalize_space(text).lower()


# ---------------------------------------------------------------- probe terms


def tokens(text: str, domain: str) -> List[str]:
    """Usable tokens of a text (``wsa coverage`` filter: stopwords, site name dropped)."""
    return [
        t
        for t in _TOKEN_RE.findall((text or "").lower())
        if t not in STOPWORDS and not is_site_name_token(t, domain)
    ]


def seed_text(doc: Dict[str, Any]) -> str:
    return " ".join(str(doc.get(k) or "") for k in ("title", "meta_description"))


def document_frequencies(docs: Iterable[Dict[str, Any]]) -> Tuple[Counter, int]:
    """(df over the title + meta tokens, number of documents)."""
    df: Counter = Counter()
    n = 0
    for doc in docs:
        n += 1
        df.update(set(tokens(seed_text(doc), doc.get("domain") or "")))
    return df, n


def seed_terms(
    doc: Dict[str, Any],
    df: Counter,
    n_docs: int,
    exclude: Set[str] = frozenset(),
    n: int = N_SEED_TERMS,
) -> List[str]:
    """Seed terms of a site, best first: tf in title + meta, then IDF, then alphabetical."""
    tf = Counter(tokens(seed_text(doc), doc.get("domain") or ""))
    ranked = sorted(
        (t for t in tf if t not in exclude),
        key=lambda t: (-tf[t], -math.log((1 + n_docs) / (1 + df.get(t, 0))), t),
    )
    return ranked[:n]


def sample_term(
    results: Sequence[Dict[str, str]],
    domain: str,
    used: Set[str],
    rng: random.Random,
    exclude: Set[str] = frozenset(),
) -> Optional[str]:
    """A term drawn uniformly from the distinct tokens of result titles and snippets."""
    vocab: Set[str] = set()
    for result in results:
        vocab.update(tokens(f"{result.get('title', '')} {result.get('snippet', '')}", domain))
    candidates = sorted(vocab - used - set(exclude))
    if not candidates:
        return None
    return rng.choice(candidates)


def site_rng(site_id: str) -> random.Random:
    return random.Random(f"qbs:{site_id}")


# ---------------------------------------------------------------- page parsing


@dataclass
class _Anchor:
    text_start: int
    text_end: int = -1
    in_heading: bool = False
    alt: str = ""


@dataclass
class ParsedPage:
    """One parse of a result page: resolved links, their anchors, text and element spans."""

    base_url: str
    links: List[Tuple[str, bool]] = field(default_factory=list)  # resolved (url, boilerplate)
    anchor_of: List[int] = field(default_factory=list)  # links[i] -> collector anchor index
    anchors: List[_Anchor] = field(default_factory=list)
    text: str = ""
    spans: List[Tuple[int, int, int, int]] = field(default_factory=list)  # text a..b, anchors c..d

    def keys(self, content_only: bool = False) -> Set[str]:
        """Normalized keys of the links (``coverage.page_link_keys``)."""
        out = set()
        for url, in_boilerplate in self.links:
            if content_only and in_boilerplate:
                continue
            key = normalize_url(url)
            if key:
                out.add(key)
        return out

    def anchor_text(self, index: int) -> str:
        a = self.anchors[index]
        end = a.text_end if a.text_end >= 0 else len(self.text)
        return normalize_space(self.text[a.text_start:end])


class _ResultCollector(HTMLParser):
    """``coverage._LinkCollector`` rules plus anchor text, heading flags and element spans."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.stack: List[Tuple[str, bool, int, int, int]] = []  # tag, flag, text0, anchors0, a
        self.links: List[Tuple[str, bool, int]] = []  # (href, boilerplate, anchor index)
        self.anchors: List[_Anchor] = []
        self.parts: List[str] = []
        self.length = 0
        self.skip = 0
        self.spans: List[Tuple[int, int, int, int]] = []

    def _inside_boilerplate(self) -> bool:
        return any(entry[1] for entry in self.stack)

    def _inside_sectioning(self) -> bool:
        return any(entry[0] in SECTIONING_TAGS for entry in self.stack)

    def _open_anchor(self) -> int:
        for entry in reversed(self.stack):
            if entry[0] == "a" and entry[4] >= 0:
                return entry[4]
        return -1

    def _add(self, text: str) -> None:
        self.parts.append(text)
        self.length += len(text)

    def _link(self, attributes: Dict[str, str]) -> int:
        in_heading = any(entry[0] in HEADING_TAGS for entry in self.stack)
        self.anchors.append(_Anchor(self.length, in_heading=in_heading))
        index = len(self.anchors) - 1
        self.links.append((attributes["href"], self._inside_boilerplate(), index))
        return index

    def _image(self, tag: str, attributes: Dict[str, str]) -> None:
        if tag != "img":
            return
        anchor = self._open_anchor()
        if anchor >= 0 and not self.anchors[anchor].alt:
            self.anchors[anchor].alt = normalize_space(
                attributes.get("alt") or attributes.get("title") or ""
            )

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        attributes = {key: (value or "") for key, value in attrs}
        self._add(" ")
        anchor = -1
        if tag == "a" and attributes.get("href"):
            anchor = self._link(attributes)
        if tag in HEADING_TAGS:
            open_anchor = self._open_anchor()
            if open_anchor >= 0:
                self.anchors[open_anchor].in_heading = True
        self._image(tag, attributes)
        if tag in VOID_TAGS:
            return
        class_tokens = set(attributes.get("class", "").lower().split())
        class_tokens.add(attributes.get("id", "").lower())
        role = attributes.get("role", "").lower()
        if tag in ("header", "footer"):
            tag_is_chrome = not self._inside_sectioning()
        else:
            tag_is_chrome = tag in BOILERPLATE_TAGS
        flag = (
            tag_is_chrome
            or bool(class_tokens & BOILERPLATE_TOKENS)
            or role in ("navigation", "banner", "contentinfo")
        )
        if tag in SKIP_TEXT_TAGS:
            self.skip += 1
        self.stack.append((tag, flag, self.length, len(self.anchors) - (anchor >= 0), anchor))

    def handle_startendtag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        attributes = {key: (value or "") for key, value in attrs}
        if tag == "a" and attributes.get("href"):
            index = self._link(attributes)
            self.anchors[index].text_end = self.length
        self._image(tag, attributes)

    def handle_data(self, data: str) -> None:
        if not self.skip:
            self._add(data)

    def _close(self, entry: Tuple[str, bool, int, int, int]) -> None:
        tag, _, text0, anchors0, anchor = entry
        if tag in SKIP_TEXT_TAGS:
            self.skip = max(0, self.skip - 1)
        if anchor >= 0:
            self.anchors[anchor].text_end = self.length
        if len(self.anchors) > anchors0 and self.length - text0 <= SPAN_MAX_CHARS:
            self.spans.append((text0, self.length, anchors0, len(self.anchors)))

    def handle_endtag(self, tag: str) -> None:
        for index in range(len(self.stack) - 1, -1, -1):
            if self.stack[index][0] == tag:
                for entry in reversed(self.stack[index:]):
                    self._close(entry)
                del self.stack[index:]
                self._add(" ")
                return

    def finish(self) -> None:
        for entry in reversed(self.stack):
            self._close(entry)
        self.stack = []


def parse_page(html_text: str, base_url: str) -> ParsedPage:
    collector = _ResultCollector()
    try:
        collector.feed(html_text)
        collector.close()
    except Exception:  # noqa: BLE001 - html.parser is lenient; keep what we have
        pass
    collector.finish()
    page = ParsedPage(base_url=base_url, anchors=collector.anchors, spans=collector.spans)
    page.text = "".join(collector.parts)
    for href, flag, anchor in collector.links:
        url = resolve_href(href, base_url)
        if url is not None:
            page.links.append((url, flag))
            page.anchor_of.append(anchor)
    return page


# ---------------------------------------------------------------- results with text


def candidate_list(page: ParsedPage, domain: str, search_url: Optional[str]) -> List[str]:
    """Ordered keys of all result candidates (``coverage.candidate_keys``)."""
    kept = filter_result_links(page.links, page.base_url, domain, search_url=search_url, top_k=10**9)
    return [k for k in (normalize_url(u) for _, u in kept) if k]


def _is_generic(text: str) -> bool:
    return text.lower().strip(" .:>»›→…") in GENERIC_ANCHOR_TEXTS


def _title_for(page: ParsedPage, anchor_indexes: Sequence[int]) -> Tuple[str, int]:
    """(title, chosen anchor index): heading anchor first, then longest non-generic text."""
    best: Tuple[Tuple[int, int, int], str, int] = ((-1, -1, 0), "", anchor_indexes[0])
    for index in anchor_indexes:
        text = page.anchor_text(index) or page.anchors[index].alt
        generic = _is_generic(text)
        score = (
            int(bool(text) and not generic),
            int(page.anchors[index].in_heading),
            min(len(text), TITLE_MAX_CHARS) if not generic else 0,
        )
        if score > best[0]:
            best = (score, text, index)
    title = best[1]
    if best[0][0] == 0:
        title = ""
    return title[:TITLE_MAX_CHARS].strip(), best[2]


def _snippet_for(
    page: ParsedPage,
    anchor: int,
    other_result_anchors: Set[int],
    title: str,
) -> str:
    """Text of the largest element around ``anchor`` without another result link."""
    a = page.anchors[anchor]
    a_end = a.text_end if a.text_end >= 0 else len(page.text)
    best: Optional[Tuple[int, int]] = None
    containing = [
        s for s in page.spans if s[2] <= anchor < s[3] and s[0] <= a.text_start and s[1] >= a_end
    ]
    containing.sort(key=lambda s: (s[1] - s[0], s[3] - s[2]))
    for text0, text1, first, last in containing:
        if any(i in other_result_anchors for i in range(first, last)):
            break
        best = (text0, text1)
    if best is None:
        return ""
    text = normalize_space(page.text[best[0] : best[1]])
    if title:
        text = normalize_space(text.replace(title, " ", 1))
    if len(text) > SNIPPET_MAX_CHARS:
        text = text[:SNIPPET_MAX_CHARS].rsplit(" ", 1)[0] + " ..."
    return text


def results_with_text(
    page: ParsedPage,
    domain: str,
    *,
    chrome: Set[str],
    search_url: Optional[str],
    top_k: int = TOP_K,
) -> List[Dict[str, str]]:
    """Top-k results ({title, url, snippet}) of a parsed page, chrome links removed."""
    kept = filter_result_links(
        page.links, page.base_url, domain, reference_keys=chrome, search_url=search_url, top_k=top_k
    )
    if not kept:
        return []
    # anchors by normalized key; anchors of every result candidate (for card boundaries)
    all_candidates = filter_result_links(
        page.links, page.base_url, domain, search_url=search_url, top_k=10**9
    )
    candidate_keys = {normalize_url(u) for _, u in all_candidates}
    anchors_by_key: Dict[str, List[int]] = {}
    for position, (url, _) in enumerate(page.links):
        key = normalize_url(url)
        if key in candidate_keys:
            anchors_by_key.setdefault(key, []).append(page.anchor_of[position])
    results = []
    for position, url in kept:
        key = normalize_url(url)
        own = anchors_by_key.get(key) or [page.anchor_of[position]]
        title, anchor = _title_for(page, own)
        others = {
            i for k, idx in anchors_by_key.items() if k != key for i in idx
        }
        snippet = _snippet_for(page, anchor, others, title)
        for index in own:  # drop "Read more" style link texts of the same result
            text = page.anchor_text(index)
            if text and _is_generic(text):
                snippet = normalize_space(snippet.replace(text, " "))
        if snippet == title:
            snippet = ""
        results.append({"title": title, "url": url, "snippet": snippet})
    return results


def sampled_text(probes: Sequence[Dict[str, Any]], max_chars: int = SAMPLED_TEXT_MAX_CHARS) -> str:
    """One line per distinct result URL: ``title - snippet``; capped at ``max_chars``."""
    lines: List[str] = []
    seen: Set[str] = set()
    for probe in probes:
        for result in probe.get("results") or []:
            key = normalize_url(result["url"]) or result["url"]
            if key in seen:
                continue
            seen.add(key)
            line = " - ".join(p for p in (result.get("title"), result.get("snippet")) if p)
            if line:
                lines.append(line)
    text = "\n".join(lines)
    if len(text) > max_chars:
        text = text[:max_chars].rsplit(" ", 1)[0]
    return text


# ---------------------------------------------------------------- one site

# fetch_page(url) -> {status, status_code, final_url, html (str or None)}
FetchPage = Callable[[str], Dict[str, Any]]


def _probe_record(query: str, rule: str, url: str, page: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "query": query,
        "rule": rule,
        "status": page["status"],
        "status_code": page.get("status_code"),
        "search_url": url,
        "final_url": page.get("final_url"),
        "note": None,
        "n_results": 0,
        "results": [],
    }


def sample_site(
    site: Dict[str, Any],
    seeds: Sequence[str],
    fetch_page: FetchPage,
    search_url: Callable[[Dict[str, Any], str], str],
    *,
    exclude: Set[str] = frozenset(),
    top_k: int = TOP_K,
) -> Dict[str, Any]:
    """Run the probes for one site and return its output row (see module docstring)."""
    domain = site["registrable_domain"]
    row: Dict[str, Any] = {
        "site_id": site["site_id"],
        "registrable_domain": domain,
        "core_reasons": site.get("core_reasons"),
        "language": site.get("language"),
        "site_status": None,
        "reference_status": None,
        "probes": [],
        "n_results": 0,
        "sampled_text": "",
    }
    if not seeds:
        row["site_status"] = "no_seed_term"
        return row
    reference_url = search_url(site, REFERENCE_QUERY)
    reference = fetch_page(reference_url)
    row["reference_status"] = reference["status"]
    if reference["status"] in STOP_STATUSES:
        row["site_status"] = reference["status"]
        return row
    ref_page = parse_page(reference["html"], reference["final_url"]) if reference.get("html") else None
    ref_content_keys = ref_page.keys(content_only=True) if ref_page else set()
    ref_candidates = candidate_list(ref_page, domain, reference_url) if ref_page else []

    pages: List[Tuple[Dict[str, Any], Optional[ParsedPage]]] = []

    def run_probe(query: str, rule: str) -> Tuple[Dict[str, Any], Optional[ParsedPage]]:
        url = search_url(site, query)
        page = fetch_page(url)
        record = _probe_record(query, rule, url, page)
        parsed = parse_page(page["html"], page["final_url"]) if page.get("html") else None
        if parsed is not None:
            final_domain = domain_of(page.get("final_url"))
            if final_domain and final_domain != domain:
                record["note"] = "redirect_off_site"
                parsed = None
            elif ref_candidates and candidate_list(parsed, domain, url) == ref_candidates:
                record["note"] = "same_as_reference"
                parsed = None
        pages.append((record, parsed))
        return record, parsed

    def extract(record: Dict[str, Any], parsed: Optional[ParsedPage], chrome: Set[str]) -> None:
        results = (
            results_with_text(parsed, domain, chrome=chrome, search_url=record["search_url"], top_k=top_k)
            if parsed is not None
            else []
        )
        record["results"] = results
        record["n_results"] = len(results)

    used: Set[str] = set()
    first, first_page = run_probe(seeds[0], "seed1")
    used.add(seeds[0])
    if first_page is not None:
        extract(first, first_page, chrome_keys(ref_content_keys, [first_page.keys()]))
    if first["status"] not in NO_RETRY_STATUSES:
        term, rule = None, None
        if first["n_results"]:
            term = sample_term(first["results"], domain, used, site_rng(site["site_id"]), exclude)
            rule = "sampled"
        if term is None:
            remaining = [s for s in seeds[1:] if s not in used]
            if remaining:
                term, rule = remaining[0], "seed2"
        if term is not None:
            run_probe(term, rule)
            used.add(term)
    # final chrome over all probe pages, then final results
    chrome = chrome_keys(ref_content_keys, [p.keys() for _, p in pages if p is not None])
    for record, parsed in pages:
        extract(record, parsed, chrome)
    row["probes"] = [record for record, _ in pages]
    row["n_results"] = sum(r["n_results"] for r in row["probes"])
    row["sampled_text"] = sampled_text(row["probes"])
    if row["n_results"]:
        row["site_status"] = "ok"
    elif any(r["status"] == "ok" for r in row["probes"]):
        row["site_status"] = "no_results"
    else:
        row["site_status"] = row["probes"][0]["status"]
    return row


# ---------------------------------------------------------------- pilot sample and summary


def draw_stratified(
    docs: Iterable[Dict[str, Any]], n: int, seed: int = 0
) -> List[Tuple[str, str]]:
    """(site_id, stratum): n/2 from 'random' core sites, the rest from 'popular' ones (disjoint)."""
    random_ids, popular_ids = [], []
    for doc in docs:
        reasons = doc.get("core_reasons") or []
        if "random" in reasons:
            random_ids.append(doc["site_id"])
        if "popular" in reasons:
            popular_ids.append(doc["site_id"])
    rng = random.Random(seed)
    n_random = n // 2
    chosen_random = rng.sample(sorted(random_ids), n_random)
    taken = set(chosen_random)
    pool = sorted(s for s in popular_ids if s not in taken)
    chosen_popular = rng.sample(pool, n - n_random)
    return [(s, "random") for s in chosen_random] + [(s, "popular") for s in chosen_popular]


def summarize_rows(rows: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
    """Counts for the pilot report: status mix, sites with results, results per site."""
    n = with_results = total_results = with_snippet = 0
    status: Counter = Counter()
    probe_status: Counter = Counter()
    notes: Counter = Counter()
    rules: Counter = Counter()
    by_stratum: Dict[str, Counter] = {}
    text_chars = 0
    for row in rows:
        n += 1
        status[row["site_status"]] += 1
        stratum = "popular" if "popular" in (row.get("core_reasons") or []) else "random"
        by_stratum.setdefault(stratum, Counter())["sites"] += 1
        if row["n_results"]:
            with_results += 1
            by_stratum[stratum]["with_results"] += 1
            text_chars += len(row.get("sampled_text") or "")
        total_results += row["n_results"]
        for probe in row["probes"]:
            probe_status[probe["status"]] += 1
            rules[probe["rule"]] += 1
            if probe.get("note"):
                notes[probe["note"]] += 1
            with_snippet += sum(1 for r in probe["results"] if r.get("snippet"))
    return {
        "sites": n,
        "sites_with_results": with_results,
        "share_with_results": (with_results / n) if n else None,
        "mean_results_per_site": (total_results / n) if n else None,
        "mean_results_per_site_with_results": (total_results / with_results) if with_results else None,
        "results_with_snippet_share": (with_snippet / total_results) if total_results else None,
        "mean_sampled_text_chars_with_results": (text_chars / with_results) if with_results else None,
        "site_status": dict(status.most_common()),
        "probe_status": dict(probe_status.most_common()),
        "probe_rules": dict(rules.most_common()),
        "probe_notes": dict(notes.most_common()),
        "by_stratum": {k: dict(v) for k, v in sorted(by_stratum.items())},
    }


def read_benchmark_queries(path: Optional[str]) -> Set[str]:
    """Normalized benchmark query texts (leakage guard); empty set if no file."""
    if not path:
        return set()
    out = set()
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                out.add(normalize_query(json.loads(line).get("text") or ""))
    out.discard("")
    return out
