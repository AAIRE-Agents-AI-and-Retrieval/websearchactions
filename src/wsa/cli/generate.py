import json
import os
import random
import re
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from html import unescape
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
from urllib.parse import urljoin, urlparse, urlunparse

import click
from openai import OpenAI

from sara.common import load_registry_bundle
from wsa.cli.fetch import (
    DEFAULT_MAX_CONTENT_BYTES,
    DEFAULT_MAX_REDIRECTS,
    DEFAULT_TIMEOUT,
    DEFAULT_USER_AGENT,
    _decode_content,
    _extract_main_content,
    _extract_meta_description,
    _extract_title,
    _fetch_url,
    _normalize_fetch_url,
    _replace_template_variables,
    _resolve_template_url,
)
from wsa.env import load_env_file
from wsa.text import normalize_text_keep_paths as _normalize_text

DEFAULT_GENERATE_OUTPUT_PATH = os.path.join("evaluation", "generated_eval.json")
DEFAULT_GENERATE_MODEL = "gpt-4o-mini"
DEFAULT_GENERATE_TEMPERATURE = 0.2
DEFAULT_GENERATE_MAX_TOKENS = 1600
DEFAULT_GENERATE_DOMAIN_COUNT = 5
DEFAULT_GENERATE_ENTRIES_PER_DOMAIN = 10
DEFAULT_GENERATE_WORKERS = 8
DEFAULT_GENERATE_SEED = 0
DEFAULT_GENERATE_ATTEMPTS = 3
DEFAULT_GENERATE_CANDIDATE_QUERIES = 4
DEFAULT_GENERATE_RESULT_PAGES = 3
DEFAULT_GENERATE_EVIDENCE_CHARS = 1200
DEFAULT_GENERATE_SEARCH_PAGE_CHARS = 1500
DEFAULT_TARGET_DOMAINS = [
    "E-commerce / DIY",
    "Tech Support / Tutorials",
    "News / Education",
    "Personal Blogs / Niche Topics",
    "Business / Professional Services",
    "General / Other",
]
DOMAIN_KEYWORDS: Sequence[Tuple[str, Sequence[str]]] = [
    (
        "E-commerce / DIY",
        (
            "shop",
            "store",
            "product",
            "catalog",
            "buy",
            "sale",
            "retail",
            "e commerce",
            "ecommerce",
            "marketplace",
            "diy",
            "keyboard",
            "parts",
            "hardware",
            "stl",
            "3d print",
        ),
    ),
    (
        "Tech Support / Tutorials",
        (
            "tech",
            "software",
            "programming",
            "developer",
            "tutorial",
            "guide",
            "configuration",
            "linux",
            "windows",
            "keyboard shortcuts",
            "it",
            "fortivoice",
            "documentation",
            "troubleshooting",
            "code",
        ),
    ),
    (
        "News / Education",
        (
            "news",
            "newspaper",
            "journal",
            "education",
            "school",
            "college",
            "university",
            "admission",
            "cut off",
            "regional",
            "announcement",
            "notification",
            "exam",
            "student",
        ),
    ),
    (
        "Personal Blogs / Niche Topics",
        (
            "blog",
            "personal",
            "lifestyle",
            "travel",
            "hobby",
            "culture",
            "history",
            "project",
            "local history",
            "regional geography",
            "independent media",
            "activism",
        ),
    ),
    (
        "Business / Professional Services",
        (
            "business",
            "service",
            "company",
            "professional",
            "consulting",
            "agency",
            "maintenance",
            "painting",
            "renovation",
            "legal",
            "medical",
            "clinic",
        ),
    ),
]
KEYWORD_PROMPT_TEMPLATE = """You are preparing site-search queries for an evaluation dataset.

Create exactly {candidate_queries} short site-search queries that are likely to return concrete articles, product pages, guides, services, prices, schedules, or other information pages from this website.

Use the generated description as the main grounding. Be creative, but stay plausible: infer what a real user would search for after reading the description, topics, and items.

Rules:
1. Use only the metadata below.
2. Prefer specific topics, item names, product names, guide names, locations, dates, named services, prices, opening hours, requirements, or events.
3. Do not use the website URL as a query.
4. Do not copy placeholder text from the schema. Every query must be a real search phrase.
5. Never return dummy labels such as "query1", "query2", "keyword1", "search term 1", or "example query".
6. Avoid generic website-section queries such as "service descriptions", "pricing guides", "customer reviews", "company history", "painting companies", or "certified professionals".
7. A good query combines a concrete subject with a detail or context, for example "newborn photography prices Kent" instead of "pricing guides".
8. Return JSON only.

Return JSON with this shape:
{{
  "queries": ["real search phrase", "another real search phrase"]
}}

Entry metadata:
{entry_json}
"""
GROUNDED_GENERATION_PROMPT_TEMPLATE = """You are generating search-grounded evaluation questions for SARA, a registry of website search endpoints.

Use the entry metadata and fetched site-search evidence below.

Important:
- The question must ask for information found in the fetched evidence.
- Do not create a website recommendation question like "Where can I find a site about X?"
- Create questions that require using the site to answer an information need.
- Scenario A (`known_site`) and Scenario B (`unknown_site`) must ask the same question and require the same answer.
- Scenario A (`known_site`) must explicitly mention the exact website URL `{website_url}`.
- Scenario A should usually insert the website URL parenthetically after the real-world organization, venue, service, product, or source name.
- Scenario A must not say "using the search bar", "use the search box", or similar UI/search-tool phrasing.
- Scenario B (`unknown_site`) must be the same information need without the website URL, hostname, or web domain.
- Scenario B must be self-contained. It must not rely on knowing "this site", "this manufacturer", "this company", "this blog", or similar hidden context.
- Scenario B should include enough real-world context to be answerable and discoverable, such as the venue, organization, product, service, city, region, event, article topic, guide topic, date, or requirement from the evidence.
- Scenario B may name a real-world entity from the evidence, such as "Schiesskeller in Leipzig"; it must not point to the website itself.
- Prefer details, examples, services, products, dates, steps, requirements, or article claims from the evidence.
- Do not ask trivial UI or utility questions about page titles, maintenance notices, login flows, lost-password pages, or generic search-result labels.
- Ignore evidence that is clearly a maintenance page, login page, password-reset flow, or other utility page rather than real site content.
- Always include a concise draft `expected_answer` based only on the fetched evidence.
- The `expected_answer` must answer only the requested fact. Do not include unrelated facts, background sentences, contact details, or extra evidence from other pages.
- Prefer one short sentence or phrase, for example "$10" or "Self-guided tours for two locations cost $10."
- Return JSON only.

Return JSON with this shape:
{{
  "target_domain": "<one of the target domain labels>",
  "expected_answer": "<short evidence-based draft answer>",
  "known_site": {{
    "question": "<same question as unknown_site, with the website URL included>",
    "focus": "<short phrase>",
    "expected_keywords": ["<keyword>", "<keyword>"]
  }},
  "unknown_site": {{
    "question": "<same information need with real-world context, but no URL or hostname>",
    "focus": "<short phrase>",
    "expected_keywords": ["<keyword>", "<keyword>"]
  }}
}}

Target domain labels:
{target_domains}

Entry metadata:
{entry_json}

Fetched evidence:
{evidence_json}
"""
_THREAD_LOCAL = threading.local()
UNKNOWN_SITE_CONTEXT_LEAK_PATTERNS = [
    re.compile(
        r"\b(?:this|that|the)\s+"
        r"(?:website|site|manufacturer|company|provider|business|brand|store|shop|blog|"
        r"organization|clinic|school|agency|contractor|designer|supplier|vendor)\b",
        flags=re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:on|from|by|offered by|provided by)\s+(?:this|that|the)\s+"
        r"(?:website|site|manufacturer|company|provider|business|brand|store|shop|blog|"
        r"organization|agency|supplier|vendor)\b",
        flags=re.IGNORECASE,
    ),
]
GENERIC_QUERY_VALUES = {
    "...",
    "…",
    "about us",
    "certified professionals",
    "company history",
    "company history and credentials",
    "contact",
    "customer reviews",
    "customer reviews and ratings",
    "our services",
    "pricing guides",
    "service descriptions",
    "service quotes",
    "services",
    "the search functionality",
    "the search functionality utilizes a url template structure",
    "the website",
    "website",
}
GENERIC_QUERY_SUFFIXES = {
    "agencies",
    "businesses",
    "companies",
    "contractors",
    "experts",
    "professionals",
    "providers",
    "specialists",
}
LOW_INFORMATION_QUERY_PATTERNS = [
    re.compile(pattern, flags=re.IGNORECASE)
    for pattern in (
        r"\bsearch functionality\b",
        r"\burl template\b",
        r"\btarget_url_template\b",
        r"\bquery parameter\b",
        r"\bthe website\b",
        r"\bthis website\b",
        r"\bsite search\b",
        r"\bsearch results?\b",
    )
]
LOW_VALUE_EVIDENCE_PATTERNS = [
    re.compile(pattern, flags=re.IGNORECASE)
    for pattern in (
        r"\bmaintenance\b",
        r"\bunder maintenance\b",
        r"\bmode maintenance\b",
        r"\bsite will be available soon\b",
        r"\bcoming soon\b",
        r"\blog(?:in|on)\b",
        r"\bsign[ -]?in\b",
        r"\bsign[ -]?up\b",
        r"\bregister\b",
        r"\baccount\b",
        r"\blost password\b",
        r"\bforgot(?:ten)? password\b",
        r"\breset password\b",
        r"\bmot de passe oubli",
        r"\bconnexion\b",
        r"\b404\b",
        r"\bnot found\b",
        r"\bpage not found\b",
        r"\baccess denied\b",
    )
]
LOW_VALUE_URL_PATTERNS = [
    re.compile(pattern, flags=re.IGNORECASE)
    for pattern in (
        r"/wp-login",
        r"/login",
        r"/signin",
        r"/sign-in",
        r"/register",
        r"/account",
        r"/connexion",
        r"lostpassword",
        r"reset",
        r"password",
    )
]
QUERY_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "at",
    "by",
    "for",
    "from",
    "how",
    "in",
    "into",
    "is",
    "of",
    "on",
    "or",
    "the",
    "to",
    "what",
    "when",
    "where",
    "which",
    "with",
    "without",
}


class GenerationSkip(Exception):
    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


def _write_json(path: str, payload: Any) -> None:
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def _write_jsonl(path: str, records: List[Dict[str, Any]]) -> None:
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def _remove_trailing_commas(raw_text: str) -> str:
    return re.sub(r",(\s*[}\]])", r"\1", raw_text)


def _extract_balanced_json_candidates(raw_text: str) -> List[str]:
    candidates: List[str] = []
    start_positions = [index for index, char in enumerate(raw_text) if char == "{"][:10]
    for start in start_positions:
        depth = 0
        in_string = False
        escape = False
        for index in range(start, len(raw_text)):
            char = raw_text[index]
            if in_string:
                if escape:
                    escape = False
                elif char == "\\":
                    escape = True
                elif char == '"':
                    in_string = False
                continue
            if char == '"':
                in_string = True
            elif char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    candidates.append(raw_text[start : index + 1])
                    break
    return candidates


def _extract_json_object(raw_text: str) -> Optional[Dict[str, Any]]:
    candidate_texts = [raw_text]

    fenced_matches = re.findall(
        r"```(?:json)?\s*(.*?)\s*```", raw_text, flags=re.DOTALL | re.IGNORECASE
    )
    candidate_texts.extend(fenced_matches)
    candidate_texts.extend(_extract_balanced_json_candidates(raw_text))

    seen = set()
    for candidate in candidate_texts:
        normalized = candidate.strip()
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        for variant in (normalized, _remove_trailing_commas(normalized)):
            try:
                parsed = json.loads(variant)
            except json.JSONDecodeError:
                continue
            if isinstance(parsed, dict):
                return parsed

    return None


def _canonical_url(value: Optional[str]) -> Optional[str]:
    if not value:
        return None
    raw_value = str(value).strip()
    if not raw_value:
        return None
    parsed = urlparse(raw_value)
    if not parsed.scheme or not parsed.netloc:
        return raw_value.rstrip("/") or raw_value
    path = parsed.path or "/"
    if path != "/":
        path = path.rstrip("/")
    return urlunparse(
        (
            parsed.scheme.lower(),
            parsed.netloc.lower(),
            path,
            "",
            parsed.query,
            "",
        )
    )


def _clean_url(values: Any) -> Optional[str]:
    candidates = values if isinstance(values, list) else [values]
    for value in candidates:
        normalized = _canonical_url(str(value)) if value else None
        if normalized:
            return normalized
    return None


def _compact_entry_for_prompt(entry: Dict[str, Any]) -> Dict[str, Any]:
    llm_annotation = entry.get("llm_annotation") or {}
    return {
        "id": entry.get("id"),
        "website_url": entry.get("website_url"),
        "language": entry.get("language"),
        "target_url_template": entry.get("target_url_template"),
        "query_parameter": entry.get("query_parameter"),
        "query_required": entry.get("query_required"),
        "website_genre": llm_annotation.get("website_genre"),
        "description": llm_annotation.get("description"),
        "topics": llm_annotation.get("topics") or [],
        "items": llm_annotation.get("items") or [],
    }


def _entry_is_usable(entry: Dict[str, Any], language: Optional[str]) -> bool:
    if language is not None and entry.get("language") != language:
        return False
    llm_annotation = entry.get("llm_annotation") or {}
    if not entry.get("id") or not entry.get("website_url"):
        return False
    if not llm_annotation.get("description"):
        return False
    if not (llm_annotation.get("topics") or llm_annotation.get("items")):
        return False
    return True


def _infer_target_domain(entry: Dict[str, Any]) -> str:
    llm_annotation = entry.get("llm_annotation") or {}
    haystack = _normalize_text(
        " ".join(
            filter(
                None,
                [
                    llm_annotation.get("website_genre"),
                    llm_annotation.get("description"),
                    " ".join(llm_annotation.get("topics") or []),
                    " ".join(llm_annotation.get("items") or []),
                ],
            )
        )
    )
    scores: List[Tuple[int, str]] = []
    for label, keywords in DOMAIN_KEYWORDS:
        score = sum(1 for keyword in keywords if keyword in haystack)
        scores.append((score, label))
    scores.sort(key=lambda item: (-item[0], item[1]))
    best_score, best_label = scores[0]
    if best_score <= 0:
        return "General / Other"
    return best_label


def _select_seed_entries(
    entries: List[Dict[str, Any]],
    *,
    domain_count: int,
    entries_per_domain: int,
    seed: int,
    language: Optional[str],
) -> Tuple[List[str], List[Dict[str, Any]], Dict[str, Any]]:
    usable_entries = [entry for entry in entries if _entry_is_usable(entry, language)]
    if not usable_entries:
        raise click.ClickException(
            "No SARA entries with enough metadata were available for generation."
        )

    buckets: Dict[str, List[Dict[str, Any]]] = {}
    for entry in usable_entries:
        buckets.setdefault(_infer_target_domain(entry), []).append(entry)

    ranked_domains = sorted(
        buckets,
        key=lambda label: (
            label == "General / Other",
            label,
        ),
    )
    selected_domains = ranked_domains[:domain_count]
    rng = random.Random(seed)
    selected_entries: List[Dict[str, Any]] = []
    sampled_counts: Dict[str, int] = {}
    for domain in selected_domains:
        candidates = sorted(buckets[domain], key=lambda item: item.get("id") or "")
        if len(candidates) > entries_per_domain:
            sampled = rng.sample(candidates, entries_per_domain)
            candidates = sorted(sampled, key=lambda item: item.get("id") or "")
        sampled_counts[domain] = len(candidates)
        selected_entries.extend(candidates)

    summary = {
        "total_entries": len(entries),
        "usable_entries": len(usable_entries),
        "bucket_counts": {label: len(buckets[label]) for label in sorted(buckets)},
        "ranked_domains": ranked_domains,
        "sampled_counts": sampled_counts,
        "seed": seed,
        "language": language,
    }
    return selected_domains, selected_entries, summary


def _get_openai_client(api_key: str, base_url: Optional[str]) -> OpenAI:
    client = getattr(_THREAD_LOCAL, "openai_client", None)
    client_key = getattr(_THREAD_LOCAL, "openai_client_key", None)
    if client is None or client_key != (api_key, base_url):
        client = OpenAI(api_key=api_key, base_url=base_url)
        _THREAD_LOCAL.openai_client = client
        _THREAD_LOCAL.openai_client_key = (api_key, base_url)
    return client


def _extract_message_text(completion: Any) -> str:
    choice = completion.choices[0].message
    content = choice.content
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                text = item.get("text")
                if text:
                    parts.append(str(text))
            else:
                text = getattr(item, "text", None)
                if text:
                    parts.append(str(text))
        joined = "\n".join(part for part in parts if part)
        if joined.strip():
            return joined

    reasoning_content = getattr(choice, "reasoning_content", None)
    if isinstance(reasoning_content, str) and reasoning_content.strip():
        return reasoning_content
    return str(content or "")


def _get_completion_finish_reason(completion: Any) -> Optional[str]:
    try:
        return completion.choices[0].finish_reason
    except Exception:
        return None


def _get_reasoning_content(completion: Any) -> str:
    try:
        reasoning_content = completion.choices[0].message.reasoning_content
    except Exception:
        return ""
    if isinstance(reasoning_content, str):
        return reasoning_content
    return ""


def _clean_keywords(values: Any) -> List[str]:
    if not isinstance(values, list):
        return []
    cleaned: List[str] = []
    seen = set()
    for value in values:
        if not isinstance(value, str):
            continue
        normalized = re.sub(r"\s+", " ", value.strip())
        if not normalized:
            continue
        key = normalized.lower()
        if key in seen:
            continue
        seen.add(key)
        cleaned.append(normalized)
    return cleaned[:5]


def _is_low_information_query(stripped_key: str) -> bool:
    if stripped_key in GENERIC_QUERY_VALUES:
        return True
    tokens = stripped_key.split()
    meaningful_tokens = [token for token in tokens if token not in QUERY_STOPWORDS]
    if any(pattern.search(stripped_key) for pattern in LOW_INFORMATION_QUERY_PATTERNS):
        return True
    if len(tokens) <= 1:
        return True
    if len(meaningful_tokens) <= 1 and not any(char.isdigit() for char in stripped_key):
        return True
    if tokens and tokens[0] in QUERY_STOPWORDS:
        return True
    if len(tokens) <= 3 and tokens and tokens[-1] in GENERIC_QUERY_SUFFIXES:
        return True
    if (
        len(tokens) <= 3
        and tokens
        and tokens[0] in {"service", "services", "pricing", "price", "prices"}
    ):
        return True
    if re.fullmatch(r"(?:and|or|with|including|featuring)\s+.+", stripped_key):
        return True
    return False


def _clean_queries(values: Any, *, limit: int) -> List[str]:
    if not isinstance(values, list):
        return []
    cleaned: List[str] = []
    seen = set()
    for value in values:
        if not isinstance(value, str):
            continue
        normalized = re.sub(r"\s+", " ", value.strip())
        if not normalized:
            continue
        key = normalized.lower()
        stripped_key = key.strip(" .,:;\"'`")
        if (
            "<" in normalized
            or ">" in normalized
            or not stripped_key
            or key in GENERIC_QUERY_VALUES
            or stripped_key
            in {
                "short query",
                "query",
                "search query",
                "real search phrase",
                "another real search phrase",
                "example query",
                "sample query",
                "keyword",
                "search term",
            }
            or re.fullmatch(r"(?:query|keyword|search term|term)\s*[-_#:]?\s*\d+", stripped_key)
            or stripped_key.startswith("placeholder")
            or _is_low_information_query(stripped_key)
        ):
            continue
        if key in seen:
            continue
        seen.add(key)
        cleaned.append(normalized)
    return cleaned[:limit]


def _merge_query_sources(
    existing: List[Dict[str, str]],
    queries: Sequence[str],
    *,
    source: str,
    limit: int,
) -> List[Dict[str, str]]:
    merged = list(existing)
    seen = {item["query"].lower() for item in merged}
    for query in _clean_queries(list(queries), limit=limit):
        key = query.lower()
        if key in seen:
            continue
        seen.add(key)
        merged.append({"query": query, "source": source})
        if len(merged) >= limit:
            break
    return merged


def _description_query_candidates(description: Optional[str], *, limit: int) -> List[str]:
    if not description:
        return []
    chunks = re.split(
        r"[.;:()\[\]]+|,\s+|\s+\b(?:and|with|for|including|featuring|offers?|provides?|speciali[sz]es in)\b\s+",
        description,
        flags=re.IGNORECASE,
    )
    candidates: List[str] = []
    for chunk in chunks:
        normalized = re.sub(r"\s+", " ", chunk.strip(" -")).strip()
        word_count = len(normalized.split())
        if 2 <= word_count <= 8:
            candidates.append(normalized)
        if len(candidates) >= limit * 2:
            break
    return _clean_queries(candidates, limit=limit)


def _fallback_query_sources(entry: Dict[str, Any], *, limit: int) -> List[Dict[str, str]]:
    llm_annotation = entry.get("llm_annotation") or {}
    query_sources: List[Dict[str, str]] = []
    query_sources = _merge_query_sources(
        query_sources,
        _description_query_candidates(llm_annotation.get("description"), limit=limit),
        source="fallback:description",
        limit=limit,
    )
    query_sources = _merge_query_sources(
        query_sources,
        llm_annotation.get("items") or [],
        source="fallback:items",
        limit=limit,
    )
    query_sources = _merge_query_sources(
        query_sources,
        llm_annotation.get("topics") or [],
        source="fallback:topics",
        limit=limit,
    )
    genre = llm_annotation.get("website_genre")
    if genre:
        query_sources = _merge_query_sources(
            query_sources,
            [genre],
            source="fallback:genre",
            limit=limit,
        )
    return query_sources[:limit]


def _fallback_queries(entry: Dict[str, Any], *, limit: int) -> List[str]:
    return [item["query"] for item in _fallback_query_sources(entry, limit=limit)]


def _fallback_keywords(entry: Dict[str, Any], focus: Optional[str]) -> List[str]:
    llm_annotation = entry.get("llm_annotation") or {}
    candidates: List[str] = []
    if focus:
        candidates.append(focus)
    candidates.extend(llm_annotation.get("topics") or [])
    candidates.extend(llm_annotation.get("items") or [])
    cleaned = _clean_keywords(candidates)
    return cleaned[:3]


def _unknown_site_question_has_context_leak(question: str) -> bool:
    return any(pattern.search(question) for pattern in UNKNOWN_SITE_CONTEXT_LEAK_PATTERNS)


def _strip_site_search_question_framing(question: str) -> str:
    cleaned = re.sub(r"\s+", " ", question.strip())
    framing_patterns = [
        r"^(?:using|use)\s+(?:the\s+)?search\s+(?:bar|box|function|tool|feature)\s+"
        r"(?:on|at|for)\s+https?://[^,\s)]+[),]?\s*",
        r"^(?:using|use)\s+https?://[^,\s)]+[),]?\s+(?:to\s+)?",
        r"^(?:on|at)\s+https?://[^,\s)]+[),]?\s*",
        r"^(?:according\s+to)\s+https?://[^,\s)]+[),]?\s*",
    ]
    previous = None
    while cleaned and previous != cleaned:
        previous = cleaned
        for pattern in framing_patterns:
            cleaned = re.sub(pattern, "", cleaned, flags=re.IGNORECASE).strip()
    if cleaned:
        cleaned = cleaned[0].upper() + cleaned[1:]
    return cleaned


def _lower_initial_word(text: str) -> str:
    if not text:
        return text
    match = re.match(r"([A-Z][a-z]+)(\b.*)", text)
    if not match:
        return text
    return match.group(1).lower() + match.group(2)


def _known_site_question_from_unknown(question: str, website_url: str) -> str:
    core_question = _strip_site_search_question_framing(question)
    if not core_question:
        return question
    return f"According to {website_url}, {_lower_initial_word(core_question)}"


def _question_signature(question: str) -> set:
    without_urls = re.sub(r"https?://\S+", " ", question)
    normalized = _normalize_text(_strip_site_search_question_framing(without_urls))
    tokens = set()
    for token in normalized.split():
        if len(token) < 3 or token in QUERY_STOPWORDS:
            continue
        tokens.add(token)
        if len(token) > 3 and token.endswith("s"):
            tokens.add(token[:-1])
    return tokens


def _questions_ask_same_need(known_question: str, unknown_question: str) -> bool:
    known_tokens = _question_signature(known_question)
    unknown_tokens = _question_signature(unknown_question)
    if not known_tokens or not unknown_tokens:
        return False
    overlap = len(known_tokens & unknown_tokens)
    return overlap / max(len(known_tokens), len(unknown_tokens)) >= 0.65


def _answer_focus_tokens(questions: Sequence[str]) -> set:
    tokens = set()
    for question in questions:
        tokens.update(_question_signature(question))
    return tokens


def _answer_type_bonus(sentence: str, questions: Sequence[str]) -> int:
    question_text = " ".join(questions).lower()
    sentence_text = sentence.lower()
    bonus = 0
    if re.search(r"\b(?:price|cost|fee|how much|rate|rates)\b", question_text):
        if re.search(
            r"(?:[$€£]\s?\d|\b\d+(?:\.\d{2})?\s?(?:usd|eur|gbp|dollars?|euros?|pounds?)\b|\bcosts?\b|\bprice\b|\bfee\b)",
            sentence_text,
        ):
            bonus += 5
    if re.search(
        r"\b(?:what year|which year|year|founded|started|began|established)\b", question_text
    ):
        if re.search(r"\b(?:1[6-9]\d{2}|20\d{2})\b", sentence_text):
            bonus += 5
    if re.search(r"\b(?:when|date|deadline|hours?|schedule|opening|closing)\b", question_text):
        if re.search(
            r"\b(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday|jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec|\d{1,2}:\d{2})\b",
            sentence_text,
        ):
            bonus += 4
    return bonus


def _concise_expected_answer(
    expected_answer: Optional[str], questions: Sequence[str]
) -> Optional[str]:
    if expected_answer is None:
        return None
    answer = re.sub(r"\s+", " ", str(expected_answer).strip())
    if not answer:
        return None
    sentences = [
        sentence.strip() for sentence in re.split(r"(?<=[.!?])\s+", answer) if sentence.strip()
    ]
    if len(sentences) > 1:
        focus_tokens = _answer_focus_tokens(questions)
        if focus_tokens:
            scored = []
            for index, sentence in enumerate(sentences):
                sentence_tokens = _question_signature(sentence)
                score = len(sentence_tokens & focus_tokens) + _answer_type_bonus(
                    sentence, questions
                )
                scored.append((score, -index, sentence))
            scored.sort(reverse=True)
            if scored[0][0] > 0:
                answer = scored[0][2]
            else:
                answer = sentences[0]
        else:
            answer = sentences[0]
    if len(answer) > 220:
        answer = answer[:220].rsplit(" ", 1)[0].rstrip() + "..."
    return answer


def _fallback_expected_answer(evidence: Dict[str, Any]) -> Optional[str]:
    for item in evidence.get("evidence_items") or []:
        text = re.sub(r"\s+", " ", str(item.get("text") or "").strip())
        if not text:
            continue
        sentences = re.split(r"(?<=[.!?])\s+", text)
        answer = " ".join(sentence for sentence in sentences[:2] if sentence).strip()
        if not answer:
            answer = text
        if len(answer) > 360:
            answer = answer[:360].rsplit(" ", 1)[0].rstrip() + "..."
        return answer
    return None


def _evidence_haystack(item: Dict[str, Any]) -> str:
    return " ".join(str(item.get(field) or "") for field in ("title", "description", "text", "url"))


def _query_tokens(query: str) -> List[str]:
    normalized = _normalize_text(query)
    tokens: List[str] = []
    seen = set()
    for token in normalized.split():
        if len(token) < 3 or token in QUERY_STOPWORDS:
            continue
        if token in seen:
            continue
        seen.add(token)
        tokens.append(token)
    return tokens


def _query_matches_evidence(query: str, item: Dict[str, Any]) -> bool:
    tokens = _query_tokens(query)
    if not tokens:
        return True
    haystack = _normalize_text(_evidence_haystack(item))
    return any(token in haystack for token in tokens)


def _is_low_value_evidence_item(item: Dict[str, Any]) -> bool:
    haystack = _evidence_haystack(item)
    if any(pattern.search(haystack) for pattern in LOW_VALUE_EVIDENCE_PATTERNS):
        return True
    url = str(item.get("url") or "")
    return any(pattern.search(url) for pattern in LOW_VALUE_URL_PATTERNS)


def _is_useful_evidence_item(item: Dict[str, Any]) -> bool:
    text = str(item.get("text") or "")
    if len(text.split()) < 20:
        return False
    if _is_low_value_evidence_item(item):
        return False
    query = str(item.get("query") or "")
    if query and not _query_matches_evidence(query, item):
        return False
    return True


def _validate_generated_payload(entry: Dict[str, Any], payload: Dict[str, Any]) -> Dict[str, Any]:
    website_url = entry.get("website_url") or ""
    host = urlparse(website_url).netloc.lower()
    target_domain = payload.get("target_domain")
    if target_domain not in DEFAULT_TARGET_DOMAINS:
        target_domain = _infer_target_domain(entry)

    validated: Dict[str, Any] = {"target_domain": target_domain}
    scenario_payloads: Dict[str, Dict[str, Any]] = {}
    for scenario_key in ("unknown_site", "known_site"):
        scenario = payload.get(scenario_key)
        if not isinstance(scenario, dict):
            raise ValueError(f"Missing scenario payload: {scenario_key}")
        question = _strip_site_search_question_framing(str(scenario.get("question") or ""))
        focus = re.sub(r"\s+", " ", str(scenario.get("focus") or "").strip())
        if not question:
            raise ValueError(f"Missing question for scenario: {scenario_key}")
        scenario_payloads[scenario_key] = {
            "question": question,
            "focus": focus,
            "expected_keywords": scenario.get("expected_keywords"),
        }

    unknown_question = scenario_payloads["unknown_site"]["question"]
    known_question = scenario_payloads["known_site"]["question"]
    if not _questions_ask_same_need(known_question, unknown_question):
        known_question = _known_site_question_from_unknown(unknown_question, website_url)
        scenario_payloads["known_site"]["question"] = known_question

    for scenario_key in ("known_site", "unknown_site"):
        scenario = scenario_payloads[scenario_key]
        question = scenario["question"]
        focus = scenario["focus"]
        lower_question = question.lower()
        if scenario_key == "known_site" and website_url.lower() not in lower_question:
            question = _known_site_question_from_unknown(unknown_question, website_url)
            lower_question = question.lower()
        if scenario_key == "unknown_site" and (
            website_url.lower() in lower_question or (host and host in lower_question)
        ):
            raise ValueError("Unknown-site question mentions the site directly.")
        if scenario_key == "unknown_site" and _unknown_site_question_has_context_leak(question):
            raise ValueError(
                "Unknown-site question depends on hidden site context such as 'this site', "
                "'this manufacturer', or 'this company'."
            )

        keywords = _clean_keywords(scenario.get("expected_keywords"))
        if len(keywords) < 2:
            keywords = _fallback_keywords(entry, focus)
        if len(keywords) < 2:
            raise ValueError(f"Not enough keywords for scenario: {scenario_key}")
        if not focus:
            focus = keywords[0]

        validated[scenario_key] = {
            "question": question,
            "focus": focus,
            "expected_keywords": keywords,
        }
    return validated


def _validate_grounded_payload(
    entry: Dict[str, Any],
    payload: Dict[str, Any],
    evidence: Dict[str, Any],
) -> Dict[str, Any]:
    validated = _validate_generated_payload(entry, payload)
    expected_answer = payload.get("expected_answer")
    if expected_answer is not None:
        expected_answer = re.sub(r"\s+", " ", str(expected_answer).strip()) or None
    if expected_answer is None:
        expected_answer = _fallback_expected_answer(evidence)
    validated["expected_answer"] = _concise_expected_answer(
        expected_answer,
        [
            validated["known_site"]["question"],
            validated["unknown_site"]["question"],
        ],
    )
    validated["expected_source_url"] = _clean_url(evidence.get("source_urls")) or _clean_url(
        entry.get("website_url")
    )
    validated["evidence"] = evidence.get("evidence_items") or []
    return validated


def _create_completion(
    client: OpenAI,
    *,
    model: str,
    temperature: float,
    max_tokens: int,
    system_prompt: str,
    user_prompt: str,
    use_json_mode: bool,
) -> Any:
    kwargs: Dict[str, Any] = {
        "model": model,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    if use_json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    return client.chat.completions.create(**kwargs)


def _repair_generated_payload(
    client: OpenAI,
    *,
    model: str,
    raw_output: str,
    max_tokens: int,
) -> Optional[Dict[str, Any]]:
    repair_prompt = f"""Convert the following model output into strict JSON.

Return a single JSON object with exactly these top-level keys:
- target_domain
- expected_answer
- known_site
- unknown_site

The top-level expected_answer must be a concise evidence-based draft answer when possible.

Each scenario object must contain:
- question
- focus
- expected_keywords

Do not add commentary. Return JSON only.

Model output to repair:
{raw_output}
"""
    for use_json_mode in (True, False):
        try:
            completion = _create_completion(
                client,
                model=model,
                temperature=0.0,
                max_tokens=max_tokens,
                system_prompt="You repair malformed model output into strict JSON.",
                user_prompt=repair_prompt,
                use_json_mode=use_json_mode,
            )
        except Exception:
            continue
        parsed = _extract_json_object(_extract_message_text(completion))
        if parsed is not None:
            return parsed
    return None


def _summarize_raw_output(raw_output: str, *, max_chars: int = 180) -> str:
    compact = re.sub(r"\s+", " ", raw_output.strip())
    if len(compact) <= max_chars:
        return compact
    return compact[:max_chars].rstrip() + "..."


def _call_json_model(
    *,
    client: OpenAI,
    model: str,
    system_prompt: str,
    user_prompt: str,
    temperature: float,
    max_tokens: int,
) -> Dict[str, Any]:
    raw_outputs: List[str] = []
    parsed_output: Optional[Dict[str, Any]] = None
    attempt_notes: List[str] = []

    for attempt_index in range(DEFAULT_GENERATE_ATTEMPTS):
        use_json_mode = attempt_index == 0
        attempt_max_tokens = max_tokens * (2**attempt_index)
        attempt_prompt = user_prompt
        if attempt_index > 0:
            attempt_prompt += (
                "\n\nPrevious attempt did not produce strict JSON. "
                "Return only one JSON object with no prose, no markdown fences, and no explanation."
            )
        try:
            completion = _create_completion(
                client,
                model=model,
                temperature=temperature,
                max_tokens=attempt_max_tokens,
                system_prompt=system_prompt,
                user_prompt=attempt_prompt,
                use_json_mode=use_json_mode,
            )
        except Exception:
            if not use_json_mode:
                raise
            completion = _create_completion(
                client,
                model=model,
                temperature=temperature,
                max_tokens=attempt_max_tokens,
                system_prompt=system_prompt,
                user_prompt=attempt_prompt,
                use_json_mode=False,
            )

        raw_output = _extract_message_text(completion)
        raw_outputs.append(raw_output)
        finish_reason = _get_completion_finish_reason(completion) or "unknown"
        reasoning_preview = _summarize_raw_output(_get_reasoning_content(completion), max_chars=120)
        attempt_notes.append(
            f"attempt={attempt_index + 1}, max_tokens={attempt_max_tokens}, "
            f"finish_reason={finish_reason}, reasoning_preview={reasoning_preview!r}"
        )
        parsed_output = _extract_json_object(raw_output)
        if parsed_output is not None:
            break

        repaired_output = _repair_generated_payload(
            client,
            model=model,
            raw_output=raw_output,
            max_tokens=attempt_max_tokens,
        )
        if repaired_output is not None:
            parsed_output = repaired_output
            break

    if parsed_output is None:
        raise ValueError(
            "The model did not return valid JSON after retries. "
            f"Last output: {_summarize_raw_output(raw_outputs[-1] if raw_outputs else '')}. "
            f"Attempts: {' | '.join(attempt_notes)}"
        )
    parsed_output["_raw_output"] = raw_outputs[-1] if raw_outputs else ""
    if len(raw_outputs) > 1:
        parsed_output["_raw_attempts"] = raw_outputs
    if attempt_notes:
        parsed_output["_generation_attempts"] = attempt_notes
    return parsed_output


def _generate_candidate_queries(
    entry: Dict[str, Any],
    *,
    client: OpenAI,
    model: str,
    temperature: float,
    max_tokens: int,
    candidate_queries: int,
) -> List[Dict[str, str]]:
    prompt = KEYWORD_PROMPT_TEMPLATE.format(
        candidate_queries=candidate_queries,
        entry_json=json.dumps(_compact_entry_for_prompt(entry), ensure_ascii=False, indent=2),
    )
    try:
        payload = _call_json_model(
            client=client,
            model=model,
            system_prompt="You create concise site-search queries and return JSON only.",
            user_prompt=prompt,
            temperature=temperature,
            max_tokens=max(400, max_tokens // 2),
        )
        queries = _clean_queries(payload.get("queries"), limit=candidate_queries)
    except Exception:
        queries = []
    query_sources = _merge_query_sources(
        [],
        queries,
        source="llm",
        limit=candidate_queries,
    )
    if len(query_sources) < candidate_queries:
        for fallback in _fallback_query_sources(entry, limit=candidate_queries):
            query_sources = _merge_query_sources(
                query_sources,
                [fallback["query"]],
                source=fallback["source"],
                limit=candidate_queries,
            )
            if len(query_sources) >= candidate_queries:
                break
    if not query_sources:
        raise GenerationSkip("No usable search keywords were generated from the registry metadata.")
    return query_sources


def _same_host(candidate_url: str, website_url: str) -> bool:
    candidate_host = urlparse(candidate_url).netloc.lower()
    website_host = urlparse(website_url).netloc.lower()
    if not candidate_host or not website_host:
        return False
    return (
        candidate_host == website_host
        or candidate_host.endswith("." + website_host)
        or website_host.endswith("." + candidate_host)
    )


def _extract_links(html_text: str, base_url: str, website_url: str, *, limit: int) -> List[str]:
    links: List[str] = []
    seen = set()
    for match in re.finditer(
        r'<a\b[^>]*\bhref=["\']([^"\']+)["\']', html_text, flags=re.IGNORECASE
    ):
        href = unescape(match.group(1)).strip()
        if not href or href.startswith(("#", "mailto:", "tel:", "javascript:")):
            continue
        absolute_url = urljoin(base_url, href)
        parsed = urlparse(absolute_url)
        if parsed.scheme not in {"http", "https"}:
            continue
        normalized = absolute_url.split("#", 1)[0]
        if normalized in seen:
            continue
        if not _same_host(normalized, website_url):
            continue
        seen.add(normalized)
        links.append(normalized)
        if len(links) >= limit:
            break
    return links


def _truncate_text(text: Optional[str], max_chars: int) -> str:
    if not text:
        return ""
    normalized = re.sub(r"\s+", " ", text.strip())
    if len(normalized) <= max_chars:
        return normalized
    return normalized[:max_chars].rstrip() + "... [truncated]"


def _collect_search_evidence(
    entry: Dict[str, Any],
    queries: List[str],
    *,
    timeout: int,
    max_redirects: int,
    user_agent: str,
    max_content_bytes: int,
    result_pages: int,
    evidence_chars: int,
    search_page_chars: int,
) -> Dict[str, Any]:
    website_url = entry.get("website_url") or ""
    target_url_template = entry.get("target_url_template")
    if not target_url_template:
        raise GenerationSkip("No target_url_template available for site search.")
    if not queries:
        raise GenerationSkip("No search keywords could be generated from the registry metadata.")

    resolved_template = _resolve_template_url(target_url_template, website_url)
    evidence_items: List[Dict[str, Any]] = []
    source_urls: List[str] = []
    search_result_urls: List[str] = []
    seen_source_urls = set()
    seen_search_result_urls = set()

    for query in queries:
        search_url = _normalize_fetch_url(_replace_template_variables(resolved_template, query))
        search_fetch = _fetch_url(
            search_url,
            timeout=timeout,
            max_redirects=max_redirects,
            user_agent=user_agent,
            max_content_bytes=max_content_bytes,
        )
        if not search_fetch.get("ok"):
            continue

        search_html = _decode_content(search_fetch["content_bytes"], search_fetch["headers"])
        final_search_url = search_fetch.get("final_url") or search_url
        if final_search_url and final_search_url not in seen_search_result_urls:
            seen_search_result_urls.add(final_search_url)
            search_result_urls.append(final_search_url)
        search_text = _extract_main_content(search_html)
        result_links = _extract_links(
            search_html,
            final_search_url,
            website_url,
            limit=max(result_pages * 2, result_pages),
        )

        if search_text:
            evidence_items.append(
                {
                    "kind": "search_result_page",
                    "query": query,
                    "url": final_search_url,
                    "title": _extract_title(search_html),
                    "description": _extract_meta_description(search_html),
                    "text": _truncate_text(search_text, search_page_chars),
                }
            )

        for result_url in result_links:
            if len(source_urls) >= result_pages:
                break
            if result_url in seen_source_urls:
                continue
            page_fetch = _fetch_url(
                result_url,
                timeout=timeout,
                max_redirects=max_redirects,
                user_agent=user_agent,
                max_content_bytes=max_content_bytes,
            )
            if not page_fetch.get("ok"):
                continue
            page_html = _decode_content(page_fetch["content_bytes"], page_fetch["headers"])
            page_text = _extract_main_content(page_html)
            if not page_text:
                continue
            final_url = page_fetch.get("final_url") or result_url
            seen_source_urls.add(result_url)
            source_urls.append(final_url)
            evidence_items.append(
                {
                    "kind": "result_page",
                    "query": query,
                    "url": final_url,
                    "search_result_url": final_search_url,
                    "title": _extract_title(page_html),
                    "description": _extract_meta_description(page_html),
                    "text": _truncate_text(page_text, evidence_chars),
                }
            )

    useful_result_pages = [
        item
        for item in evidence_items
        if item.get("kind") == "result_page" and _is_useful_evidence_item(item)
    ]
    if not useful_result_pages:
        raise GenerationSkip(
            "Site search did not return any meaningful result pages after filtering maintenance, "
            "login, password-reset, and unrelated utility pages."
        )

    useful_search_pages = [
        item
        for item in evidence_items
        if item.get("kind") == "search_result_page" and _is_useful_evidence_item(item)
    ]
    useful_items = useful_result_pages + useful_search_pages

    if not source_urls:
        source_urls = [item["url"] for item in useful_result_pages if item.get("url")][
            :result_pages
        ]

    return {
        "search_queries": queries,
        "search_result_urls": search_result_urls,
        "source_urls": source_urls or [website_url],
        "evidence_items": useful_items[: max(result_pages + len(queries), 1)],
    }


def _generate_for_entry(
    entry: Dict[str, Any],
    *,
    model: str,
    api_key: str,
    base_url: Optional[str],
    temperature: float,
    max_tokens: int,
    candidate_queries: int,
    result_pages: int,
    timeout: int,
    max_redirects: int,
    user_agent: str,
    max_content_bytes: int,
    evidence_chars: int,
    search_page_chars: int,
    progress_callback: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    website_url = entry.get("website_url") or ""
    client = _get_openai_client(api_key, base_url)

    if progress_callback:
        progress_callback("4/8 generating candidate search keywords from registry metadata")
    query_sources = _generate_candidate_queries(
        entry,
        client=client,
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
        candidate_queries=candidate_queries,
    )
    queries = [item["query"] for item in query_sources]
    if progress_callback:
        labeled_queries = ", ".join(f"{item['query']} [{item['source']}]" for item in query_sources)
        progress_callback(f"4/8 keywords ready: {labeled_queries}")
        progress_callback("5/8 fetching site-search results through target_url_template")
    evidence = _collect_search_evidence(
        entry,
        queries,
        timeout=timeout,
        max_redirects=max_redirects,
        user_agent=user_agent,
        max_content_bytes=max_content_bytes,
        result_pages=result_pages,
        evidence_chars=evidence_chars,
        search_page_chars=search_page_chars,
    )
    if progress_callback:
        progress_callback(
            "6/8 evidence accepted: "
            f"{len(evidence.get('evidence_items') or [])} item(s), "
            f"{len(evidence.get('source_urls') or [])} source URL(s)"
        )
    prompt = GROUNDED_GENERATION_PROMPT_TEMPLATE.format(
        target_domains=", ".join(DEFAULT_TARGET_DOMAINS),
        website_url=website_url,
        entry_json=json.dumps(_compact_entry_for_prompt(entry), ensure_ascii=False, indent=2),
        evidence_json=json.dumps(evidence, ensure_ascii=False, indent=2),
    )
    if progress_callback:
        progress_callback("7/8 asking model to create known-site and unknown-site questions")
    parsed_output = _call_json_model(
        client=client,
        model=model,
        system_prompt=(
            "You create evidence-grounded evaluation questions. "
            "Use only the fetched evidence and return JSON only."
        ),
        user_prompt=prompt,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    validated_payload = _validate_grounded_payload(entry, parsed_output, evidence)
    if progress_callback:
        progress_callback("8/8 generated question JSON validated")
    validated_payload["raw_output"] = parsed_output.get("_raw_output", "")
    if parsed_output.get("_raw_attempts"):
        validated_payload["raw_attempts"] = parsed_output["_raw_attempts"]
    if parsed_output.get("_generation_attempts"):
        validated_payload["generation_attempts"] = parsed_output["_generation_attempts"]
    return validated_payload


def _build_eval_records(
    entry: Dict[str, Any],
    generated: Dict[str, Any],
    model: str,
) -> List[Dict[str, Any]]:
    llm_annotation = entry.get("llm_annotation") or {}
    records = []
    for scenario_key, scenario_type in (
        ("known_site", "known_site"),
        ("unknown_site", "unknown_site"),
    ):
        scenario = generated[scenario_key]
        record = {
            "id": f"{entry.get('id')}-{scenario_type}",
            "question": scenario["question"],
            "expected_answer": generated.get("expected_answer"),
            "expected_keywords": scenario["expected_keywords"],
            "expected_entry_id": entry.get("id"),
            "expected_website_url": entry.get("website_url"),
            "expected_source_url": generated.get("expected_source_url") or entry.get("website_url"),
            "scenario_type": scenario_type,
            "target_domain": generated.get("target_domain"),
            "focus": scenario["focus"],
            "generation_trace": generated.get("evidence") or [],
            "seed": {
                "entry_id": entry.get("id"),
                "website_url": entry.get("website_url"),
                "website_genre": llm_annotation.get("website_genre"),
                "topics": llm_annotation.get("topics") or [],
                "items": llm_annotation.get("items") or [],
            },
            "generation_model": model,
        }
        records.append(record)
    return records


def _write_dataset(path: str, records: List[Dict[str, Any]]) -> None:
    if path.endswith(".json"):
        _write_json(
            path,
            {
                "_comment": (
                    "This file was generated by `wsa generate`. It is a human-readable JSON "
                    "evaluation set. Use `.jsonl` output only when you explicitly want line-delimited records."
                ),
                "examples": records,
            },
        )
        return
    _write_jsonl(path, records)


@click.command(name="generate")
@click.argument("output_path", type=str, required=False, default=DEFAULT_GENERATE_OUTPUT_PATH)
@click.option("--model", type=str, default=DEFAULT_GENERATE_MODEL, show_default=True)
@click.option("--api-key", type=str, default=None)
@click.option("--base-url", type=str, default=None)
@click.option("--temperature", type=float, default=DEFAULT_GENERATE_TEMPERATURE, show_default=True)
@click.option("--max-tokens", type=int, default=DEFAULT_GENERATE_MAX_TOKENS, show_default=True)
@click.option(
    "--domains", "domain_count", type=int, default=DEFAULT_GENERATE_DOMAIN_COUNT, show_default=True
)
@click.option(
    "--entries-per-domain", type=int, default=DEFAULT_GENERATE_ENTRIES_PER_DOMAIN, show_default=True
)
@click.option("--language", type=str, default=None)
@click.option("--seed", type=int, default=DEFAULT_GENERATE_SEED, show_default=True)
@click.option("--workers", type=int, default=DEFAULT_GENERATE_WORKERS, show_default=True)
@click.option(
    "--candidate-queries", type=int, default=DEFAULT_GENERATE_CANDIDATE_QUERIES, show_default=True
)
@click.option("--result-pages", type=int, default=DEFAULT_GENERATE_RESULT_PAGES, show_default=True)
@click.option("--timeout", type=int, default=DEFAULT_TIMEOUT, show_default=True)
@click.option("--max-redirects", type=int, default=DEFAULT_MAX_REDIRECTS, show_default=True)
@click.option("--user-agent", type=str, default=DEFAULT_USER_AGENT, show_default=True)
@click.option("--max-content-bytes", type=int, default=DEFAULT_MAX_CONTENT_BYTES, show_default=True)
@click.option(
    "--evidence-chars", type=int, default=DEFAULT_GENERATE_EVIDENCE_CHARS, show_default=True
)
@click.option(
    "--search-page-chars", type=int, default=DEFAULT_GENERATE_SEARCH_PAGE_CHARS, show_default=True
)
@click.option("--overwrite", is_flag=True, default=False)
def generate(
    output_path: str,
    model: str,
    api_key: Optional[str],
    base_url: Optional[str],
    temperature: float,
    max_tokens: int,
    domain_count: int,
    entries_per_domain: int,
    language: Optional[str],
    seed: int,
    workers: int,
    candidate_queries: int,
    result_pages: int,
    timeout: int,
    max_redirects: int,
    user_agent: str,
    max_content_bytes: int,
    evidence_chars: int,
    search_page_chars: int,
    overwrite: bool,
) -> None:
    """
    Generate a reflective evaluation dataset from the local SARA registry.
    """
    load_env_file()
    if api_key is None:
        api_key = os.getenv("API_KEY") or os.getenv("OPENAI_API_KEY")
    if base_url is None:
        base_url = os.getenv("BASE_URL") or os.getenv("OPENAI_BASE_URL")
    if not api_key:
        raise click.ClickException("No API key provided. Set API_KEY in .env or pass --api-key.")
    if domain_count <= 0:
        raise click.ClickException("--domains must be at least 1.")
    if entries_per_domain <= 0:
        raise click.ClickException("--entries-per-domain must be at least 1.")
    if workers <= 0:
        raise click.ClickException("--workers must be at least 1.")
    if candidate_queries <= 0:
        raise click.ClickException("--candidate-queries must be at least 1.")
    if result_pages <= 0:
        raise click.ClickException("--result-pages must be at least 1.")
    if os.path.exists(output_path) and not overwrite:
        raise click.ClickException(
            f"Output already exists: {output_path}. Pass --overwrite to replace it."
        )

    click.echo("wsa generate: search-grounded evaluation generation")
    click.echo("")
    click.echo("Procedure:")
    click.echo("1. Load SARA registry entries.")
    click.echo(
        "2. Keep entries with usable metadata and assign fixed keyword-based domain buckets."
    )
    click.echo("3. Sample sites from selected domain buckets using the configured seed.")
    click.echo("4. Generate candidate search keywords for each site.")
    click.echo("5. Search each sampled site through its target_url_template.")
    click.echo("6. Skip sites whose search results do not provide useful evidence.")
    click.echo(
        "7. Generate known-site and unknown-site information questions from fetched evidence."
    )
    click.echo(
        "8. Write evaluation records with questions, evidence, source URLs, and draft answers."
    )
    click.echo("")

    entries = load_registry_bundle()
    selected_domains, selected_entries, sampling_summary = _select_seed_entries(
        entries,
        domain_count=domain_count,
        entries_per_domain=entries_per_domain,
        seed=seed,
        language=language,
    )
    click.echo(
        f"Step 1 complete: loaded {sampling_summary['total_entries']} SARA registry entr{'y' if sampling_summary['total_entries'] == 1 else 'ies'}."
    )
    language_note = f" for language {language!r}" if language else ""
    click.echo(
        f"Step 2 complete: kept {sampling_summary['usable_entries']} entr"
        f"{'y' if sampling_summary['usable_entries'] == 1 else 'ies'}"
        f"{language_note} with id, website URL, description, and topics/items."
    )
    click.echo("Bucket rule: fixed labels are inferred from genre, description, topics, and items.")
    click.echo(
        "Step 3 complete: selected "
        f"{len(selected_entries)} seed entr{'y' if len(selected_entries) == 1 else 'ies'} "
        f"across {len(selected_domains)} domain bucket(s)."
    )
    bucket_counts = sampling_summary["bucket_counts"]
    sampled_counts = sampling_summary["sampled_counts"]
    click.echo("Bucket counts before sampling:")
    for domain in sampling_summary["ranked_domains"]:
        click.echo(
            f"- {domain}: {bucket_counts.get(domain, 0)} usable entr"
            f"{'y' if bucket_counts.get(domain, 0) == 1 else 'ies'}"
        )
    click.echo("Sampling details:")
    click.echo("- Buckets use the fixed domain label order; General / Other is used last.")
    click.echo(
        "- Entries inside each selected bucket are sampled with Python random.sample and the configured seed."
    )
    for domain in selected_domains:
        click.echo(
            f"- {domain}: sampled {sampled_counts.get(domain, 0)} "
            f"of {bucket_counts.get(domain, 0)} usable entr"
            f"{'y' if bucket_counts.get(domain, 0) == 1 else 'ies'}"
        )
    click.echo(f"Sampling seed: {sampling_summary['seed']}")
    click.echo("")
    click.echo(
        "Step 4-8 running now. Progress is printed per site; the slow parts are "
        "model calls and live website fetches."
    )
    click.echo("")

    generated_by_entry: Dict[str, Dict[str, Any]] = {}
    skipped: List[str] = []
    failures: List[str] = []
    log_lock = threading.Lock()

    def make_progress_callback(host: str, domain: str) -> Callable[[str], None]:
        def callback(message: str) -> None:
            with log_lock:
                click.echo(f"WORK: {host} [{domain}] -> {message}")

        return callback

    with ThreadPoolExecutor(max_workers=workers) as executor:
        future_to_entry = {}
        for entry in selected_entries:
            website_url = entry.get("website_url") or "unknown website"
            host = urlparse(website_url).netloc or website_url
            domain = _infer_target_domain(entry)
            future = executor.submit(
                _generate_for_entry,
                entry,
                model=model,
                api_key=api_key,
                base_url=base_url,
                temperature=temperature,
                max_tokens=max_tokens,
                candidate_queries=candidate_queries,
                result_pages=result_pages,
                timeout=timeout,
                max_redirects=max_redirects,
                user_agent=user_agent,
                max_content_bytes=max_content_bytes,
                evidence_chars=evidence_chars,
                search_page_chars=search_page_chars,
                progress_callback=make_progress_callback(host, domain),
            )
            future_to_entry[future] = entry
        for future in as_completed(future_to_entry):
            entry = future_to_entry[future]
            entry_id = entry.get("id") or "unknown"
            website_url = entry.get("website_url") or "unknown website"
            host = urlparse(website_url).netloc or website_url
            domain = _infer_target_domain(entry)
            try:
                generated = future.result()
                generated_by_entry[entry_id] = generated
                queries = ", ".join(generated.get("search_queries") or []) or "none recorded"
                source = generated.get("expected_source_url")
                answer_status = (
                    "draft answer created"
                    if generated.get("expected_answer")
                    else "no draft answer"
                )
                click.echo(
                    f"OK: {host} [{domain}] -> {answer_status}; "
                    f"queries: {queries}; evidence source: {source or 'none'}"
                )
            except GenerationSkip as exc:
                skipped.append(f"{host}: {exc.reason}")
                click.echo(f"SKIP: {host} [{domain}] -> {exc.reason}")
            except Exception as exc:
                hint = str(exc)
                if "Missing scenario payload" in hint:
                    hint = (
                        "The model returned JSON, but not the expected question schema. "
                        "Try a smaller batch, a larger --max-tokens value, or fewer --workers."
                    )
                failures.append(f"{host} ({entry_id}): {hint}")
                click.echo(f"ERROR: {host} [{domain}] -> {hint}", err=True)

    records: List[Dict[str, Any]] = []
    for entry in sorted(selected_entries, key=lambda item: item.get("id") or ""):
        entry_id = entry.get("id")
        if entry_id not in generated_by_entry:
            continue
        records.extend(_build_eval_records(entry, generated_by_entry[entry_id], model))
    if not records:
        raise click.ClickException("Question generation did not produce any records.")

    _write_dataset(output_path, records)
    click.echo("")
    click.echo(f"Wrote {len(records)} generated evaluation record(s) to {output_path}")
    click.echo(
        f"Summary: {len(generated_by_entry)} site(s) generated, "
        f"{len(skipped)} skipped, {len(failures)} failed."
    )
    if skipped:
        click.echo("")
        click.echo("Skipped sites:")
        for item in skipped[:20]:
            click.echo(f"- {item}")
        if len(skipped) > 20:
            click.echo(f"- ... {len(skipped) - 20} more")
    if failures:
        click.echo("")
        click.echo("Failed sites:")
        for item in failures[:20]:
            click.echo(f"- {item}", err=True)
        if len(failures) > 20:
            click.echo(f"- ... {len(failures) - 20} more", err=True)
        click.echo(
            "Completed with failures. Re-run with a smaller sample, inspect the failed site, "
            "increase --max-tokens, or reduce --workers.",
            err=True,
        )
