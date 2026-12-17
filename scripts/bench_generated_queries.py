"""Generated benchmark queries (RQ2): one LLM-written information need per held-out source site.

Source sites. Population: annotated core records (``datasets/part/llm_annotated_core``, read only)
with a genre from the fixed taxonomy (``GENRE_ALIASES`` applied), an annotation description and
at least ``MIN_CONTENT_CHARS`` characters of homepage main text. Core set stratum: ``random`` if
``core_reasons`` contains "random" (sites in both sets count as random), else ``popular``.
Draw (``random.Random(seed)``, pool sorted by site_id): per stratum ``--n-per-set`` sites spread
over the 26 genres (genre order shuffled; each genre gets n // 26, the first n % 26 genres one more).
Within a (stratum, genre) cell, half the quota (rounded down) is a uniform draw; the rest favours
language spread: pick a language (record ``language``/``in_language`` primary subtag, else "und")
not yet in the cell, uniformly, then a site of that language; uniform when none is left.
At most one source site per registrable domain. A genre cell with too few sites gives what it has.

Generation. For each source site the model (default ``gemma4-31b-it`` on ``innkube``,
temperature 0, JSON output, <= 4 parallel calls; free, no ledger row) reads the homepage title,
meta description and main text (first ``CONTENT_CHARS`` characters) - not the LLM annotation,
which selectors index - and writes one information need this site would answer, in the site's
content language, plus an English version. Validation: JSON with ``language`` (ISO 639 code),
``query``, ``query_en``; each 1-``MAX_CHARS`` characters and <= ``MAX_WORDS`` words; no URL or
domain-like token; no "this site"-type reference; the registrable-domain label (>= 4 characters)
and the full domain do not occur in either text (spaces and punctuation removed). On failure one
retry that shows the model its answer and the reason; then the site is logged as a failure.
The model may answer ``"usable": false`` for a page without own content (parked or for-sale
domain, maintenance, login or error page); such a site gets no query, no retry, and is logged as
``unusable_site`` (no replacement draw).

Leakage: ``source_site_id`` is kept; ``Selector.excluded`` removes every site on its registrable
domain from that query's candidates (spec 9). "Held-out" means exactly this exclusion.

    uv run python scripts/bench_generated_queries.py \\
        --shards 'datasets/part/llm_annotated_core/shard_*/search_actions.jsonl' \\
        --out datasets/part/bench/queries_generated.jsonl \\
        --ids-out data/bench_generated_source_site_ids.txt --n-per-set 150 --seed 20261210
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import random
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

from wsa.endpoints import resolve_endpoint
from wsa.env import load_env_file

DEFAULT_MODEL = "gemma4-31b-it"
ENDPOINT = "innkube"
MAX_WORKERS = 4
CONTENT_CHARS = 3000
MIN_CONTENT_CHARS = 200
MAX_CHARS = 200
MAX_WORDS = 25
ATTEMPTS = 2
UNUSABLE = "model marks the site as unusable"
CORE_SETS = ("random", "popular")
GENRES_FILE = os.path.join(
    os.path.dirname(__file__), "..", "src", "wsa", "cli", "llm_prompts", "genres.txt"
)

SYSTEM_PROMPT = (
    "You write realistic information needs for a website-selection benchmark. "
    "Answer with one JSON object only."
)
USER_PROMPT = """Below is the homepage of a website (title, meta description, start of the main text).

Write ONE information need that a person could have and that this website would satisfy well. Write it the way the person would type it into a web search engine or ask an AI assistant: a short question or keyword query (3 to 15 words).
Rules:
- The need is about the content, products, services or information the site offers, specific enough that a site like this one is the right place to go. Other similar sites may answer it too.
- Do not name the website, its brand, its company or organisation name, or its domain. Do not write "this site", "this website", "this shop" or similar. Place names, product types and topics are fine.
- Write "query" in the main language of the site's content (the language of the main text). Give that language as an ISO 639-1 code in "language".
- Write "query_en" as an English version of the same need; if the language is English, repeat the query.
- If the page is not a real website with own content (a domain for sale or parked domain, a maintenance, login or error page, an empty template), set "usable" to false and leave both queries empty. Otherwise set "usable" to true.

Return JSON: {{"usable": true, "language": "xx", "query": "...", "query_en": "..."}}

Website:
title: {title}
description: {description}
main text:
{content}
"""
RETRY_PROMPT = "Your answer is invalid: {reason}. Answer again with one JSON object that follows all rules."
PROMPT_SHA256 = hashlib.sha256(
    (SYSTEM_PROMPT + "\n" + USER_PROMPT + "\n" + RETRY_PROMPT).encode("utf-8")
).hexdigest()

_URLISH = re.compile(r"https?:|\bwww\b|\b[a-z0-9-]+\.[a-z]{2,6}\b", re.IGNORECASE)
_SELF_REF = re.compile(
    r"\b(this|that) (site|website|web site|page|shop|store|portal|platform|blog)\b", re.IGNORECASE
)
_LANG = re.compile(r"^[a-z]{2,3}$")
_NON_ALNUM = re.compile(r"[\W_]+", re.UNICODE)


def _text(value) -> str:
    return "" if value in (None, "None") else " ".join(str(value).split())


def squash(text: str) -> str:
    return _NON_ALNUM.sub("", text.lower())


def load_genres(path: str = GENRES_FILE) -> list[str]:
    with open(path, encoding="utf-8") as f:
        return [ln.strip() for ln in f if ln.strip()]


def record_language(rec: dict) -> str:
    lang = _text(rec.get("language")) or _text(rec.get("in_language"))
    lang = re.split(r"[-_]", lang.lower())[0] if lang else ""
    return lang if _LANG.match(lang) else "und"


def candidate(rec: dict, genres: set[str], aliases: dict) -> dict | None:
    """Compact source-site candidate from an annotated record, or None if not eligible."""
    ann = rec.get("llm_annotation")
    if not isinstance(ann, dict) or not ann.get("description"):
        return None
    genre = aliases.get(ann.get("website_genre"), ann.get("website_genre"))
    content = _text(rec.get("website_main_content"))
    if genre not in genres or len(content) < MIN_CONTENT_CHARS or not rec.get("site_id"):
        return None
    reasons = rec.get("core_reasons") or []
    return {
        "site_id": str(rec["site_id"]),
        "domain": rec.get("registrable_domain") or "",
        "genre": genre,
        "core_set": "random" if "random" in reasons else "popular",
        "core_reasons": reasons,
        "record_language": record_language(rec),
        "title": _text(rec.get("website_title")),
        "description": _text(rec.get("website_description")),
        "content": content[:CONTENT_CHARS],
    }


def draw(cands: list[dict], genres: list[str], n_per_set: int, seed: int) -> list[dict]:
    """Stratified seeded draw (see module docstring). Returns sites in draw order."""
    rng = random.Random(seed)
    cells: dict = defaultdict(list)
    for c in sorted(cands, key=lambda c: c["site_id"]):
        cells[(c["core_set"], c["genre"])].append(c)
    used_domains: set[str] = set()
    out = []
    for core_set in CORE_SETS:
        order = list(genres)
        rng.shuffle(order)
        base, extra = divmod(n_per_set, len(order))
        for i, genre in enumerate(order):
            quota = base + (1 if i < extra else 0)
            pool = [c for c in cells[(core_set, genre)] if c["domain"] not in used_domains]
            picked: list[dict] = []
            n_uniform = quota // 2
            while len(picked) < quota and pool:
                if len(picked) < n_uniform:
                    choice = rng.choice(pool)
                else:
                    have = {p["record_language"] for p in picked}
                    langs = sorted({c["record_language"] for c in pool} - have)
                    if langs:
                        lang = rng.choice(langs)
                        choice = rng.choice([c for c in pool if c["record_language"] == lang])
                    else:
                        choice = rng.choice(pool)
                picked.append(choice)
                used_domains.add(choice["domain"])
                pool = [c for c in pool if c["domain"] not in used_domains]
            out.extend(picked)
    return out


def build_prompt(site: dict) -> str:
    return USER_PROMPT.format(title=site["title"], description=site["description"], content=site["content"])


def validate(raw: str, domain: str) -> tuple[dict | None, str | None]:
    """(parsed answer, None) or (None, reason)."""
    match = re.search(r"\{.*\}", raw or "", flags=re.DOTALL)
    if not match:
        return None, "no JSON object"
    try:
        obj = json.loads(match.group(0))
    except ValueError:
        return None, "JSON does not parse"
    if not isinstance(obj, dict):
        return None, "JSON is not an object"
    if obj.get("usable") is False:
        return None, UNUSABLE
    lang = obj.get("language")
    lang = lang.strip().lower() if isinstance(lang, str) else ""
    if not _LANG.match(lang):
        return None, "language is not an ISO 639 code"
    out = {"language": lang}
    label = domain.split(".")[0] if domain else ""
    for key in ("query", "query_en"):
        val = obj.get(key)
        if not isinstance(val, str) or not val.strip():
            return None, f"{key} is empty"
        val = " ".join(val.split())
        if len(val) > MAX_CHARS or len(val.split()) > MAX_WORDS:
            return None, f"{key} is too long"
        if _URLISH.search(val):
            return None, f"{key} contains a URL or domain"
        if _SELF_REF.search(val):
            return None, f"{key} refers to the site itself"
        sq = squash(val)
        if (len(label) >= 4 and squash(label) in sq) or (domain and squash(domain) in sq):
            return None, f"{key} names the site or brand ({label})"
        out[key] = val
    return out, None


def generate(client, model: str, site: dict) -> tuple[dict | None, list[dict]]:
    """(answer or None, attempts log). Retry once with the reason."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_prompt(site)},
    ]
    attempts = []
    for _ in range(ATTEMPTS):
        raw = ""
        try:
            completion = client.chat.completions.create(
                model=model, temperature=0, max_tokens=400,
                response_format={"type": "json_object"}, messages=messages,
            )
            raw = completion.choices[0].message.content or ""
            answer, reason = validate(raw, site["domain"])
        except Exception as exc:  # noqa: BLE001 - any API failure counts as a failed attempt
            answer, reason = None, f"api error: {type(exc).__name__}"
        attempts.append({"raw": raw[:1000], "reason": reason})
        if answer or reason == UNUSABLE:
            return answer, attempts
        messages = messages[:2] + [
            {"role": "assistant", "content": raw or "(no answer)"},
            {"role": "user", "content": RETRY_PROMPT.format(reason=reason)},
        ]
    return None, attempts


def run(sites, client, model, workers=MAX_WORKERS):
    """(query rows, failure rows) in draw order."""
    with ThreadPoolExecutor(max_workers=min(workers, MAX_WORKERS)) as pool:
        results = list(pool.map(lambda s: generate(client, model, s), sites))
    rows, failures = [], []
    for i, (site, (answer, attempts)) in enumerate(zip(sites, results, strict=True), 1):
        if answer is None:
            kind = "unusable_site" if attempts[-1]["reason"] == UNUSABLE else "failed"
            failures.append({"site_id": site["site_id"], "domain": site["domain"], "kind": kind,
                             "attempts": attempts})
            continue
        rows.append({
            "query_id": f"gen-{i:04d}",
            "text": answer["query"],
            "source": "generated",
            "language": answer["language"],
            "source_site_id": site["site_id"],
            "text_en": answer["query_en"],
            "source_domain": site["domain"],
            "source_genre": site["genre"],
            "source_core_set": site["core_set"],
            "source_core_reasons": site["core_reasons"],
            "source_record_language": site["record_language"],
            "retried": len(attempts) > 1,
        })
    return rows, failures


def main(argv=None, client=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--shards", default="datasets/part/llm_annotated_core/shard_*/search_actions.jsonl")
    parser.add_argument("--out", default="datasets/part/bench/queries_generated.jsonl")
    parser.add_argument("--ids-out", default="data/bench_generated_source_site_ids.txt")
    parser.add_argument("--meta-out", default=None, help="default: <out>.meta.json")
    parser.add_argument("--failures-out", default=None, help="default: <out>.failures.jsonl")
    parser.add_argument("--n-per-set", type=int, default=150)
    parser.add_argument("--seed", type=int, default=20261210)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--env-file", default=".env")
    parser.add_argument("--workers", type=int, default=MAX_WORKERS)
    parser.add_argument("--draw-only", action="store_true", help="write the site-id list, no LLM calls")
    args = parser.parse_args(argv)

    from sara.common import GENRE_ALIASES

    genres = load_genres()
    gset = set(genres)
    cands, n_records = [], 0
    for path in sorted(glob.glob(args.shards)):
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    n_records += 1
                    c = candidate(json.loads(line), gset, GENRE_ALIASES)
                    if c:
                        cands.append(c)
    sites = draw(cands, genres, args.n_per_set, args.seed)
    command = (
        f"uv run python scripts/bench_generated_queries.py --shards '{args.shards}' --out {args.out}"
        f" --ids-out {args.ids_out} --n-per-set {args.n_per_set} --seed {args.seed} --model {args.model}"
    )
    with open(args.ids_out, "w", encoding="utf-8") as f:
        f.write("# Source sites of generated benchmark queries (frozen draw; order = query order gen-0001...).\n")
        f.write(f"# Made by: {command}\n")
        f.write("# Format: site_id<TAB>core_set<TAB>genre<TAB>record_language\n")
        for s in sites:
            f.write(f"{s['site_id']}\t{s['core_set']}\t{s['genre']}\t{s['record_language']}\n")
    print(f"records {n_records}; eligible {len(cands)}; drawn {len(sites)} -> {args.ids_out}")
    if args.draw_only:
        return 0

    if client is None:
        from openai import OpenAI

        load_env_file(args.env_file)
        api_key, base_url = resolve_endpoint(ENDPOINT)
        if not api_key:
            print("no API key for endpoint innkube", file=sys.stderr)
            return 1
        client = OpenAI(api_key=api_key, base_url=base_url)
    rows, failures = run(sites, client, args.model, args.workers)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    with open(args.failures_out or args.out + ".failures.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in failures)
    eligible = Counter(c["core_set"] for c in cands)
    meta = {
        "command": command,
        "seed": args.seed,
        "n_per_set": args.n_per_set,
        "model": args.model,
        "endpoint": ENDPOINT,
        "temperature": 0,
        "prompt_sha256": PROMPT_SHA256,
        "content_chars": CONTENT_CHARS,
        "min_content_chars": MIN_CONTENT_CHARS,
        "counts": {
            "records": n_records,
            "eligible": len(cands),
            "eligible_by_core_set": dict(eligible),
            "drawn": len(sites),
            "ok": len(rows),
            "retried_ok": sum(r["retried"] for r in rows),
            "unusable_site": sum(f["kind"] == "unusable_site" for f in failures),
            "failed": sum(f["kind"] == "failed" for f in failures),
        },
    }
    with open(args.meta_out or args.out + ".meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print(json.dumps(meta["counts"]))
    print(f"{len(rows)} generated queries -> {args.out}; {len(failures)} without query (failed or unusable site)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
