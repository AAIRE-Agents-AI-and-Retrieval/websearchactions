"""R4 query rule ``llm_site_lang``: an LLM writes 2 site-search queries per site, in the site language.

For each site of a site-ids file (only IDs and order are used) the script reads the site's record
from the fetched-sites dir (``wsa fetch-sites`` output; read only): homepage title, meta
description, main text truncated to 3000 characters, and the language fields. It asks the model
(default ``gemma4-31b-it`` on the ``innkube`` endpoint, temperature 0, JSON output) for exactly 2
short queries (1-5 words) that a visitor would type into the site's own search box, in the main
language of the site's content, about things the site offers; no brand or site name, no
navigation words. Output is validated (2 non-empty distinct queries, <= 5 words each); on failure
one retry, then ``# no usable query <site_id>``. Sites without homepage text are written as
``# no content <site_id>`` (no call). The header records the model and the SHA-256 of the prompts.
At most 4 parallel calls (the cluster is shared). Innkube is free: no ledger row.

    uv run python scripts/r4_llm_queries.py \\
        --site-ids data/r4_site_ids_core_random.txt \\
        --input-dir datasets/part/fetched_sites_core \\
        --output data/r4_site_ids_core_random_llm.txt
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor

from wsa.coverage import iter_fetched_records, read_site_ids
from wsa.endpoints import resolve_endpoint
from wsa.env import load_env_file

DEFAULT_MODEL = "gemma4-31b-it"
ENDPOINT = "innkube"
MAX_WORKERS = 4
MAX_WORDS = 5
CONTENT_CHARS = 3000
ATTEMPTS = 2

SYSTEM_PROMPT = (
    "You write realistic search queries for the search box of a website. "
    "Answer with one JSON object only."
)
USER_PROMPT = """Below is the homepage of a website (title, meta description, language fields, start of the main text).

Write exactly 2 short search queries (1 to 5 words each) that a visitor would type into THIS website's own search box, about things the site offers (products, topics, services, content).
Rules:
- Write the queries in the main language of the site's content (the language of the main text), not in English unless the content is English.
- Do not use the brand name, the site name or the domain.
- Do not use navigation or generic words such as contact, login, home, about, news.
- The two queries must be different from each other.

Return JSON: {{"queries": ["query 1", "query 2"]}}

Website:
title: {title}
description: {description}
language: {language}
in_language: {in_language}
main text:
{content}
"""
PROMPT_SHA256 = hashlib.sha256((SYSTEM_PROMPT + "\n" + USER_PROMPT).encode("utf-8")).hexdigest()


def _text(value) -> str:
    return "" if value in (None, "None") else " ".join(str(value).split())


def build_prompt(record: dict) -> str | None:
    """User prompt for a record, or None if it has no homepage text."""
    title = _text(record.get("website_title"))
    description = _text(record.get("website_description"))
    content = _text(record.get("website_main_content"))[:CONTENT_CHARS]
    if not (title or description or content):
        return None
    return USER_PROMPT.format(
        title=title,
        description=description,
        language=_text(record.get("language")),
        in_language=_text(record.get("in_language")),
        content=content,
    )


def parse_queries(raw: str) -> list[str] | None:
    """Two valid queries from the model output, else None."""
    match = re.search(r"\{.*\}", raw or "", flags=re.DOTALL)
    if not match:
        return None
    try:
        queries = json.loads(match.group(0)).get("queries")
    except (ValueError, AttributeError):
        return None
    if not isinstance(queries, list) or len(queries) != 2:
        return None
    cleaned = []
    for query in queries:
        if not isinstance(query, str):
            return None
        query = " ".join(query.replace("\t", " ").replace("#", " ").split())
        if not query or len(query.split()) > MAX_WORDS:
            return None
        cleaned.append(query)
    if cleaned[0].lower() == cleaned[1].lower():
        return None
    return cleaned


def generate_queries(client, model: str, prompt: str) -> list[str] | None:
    """Call the model (retry once on an invalid answer or an API error)."""
    for _ in range(ATTEMPTS):
        try:
            completion = client.chat.completions.create(
                model=model,
                temperature=0,
                max_tokens=400,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
            )
            queries = parse_queries(completion.choices[0].message.content or "")
        except Exception:  # noqa: BLE001 - any API failure counts as a failed attempt
            queries = None
        if queries:
            return queries
    return None


def run(site_ids, records_by_id, client, model, workers=MAX_WORKERS):
    """(lines in site order, counts)."""
    counts = {"sites": len(site_ids), "ok": 0, "no_usable": 0, "no_content": 0, "no_record": 0}
    prompts = {}
    for sid in site_ids:
        record = records_by_id.get(sid)
        prompts[sid] = build_prompt(record) if record is not None else None
    todo = [sid for sid in site_ids if prompts[sid]]
    with ThreadPoolExecutor(max_workers=min(workers, MAX_WORKERS)) as pool:
        outs = pool.map(lambda s: generate_queries(client, model, prompts[s]), todo)
        results = dict(zip(todo, outs, strict=True))
    lines = []
    for sid in site_ids:
        if sid not in records_by_id:
            counts["no_record"] += 1
            lines.append(f"# no record {sid}")
        elif not prompts[sid]:
            counts["no_content"] += 1
            lines.append(f"# no content {sid}")
        elif results[sid]:
            counts["ok"] += 1
            lines.append("\t".join([sid, *results[sid]]))
        else:
            counts["no_usable"] += 1
            lines.append(f"# no usable query {sid}")
    return lines, counts


def main(argv=None, client=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--site-ids", default="data/r4_site_ids_core_random.txt")
    parser.add_argument("--input-dir", default="datasets/part/fetched_sites_core")
    parser.add_argument("--output", default="data/r4_site_ids_core_random_llm.txt")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--env-file", default=".env")
    parser.add_argument("--workers", type=int, default=MAX_WORKERS)
    args = parser.parse_args(argv)

    site_ids = [sid for sid, _ in read_site_ids(args.site_ids)]
    wanted = set(site_ids)
    records = {}
    for rec in iter_fetched_records(args.input_dir):
        sid = str(rec.get("site_id"))
        if sid in wanted and sid not in records:
            records[sid] = rec
    if client is None:
        from openai import OpenAI

        load_env_file(args.env_file)
        api_key, base_url = resolve_endpoint(ENDPOINT)
        if not api_key:
            print("no API key for endpoint innkube", file=sys.stderr)
            return 1
        client = OpenAI(api_key=api_key, base_url=base_url)
    lines, counts = run(site_ids, records, client, args.model, args.workers)

    header = [
        "# R4 coverage sample, query rule 3 (llm_site_lang): LLM-written site search queries in the site language.",
        f"# Made by: uv run python scripts/r4_llm_queries.py --site-ids {args.site_ids}"
        f" --input-dir {args.input_dir} --output {args.output}",
        "# query_rule: llm_site_lang",
        f"# Model: {args.model} on endpoint {ENDPOINT}, temperature 0, JSON output; prompt sha256: {PROMPT_SHA256}",
        f"# Input per site: homepage title, meta description, main text (first {CONTENT_CHARS} chars), language fields.",
        f"# Rule: exactly 2 distinct queries of 1-{MAX_WORDS} words, in the site's content language, no brand/navigation"
        " words; 1 retry, then `# no usable query <id>`.",
        "# Same site IDs and order as the source file. Format: site_id<TAB>query 1<TAB>query 2.",
        "# Use: wsa coverage --site-ids " + args.output + " --input-dir " + args.input_dir,
        f"# Counts: sites {counts['sites']}; 2 queries {counts['ok']}; no usable query {counts['no_usable']};"
        f" no content {counts['no_content']}; no record {counts['no_record']}.",
    ]
    with open(args.output, "w", encoding="utf-8") as handle:
        handle.write("\n".join(header + lines) + "\n")
    print(
        f"sites {counts['sites']}; with 2 queries {counts['ok']}; no usable query {counts['no_usable']}; "
        f"no content {counts['no_content']}; no record {counts['no_record']}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
