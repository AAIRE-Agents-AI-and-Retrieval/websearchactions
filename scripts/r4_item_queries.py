"""R4 query rule 2: site search queries from the LLM annotation (`items`, fallback `topics`).

Reads a frozen site-ids file (``site_id[<TAB>queries]`` lines; only the site IDs and their
order are used) and the annotated shards ``<annotation-dir>/shard_*/search_actions.jsonl``
(records with ``site_id`` and ``llm_annotation``). Writes a new frozen file with the same
site IDs in the same order and two queries per site, with the header ``# query_rule: items``
that ``wsa coverage --site-ids`` reads as the rule label (rule names ``items_1``, ``items_2``).

Rule: candidates are the ``items`` entries in annotation order, then the ``topics`` entries
(fallback). A candidate is usable if, after stripping punctuation and whitespace at both ends,
it has 1-6 words and is not a generic word (``GENERIC``). Duplicates (case-insensitive) are
skipped. Query 1 = first usable candidate, query 2 = second. The text is kept as written (site
language, no case change). No LLM calls, no network. Sites with no annotation record are
written as ``# missing <site_id>``, sites with no usable candidate as ``# no usable query <site_id>``; sites with 1 usable candidate get one query (and are
ineligible for ``wsa coverage``, which needs 2).

    uv run python scripts/r4_item_queries.py \\
        --site-ids data/r4_site_ids_core_random.txt \\
        --annotation-dir datasets/part/llm_annotated_core \\
        --output data/r4_site_ids_core_random_items.txt
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import string
import sys

from wsa.coverage import read_site_ids

MAX_WORDS = 6
N_QUERIES = 2
GENERIC = frozenset({
    "products", "product", "services", "service", "home", "homepage", "about", "about us",
    "contact", "contact us", "news", "blog", "shop", "store", "items", "information", "info",
    "general", "other", "others", "misc", "miscellaneous", "website", "websites", "business",
    "company", "search", "menu", "login", "more", "various", "content", "offers", "solutions",
})
_STRIP = string.punctuation + string.whitespace + "–—‘’“”•«»…"


def clean_candidate(text) -> str | None:
    """Stripped text if usable as a query, else None."""
    if not isinstance(text, str):
        return None
    text = " ".join(text.split()).strip(_STRIP)
    if text.count("(") > text.count(")"):
        text += ")"  # keep a closing bracket the end-strip removed: "tofu (deep-fried)"
    if not text or len(text.split()) > MAX_WORDS or text.lower() in GENERIC:
        return None
    return text


def item_queries(annotation: dict, n: int = N_QUERIES) -> list[str]:
    """Up to ``n`` queries: usable ``items`` entries first, then ``topics``."""
    queries: list[str] = []
    seen: set[str] = set()
    for field in ("items", "topics"):
        values = annotation.get(field)
        for value in values if isinstance(values, list) else []:
            text = clean_candidate(value)
            if text and text.lower() not in seen:
                seen.add(text.lower())
                queries.append(text)
                if len(queries) == n:
                    return queries
    return queries


def load_annotations(annotation_dir: str) -> dict[str, dict]:
    """site_id -> llm_annotation over all shards (first record wins)."""
    out: dict[str, dict] = {}
    for path in sorted(glob.glob(os.path.join(annotation_dir, "shard_*", "search_actions.jsonl"))):
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                try:
                    rec = json.loads(line)
                except ValueError:
                    continue  # a shard may be mid-write
                ann = rec.get("llm_annotation")
                site_id = str(rec.get("site_id"))
                if isinstance(ann, dict) and site_id not in out:
                    out[site_id] = ann
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--site-ids", default="data/r4_site_ids_core_random.txt")
    parser.add_argument("--annotation-dir", default="datasets/part/llm_annotated_core")
    parser.add_argument("--output", default="data/r4_site_ids_core_random_items.txt")
    args = parser.parse_args(argv)

    site_ids = [sid for sid, _ in read_site_ids(args.site_ids)]
    annotations = load_annotations(args.annotation_dir)
    counts = {"sites": len(site_ids), "two": 0, "one": 0, "zero": 0, "missing": 0}
    lines = []
    for sid in site_ids:
        ann = annotations.get(sid)
        if ann is None:
            counts["missing"] += 1
            lines.append(f"# missing {sid}")
            continue
        queries = item_queries(ann)
        if not queries:
            counts["zero"] += 1
            lines.append(f"# no usable query {sid}")
            continue
        counts["two" if len(queries) == 2 else "one"] += 1
        lines.append("\t".join([sid, *queries]))

    header = [
        "# R4 coverage sample, query rule 2 (items): site search queries from the LLM annotation.",
        f"# Made by: uv run python scripts/r4_item_queries.py --site-ids {args.site_ids}"
        f" --annotation-dir {args.annotation_dir} --output {args.output}",
        "# query_rule: items",
        "# Rule: query 1 = first usable `items` entry, query 2 = second (fallback: `topics` entries);",
        f"#   usable = 1-{MAX_WORDS} words after stripping end punctuation, not a generic word; text as written.",
        "# Same site IDs and order as the source file; `# missing <site_id>` = not annotated at generation time.",
        "# Format: site_id<TAB>query 1<TAB>query 2.",
        "# Use: wsa coverage --site-ids " + args.output + " --input-dir datasets/part/fetched_sites_core",
        f"# Counts: sites {counts['sites']}; 2 queries {counts['two']}; 1 query {counts['one']};"
        f" 0 queries {counts['zero']}; missing {counts['missing']}.",
    ]
    with open(args.output, "w", encoding="utf-8") as handle:
        handle.write("\n".join(header + lines) + "\n")
    print(
        f"sites {counts['sites']}; with 2 queries {counts['two']}; with 1 {counts['one']}; "
        f"with 0 {counts['zero']}; missing (no annotation) {counts['missing']}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
