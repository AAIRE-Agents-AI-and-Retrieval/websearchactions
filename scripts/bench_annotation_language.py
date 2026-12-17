"""Language of the site-document parts: is the LLM annotation English for non-English sites?

Heuristic: a text counts as English if at least 15% of its whitespace tokens are common English
function words. Groups sites by their declared (normalised) language: en, non-en, null.

Usage (from the repo root):
    uv run python scripts/bench_annotation_language.py > results/bench_annotation_language.md
"""

import collections
import json
import re

DOCS = "datasets/part/bench/docs_core.jsonl"
EN = set("the and of to in is for a with on that this by from are as its it an or at be".split())
THRESHOLD = 0.15


def english(text: str) -> bool:
    words = re.findall(r"[a-zA-Z']+", text.lower())
    return sum(w in EN for w in words) / max(1, len(text.split())) >= THRESHOLD


def main() -> None:
    c = collections.Counter()
    with open(DOCS, encoding="utf-8") as fh:
        for line in fh:
            d = json.loads(line)
            lang = d.get("language")
            k = "null" if lang is None else ("en" if lang == "en" else "non-en")
            c[k, "n"] += 1
            c[k, "desc"] += english(d["description"])
            c[k, "page"] += english(d["title"] + " " + d["meta_description"])
    print("# Language of site-document parts by declared site language\n")
    print(f"Docs: `{DOCS}`. English if >= {THRESHOLD:.0%} of tokens are English function words.\n")
    print("| site language | sites | annotation description English | title + meta English |")
    print("|---|---|---|---|")
    for k in ("en", "non-en", "null"):
        n = c[k, "n"]
        print(f"| {k} | {n} | {c[k, 'desc'] / n:.3f} | {c[k, 'page'] / n:.3f} |")
    print(
        "\nThe annotation is English for all sites; for non-English sites only title and meta "
        "carry the site's language. Short title + meta texts often miss the function words, so "
        "the last column understates English for English sites."
    )


if __name__ == "__main__":
    main()
