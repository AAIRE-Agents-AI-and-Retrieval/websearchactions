"""Real benchmark queries (RQ2): TREC FedWeb 2014 query terms + a seeded sample of ORCAS-I gold queries.

Sources (raw files are untrusted data; run this script with ``python -I``):
- FedWeb 2014: ``queryterms_fedweb2014.txt`` (75 test topics, ``topic_id<TAB>query``), from
  https://trec.nist.gov/data/federated/2014/queryterms_fedweb2014.txt. All topics are kept that
  pass the filter.
- ORCAS-I gold: ``ORCAS-I-gold.tsv`` (1,000 ORCAS queries with a manual intent label by two IR
  experts; ``qid, query, did, url, label_manual, data_split``), CC BY 4.0, from
  https://researchdata.tuwien.ac.at/records/pp7xz-n9a06. A seeded sample of ``--n-orcas`` queries
  is drawn from the filtered pool (``random.Random(seed).sample`` over the pool sorted by qid).

Navigational filter (a query that names one site does not test site selection). A query is dropped if:
1. ORCAS-I only: its manual label is not Factual, Instrumental or Transactional (drops Navigational
   and Abstain = intent unclear to the annotators).
2. It contains a URL or a domain-like token (``http``, ``www``, or ``word.tld``).
3. It contains a site-access word: login, log in, sign in, sign up, website, homepage, official site.
4. ORCAS-I only: the label of the clicked URL's registrable domain (the part before the public
   suffix, >= 4 characters) occurs in the query with spaces and punctuation removed
   (e.g. "vizio tv remote app" -> vizio.com).
5. Duplicate text (case-insensitive) after an earlier kept query.

Writes ``queries_real.jsonl`` (spec schema; extra fields ``subsource``, ``intent``, ``click_domain``),
a frozen ID list (``data/bench_real_query_ids.txt``, IDs only, no query text) and a meta JSON
with counts per filter step for the manifest.

    python -I scripts/bench_real_queries.py \\
        --raw-dir datasets/part/bench/raw --out datasets/part/bench/queries_real.jsonl \\
        --ids-out data/bench_real_query_ids.txt --n-orcas 225 --seed 20261210
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import re
import sys
from collections import Counter
from urllib.parse import urlparse

KEEP_INTENTS = ("Factual", "Instrumental", "Transactional")
_URLISH = re.compile(r"https?:|\bwww\b|\b[a-z0-9-]+\.[a-z]{2,6}\b", re.IGNORECASE)
_ACCESS = re.compile(
    r"\b(login|log in|log-in|sign in|signin|sign up|signup|website|homepage|home page|official site)\b",
    re.IGNORECASE,
)
_NON_ALNUM = re.compile(r"[\W_]+", re.UNICODE)


def squash(text: str) -> str:
    return _NON_ALNUM.sub("", text.lower())


def domain_label(url: str) -> str | None:
    """Registrable-domain label of a URL ('https://shop.vizio.com/x' -> 'vizio')."""
    from wsa.sites import registrable_domain

    host = urlparse(url or "").hostname
    dom = registrable_domain(host) if host else None
    if not dom:
        return None
    return dom.split(".")[0]


def drop_reason(query: str, intent: str | None = None, click_url: str | None = None) -> str | None:
    """The first filter rule that drops the query, or None if it is kept."""
    if intent is not None and intent not in KEEP_INTENTS:
        return f"intent:{intent}"
    if _URLISH.search(query):
        return "url_or_domain"
    if _ACCESS.search(query):
        return "access_word"
    if click_url:
        label = domain_label(click_url)
        if label and len(label) >= 4 and label in squash(query):
            return "names_click_domain"
    return None


def read_fedweb2014(path: str) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t", 1)
            if len(parts) == 2 and parts[1].strip():
                rows.append({"topic_id": parts[0].strip(), "query": " ".join(parts[1].split())})
    return rows


def read_orcas_gold(path: str) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        return [
            {
                "qid": r["qid"],
                "query": " ".join((r["query"] or "").split()),
                "url": r["url"],
                "intent": r["label_manual"],
            }
            for r in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE)
            if (r.get("query") or "").strip()
        ]


def sha256_file(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def build(fedweb_rows, orcas_rows, n_orcas: int, seed: int):
    """(query rows, counts)."""
    counts: dict = {"fedweb2014": Counter(), "orcas_i_gold": Counter()}
    seen: set[str] = set()
    out = []
    for r in fedweb_rows:
        counts["fedweb2014"]["input"] += 1
        reason = drop_reason(r["query"])
        if reason is None and r["query"].lower() in seen:
            reason = "duplicate"
        if reason:
            counts["fedweb2014"][f"drop:{reason}"] += 1
            continue
        seen.add(r["query"].lower())
        counts["fedweb2014"]["kept"] += 1
        out.append(
            {"query_id": f"real-fedweb14-{r['topic_id']}", "text": r["query"], "source": "real",
             "language": "en", "subsource": "fedweb2014"}
        )
    pool = []
    for r in sorted(orcas_rows, key=lambda r: int(r["qid"]) if r["qid"].isdigit() else r["qid"]):
        counts["orcas_i_gold"]["input"] += 1
        reason = drop_reason(r["query"], intent=r["intent"], click_url=r["url"])
        if reason is None and r["query"].lower() in seen:
            reason = "duplicate"
        if reason:
            counts["orcas_i_gold"][f"drop:{reason}"] += 1
            continue
        seen.add(r["query"].lower())
        pool.append(r)
    counts["orcas_i_gold"]["pool"] = len(pool)
    if n_orcas > len(pool):
        raise ValueError(f"--n-orcas {n_orcas} > filtered pool {len(pool)}")
    for r in random.Random(seed).sample(pool, n_orcas):
        host = urlparse(r["url"]).hostname
        out.append(
            {"query_id": f"real-orcas-{r['qid']}", "text": r["query"], "source": "real",
             "language": "en", "subsource": "orcas_i_gold", "intent": r["intent"],
             "click_domain": host}
        )
    counts["orcas_i_gold"]["sampled"] = n_orcas
    return out, {k: dict(v) for k, v in counts.items()}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--raw-dir", default="datasets/part/bench/raw")
    parser.add_argument("--out", default="datasets/part/bench/queries_real.jsonl")
    parser.add_argument("--ids-out", default="data/bench_real_query_ids.txt")
    parser.add_argument("--meta-out", default=None, help="default: <out>.meta.json")
    parser.add_argument("--n-orcas", type=int, default=225)
    parser.add_argument("--seed", type=int, default=20261210)
    args = parser.parse_args(argv)

    fw_path = os.path.join(args.raw_dir, "fedweb2014", "queryterms_fedweb2014.txt")
    oi_path = os.path.join(args.raw_dir, "orcas_i", "ORCAS-I-gold.tsv")
    rows, counts = build(read_fedweb2014(fw_path), read_orcas_gold(oi_path), args.n_orcas, args.seed)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    command = (
        f"python -I scripts/bench_real_queries.py --raw-dir {args.raw_dir} --out {args.out}"
        f" --ids-out {args.ids_out} --n-orcas {args.n_orcas} --seed {args.seed}"
    )
    with open(args.ids_out, "w", encoding="utf-8") as f:
        f.write("# Real benchmark query IDs (frozen; query text stays out of git, see datasets/part/bench/).\n")
        f.write(f"# Made by: {command}\n")
        f.write("".join(r["query_id"] + "\n" for r in rows))
    meta = {
        "command": command,
        "seed": args.seed,
        "n_orcas": args.n_orcas,
        "filter_rules": __doc__.split("Navigational filter")[1].split("Writes")[0].strip(),
        "raw_files": {
            "fedweb2014": {"path": fw_path, "sha256": sha256_file(fw_path),
                           "url": "https://trec.nist.gov/data/federated/2014/queryterms_fedweb2014.txt"},
            "orcas_i_gold": {"path": oi_path, "sha256": sha256_file(oi_path),
                             "url": "https://researchdata.tuwien.ac.at/records/pp7xz-n9a06/files/ORCAS-I-gold.tsv?download=1"},
        },
        "counts": counts,
        "n_queries": len(rows),
    }
    with open(args.meta_out or args.out + ".meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print(json.dumps(counts))
    print(f"{len(rows)} real queries -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
