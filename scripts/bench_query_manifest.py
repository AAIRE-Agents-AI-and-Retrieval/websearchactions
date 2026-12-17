"""Merge real and generated benchmark queries into ``queries.jsonl`` and write the manifest.

Reads ``queries_real.jsonl`` and ``queries_generated.jsonl`` (and their ``.meta.json`` files,
written by ``scripts/bench_real_queries.py`` and ``scripts/bench_generated_queries.py``), writes
real queries first, then generated ones, and a manifest with counts by source, subsource,
language, genre and core set, plus the input metas (seeds, commands, model, prompt sha256,
raw-file hashes) and the licence notes. Offline.

    uv run python scripts/bench_query_manifest.py \\
        --real datasets/part/bench/queries_real.jsonl \\
        --generated datasets/part/bench/queries_generated.jsonl \\
        --out datasets/part/bench/queries.jsonl --manifest datasets/part/bench/queries_manifest.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import Counter

LICENCES = {
    "fedweb2014": "TREC 2014 FedWeb test topics (query terms), trec.nist.gov; the data page states no licence or "
                  "access terms (open download, no agreement). Redistribution terms unclear: cite, do not re-host "
                  "without checking with NIST.",
    "orcas_i_gold": "ORCAS-I gold set (Alexander, Kusa, de Vries, SIGIR 2022), CC BY 4.0 on TU Wien research data; "
                    "the queries come from ORCAS (Microsoft), whose terms say non-commercial research only, no licence "
                    "granted.",
    "generated": "Written by the LLM from homepage text of core sites; our own data.",
}


def _counts(rows, key):
    return dict(Counter(str(r.get(key)) for r in rows).most_common())


def _meta(path):
    p = path + ".meta.json"
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def _read(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--real", default="datasets/part/bench/queries_real.jsonl")
    parser.add_argument("--generated", default="datasets/part/bench/queries_generated.jsonl")
    parser.add_argument("--out", default="datasets/part/bench/queries.jsonl")
    parser.add_argument("--manifest", default="datasets/part/bench/queries_manifest.json")
    args = parser.parse_args(argv)

    real, gen = _read(args.real), _read(args.generated)
    rows = real + gen
    ids = [r["query_id"] for r in rows]
    if len(set(ids)) != len(ids):
        print("duplicate query_id", file=sys.stderr)
        return 1
    with open(args.out, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    with open(args.out, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()
    manifest = {
        "file": args.out,
        "sha256": sha,
        "n_queries": len(rows),
        "text_field": "text is the query in its own language (real: English; generated: the site's content "
                      "language). Generated rows also carry text_en, an English version, for a cross-lingual check.",
        "counts": {
            "by_source": _counts(rows, "source"),
            "by_language": _counts(rows, "language"),
            "real": {"by_subsource": _counts(real, "subsource"), "by_intent": _counts(real, "intent")},
            "generated": {
                "by_language": _counts(gen, "language"),
                "by_genre": _counts(gen, "source_genre"),
                "by_core_set": _counts(gen, "source_core_set"),
                "by_record_language": _counts(gen, "source_record_language"),
                "text_equals_text_en": sum(r.get("text") == r.get("text_en") for r in gen),
            },
        },
        "inputs": {
            "real": {"path": args.real, "meta": _meta(args.real)},
            "generated": {"path": args.generated, "meta": _meta(args.generated)},
        },
        "licences": LICENCES,
        "command": (f"uv run python scripts/bench_query_manifest.py --real {args.real} --generated {args.generated}"
                    f" --out {args.out} --manifest {args.manifest}"),
    }
    with open(args.manifest, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    print(json.dumps(manifest["counts"], ensure_ascii=False))
    print(f"{len(rows)} queries -> {args.out}; manifest -> {args.manifest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
