#!/usr/bin/env python3
"""Select the validated core of sites.

The core is the union of:
  * popular: sites whose registrable domain is in the Tranco top-1M list, at most --cap sites
    per domain (highest ``record_count`` first, ties by ``site_id``);
  * random: a uniform random sample of --sample-size sites over all sites (fixed --seed),
    drawn independently of the popular set, so it estimates rates for the full registry.

Each output line is the input site record plus ``core_reasons`` (list of "popular"/"random")
and ``tranco_rank`` (int or null). Output is sorted by ``site_id``.

Usage:
    uv run python scripts/select_core_sites.py --sites datasets/part/sites/sites.jsonl \
        --tranco datasets/tranco/top-1m.csv.zip --out datasets/part/core/sites.jsonl
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import random
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Tuple


def load_tranco(path: Path) -> Dict[str, int]:
    """Map domain -> rank from a Tranco CSV (``rank,domain``), plain or zipped."""
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as zf:
            name = zf.namelist()[0]
            text = zf.read(name).decode("utf-8")
    else:
        text = path.read_text(encoding="utf-8")
    ranks: Dict[str, int] = {}
    for row in csv.reader(io.StringIO(text)):
        if len(row) >= 2:
            ranks.setdefault(row[1].strip().lower(), int(row[0]))
    return ranks


def select_popular(rows: Iterable[Tuple[str, str, int]], ranks: Dict[str, int], cap: int) -> set:
    """rows: (site_id, registrable_domain, record_count). Return site_ids kept."""
    per_domain: Dict[str, List[Tuple[int, str]]] = defaultdict(list)
    for site_id, domain, count in rows:
        if domain in ranks:
            per_domain[domain].append((-count, site_id))
    keep = set()
    for items in per_domain.values():
        items.sort()
        keep.update(site_id for _, site_id in items[:cap])
    return keep


def select_random(site_ids: List[str], sample_size: int, seed: int) -> set:
    ordered = sorted(site_ids)
    if sample_size >= len(ordered):
        return set(ordered)
    return set(random.Random(seed).sample(ordered, sample_size))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sites", type=Path, required=True)
    ap.add_argument("--tranco", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cap", type=int, default=3)
    ap.add_argument("--sample-size", type=int, default=50_000)
    ap.add_argument("--seed", type=int, default=20261209)
    args = ap.parse_args()

    ranks = load_tranco(args.tranco)
    keys: List[Tuple[str, str, int]] = []
    with args.sites.open(encoding="utf-8") as fh:
        for line in fh:
            rec = json.loads(line)
            keys.append((rec["site_id"], rec["registrable_domain"], int(rec.get("record_count") or 0)))

    popular = select_popular(keys, ranks, args.cap)
    sampled = select_random([k[0] for k in keys], args.sample_size, args.seed)
    core = popular | sampled

    args.out.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    tmp = args.out.with_suffix(".jsonl.tmp")
    with args.sites.open(encoding="utf-8") as fh, tmp.open("w", encoding="utf-8") as out:
        for line in fh:
            rec = json.loads(line)
            sid = rec["site_id"]
            if sid not in core:
                continue
            rec["core_reasons"] = [r for r, s in (("popular", popular), ("random", sampled)) if sid in s]
            rec["tranco_rank"] = ranks.get(rec["registrable_domain"])
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            written += 1
    tmp.replace(args.out)

    summary = {
        "input_sites": len(keys),
        "tranco_entries": len(ranks),
        "cap_per_domain": args.cap,
        "popular_sites": len(popular),
        "random_sites": len(sampled),
        "overlap": len(popular & sampled),
        "core_sites": written,
        "seed": args.seed,
    }
    args.out.with_name("summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
