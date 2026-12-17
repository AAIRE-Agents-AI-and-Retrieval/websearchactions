"""R4 coverage by site genre: per genre, scored sites and mean share of site results
missing from Brave ``q site:domain`` (site mean over its scored queries).

Usage: uv run python scripts/r4_by_genre.py datasets/part/coverage/r4_core_random_idf_pairs.jsonl \
    datasets/part/coverage/r4_core_random_llm_pairs.jsonl > results/site_vs_web_coverage_core_by_genre.txt
"""

import collections
import glob
import json
import sys

ANNOTATED = "datasets/part/llm_annotated_core/shard_*/search_actions.jsonl"


def genres_for(site_ids: set) -> dict:
    out = {}
    for path in sorted(glob.glob(ANNOTATED)):
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                rec = json.loads(line)
                if rec["site_id"] in site_ids:
                    out[rec["site_id"]] = (rec.get("llm_annotation") or {}).get("website_genre", "(none)")
    return out


def main(paths: list) -> None:
    rows = {p: [json.loads(line) for line in open(p, encoding="utf-8")] for p in paths}
    ids = {r["site_id"] for rs in rows.values() for r in rs}
    genre = genres_for(ids)
    for path, rs in rows.items():
        per_site = collections.defaultdict(list)
        all_sites = collections.Counter()
        seen = set()
        for r in rs:
            if r["site_id"] not in seen:
                seen.add(r["site_id"])
                all_sites[genre.get(r["site_id"], "(none)")] += 1
            if r.get("recall_site_op") is not None:
                per_site[r["site_id"]].append(1 - r["recall_site_op"])
        by_genre = collections.defaultdict(list)
        for sid, vals in per_site.items():
            by_genre[genre.get(sid, "(none)")].append(sum(vals) / len(vals))
        print(f"== {path}")
        print(f"{'genre':42s} {'sites':>5s} {'scored':>6s} {'missing_site_op':>15s}")
        for g, n in all_sites.most_common():
            v = by_genre.get(g, [])
            mean = f"{sum(v) / len(v):.3f}" if v else "-"
            print(f"{g[:42]:42s} {n:5d} {len(v):6d} {mean:>15s}")


if __name__ == "__main__":
    main(sys.argv[1:])
