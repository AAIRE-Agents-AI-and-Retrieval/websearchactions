"""Stage-1 crawl outcome per core set (random / popular), in % of sites.

Reads datasets/part/fetched_sites_core/shard_*/search_actions.jsonl. A site in both sets counts
in both. Usage (repo root):
    uv run python scripts/stage1_funnel.py > results/stage1_funnel.md
"""

import collections
import glob
import json

counts = {s: collections.Counter() for s in ("random", "popular")}
for path in sorted(glob.glob("datasets/part/fetched_sites_core/shard_*/search_actions.jsonl")):
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            key = (r["fetch_status"], r["website_fetch_status"], r["url_template_fetch_status"])
            for reason in r["core_reasons"]:
                s = "random" if reason == "random" else "popular"
                counts[s][key] += 1

print("# Stage-1 outcome per core set\n")
for s, c in counts.items():
    n = sum(c.values())
    print(f"## {s} (n = {n})\n")
    print("| fetch_status | website | search URL | sites | % |")
    print("|---|---|---|---|---|")
    for (f, w, u), k in c.most_common():
        print(f"| {f} | {w} | {u} | {k} | {100 * k / n:.1f} |")
    print()


def group(key: tuple) -> str:
    """Paper table rows (paper/sections/dataset_analysis.tex, tab:funnel)."""
    f, w, u = key
    if f == "ok":
        return "Endpoint works"
    if w == "robots_unavailable":
        return "robots.txt unreachable (skipped)"
    if w == "robots_disallowed":
        return "robots.txt disallows homepage"
    if w != "ok":
        return "Homepage fails"
    if u == "robots_disallowed":
        return "robots.txt disallows search URL"
    return "Search URL fails"


print("## Paper table (tab:funnel)\n")
print("| Outcome | random % | popular % |")
print("|---|---|---|")
rows = collections.defaultdict(dict)
for s, c in counts.items():
    n = sum(c.values())
    g = collections.Counter()
    for k, v in c.items():
        g[group(k)] += v
    for name, v in g.items():
        rows[name][s] = 100 * v / n
for name, v in rows.items():
    print(f"| {name} | {v.get('random', 0):.1f} | {v.get('popular', 0):.1f} |")
