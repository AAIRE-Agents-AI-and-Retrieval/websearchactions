"""Genre shares of the validated core, all and per core set (random vs popular).

The validated core holds the sites with a working endpoint (fetch_status ok) and a complete
annotation; a site whose annotation has no description is left out.

Usage: uv run python scripts/genre_shares.py > results/genre_shares_core.txt
"""

import collections
import glob
import json

ANNOTATED = "datasets/part/llm_annotated_core/shard_*/search_actions.jsonl"


def main() -> None:
    per_set = {"random": collections.Counter(), "popular": collections.Counter()}
    total = collections.Counter()
    ok_sites = missing = errors = no_desc = 0
    for path in sorted(glob.glob(ANNOTATED)):
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                rec = json.loads(line)
                if rec.get("fetch_status") != "ok":
                    continue
                ok_sites += 1
                if rec.get("llm_annotation_error"):
                    errors += 1
                ann = rec.get("llm_annotation")
                if not ann:
                    missing += 1
                    continue
                if not (ann.get("description") or "").strip():
                    no_desc += 1
                    continue
                genre = ann.get("website_genre") or "(none)"
                total[genre] += 1
                for reason in rec.get("core_reasons") or []:
                    per_set[reason][genre] += 1
    n_random = sum(per_set["random"].values())
    n_popular = sum(per_set["popular"].values())
    print("ok sites", ok_sites, "null", missing, "err", errors, "no description", no_desc, "genres", len(total))
    print("validated core", sum(total.values()))
    print("annotated random", n_random, "popular", n_popular)
    print(f"{'genre':42s} {'all':>7s} {'rand%':>6s} {'pop%':>6s}")
    for genre, count in total.most_common():
        rand = 100 * per_set["random"][genre] / n_random
        pop = 100 * per_set["popular"][genre] / n_popular
        print(f"{genre[:42]:42s} {count:7d} {rand:6.1f} {pop:6.1f}")


if __name__ == "__main__":
    main()
