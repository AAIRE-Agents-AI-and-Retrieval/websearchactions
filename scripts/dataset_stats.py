#!/usr/bin/env python3
"""Compute descriptive statistics over the llm_annotated WebSearchActions JSONL files.

Streams every ``part_*/search_actions.jsonl`` below --input-dir with a small worker pool and
writes ``dataset_stats.json`` and ``dataset_stats.md`` into --out-dir.

Usage:
    uv run python scripts/dataset_stats.py --input-dir <llm_annotated dir> \
        [--sara-bundle bundle.tar.gz] [--out-dir results/] [--workers 8]
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import statistics
import tarfile
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path
from typing import Any, Dict, Iterable, Optional
from urllib.parse import unquote, urlsplit

from wsa.language import normalize_language

TEMPLATE_BUCKET_RULES = [
    ["wordpress_s", "query string contains parameter `s=` (e.g. `/?s={search_term_string}`)"],
    ["search_path_q", "path contains `search` and query string has parameter `q=`"],
    ["path_style", "placeholder `{...}` occurs in the URL path (e.g. `/search/{term}`)"],
    ["other_query_param", "placeholder occurs in the query string, none of the rules above"],
    ["other", "no placeholder in path or query (or template missing/unparseable)"],
]
_PLACEHOLDER = re.compile(r"\{[^{}]*\}")


# ---------------------------------------------------------------- pure helpers


def normalize_host(url: Optional[str]) -> Optional[str]:
    """Lowercased netloc (userinfo dropped) minus a leading ``www.``."""
    if not url or not isinstance(url, str):
        return None
    try:
        netloc = urlsplit(url.strip()).netloc.lower()
    except ValueError:
        return None
    if "@" in netloc:
        netloc = netloc.rsplit("@", 1)[1]
    if netloc.startswith("www."):
        netloc = netloc[4:]
    return netloc or None


def tld_of(host: Optional[str]) -> Optional[str]:
    if not host:
        return None
    host = host.split(":", 1)[0]
    if host.startswith("[") or re.fullmatch(r"[\d.]+", host):
        return "(ip)"
    return host.rsplit(".", 1)[-1] or None


def bucket_template(template: Optional[str]) -> str:
    """Assign a URL template to one regex bucket (see TEMPLATE_BUCKET_RULES, first match wins)."""
    if not template or not isinstance(template, str):
        return "other"
    try:
        parts = urlsplit(unquote(template))
    except ValueError:
        return "other"
    path, query = parts.path, parts.query
    if re.search(r"(^|&)s=", query):
        return "wordpress_s"
    if "search" in path.lower() and re.search(r"(^|&)q=", query):
        return "search_path_q"
    if _PLACEHOLDER.search(path):
        return "path_style"
    if _PLACEHOLDER.search(query):
        return "other_query_param"
    return "other"


def parse_annotation(value: Any):
    """Return (dict_or_None, kind). kind in dict|str_ok|str_bad|none|other."""
    if value is None:
        return None, "none"
    if isinstance(value, dict):
        return value, "dict"
    if isinstance(value, str):
        try:
            parsed = ast.literal_eval(value)
        except (ValueError, SyntaxError, MemoryError, RecursionError):
            return None, "str_bad"
        return (parsed, "str_ok") if isinstance(parsed, dict) else (None, "str_bad")
    return None, "other"


def parse_raw(value: Any) -> str:
    if value is None:
        return "none"
    if not isinstance(value, str):
        return "other"
    try:
        obj = json.loads(value)
    except ValueError:
        return "bad"
    return "ok" if isinstance(obj, dict) else "bad"


def top(counter: Counter, n: int) -> list:
    return [[k, v] for k, v in counter.most_common(n)]


# ---------------------------------------------------------------- worker

COUNTERS = [
    "fetch_ok", "language", "in_language", "language_norm", "tld", "genre", "query_param", "http_methods_kind",
    "template_bucket", "ann_kind", "raw_kind", "topics_n", "n_templates", "flags", "genre_type",
]


def process_file(path: str) -> Dict[str, Any]:
    c = {name: Counter() for name in COUNTERS}
    host_counts: Counter = Counter()
    ids = []
    ok_ids = []
    examples: Dict[str, list] = {}
    n = 0
    bad_lines = 0

    def ex(key: str, rid: Any) -> None:
        lst = examples.setdefault(key, [])
        if len(lst) < 3:
            lst.append(rid)

    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except ValueError:
                bad_lines += 1
                continue
            n += 1
            rid = r.get("id")
            ids.append(rid)
            host = normalize_host(r.get("website_url")) or normalize_host(
                r.get("target_url_template")
            )
            if r.get("website_url") is None:
                c["flags"]["website_url_null"] += 1
                ex("website_url_null", rid)
            host_counts[host or "(none)"] += 1
            c["tld"][tld_of(host) or "(none)"] += 1

            ok = r.get("url_template_fetch_ok")
            c["fetch_ok"][str(ok)] += 1
            if ok is True:
                ok_ids.append(rid)
            elif ok is None:
                ex("fetch_ok_null", rid)
            for key in ("language", "in_language"):
                c[key][r.get(key) if r.get(key) is not None else "(null)"] += 1
            c["language_norm"][normalize_language(r.get("language") or r.get("in_language")) or "(null)"] += 1
            for key, label in (
                ("website_title", "has_title"),
                ("website_description", "has_description"),
                ("website_main_content", "has_main_content"),
                ("website_url_redirected", "website_redirected"),
                ("url_template_test_url_redirected", "test_url_redirected"),
            ):
                if r.get(key):
                    c["flags"][label] += 1

            ann, kind = parse_annotation(r.get("llm_annotation"))
            c["ann_kind"][kind] += 1
            if kind == "str_bad":
                ex("annotation_unparseable", rid)
            if kind == "none":
                c["flags"]["ann_none_with_fetch_ok_true" if ok is True else "ann_none_other"] += 1
                if ok is True:
                    ex("annotation_none_but_fetch_ok", rid)
            if ann is not None and ok is not True:
                c["flags"]["ann_present_but_fetch_not_true"] += 1
                ex("annotation_present_fetch_not_true", rid)
            rk = parse_raw(r.get("llm_annotation_raw"))
            c["raw_kind"][rk] += 1
            if rk == "bad":
                ex("raw_unparseable", rid)
            if ann is not None:
                genre = ann.get("website_genre")
                c["genre_type"][type(genre).__name__] += 1
                if isinstance(genre, str):
                    c["genre"][genre] += 1
                else:
                    ex("genre_not_string", rid)
                topics = ann.get("topics")
                if isinstance(topics, list):
                    c["topics_n"][len(topics)] += 1
                else:
                    c["topics_n"]["(not a list)"] += 1
                    ex("topics_not_list", rid)

            qps = r.get("query_parameters") or []
            for name in set(qps):
                c["query_param"][name] += 1
            if not qps:
                c["flags"]["no_query_parameters"] += 1
            if r.get("query_required") is True:
                c["flags"]["query_required_true"] += 1
            elif r.get("query_required") is None:
                c["flags"]["query_required_null"] += 1
            hm = r.get("http_methods") or []
            c["http_methods_kind"][",".join(sorted(hm)) if hm else "(empty)"] += 1
            tpls = r.get("target_url_templates") or []
            c["n_templates"][min(len(tpls), 5)] += 1
            if len(tpls) > 1:
                ex("multiple_templates", rid)
            tpl = r.get("target_url_template") or (tpls[0] if tpls else None)
            if tpl is None:
                ex("template_missing", rid)
            b = bucket_template(tpl)
            c["template_bucket"][b] += 1
            if b == "other":
                ex("template_bucket_other", rid)
    return {
        "path": path, "n": n, "bad_lines": bad_lines, "counters": c, "hosts": host_counts,
        "ids": ids, "ok_ids": ok_ids, "examples": examples,
    }


# ---------------------------------------------------------------- aggregation


def load_registry(bundle: Path) -> Dict[str, Any]:
    with tarfile.open(bundle, "r:gz") as tf:
        members = tf.getmembers()
        member = next(m for m in members if m.name.endswith("registry.json"))
        reg = json.load(tf.extractfile(member))
        n_entry_files = sum(
            1 for m in members if "/entries/" in "/" + m.name and m.name.endswith(".json")
        )
    entries = reg.get("entries", [])
    field_counts: Counter = Counter()
    for e in entries:
        field_counts.update(e.keys())
    return {
        "meta": {k: v for k, v in reg.items() if k != "entries"},
        "n_entries": len(entries),
        "ids": {e["id"] for e in entries},
        "field_counts": dict(field_counts),
        "n_entry_files": n_entry_files,
    }


def pct(a: int, b: int) -> float:
    return round(100.0 * a / b, 3) if b else 0.0


def files_iter(root: Path) -> Iterable[str]:
    return [str(p) for p in sorted(root.glob("*/search_actions.jsonl"))]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input-dir", required=True, type=Path)
    ap.add_argument("--out-dir", type=Path, default=Path("results"))
    ap.add_argument("--sara-bundle", type=Path, default=None, help="SARA bundle.tar.gz")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    t0 = time.time()
    files = list(files_iter(args.input_dir))
    total = {name: Counter() for name in COUNTERS}
    hosts: Counter = Counter()
    ids: set = set()
    ok_ids: set = set()
    examples: Dict[str, list] = {}
    per_file = []
    bad_lines = 0
    n_records = 0
    dup_id_examples = []
    with Pool(min(args.workers, 8)) as pool:
        for i, res in enumerate(pool.imap_unordered(process_file, files, chunksize=2)):
            per_file.append(res["n"])
            n_records += res["n"]
            bad_lines += res["bad_lines"]
            for name, ctr in res["counters"].items():
                total[name].update(ctr)
            hosts.update(res["hosts"])
            for rid in res["ids"]:
                if rid in ids and len(dup_id_examples) < 5:
                    dup_id_examples.append(rid)
                ids.add(rid)
            ok_ids.update(res["ok_ids"])
            for k, v in res["examples"].items():
                lst = examples.setdefault(k, [])
                lst.extend(v[: 3 - len(lst)])
            if (i + 1) % 200 == 0:
                print(f"{i + 1}/{len(files)} files, {n_records} records", flush=True)

    out: Dict[str, Any] = {"input_dir": str(args.input_dir)}
    out["files"] = {
        "n_files": len(files),
        "records_per_file_min": min(per_file) if per_file else None,
        "records_per_file_median": statistics.median(per_file) if per_file else None,
        "records_per_file_max": max(per_file) if per_file else None,
        "files_with_0_records": sum(1 for x in per_file if x == 0),
        "unparseable_json_lines": bad_lines,
    }
    per_host = Counter(hosts.values())
    out["records"] = {
        "records": n_records,
        "unique_ids": len(ids),
        "records_with_duplicate_id": n_records - len(ids),
        "unique_hosts": len(hosts),
        "hosts_with_more_than_1_record": sum(1 for v in hosts.values() if v > 1),
        "records_on_hosts_with_more_than_1_record": sum(v for v in hosts.values() if v > 1),
        "records_per_host_median": statistics.median(hosts.values()) if hosts else None,
        "records_per_host_max": max(hosts.values()) if hosts else None,
        "hosts_with_1_record": per_host.get(1, 0),
        "hosts_with_2_records": per_host.get(2, 0),
        "hosts_with_3_records": per_host.get(3, 0),
        "hosts_with_4_records": per_host.get(4, 0),
        "hosts_with_5plus_records": sum(v for k, v in per_host.items() if k >= 5),
        "top_hosts": top(hosts, 20),
    }
    f = total["flags"]
    fo = total["fetch_ok"]
    out["funnel"] = {
        "url_template_fetch_ok": dict(fo),
        "website_fetch": {k: f.get(k, 0) for k in (
            "has_title", "has_description", "has_main_content", "website_redirected",
            "test_url_redirected")},
        "llm_annotation_kind": dict(total["ann_kind"]),
        "llm_annotation_raw_kind": dict(total["raw_kind"]),
        "annotation_parseable_as_dict": sum(
            total["ann_kind"].get(k, 0) for k in ("dict", "str_ok")),
        "annotation_none_with_fetch_ok_true": f.get("ann_none_with_fetch_ok_true", 0),
        "annotation_none_with_fetch_ok_not_true": f.get("ann_none_other", 0),
        "annotation_present_but_fetch_not_true": f.get("ann_present_but_fetch_not_true", 0),
    }
    out["language"] = {
        "language_top30": top(total["language"], 30),
        "language_distinct": len(total["language"]),
        "language_null_share_pct": pct(total["language"].get("(null)", 0), n_records),
        "in_language_top30": top(total["in_language"], 30),
        "in_language_distinct": len(total["in_language"]),
        "in_language_null_share_pct": pct(total["in_language"].get("(null)", 0), n_records),
        "language_norm_top30": top(total["language_norm"], 30),
        "language_norm_distinct": len(total["language_norm"]),
        "language_norm_null_share_pct": pct(total["language_norm"].get("(null)", 0), n_records),
    }
    out["tld"] = {"top30": top(total["tld"], 30), "distinct": len(total["tld"])}
    topics = total["topics_n"]
    int_topics = {k: v for k, v in topics.items() if isinstance(k, int)}
    out["annotation"] = {
        "website_genre_top40": top(total["genre"], 40),
        "website_genre_distinct": len(total["genre"]),
        "website_genre_total_nonnull": sum(total["genre"].values()),
        "website_genre_value_types": dict(total["genre_type"]),
        "topics_per_record_histogram": {str(k): v for k, v in sorted(
            topics.items(), key=lambda kv: (isinstance(kv[0], str), kv[0]))},
        "topics_mean": round(
            sum(k * v for k, v in int_topics.items()) / max(1, sum(int_topics.values())), 3),
    }
    out["query"] = {
        "query_parameter_names_top20": top(total["query_param"], 20),
        "query_parameter_names_distinct": len(total["query_param"]),
        "records_without_query_parameters": f.get("no_query_parameters", 0),
        "query_required_true": f.get("query_required_true", 0),
        "query_required_true_pct": pct(f.get("query_required_true", 0), n_records),
        "query_required_null": f.get("query_required_null", 0),
        "http_methods": top(total["http_methods_kind"], 10),
        "http_methods_nonempty_pct": pct(
            n_records - total["http_methods_kind"].get("(empty)", 0), n_records),
        "target_url_templates_count_histogram_5_means_5plus": {
            str(k): v for k, v in sorted(total["n_templates"].items())},
        "records_with_multiple_templates": sum(
            v for k, v in total["n_templates"].items() if k > 1),
    }
    out["template_buckets"] = {
        "rules_first_match_wins": TEMPLATE_BUCKET_RULES,
        "counts": dict(total["template_bucket"]),
        "shares_pct": {k: pct(v, n_records) for k, v in total["template_bucket"].items()},
    }
    if args.sara_bundle:
        reg = load_registry(args.sara_bundle)
        rid = reg.pop("ids")
        in_reg = len(ok_ids & rid)
        all_in = len(ids & rid)
        out["sara"] = {
            **reg,
            "fetch_ok_true_unique_ids": len(ok_ids),
            "fetch_ok_true_ids_in_registry": in_reg,
            "fetch_ok_true_in_registry_pct": pct(in_reg, len(ok_ids)),
            "registry_ids_found_in_llm_annotated": all_in,
            "registry_ids_not_in_llm_annotated": len(rid) - all_in,
            "registry_ids_in_llm_annotated_but_fetch_ok_not_true": all_in - in_reg,
            "fetch_ok_true_ids_not_in_registry_examples": sorted(ok_ids - rid)[:3],
        }
    out["examples"] = examples
    out["duplicate_id_examples"] = dup_id_examples
    out["runtime_seconds"] = round(time.time() - t0, 1)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "dataset_stats.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (args.out_dir / "dataset_stats.md").write_text(render_md(out), encoding="utf-8")
    print(f"done in {out['runtime_seconds']}s")


# ---------------------------------------------------------------- markdown


def table(rows: list, headers: list) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    for r in rows:
        cells = [str(x).replace("|", "\\|").replace("\n", " ") for x in r]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def kv(d: dict) -> str:
    rows = [[k, f"{v:,}" if isinstance(v, int) and not isinstance(v, bool) else v]
            for k, v in d.items() if not isinstance(v, (list, dict))]
    return table(rows, ["key", "value"])


def render_md(o: Dict[str, Any]) -> str:
    n = o["records"]["records"]
    s = ["# Dataset statistics (llm_annotated)\n",
         f"Generated by `scripts/dataset_stats.py`; input `{o['input_dir']}`; "
         f"runtime {o['runtime_seconds']} s. All numbers computed by the script.\n"]
    s.append("## Files and records\n")
    s.append(kv(o["files"]))
    s.append("\n" + kv(o["records"]))
    s.append("\nTop 20 hosts by record count:\n\n"
             + table(o["records"]["top_hosts"], ["host", "records"]))
    fu = o["funnel"]
    s.append("\n## Funnel\n\n`url_template_fetch_ok`:\n\n" + table(
        [[k, f"{v:,}", f"{pct(v, n)}%"] for k, v in fu["url_template_fetch_ok"].items()],
        ["value", "records", "share"]))
    s.append("\nWebsite fetch info (non-empty fields):\n\n" + table(
        [[k, f"{v:,}", f"{pct(v, n)}%"] for k, v in fu["website_fetch"].items()],
        ["field", "records", "share"]))
    s.append("\nAnnotation parse status:\n\n" + table(
        [[f"llm_annotation:{k}", f"{v:,}", f"{pct(v, n)}%"] for k, v in
         fu["llm_annotation_kind"].items()]
        + [[f"llm_annotation_raw:{k}", f"{v:,}", f"{pct(v, n)}%"] for k, v in
           fu["llm_annotation_raw_kind"].items()],
        ["kind", "records", "share"]))
    s.append("\n" + kv({k: v for k, v in fu.items() if k.startswith("annotation_")}))
    lg = o["language"]
    s.append("\n## Language\n\n" + kv(lg))
    s.append("\n`language` top 30:\n\n" + table(lg["language_top30"], ["value", "records"]))
    s.append("\n`in_language` top 30:\n\n" + table(lg["in_language_top30"], ["value", "records"]))
    s.append("\nNormalised (`language`, else `in_language`; `wsa.language`) top 30:\n\n"
             + table(lg.get("language_norm_top30", []), ["code", "records"]))
    s.append(f"\n## TLD (distinct: {o['tld']['distinct']})\n\n"
             + table(o["tld"]["top30"], ["tld", "records"]))
    an = o["annotation"]
    s.append(f"\n## Annotation: website_genre (distinct: {an['website_genre_distinct']:,}, "
             f"non-null: {an['website_genre_total_nonnull']:,})\n\n"
             + table(an["website_genre_top40"], ["genre", "records"]))
    s.append(f"\nTopics per record (histogram; mean {an['topics_mean']}):\n\n"
             + table(list(an["topics_per_record_histogram"].items()), ["n topics", "records"]))
    q = o["query"]
    s.append("\n## Query / action fields\n\nTop query parameter names (records containing them; "
             f"distinct names: {q['query_parameter_names_distinct']:,}):\n\n"
             + table(q["query_parameter_names_top20"], ["name", "records"]))
    s.append("\n" + kv(q))
    s.append("\nhttp_methods values:\n\n" + table(q["http_methods"], ["value", "records"]))
    s.append("\nNumber of target_url_templates per record:\n\n" + table(
        list(q["target_url_templates_count_histogram_5_means_5plus"].items()),
        ["n templates (5 = 5+)", "records"]))
    tb = o["template_buckets"]
    s.append("\n## URL template buckets\n\nRules (first match wins, on the unquoted template):\n\n"
             + table(tb["rules_first_match_wins"], ["bucket", "rule"]) + "\n"
             + table([[k, f"{v:,}", f"{tb['shares_pct'][k]}%"] for k, v in tb["counts"].items()],
                     ["bucket", "records", "share"]))
    if "sara" in o:
        sa = o["sara"]
        s.append("\n## SARA registry\n\n" + kv(sa["meta"]) + "\n" + kv(
            {k: v for k, v in sa.items() if k != "meta"})
            + "\nRegistry entry fields (count of entries having the field):\n\n"
            + table(list(sa["field_counts"].items()), ["field", "entries"])
            + "\nFetch-ok ids not in registry (examples): "
            + ", ".join(sa["fetch_ok_true_ids_not_in_registry_examples"]) + "\n")
    s.append("\n## Notes / anomalies\n\nExample ids per anomaly (up to 3, from script output):\n\n"
             + table([[k, ", ".join(map(str, v))] for k, v in o["examples"].items()],
                     ["anomaly", "example ids"]))
    s.append("\nDuplicate id examples: " + (", ".join(o["duplicate_id_examples"]) or "none") + "\n")
    return "\n".join(s)


if __name__ == "__main__":
    main()
