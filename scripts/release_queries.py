"""Release tool for the benchmark query file (third-party query texts, spec 11).

The 300 real queries come from TREC FedWeb 2014 and ORCAS-I. The public release holds their
IDs only. Users fetch the original files and fill the texts back in.

    python -I scripts/release_queries.py strip --in queries.jsonl --out queries_public.jsonl
    python -I scripts/release_queries.py fetch --raw-dir raw
    python -I scripts/release_queries.py fill --in queries_public.jsonl --raw-dir raw --out queries.jsonl

``strip`` sets ``text`` (and ``text_en``, if present) of every source=real row to null. Other
fields stay: ``intent`` and ``click_domain`` come from the ORCAS-I label and click URL, not from
the query text. Generated rows are not changed. ``fill`` uses the readers and ID rules of
``bench_real_queries.py`` and stops if one real ID does not resolve.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys
import urllib.request

_HERE = os.path.dirname(os.path.abspath(__file__))


def _load_real():
    spec = importlib.util.spec_from_file_location(
        "bench_real_queries", os.path.join(_HERE, "bench_real_queries.py")
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# Pinned raw files (from queries_manifest.json, inputs.real.meta.raw_files): relative path, URL, sha256.
RAW_FILES = {
    "fedweb2014": {
        "path": "fedweb2014/queryterms_fedweb2014.txt",
        "url": "https://trec.nist.gov/data/federated/2014/queryterms_fedweb2014.txt",
        "sha256": "34da3d25aea942c4128f2df528c9c729b0a631c0374197966b44777dad5cd5a1",
    },
    "orcas_i_gold": {
        "path": "orcas_i/ORCAS-I-gold.tsv",
        "url": "https://researchdata.tuwien.ac.at/records/pp7xz-n9a06/files/ORCAS-I-gold.tsv?download=1",
        "sha256": "d796800a88df4c26ab48334bf9131426411c432590ccb48e307bec942ac914a8",
    },
}
TEXT_FIELDS = ("text", "text_en")


class ReleaseError(Exception):
    pass


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _read_jsonl(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _write_jsonl(path: str, rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def strip_rows(rows: list[dict]) -> list[dict]:
    out = []
    for r in rows:
        r = dict(r)
        if r.get("source") == "real":
            for k in TEXT_FIELDS:
                if k in r:
                    r[k] = None
        out.append(r)
    return out


def fetch_raw(raw_dir: str, raw_files: dict = RAW_FILES, opener=urllib.request.urlopen) -> None:
    """Download each raw file that is missing or has a wrong sha256. Verify before the write."""
    for name, spec in raw_files.items():
        dest = os.path.join(raw_dir, spec["path"])
        if os.path.isfile(dest):
            with open(dest, "rb") as f:
                if _sha256_bytes(f.read()) == spec["sha256"]:
                    print(f"{name}: present, sha256 ok, skip download")
                    continue
        with opener(spec["url"]) as resp:
            data = resp.read()
        got = _sha256_bytes(data)
        if got != spec["sha256"]:
            raise ReleaseError(
                f"sha256 mismatch for {name} ({spec['url']}): expected {spec['sha256']}, got {got}"
            )
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        with open(dest, "wb") as f:
            f.write(data)
        print(f"{name}: downloaded, sha256 ok -> {dest}")


def _check_raw(raw_dir: str, raw_files: dict) -> dict:
    paths = {}
    for name, spec in raw_files.items():
        p = os.path.join(raw_dir, spec["path"])
        if not os.path.isfile(p):
            raise ReleaseError(f"raw file missing: {p} (run the fetch command)")
        with open(p, "rb") as f:
            got = _sha256_bytes(f.read())
        if got != spec["sha256"]:
            raise ReleaseError(f"sha256 mismatch for {p}: expected {spec['sha256']}, got {got}")
        paths[name] = p
    return paths


def resolve_texts(raw_dir: str, raw_files: dict = RAW_FILES) -> dict[str, str]:
    """query_id -> text, with the ID rules of bench_real_queries.build."""
    real = _load_real()
    paths = _check_raw(raw_dir, raw_files)
    texts = {}
    for r in real.read_fedweb2014(paths["fedweb2014"]):
        texts[f"real-fedweb14-{r['topic_id']}"] = r["query"]
    for r in real.read_orcas_gold(paths["orcas_i_gold"]):
        texts[f"real-orcas-{r['qid']}"] = r["query"]
    return texts


def fill_rows(rows: list[dict], texts: dict[str, str]) -> list[dict]:
    missing = [r["query_id"] for r in rows if r.get("source") == "real" and r["query_id"] not in texts]
    if missing:
        raise ReleaseError(f"{len(missing)} real query IDs do not resolve: {', '.join(missing[:10])}")
    out = []
    for r in rows:
        r = dict(r)
        if r.get("source") == "real":
            r["text"] = texts[r["query_id"]]
        out.append(r)
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("strip", help="null the text of real rows")
    s.add_argument("--in", dest="inp", required=True)
    s.add_argument("--out", required=True)
    f = sub.add_parser("fetch", help="download and verify the raw files")
    f.add_argument("--raw-dir", required=True)
    g = sub.add_parser("fill", help="fill real texts from the raw files")
    g.add_argument("--in", dest="inp", required=True)
    g.add_argument("--raw-dir", required=True)
    g.add_argument("--out", required=True)
    g.add_argument("--check-against", help="full file; print how many real rows match exactly")
    args = p.parse_args(argv)
    try:
        if args.cmd == "strip":
            rows = strip_rows(_read_jsonl(args.inp))
            _write_jsonl(args.out, rows)
            n = sum(r.get("source") == "real" for r in rows)
            print(f"{len(rows)} rows -> {args.out} ({n} real rows without text)")
        elif args.cmd == "fetch":
            fetch_raw(args.raw_dir)
        else:
            rows = fill_rows(_read_jsonl(args.inp), resolve_texts(args.raw_dir))
            _write_jsonl(args.out, rows)
            n = sum(r.get("source") == "real" for r in rows)
            print(f"{len(rows)} rows -> {args.out} ({n} real texts filled)")
            if args.check_against:
                ref = {r["query_id"]: r for r in _read_jsonl(args.check_against)}
                ok = sum(1 for r in rows if r.get("source") == "real" and ref.get(r["query_id"]) == r)
                print(f"{ok}/{n} real texts match")
                if ok != n:
                    return 1
    except ReleaseError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
