"""Build site documents (the text that selectors index) from annotated shards."""

from __future__ import annotations

import glob
from typing import Any, Dict, Iterable, Iterator, Optional

from wsa.benchmark.io import read_jsonl
from wsa.language import normalize_language


def build_site_document(rec: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """One site document from an annotated record; None if it has no annotation."""
    ann = rec.get("llm_annotation")
    if not isinstance(ann, dict) or not ann.get("description"):
        return None
    site_id = rec.get("site_id") or rec.get("id")
    if not site_id:
        return None
    doc = {
        "site_id": site_id,
        "domain": rec.get("registrable_domain"),
        "url": rec.get("website_url"),
        "language": normalize_language(rec.get("language") or rec.get("in_language")),
        "core_reasons": rec.get("core_reasons") or [],
        "tranco_rank": rec.get("tranco_rank"),
        "title": rec.get("website_title") or "",
        "meta_description": rec.get("website_description") or "",
        "genre": ann.get("website_genre") or "",
        "topics": [str(t) for t in ann.get("topics") or []],
        "items": [str(t) for t in ann.get("items") or []],
        "description": ann.get("description") or "",
    }
    doc["text"] = document_text(doc)
    return doc


def document_text(doc: Dict[str, Any]) -> str:
    """Text a selector indexes. search_steps are left out: they are boilerplate."""
    parts = [
        doc["title"],
        doc["meta_description"],
        doc["genre"],
        "; ".join(doc["topics"]),
        "; ".join(doc["items"]),
        doc["description"],
    ]
    return "\n".join(p for p in parts if p)


def iter_site_documents(pattern: str) -> Iterator[Dict[str, Any]]:
    """Site documents from every file matching a glob; first occurrence of a site_id wins."""
    seen = set()
    for path in sorted(glob.glob(pattern)):
        for rec in read_jsonl(path):
            doc = build_site_document(rec)
            if doc and doc["site_id"] not in seen:
                seen.add(doc["site_id"])
                yield doc


HOMEPAGE_CHARS = 1500


def homepage_text(title: str, meta_description: str, main_content: str, chars: int = HOMEPAGE_CHARS) -> str:
    """Raw-homepage representation: title, meta description, first `chars` of the main text.
    No LLM field (genre, topics, items, description) reaches the text."""
    main = (main_content or "").strip()[:chars]
    return "\n".join(p for p in (title, meta_description, main) if p)


def iter_homepage_documents(
    base_docs: Iterable[Dict[str, Any]], pattern: str, chars: int = HOMEPAGE_CHARS
) -> Iterator[Dict[str, Any]]:
    """Same sites, order and metadata (site_id, domain, language, ...) as `base_docs`;
    `text` is rebuilt from the raw homepage text joined by site_id from the shards.
    The LLM fields are dropped. Docs without main text keep title + meta description."""
    base = {d["site_id"]: d for d in base_docs}
    raw: Dict[str, str] = {}
    for path in sorted(glob.glob(pattern)):
        for rec in read_jsonl(path):
            sid = rec.get("site_id") or rec.get("id")
            if sid in base and sid not in raw:
                raw[sid] = rec.get("website_main_content") or ""
    for sid, d in base.items():
        out = {k: v for k, v in d.items() if k not in ("genre", "topics", "items", "description", "text")}
        out["meta_description"] = d.get("meta_description") or ""
        out["main_content_chars"] = len((raw.get(sid) or "").strip())
        out["text"] = homepage_text(d.get("title") or "", out["meta_description"], raw.get(sid, ""), chars)
        yield out


def iter_qbs_documents(
    base_docs: Iterable[Dict[str, Any]], qbs_rows: Iterable[Dict[str, Any]]
) -> Iterator[Dict[str, Any]]:
    """Query-based-sampling representation: same sites, order and metadata as `base_docs`;
    `text` is title + meta description + the site's `sampled_text` from `wsa bench qbs`
    (result titles and snippets of its own search). The LLM fields are dropped.
    Sites without sampled text keep title + meta description."""
    base = {d["site_id"]: d for d in base_docs}
    sampled: Dict[str, str] = {}
    for r in qbs_rows:
        sid = r.get("site_id")
        if sid in base and sid not in sampled:
            sampled[sid] = r.get("sampled_text") or ""
    for sid, d in base.items():
        out = {k: v for k, v in d.items() if k not in ("genre", "topics", "items", "description", "text")}
        out["meta_description"] = d.get("meta_description") or ""
        text = (sampled.get(sid) or "").strip()
        out["sampled_chars"] = len(text)
        out["text"] = "\n".join(p for p in (d.get("title") or "", out["meta_description"], text) if p)
        yield out
