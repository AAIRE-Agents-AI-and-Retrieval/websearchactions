"""Shared text normalization helpers.

The three variants intentionally keep the exact behavior of the helpers that
previously lived in ``evaluate.py``, ``generate.py`` and ``sara/cli/dashboard.py``.
"""

from __future__ import annotations

import re
from html import unescape
from typing import Optional


def normalize_text(text: Optional[str]) -> str:
    """Lowercase, unescape HTML, drop URLs and punctuation (keyword matching)."""
    if not text:
        return ""
    text = unescape(text.lower())
    text = re.sub(r"https?://\S+", " ", text)
    text = re.sub(r"[^\w\s]", " ", text, flags=re.UNICODE)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def normalize_text_keep_paths(text: Optional[str]) -> str:
    """Lowercase and strip punctuation but keep ``/``, ``.`` and ``-`` (URL-ish haystacks)."""
    if not text:
        return ""
    text = text.lower()
    text = re.sub(r"https?://", " ", text)
    text = re.sub(r"[^\w\s/.-]", " ", text, flags=re.UNICODE)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def normalize_whitespace_lower(text: Optional[str]) -> str:
    """Lowercase and collapse whitespace only."""
    if not text:
        return ""
    return re.sub(r"\s+", " ", text.strip().lower())
