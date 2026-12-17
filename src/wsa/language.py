"""Normalise the language values that websites declare (schema.org inLanguage, <html lang>).

Rules: lower case; the first value of a list ("en, english" -> "en"); the primary subtag
("en-US" -> "en"); English language names and ISO 639-2/3 codes with an ISO 639-1 code
map to that code; Norwegian Bokmal and Nynorsk ("nb", "nn") map to the macrolanguage "no",
because sites rarely tell them apart. Other three-letter codes stay (e.g. "ary", "ckb").
Values that are not language codes (blank-node IDs, "global", "x") become None.
"""

from __future__ import annotations

import re
from typing import Any, Optional

_NAMES = {
    "english": "en", "german": "de", "deutsch": "de", "french": "fr", "francais": "fr",
    "spanish": "es", "espanol": "es", "italian": "it", "italiano": "it", "portuguese": "pt",
    "dutch": "nl", "russian": "ru", "japanese": "ja", "chinese": "zh", "korean": "ko",
    "polish": "pl", "turkish": "tr", "arabic": "ar", "swedish": "sv", "danish": "da",
    "norwegian": "no", "finnish": "fi", "czech": "cs", "greek": "el", "hebrew": "he",
    "hungarian": "hu", "romanian": "ro", "ukrainian": "uk", "vietnamese": "vi", "thai": "th",
    "indonesian": "id", "persian": "fa", "hindi": "hi",
}  # fmt: skip
_ISO3 = {
    "eng": "en", "deu": "de", "ger": "de", "fra": "fr", "fre": "fr", "spa": "es", "ita": "it",
    "por": "pt", "nld": "nl", "dut": "nl", "rus": "ru", "jpn": "ja", "zho": "zh", "chi": "zh",
    "kor": "ko", "pol": "pl", "tur": "tr", "ara": "ar", "swe": "sv", "dan": "da", "nor": "no",
    "nob": "no", "nno": "no", "fin": "fi", "ces": "cs", "cze": "cs", "ell": "el", "gre": "el",
    "heb": "he", "hun": "hu", "ron": "ro", "rum": "ro", "ukr": "uk", "vie": "vi", "tha": "th",
    "ind": "id", "fas": "fa", "per": "fa", "hin": "hi", "cat": "ca", "hrv": "hr", "srp": "sr",
    "slk": "sk", "slo": "sk", "slv": "sl", "bul": "bg", "est": "et", "lav": "lv", "lit": "lt",
}  # fmt: skip
_MACRO = {"nb": "no", "nn": "no", "iw": "he", "in": "id", "ji": "yi"}
_CODE = re.compile(r"^[a-z]{2,3}$")


def normalize_language(value: Any) -> Optional[str]:
    """ISO 639 code (639-1 where one exists) for a declared language value, or None."""
    if not isinstance(value, str):
        return None
    v = value.strip().lower()
    if not v or v.startswith((":", "_:")):
        return None
    v = re.split(r"[,;/\s]+", v)[0]
    if v in _NAMES:
        return _NAMES[v]
    v = re.split(r"[-_]", v)[0]
    v = _ISO3.get(v, v)
    v = _MACRO.get(v, v)
    return v if _CODE.match(v) else None
