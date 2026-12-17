import pytest

from wsa.language import normalize_language


@pytest.mark.parametrize(
    "raw, code",
    [
        ("en", "en"),
        ("en-US", "en"),
        ("EN_gb", "en"),
        ("en, english", "en"),
        ("English", "en"),
        ("eng", "en"),
        ("heb", "he"),
        ("nb", "no"),
        ("nn-NO", "no"),
        ("no", "no"),
        ("ary", "ary"),
        (":ne0ce52a439f2450abebf844bd7cd00bfxb7", None),
        ("global", None),
        ("x", None),
        ("/", None),
        ("", None),
        (None, None),
        (["en"], None),
    ],
)
def test_normalize_language(raw, code):
    assert normalize_language(raw) == code
