import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "dataset_stats", Path(__file__).resolve().parents[1] / "scripts" / "dataset_stats.py"
)
ds = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ds)


def test_normalize_host():
    assert ds.normalize_host("https://WWW.Example.COM/a?b=1") == "example.com"
    assert ds.normalize_host("http://user@sub.example.org:8080/") == "sub.example.org:8080"
    assert ds.normalize_host("not a url") is None
    assert ds.normalize_host(None) is None


def test_tld_of():
    assert ds.tld_of("example.co.uk") == "uk"
    assert ds.tld_of("1.2.3.4") == "(ip)"
    assert ds.tld_of(None) is None


def test_bucket_template():
    b = ds.bucket_template
    assert b("https://x.org/?s={search_term_string}") == "wordpress_s"
    assert b("https://x.org/search?q={q}") == "search_path_q"
    assert b("https://x.org/search/{term}") == "path_style"
    assert b("https://x.org/find?query={q}") == "other_query_param"
    assert b("https://x.org/") == "other"
    assert b(None) == "other"


def test_parse_annotation():
    assert ds.parse_annotation("{'a': 1}") == ({"a": 1}, "str_ok")
    assert ds.parse_annotation({"a": 1})[1] == "dict"
    assert ds.parse_annotation("{bad")[1] == "str_bad"
    assert ds.parse_annotation(None)[1] == "none"
    assert ds.parse_raw('{"a": 1}') == "ok"
    assert ds.parse_raw("x") == "bad"
