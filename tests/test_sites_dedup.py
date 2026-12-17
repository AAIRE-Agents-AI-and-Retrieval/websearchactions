import json
import os

from click.testing import CliRunner

from wsa.cli.dedup import dedup, group_rows, record_to_compact
from wsa.sites import normalize_template, registrable_domain, shard_of, site_id


def test_registrable_domain_uses_psl_offline():
    assert registrable_domain("www.bbc.co.uk") == "bbc.co.uk"
    assert registrable_domain("shop.example.com") == "example.com"
    assert registrable_domain("EXAMPLE.com.") == "example.com"
    # PSL private section: each blogspot / github.io user is its own site
    assert registrable_domain("foo.blogspot.com") == "foo.blogspot.com"
    assert registrable_domain("x.github.io") == "x.github.io"
    assert registrable_domain("192.168.0.1") == "192.168.0.1"
    assert registrable_domain("intranet") == "intranet"
    assert registrable_domain(None) is None


def test_normalize_template_rules():
    n = normalize_template("  HTTPS://WWW.Example.COM/Search?Q={search_term_string}&x=1  ")
    assert n.template == "https://example.com/Search?Q={q}&x=1"
    assert n.host == "example.com"
    assert n.raw_host == "www.example.com"
    # percent-encoded braces, default port dropped, other port kept
    assert (
        normalize_template("https://example.com:443/?s=%7Bsearch_term%7D").template
        == "https://example.com/?s={q}"
    )
    assert (
        normalize_template("http://example.com:8080/s/{x}").template
        == "http://example.com:8080/s/{q}"
    )
    # http and https stay distinct; only one www. is stripped; www2 is kept
    assert normalize_template("http://example.com/?s={a}").template.startswith("http://")
    assert normalize_template("https://www.www.ex.org/?s={a}").host == "www.ex.org"
    assert normalize_template("https://www2.ex.org/?s={a}").host == "www2.ex.org"
    # empty path -> "/", fragment kept
    assert normalize_template("https://ex.org?q={a}").template == "https://ex.org/?q={a}".replace(
        "{a}", "{q}"
    )
    assert normalize_template("https://ex.org/#/find/{a}").template == "https://ex.org/#/find/{q}"


def test_normalize_template_relative_and_invalid():
    n = normalize_template("/search?q={term}", "https://www.ex.org/page")
    assert n.template == "https://ex.org/search?q={q}"
    assert normalize_template("//cdn.ex.org/?q={x}", "https://ex.org/").host == "cdn.ex.org"
    assert normalize_template("/search?q={term}") is None
    assert normalize_template("ftp://ex.org/{q}") is None
    assert normalize_template("") is None
    assert normalize_template(None) is None
    assert normalize_template("https://[bad/?q={q}") is None


def test_site_id_and_shard_are_stable():
    assert site_id("ex.org", "https://ex.org/?s={q}") == site_id("ex.org", "https://ex.org/?s={q}")
    assert site_id("ex.org", "https://ex.org/?s={q}") != site_id("ex.org", "http://ex.org/?s={q}")
    assert shard_of("ex.org", 256) == shard_of("ex.org", 256)
    assert 0 <= shard_of("ex.org", 7) < 7


def _record(rid, template, website=None, language=None, in_language=None, params=None, req=True):
    return {
        "id": rid,
        "website_url": website,
        "language": language,
        "in_language": in_language,
        "target_url_template": template,
        "query_parameters": params or ["search_term_string"],
        "query_required": req,
    }


FIXTURE = [
    # same site: www/non-www, different placeholder names, relative template
    _record(
        "a1", "https://www.ex.org/?s={search_term_string}", "https://www.ex.org/", "en", "en-US"
    ),
    _record("a2", "https://ex.org/?s={query}", "https://ex.org/", "en", "en-GB", ["query"]),
    _record("a3", "/?s={search_term_string}", "https://www.ex.org/blog/", "de", "de-DE"),
    _record(
        "a4", "https://www.ex.org/?s={search_term_string}", "https://www.ex.org/", "en", "en-US"
    ),
    # same domain, different template -> second site
    _record("b1", "https://shop.ex.org/search?q={q}", "https://shop.ex.org/"),
    # http variant stays separate
    _record("c1", "http://ex.org/?s={search_term_string}", "http://ex.org/"),
    # different domain
    _record("d1", "https://other.co.uk/find/{search_term_string}", None, "fr", "fr-FR"),
    # skipped
    _record("e1", None, "https://ex.org/"),
    _record("e2", "/?s={x}", None),
]


def test_record_to_compact_skip_reasons():
    assert record_to_compact(FIXTURE[-2]) == (None, "no_template")
    assert record_to_compact(FIXTURE[-1]) == (None, "invalid_template")


def test_group_rows():
    rows = [row for row, _ in map(record_to_compact, FIXTURE) if row is not None]
    sites = {site["normalized_template"]: site for site in group_rows(rows)}
    assert set(sites) == {
        "https://ex.org/?s={q}",
        "https://shop.ex.org/search?q={q}",
        "http://ex.org/?s={q}",
        "https://other.co.uk/find/{q}",
    }
    main = sites["https://ex.org/?s={q}"]
    assert main["registrable_domain"] == "ex.org"
    assert main["record_count"] == 4
    assert main["site_id"] == main["id"] == site_id("ex.org", "https://ex.org/?s={q}")
    assert main["target_url_template"] == "https://www.ex.org/?s={search_term_string}"
    assert main["target_url_templates_total"] == 3
    assert main["hosts"] == ["ex.org", "www.ex.org"]
    assert main["website_url"] == "https://www.ex.org/"
    assert main["sample_website_urls"][0] == "https://www.ex.org/"
    assert main["source_record_ids"] == ["a1", "a2", "a3", "a4"]
    assert main["source_record_ids_total"] == 4
    assert main["language"] == "en"
    assert main["language_distribution"] == {"en": 3, "de": 1}
    assert main["in_language"] == "en-US"
    assert main["query_parameter"] == "search_term_string"
    assert main["query_parameters"] == ["query", "search_term_string"]
    assert main["query_required"] is True
    assert sites["https://other.co.uk/find/{q}"]["registrable_domain"] == "other.co.uk"
    assert sites["https://shop.ex.org/search?q={q}"]["registrable_domain"] == "ex.org"


def test_dedup_command_end_to_end(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for i, chunk in enumerate([FIXTURE[:4], FIXTURE[4:]]):
        part = tmp_path / "datasets" / "toy" / "results" / f"part_{i:04d}"
        part.mkdir(parents=True)
        (part / "search_actions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in chunk))
    empty = tmp_path / "datasets" / "toy" / "results" / "part_0009"
    empty.mkdir()
    (empty / "search_actions.jsonl").write_text("")

    result = CliRunner().invoke(dedup, ["toy", "--workers", "2", "--num-shards", "4"])
    assert result.exit_code == 0, result.output
    out = tmp_path / "datasets" / "toy" / "sites"
    sites = [json.loads(line) for line in (out / "sites.jsonl").read_text().splitlines()]
    assert len(sites) == 4
    assert len({s["site_id"] for s in sites}) == 4
    summary = json.loads((out / "summary.json").read_text())
    assert summary["input_files"] == 2
    assert summary["input_records"] == 9
    assert summary["skipped"] == {"invalid_template": 1, "no_template": 1}
    assert summary["grouped_records"] == 7
    assert summary["sites"] == 4
    assert summary["registrable_domains"] == 2
    assert summary["top_domains_by_record_count"][0] == {
        "registrable_domain": "ex.org",
        "record_count": 6,
        "sites": 3,
    }
    assert not os.path.exists(out / "_tmp")

    # refuses to overwrite without the flag; rebuild is deterministic
    assert CliRunner().invoke(dedup, ["toy"]).exit_code != 0
    first = (out / "sites.jsonl").read_text()
    again = CliRunner().invoke(dedup, ["toy", "--workers", "1", "--num-shards", "4", "--overwrite"])
    assert again.exit_code == 0, again.output
    assert (out / "sites.jsonl").read_text() == first
