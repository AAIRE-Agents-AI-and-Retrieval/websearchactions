"""Offline tests for query-based sampling (``wsa bench qbs``); no network."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from click.testing import CliRunner

from wsa.benchmark import qbs
from wsa.cli import qbs as qbs_cli
from wsa.coverage import REFERENCE_QUERY, chrome_keys

FIXTURES = Path(__file__).parent / "fixtures" / "qbs"
DOMAIN = "example-garden.org"
BASE = "https://www.example-garden.org/?s="


def _html(name: str) -> str:
    return (FIXTURES / name).read_text(encoding="utf-8")


def _search_url(site, query):
    return BASE + query.replace(" ", "+")


SITE = {
    "site_id": "s1",
    "registrable_domain": DOMAIN,
    "core_reasons": ["random"],
    "language": "en",
}


class FakeFetch:
    """URL -> page dict; records the requested URLs."""

    def __init__(self, pages):
        self.pages = pages
        self.urls = []

    def __call__(self, url):
        self.urls.append(url)
        for key, page in self.pages.items():
            if url == BASE + key:
                return {"final_url": url, "status_code": 200, **page}
        return {"status": "ok", "status_code": 200, "final_url": url, "html": _html("reference.html")}


def ok(name):
    return {"status": "ok", "html": _html(name)}


# ---------------------------------------------------------------- extraction


def test_results_with_text_titles_snippets_and_chrome():
    page = qbs.parse_page(_html("results_roses.html"), BASE + "roses")
    ref = qbs.parse_page(_html("reference.html"), BASE + REFERENCE_QUERY)
    chrome = chrome_keys(ref.keys(content_only=True), [page.keys()])
    results = qbs.results_with_text(page, DOMAIN, chrome=chrome, search_url=BASE + "roses")
    assert [r["url"].rsplit("/", 1)[1] for r in results] == [
        "pruning-roses",
        "rose-pests",
        "rosa-gallica",
    ]
    first, second, third = results
    assert first["title"] == "How to prune climbing roses"  # heading anchor, not "Read more"
    assert first["snippet"].startswith("Pruning climbing roses in late winter")
    assert "Read more" not in first["snippet"]
    assert second["title"] == "Aphids on a rose stem"  # image-only link: alt text
    assert "black spot" in second["snippet"]
    assert third["title"] == "Rosa gallica"
    assert "French rose" in third["snippet"]
    # script text and nav/footer links never show up
    assert all("script-link" not in r["url"] and "about" not in r["url"] for r in results)


def test_snippet_stops_at_container_with_other_results():
    page = qbs.parse_page(_html("results_second.html"), BASE + "aphid")
    results = qbs.results_with_text(page, DOMAIN, chrome=set(), search_url=BASE + "aphid", top_k=2)
    assert results[0]["title"] == "Rose pests and diseases"
    assert results[0]["snippet"] == "Aphids, black spot and mildew: what to do."
    assert "ladybirds" not in results[0]["snippet"].lower()


def test_top_k_limits_results():
    page = qbs.parse_page(_html("results_roses.html"), BASE + "roses")
    assert len(qbs.results_with_text(page, DOMAIN, chrome=set(), search_url=None, top_k=2)) == 2


def test_sampled_text_dedups_urls_and_caps_length():
    probes = [
        {"results": [{"title": "A", "url": "https://x.org/a", "snippet": "alpha"}]},
        {"results": [
            {"title": "A again", "url": "https://www.x.org/a/", "snippet": ""},
            {"title": "B", "url": "https://x.org/b", "snippet": ""},
        ]},
    ]
    assert qbs.sampled_text(probes) == "A - alpha\nB"
    long = [{"results": [{"title": "word " * 50, "url": "https://x.org/c", "snippet": ""}]}]
    assert len(qbs.sampled_text(long, max_chars=40)) <= 40


# ---------------------------------------------------------------- probe terms


def test_seed_terms_rank_tf_then_idf_and_drop_site_name_and_excluded():
    doc = {
        "domain": "rosegarden.com",
        "title": "Rosegarden: climbing roses and climbing plants",
        "meta_description": "Garden plants, climbing roses, hedges",
    }
    df = Counter({"climbing": 5, "roses": 50, "plants": 80, "hedges": 2, "garden": 90})
    seeds = qbs.seed_terms(doc, df, 100)
    assert seeds[0] == "climbing"  # tf 3
    assert "rosegarden" not in seeds and "garden" not in seeds  # site-name tokens
    assert seeds[1] == "roses"  # tf 2, ahead of plants (tf 2) by IDF
    assert qbs.seed_terms(doc, df, 100, exclude={"climbing"})[0] == "roses"


def test_sample_term_is_deterministic_and_excludes_used():
    results = [{"title": "Rosa gallica", "snippet": "old French rose flowers"}]
    a = qbs.sample_term(results, DOMAIN, {"rosa"}, qbs.site_rng("s1"))
    b = qbs.sample_term(results, DOMAIN, {"rosa"}, qbs.site_rng("s1"))
    assert a == b and a in {"gallica", "french", "rose", "flowers"}
    assert qbs.sample_term([{"title": "rosa", "snippet": ""}], DOMAIN, {"rosa"},
                           qbs.site_rng("s1")) is None


def test_read_benchmark_queries_normalizes(tmp_path):
    path = tmp_path / "q.jsonl"
    path.write_text('{"query_id": "1", "text": " Zeus  Family Tree "}\n', encoding="utf-8")
    assert qbs.read_benchmark_queries(str(path)) == {"zeus family tree"}
    assert qbs.read_benchmark_queries(None) == set()


# ---------------------------------------------------------------- one site


def test_sample_site_reference_seed_and_sampled_probe():
    fetch = FakeFetch({"roses": ok("results_roses.html")})
    row = qbs.sample_site(SITE, ["roses", "hedges"], fetch, _search_url)
    assert fetch.urls[0] == BASE + REFERENCE_QUERY
    assert fetch.urls[1] == BASE + "roses"
    assert [p["rule"] for p in row["probes"]] == ["seed1", "sampled"]
    assert row["probes"][1]["query"] not in ("roses", "hedges")
    assert row["probes"][0]["n_results"] == 3
    assert row["site_status"] == "ok"
    assert row["n_results"] == 3  # the second probe page equals the reference page
    assert row["probes"][1]["note"] == "same_as_reference"
    assert "How to prune climbing roses" in row["sampled_text"]


def test_sample_site_falls_back_to_second_seed_without_results():
    fetch = FakeFetch({"hedges": ok("results_second.html")})
    row = qbs.sample_site(SITE, ["roses", "hedges"], fetch, _search_url)
    assert [(p["query"], p["rule"]) for p in row["probes"]] == [("roses", "seed1"), ("hedges", "seed2")]
    assert row["probes"][0]["n_results"] == 0
    assert row["probes"][1]["n_results"] == 2
    assert row["site_status"] == "ok"


def test_sample_site_stops_when_robots_disallow():
    fetch = FakeFetch({REFERENCE_QUERY: {"status": "robots_disallowed", "html": None}})
    row = qbs.sample_site(SITE, ["roses"], fetch, _search_url)
    assert row["site_status"] == "robots_disallowed"
    assert row["probes"] == [] and len(fetch.urls) == 1


def test_sample_site_no_second_probe_after_timeout():
    fetch = FakeFetch({"roses": {"status": "timeout", "status_code": None, "html": None}})
    row = qbs.sample_site(SITE, ["roses", "hedges"], fetch, _search_url)
    assert len(row["probes"]) == 1 and row["site_status"] == "timeout"


def test_sample_site_off_site_redirect_gives_no_results():
    page = {"status": "ok", "html": _html("results_roses.html"),
            "final_url": "https://other.example.net/?s=roses"}
    fetch = FakeFetch({"roses": page})
    row = qbs.sample_site(SITE, ["roses"], fetch, _search_url)
    assert row["probes"][0]["note"] == "redirect_off_site"
    assert row["site_status"] == "no_results"


def test_sample_site_without_seed_term_sends_nothing():
    fetch = FakeFetch({})
    row = qbs.sample_site(SITE, [], fetch, _search_url)
    assert row["site_status"] == "no_seed_term" and fetch.urls == []


# ---------------------------------------------------------------- pilot draw, summary, guard


def test_draw_stratified_halves_disjoint_and_deterministic():
    docs = [{"site_id": f"r{i}", "core_reasons": ["random"]} for i in range(20)]
    docs += [{"site_id": f"p{i}", "core_reasons": ["popular"]} for i in range(20)]
    docs += [{"site_id": "both", "core_reasons": ["popular", "random"]}]
    drawn = qbs.draw_stratified(docs, 10, seed=1)
    assert drawn == qbs.draw_stratified(docs, 10, seed=1)
    assert Counter(s for _, s in drawn) == {"random": 5, "popular": 5}
    assert len({i for i, _ in drawn}) == 10


def test_summarize_rows_counts():
    rows = [
        {"site_status": "ok", "core_reasons": ["random"], "n_results": 3, "sampled_text": "abc",
         "probes": [{"status": "ok", "rule": "seed1", "note": None,
                     "results": [{"snippet": "x"}, {"snippet": ""}, {"snippet": "y"}]}]},
        {"site_status": "robots_disallowed", "core_reasons": ["popular"], "n_results": 0,
         "sampled_text": "", "probes": []},
    ]
    summary = qbs.summarize_rows(rows)
    assert summary["sites_with_results"] == 1
    assert summary["mean_results_per_site"] == 1.5
    assert summary["site_status"] == {"ok": 1, "robots_disallowed": 1}
    assert summary["by_stratum"]["random"] == {"sites": 1, "with_results": 1}


def test_memory_guard_stops_on_rss_and_available():
    t = [0.0]
    guard = qbs_cli.MemoryGuard(4e9, 3e9, rss=lambda: int(1e9), available=lambda: int(8e9),
                                clock=lambda: t[0])
    assert guard.check() is None
    guard._available = lambda: int(2e9)
    assert guard.check() is None  # throttled: checked at most once per second
    t[0] = 2.0
    assert "MemAvailable" in guard.check()
    high = qbs_cli.MemoryGuard(4e9, 3e9, rss=lambda: int(5e9), available=lambda: int(8e9))
    assert "RSS" in high.check()
    assert list(qbs_cli.guarded(iter([{"a": 1}]), high)) == []


# ---------------------------------------------------------------- CLI (fake fetch)


def _write_inputs(tmp_path):
    docs = tmp_path / "docs.jsonl"
    rows = [
        {"site_id": "a1", "domain": DOMAIN, "title": "Roses roses and hedges",
         "meta_description": "", "core_reasons": ["random"], "language": "en"},
        {"site_id": "b2", "domain": "other.org", "title": "Garden tools",
         "meta_description": "", "core_reasons": ["popular"], "language": "en"},
    ]
    docs.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    shard = tmp_path / "fetched" / "shard_00000"
    shard.mkdir(parents=True)
    fetched = [
        {"site_id": "a1", "registrable_domain": DOMAIN, "fetch_status": "ok",
         "target_url_template": BASE + "{search_term_string}", "website_url": "https://www.example-garden.org/"},
        {"site_id": "b2", "registrable_domain": "other.org", "fetch_status": "ok",
         "target_url_template": "https://other.org/?q={q}", "website_url": "https://other.org/"},
    ]
    (shard / "search_actions.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in fetched), encoding="utf-8"
    )
    return docs, tmp_path / "fetched"


def test_cli_runs_resumes_and_logs_skipped(tmp_path, monkeypatch):
    docs, fetched = _write_inputs(tmp_path)
    out = tmp_path / "qbs" / "qbs.jsonl"
    monkeypatch.setenv("WSA_CONTACT_URL", "https://example.org/contact")
    monkeypatch.setattr(qbs_cli, "load_env_file", lambda *a, **k: None)
    pages = {BASE + "roses": _html("results_roses.html")}

    def fake_make_fetch_page(fetcher):
        def fetch_page(url):
            if "other.org" in url:
                return {"status": "robots_disallowed", "status_code": None, "final_url": url,
                        "html": None}
            return {"status": "ok", "status_code": 200, "final_url": url,
                    "html": pages.get(url, _html("reference.html"))}
        return fetch_page

    monkeypatch.setattr(qbs_cli, "make_fetch_page", fake_make_fetch_page)
    args = ["--docs", str(docs), "--fetched-dir", str(fetched), "--queries", str(tmp_path / "none"),
            "--out", str(out), "--concurrency", "2", "--progress-seconds", "3600"]
    runner = CliRunner()
    result = runner.invoke(qbs_cli.qbs, args + ["--limit", "1"])
    assert result.exit_code == 0, result.output
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert [r["site_id"] for r in rows] == ["a1"]
    assert rows[0]["probes"][0]["query"] == "roses" and rows[0]["site_status"] == "ok"

    again = runner.invoke(qbs_cli.qbs, args)
    assert again.exit_code != 0 and "--resume" in again.output

    resumed = runner.invoke(qbs_cli.qbs, args + ["--resume"])
    assert resumed.exit_code == 0, resumed.output
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert [r["site_id"] for r in rows] == ["a1", "b2"]
    skipped = [json.loads(line) for line in Path(str(out) + ".skipped.jsonl").read_text().splitlines()]
    assert [(s["site_id"], s["status"]) for s in skipped] == [("b2", "robots_disallowed")]
    summary = json.loads(Path(str(out) + ".summary.json").read_text())
    assert summary["sites"] == 2 and summary["sites_with_results"] == 1
    assert len(Path(str(out) + ".runs.jsonl").read_text().splitlines()) == 2


def test_cli_draw_pilot(tmp_path):
    docs, _ = _write_inputs(tmp_path)
    target = tmp_path / "ids.txt"
    result = CliRunner().invoke(qbs_cli.qbs, ["--docs", str(docs), "--draw-pilot", "2",
                                              "--site-ids-out", str(target)])
    assert result.exit_code == 0, result.output
    assert qbs_cli.read_site_id_file(str(target)) == ["a1", "b2"]
