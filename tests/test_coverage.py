import json
import os
from collections import Counter

import pytest
from click.testing import CliRunner

from wsa.brave import BraveCache, BraveClient, brave_cache_key, parse_brave_results
from wsa.cli.coverage import add_metrics, coverage
from wsa.coverage import (
    BudgetExceeded,
    BudgetGuard,
    append_ledger_row,
    bootstrap_mean_ci,
    candidate_keys,
    chrome_keys,
    count_uncached_calls,
    extract_result_urls,
    is_site_name_token,
    ledger_spend_on,
    make_queries,
    normalize_url,
    ok_sites,
    overlap_metrics,
    page_link_keys,
    per_site_means,
    plan_queries,
    rank_terms,
    read_query_rule_label,
    read_site_ids,
    select_sites_by_id,
    utc_today,
)

FIXTURE = os.path.join(os.path.dirname(__file__), "fixtures", "coverage", "search_results.html")
SEARCH_URL = "https://www.example.com/?s=tequila"

# ---------------------------------------------------------------- URL normalization


@pytest.mark.parametrize(
    "a,b",
    [
        ("https://www.example.com/a/", "http://example.com/a"),
        ("https://Example.com/a?utm_source=x&id=3", "https://example.com/a?id=3"),
        ("https://example.com/a?b=2&a=1", "https://example.com/a?a=1&b=2"),
        ("https://example.com/a#frag", "https://example.com/a"),
        ("https://example.com:443/a", "https://example.com/a"),
        ("https://example.com/a/index.html", "https://example.com/a"),
        ("https://example.com/caf%C3%A9", "https://example.com/café"),
        ("https://example.com/p?gclid=1&fbclid=2", "https://example.com/p"),
        ("https://example.com/", "https://example.com"),
    ],
)
def test_normalize_url_equal(a, b):
    assert normalize_url(a) == normalize_url(b)


def test_normalize_url_keeps_distinctions():
    assert normalize_url("https://example.com/a?id=1") != normalize_url("https://example.com/a?id=2")
    assert normalize_url("https://shop.example.com/a") != normalize_url("https://example.com/a")
    assert normalize_url("https://example.com:8080/a") != normalize_url("https://example.com/a")
    assert normalize_url("mailto:x@example.com") is None


# ---------------------------------------------------------------- extraction


def test_extract_result_urls_fixture():
    html = open(FIXTURE, encoding="utf-8").read()
    reference_keys = {normalize_url("https://example.com/popular-post/")}
    urls = extract_result_urls(
        html, SEARCH_URL, "example.com", reference_keys=reference_keys, search_url=SEARCH_URL
    )
    assert [normalize_url(u) for u in urls] == [
        "example.com/tequila-blanco",
        "example.com/tequila-reposado",
        "shop.example.com/products/anejo",
    ]


def test_chrome_keys_keep_results_shown_on_no_results_page():
    # The reference ("no results") page shows popular items; one of them is a real result.
    reference = {"a.com/menu", "a.com/popular-1", "a.com/popular-2"}
    q1 = {"a.com/menu", "a.com/popular-1", "a.com/hit-1"}
    q2 = {"a.com/menu", "a.com/hit-2"}
    assert chrome_keys(reference, [q1, q2]) == {"a.com/menu"}
    assert chrome_keys(set(), [q1, q2]) == set()


def test_candidate_keys_detect_no_results_page():
    page = '<main><a href="/p/x?_pos=1&_sid=9">x</a><a href="/tag/y">t</a><a href="/p/z">z</a></main>'
    same = '<main><a href="/p/x">x</a><a href="/p/z/">z</a></main>'
    keys = candidate_keys(page, SEARCH_URL, "example.com", search_url=SEARCH_URL)
    assert keys == ["example.com/p/x", "example.com/p/z"]
    assert candidate_keys(same, SEARCH_URL, "example.com") == keys


def test_extract_result_urls_top_k():
    links = "".join(f'<a href="/post-{i}">p</a>' for i in range(30))
    urls = extract_result_urls(f"<main>{links}</main>", SEARCH_URL, "example.com")
    assert len(urls) == 10


def test_extract_result_urls_drops_template_placeholders():
    html = '<main><a href="/{{ link }}">x</a><a href="/real-post">y</a></main>'
    urls = extract_result_urls(html, SEARCH_URL, "example.com")
    assert [normalize_url(u) for u in urls] == ["example.com/real-post"]


def test_extract_handles_unclosed_tags():
    html = '<nav><a href="/x">x</a></nav><p><a href="/result-1">r</a><div><a href="/r2">r</a>'
    urls = extract_result_urls(html, SEARCH_URL, "example.com")
    assert [normalize_url(u) for u in urls] == ["example.com/result-1", "example.com/r2"]


def test_header_inside_article_is_content():
    # Many themes wrap the result title link in <article><header><h2><a>.
    html = (
        '<header class="site-header"><a href="/about-us">About</a></header>'
        '<main><article><header><h2><a href="/tequila-blanco">T</a></h2></header>'
        '<footer><a href="/tequila-blanco#more">more</a></footer></article>'
        '<section><header><a href="/agave-farm">A</a></header></section></main>'
        '<footer><a href="/our-team">Team</a></footer>'
    )
    urls = extract_result_urls(html, SEARCH_URL, "example.com")
    assert [normalize_url(u) for u in urls] == [
        "example.com/tequila-blanco",
        "example.com/agave-farm",
    ]


def test_reference_menu_link_kept_when_query_page_lists_it_as_result():
    # Small site: the menu links to /tequila; the search for "tequila" lists that page as
    # its only result. Chrome is built from the reference page's content links only.
    reference = (
        '<nav><a href="/tequila">Tequila</a><a href="/mezcal">Mezcal</a></nav>'
        '<main><p>Nothing found</p><a href="/popular">Popular</a></main>'
    )
    query_page = (
        '<nav><a href="/tequila">Tequila</a><a href="/mezcal">Mezcal</a></nav>'
        '<main><article><a href="/tequila">Tequila</a></article>'
        '<a href="/popular">Popular</a></main>'
    )
    ref_keys = page_link_keys(reference, SEARCH_URL, content_only=True)
    assert ref_keys == {"example.com/popular"}
    q_keys = page_link_keys(query_page, SEARCH_URL)
    chrome = chrome_keys(ref_keys, [q_keys])
    urls = extract_result_urls(query_page, SEARCH_URL, "example.com", reference_keys=chrome)
    assert [normalize_url(u) for u in urls] == ["example.com/tequila"]


def test_page_link_keys_all_vs_content_only():
    html = '<nav><a href="/menu-item">m</a></nav><main><a href="/post">p</a></main>'
    assert page_link_keys(html, SEARCH_URL) == {"example.com/menu-item", "example.com/post"}
    assert page_link_keys(html, SEARCH_URL, content_only=True) == {"example.com/post"}


def test_cloudflare_email_protection_link_dropped():
    html = (
        '<main><a href="/cdn-cgi/l/email-protection#abc">[email]</a>'
        '<a href="/burger-menu-2024">b</a></main>'
    )
    urls = extract_result_urls(html, SEARCH_URL, "example.com")
    assert [normalize_url(u) for u in urls] == ["example.com/burger-menu-2024"]


# ---------------------------------------------------------------- frozen sample


def test_read_site_ids_skips_comments_blanks_and_duplicates(tmp_path):
    path = tmp_path / "ids.txt"
    path.write_text(
        "# header\n\ns2\ns0  # note\ns2\ns5\tagave\tagave blanco\n", encoding="utf-8"
    )
    assert read_site_ids(str(path)) == [
        ("s2", None),
        ("s0", None),
        ("s5", ["agave", "agave blanco"]),
    ]


def test_select_sites_by_id_keeps_file_order_and_reports():
    planned = [
        ({"site_id": "s0"}, [{"query": "a", "rule": "top1_term"}, {"query": "a b", "rule": "x"}]),
        ({"site_id": "s1"}, [{"query": "c", "rule": "top1_term"}]),
        ({"site_id": "s2"}, [{"query": "d", "rule": "top1_term"}, {"query": "d e", "rule": "x"}]),
    ]
    entries = [("s2", None), ("s9", None), ("s1", None), ("s0", ["zz", "zz yy", "ww"])]
    selected, missing, ineligible = select_sites_by_id(planned, entries, 2)
    assert [site["site_id"] for site, _ in selected] == ["s2", "s0"]
    assert selected[1][1] == [
        {"query": "zz", "rule": "top1_term"},
        {"query": "zz yy", "rule": "top2_terms"},
    ]
    assert missing == ["s9"]
    assert ineligible == ["s1"]


# ---------------------------------------------------------------- queries


def test_site_name_tokens_dropped():
    assert is_site_name_token("tequila", "tequilashop.mx")
    assert is_site_name_token("athlétique", "accesathletique.com")
    assert not is_site_name_token("agave", "tequilashop.mx")


def test_query_generation_rule():
    sites = [
        {"registrable_domain": "tequilashop.mx", "website_title": "Tequila Shop",
         "website_main_content": "agave agave agave blanco blanco tequila tequila common common"},
        {"registrable_domain": "other.com", "website_main_content": "common common words words"},
    ]
    planned = plan_queries(sites, 2)
    assert [q["query"] for q in planned[0][1]] == ["agave", "agave blanco"]
    assert [q["rule"] for q in planned[0][1]] == ["top1_term", "top2_terms"]
    assert rank_terms(Counter({"x": 1}), Counter(), 2) == []  # tf >= 2 required
    assert make_queries(["solo"], 2) == [{"query": "solo", "rule": "top1_term"}]


def test_ok_sites_one_per_domain():
    records = [
        {"site_id": "b", "registrable_domain": "a.com", "fetch_status": "ok", "target_url_template": "t"},
        {"site_id": "a", "registrable_domain": "a.com", "fetch_status": "ok", "target_url_template": "t"},
        {"site_id": "c", "registrable_domain": "c.com", "fetch_status": "http_error", "target_url_template": "t"},
    ]
    assert [s["site_id"] for s in ok_sites(records)] == ["a"]


# ---------------------------------------------------------------- metrics


def test_overlap_metrics():
    m = overlap_metrics(
        ["https://www.a.com/1/", "https://a.com/2", "https://a.com/3", "https://a.com/4"],
        ["http://a.com/1", "https://a.com/2?utm_medium=x", "https://b.com/9"],
    )
    assert m == {"n_site": 4, "n_brave": 3, "n_found": 2, "recall": 0.5, "precision": 2 / 3}
    assert overlap_metrics([], ["https://a.com"])["recall"] is None


def test_add_metrics_and_site_means():
    pair = {
        "site_id": "s1",
        "registrable_domain": "a.com",
        "site_urls": ["https://a.com/1", "https://a.com/2"],
        "brave_site_op": {"urls": ["https://a.com/1"], "error": None},
        "brave_plain": {"urls": ["https://x.com/1", "https://a.com/9"], "error": None},
    }
    add_metrics(pair)
    assert pair["recall_site_op"] == 0.5
    assert pair["recall_plain"] == 0.0
    assert pair["n_brave_plain_on_domain"] == 1
    pairs = [pair, {"site_id": "s1", "recall_site_op": 1.0}, {"site_id": "s2", "recall_site_op": 0.0}]
    assert per_site_means(pairs, "recall_site_op") == [0.75, 0.0]
    errored = dict(pair, brave_plain={"urls": [], "error": "HTTP 500"})
    add_metrics(errored)
    assert errored["recall_site_op"] is None


def test_bootstrap_ci_contains_mean():
    stat = bootstrap_mean_ci([0.0, 0.5, 1.0, 1.0], n_resamples=2000, seed=1)
    assert stat["n"] == 4 and stat["mean"] == 0.625
    assert stat["ci_low"] <= stat["mean"] <= stat["ci_high"]
    assert bootstrap_mean_ci([])["mean"] is None


# ---------------------------------------------------------------- budget guard


def _ledger(tmp_path, rows):
    path = str(tmp_path / "costs.csv")
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("date,experiment,service,model,calls,input_tokens,output_tokens,usd,usd_kind,output_path\n")
        for row in rows:
            handle.write(row + "\n")
    return path


def test_ledger_spend_sums_only_that_day(tmp_path):
    path = _ledger(
        tmp_path,
        [
            "2026-12-09,E1,brave,web-search,100,0,0,0.9,estimated,x",
            "2026-12-09T10:00:00Z,E2,llm,m,5,10,10,0,actual,y",
            "2026-12-08,E1,brave,web-search,1000,0,0,9.0,estimated,x",
            "2026-12-09,E3,brave,web-search,10,0,0,bad,estimated,x",
        ],
    )
    assert ledger_spend_on([path, path, str(tmp_path / "missing.csv")], "2026-12-09") == pytest.approx(0.9)


def test_budget_guard_refuses_plan():
    with pytest.raises(BudgetExceeded):
        BudgetGuard(0.009, 0.0).check_plan(3000)  # $27 > $20 per run
    with pytest.raises(BudgetExceeded):
        BudgetGuard(0.009, 29.5).check_plan(100)  # $0.90 > $0.50 left today
    assert BudgetGuard(0.009, 0.0).check_plan(200) == pytest.approx(1.8)


def test_budget_guard_stops_mid_run():
    guard = BudgetGuard(1.0, 27.0)  # 3 USD left today
    for _ in range(3):
        guard.charge()
    with pytest.raises(BudgetExceeded):
        guard.charge()
    assert guard.calls == 3


def test_append_ledger_row_creates_header(tmp_path):
    path = str(tmp_path / "new.csv")
    append_ledger_row(path, {"date": "2026-12-09", "service": "brave", "usd": "0.0090", "calls": 1})
    append_ledger_row(path, {"date": "2026-12-09", "service": "brave", "usd": "0.0180", "calls": 2})
    lines = open(path, encoding="utf-8").read().splitlines()
    assert lines[0].startswith("date,experiment,service")
    assert len(lines) == 3
    assert ledger_spend_on([path], "2026-12-09") == pytest.approx(0.027)


# ---------------------------------------------------------------- Brave cache / client (offline)


def test_brave_client_uses_cache_and_guard(tmp_path):
    cache = BraveCache(str(tmp_path / "cache.json"))
    calls = []
    guard = BudgetGuard(0.009, 0.0)

    def fake_get(url, headers, timeout):
        calls.append(url)
        payload = {"web": {"results": [{"url": "https://a.com/1", "title": "One"}]}}
        return 200, json.dumps(payload).encode()

    client = BraveClient("k", cache, on_paid_call=guard.charge, http_get=fake_get,
                         sleep=lambda s: None, min_interval=0)
    entry, hit = client.search("tequila  site:a.com", 20)
    assert not hit and entry["results"][0]["url"] == "https://a.com/1"
    entry, hit = client.search("tequila site:a.com", 20)
    assert hit and len(calls) == 1 and guard.calls == 1
    # persisted with the key format shared with `wsa evaluate`
    data = json.load(open(tmp_path / "cache.json", encoding="utf-8"))
    assert brave_cache_key("tequila site:a.com", 20) in data
    assert BraveCache(str(tmp_path / "cache.json")).has("tequila site:a.com", 20)


def test_brave_key_matches_evaluate():
    pytest.importorskip("sara.common")
    from wsa.cli.evaluate import _brave_search_cache_key

    assert _brave_search_cache_key(" a  b ", 5) == brave_cache_key("a b", 5)


def test_parse_brave_results_limits_count():
    payload = {"web": {"results": [{"url": f"https://a.com/{i}", "title": "t"} for i in range(30)]}}
    assert len(parse_brave_results(payload, 20)) == 20


def test_count_uncached_calls(tmp_path):
    cache = BraveCache(str(tmp_path / "cache.json"))
    cache.put("agave site:a.com", 20, 200, [])
    sampled = [({"registrable_domain": "a.com"}, [{"query": "agave"}, {"query": "agave blanco"}])]
    assert count_uncached_calls(sampled, cache.has, 20) == (3, 4)


def test_dry_run_counts_cache(tmp_path):
    shard = tmp_path / "fetched" / "shard_00000"
    shard.mkdir(parents=True)
    records = []
    words = [("agave", "blanco"), ("piano", "tuning"), ("garden", "patio")]
    for i in range(3):
        records.append({
            "site_id": f"s{i}", "registrable_domain": f"site{i}.com", "fetch_status": "ok",
            "target_url_template": f"https://site{i}.com/?s={{q}}",
            "website_main_content": f"{words[i][0]} {words[i][0]} {words[i][1]} {words[i][1]} shared shared",
        })
    (shard / "search_actions.jsonl.part").write_text(
        "".join(json.dumps(r) + "\n" for r in records) + '{"torn": ', encoding="utf-8"
    )
    cache_path = str(tmp_path / "cache.json")
    BraveCache(cache_path).put("agave site:site0.com", 20, 200, [])
    BraveCache(cache_path).put("agave", 20, 200, [])
    result = CliRunner().invoke(
        coverage,
        ["--dry-run", "--input-dir", str(tmp_path / "fetched"), "--sites", "3", "--min-sites", "1",
         "--brave-cache", cache_path, "--ledger", str(tmp_path / "costs.csv"),
         "--env-file", str(tmp_path / "none.env")],
    )
    assert result.exit_code == 0, result.output
    assert "sampled: 3" in result.output
    assert "Brave requests planned: 12" in result.output
    assert "uncached: 10" in result.output
    assert "estimate $0.09" in result.output
    assert not os.path.exists(tmp_path / "costs.csv")


def test_dry_run_refuses_over_daily_budget(tmp_path):
    shard = tmp_path / "fetched" / "shard_00000"
    shard.mkdir(parents=True)
    record = {"site_id": "s0", "registrable_domain": "site0.com", "fetch_status": "ok",
              "target_url_template": "https://site0.com/?s={q}",
              "website_main_content": "alpha alpha beta beta"}
    (shard / "search_actions.jsonl").write_text(json.dumps(record) + "\n", encoding="utf-8")
    ledger = _ledger(tmp_path, [f"{utc_today()},E,brave,web-search,1,0,0,29.99,estimated,x"])
    result = CliRunner().invoke(
        coverage,
        ["--dry-run", "--input-dir", str(tmp_path / "fetched"), "--min-sites", "1",
         "--brave-cache", str(tmp_path / "c.json"), "--ledger", ledger,
         "--env-file", str(tmp_path / "none.env")],
    )
    assert result.exit_code != 0
    assert "remaining daily budget" in result.output


def test_dry_run_with_site_ids_uses_listed_sites(tmp_path):
    shard = tmp_path / "fetched" / "shard_00000"
    shard.mkdir(parents=True)
    words = ["agave", "piano", "garden", "violin"]
    records = [
        {"site_id": f"s{i}", "registrable_domain": f"site{i}.com", "fetch_status": "ok",
         "target_url_template": f"https://site{i}.com/?s={{q}}",
         "website_main_content": f"{w} {w} extra{w} extra{w}"}
        for i, w in enumerate(words)
    ]
    (shard / "search_actions.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in records), encoding="utf-8"
    )
    ids = tmp_path / "ids.txt"
    ids.write_text("# frozen\ns3\ts3a\ts3a s3b\ns1\nmissing-id\n", encoding="utf-8")
    result = CliRunner().invoke(
        coverage,
        ["--dry-run", "--input-dir", str(tmp_path / "fetched"), "--site-ids", str(ids),
         "--min-sites", "1", "--brave-cache", str(tmp_path / "c.json"),
         "--ledger", str(tmp_path / "costs.csv"), "--env-file", str(tmp_path / "none.env")],
    )
    assert result.exit_code == 0, result.output
    assert "not in input: 1" in result.output
    assert "skipped (not an ok site in input): missing-id" in result.output
    assert "sampled: 2" in result.output
    assert "Brave requests planned: 8" in result.output
    assert "e.g. site3.com: ['s3a', 's3a s3b']" in result.output
    assert "(1 with frozen queries)" in result.output


def test_query_rule_label_from_header_names_frozen_rules(tmp_path):
    path = tmp_path / "ids.txt"
    path.write_text("# a header\n# query_rule: items\ns0\tfoo\tbar baz\n", encoding="utf-8")
    assert read_query_rule_label(str(path)) == "items"
    plain = tmp_path / "plain.txt"
    plain.write_text("# header\ns0\n# query_rule: late\n", encoding="utf-8")
    assert read_query_rule_label(str(plain)) is None
    planned = [({"site_id": "s0"}, [{"query": "a", "rule": "top1_term"}] * 2)]
    selected, _, _ = select_sites_by_id(planned, read_site_ids(str(path)), 2, "items")
    assert [q["rule"] for q in selected[0][1]] == ["items_1", "items_2"]
