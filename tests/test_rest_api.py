"""Offline tests for the REST API and the NDJSON stream (E43, docs/app/design.md section 4).
Fake fetchers, fake resolvers, no network."""

import json
import logging
import warnings

import pytest

from test_mcp_server import PAGE, UA, FakeFetcher, write_release
from test_public_app import fake_resolver, make_client, mcp_call, ready_tools
from wsa import coverage, mcp_server, ssrf
from wsa import public_app as pa
from wsa import site_registry as sr
from wsa import site_search as ss
from wsa.cli import fetch_sites as fs
from wsa.polite import RobotsCache

warnings.filterwarnings("ignore", message=".*httpx.*")


@pytest.fixture()
def registry(tmp_path):
    return sr.load_registry(str(write_release(tmp_path / "release")), environ={})


class HostFetcher(FakeFetcher):
    """FakeFetcher that fails (robots_disallowed) for URLs containing ``fail_for``."""

    def __init__(self, fail_for=""):
        super().__init__()
        self.fail_for = fail_for

    def get(self, url):
        if self.fail_for and self.fail_for in url:
            self.urls.append(url)
            return {"status": "robots_disallowed", "reason": "disallowed by robots.txt",
                    "status_code": None, "final_url": url, "headers": {}, "content_bytes": b""}
        return super().get(url)


def ndjson(res):
    return [json.loads(line) for line in res.text.splitlines() if line.strip()]


def tools_with(registry, searcher):
    lazy = sr.LazyRegistry(lambda: registry)
    lazy.get(5)
    return mcp_server.WsaTools(lazy, searcher)


def test_rest_select_and_budget_429(registry):
    tools = ready_tools(registry, public_limits=pa.PublicLimits(select_client_per_minute=2))
    with make_client(tools) as client:
        res = client.get("/api/v1/select", params={"q": "gorilla families", "k": 2, "language": "en"})
        assert res.status_code == 200
        body = res.json()
        assert body["selector"] == "bm25" and 1 <= len(body["results"]) <= 2
        assert all(r["language"] == "en" for r in body["results"]) and "elapsed_ms" in body
        assert client.get("/api/v1/select", params={"q": "gorilla"}).status_code == 200
        res = client.get("/api/v1/select", params={"q": "gorilla"})  # third in one minute
        assert res.status_code == 429 and res.headers["retry-after"] == "60"
        assert res.json()["status"] == "rate_limited"
    with make_client(ready_tools(registry)) as client:
        assert client.get("/api/v1/select", params={"q": ""}).status_code == 400
        assert client.get("/api/v1/select", params={"q": "x", "k": "abc"}).status_code == 400


def test_rest_search_returns_links_with_text_and_exact_url(registry):
    fetcher = HostFetcher()
    with make_client(ready_tools(registry, fetcher)) as client:
        res = client.post("/api/v1/search", json={"site": "a" * 32, "query": "gorilla birth"})
        assert client.get("/api/v1/search").status_code == 405
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok" and body["http_status"] == 200
    assert body["url"] == fetcher.urls[0] == "https://www.gorillas.org/?s=gorilla+birth"
    assert body["links"] == [
        {"url": "https://www.gorillas.org/2024/05/new-gorilla-birth/", "text": "A new gorilla birth"},
        {"url": "https://www.gorillas.org/families/kwitonda/", "text": "Kwitonda family"}]
    assert isinstance(body["elapsed_ms"], float) and "text" not in body


def test_rest_search_budget_429_unknown_site_and_bad_input(registry):
    with make_client(ready_tools(registry)) as client:
        def post(**body):
            return client.post("/api/v1/search", json=body)

        assert [post(site="a" * 32, query="gorilla").status_code for _ in range(10)] == [200] * 10
        res = post(site="a" * 32, query="gorilla")
        assert res.status_code == 429 and res.headers["retry-after"] == "60"
        assert res.json()["status"] == "rate_limited"
        assert post(site="https://evil.example/", query="x").status_code == 404
        assert post(site="a" * 32, query=" ").status_code == 400
        assert post(site="a" * 32, query="x" * 1000).status_code == 400
        assert client.post("/api/v1/search", content=b"nope").status_code == 400
        assert client.post("/api/v1/search", json={"site": 3}).status_code == 400


def test_rest_search_ssrf_refusal(registry, monkeypatch):
    resolver = fake_resolver({"www.gorillas.org": ["10.0.0.5"]})
    robots = []
    fetcher = fs.PoliteFetcher(UA, ssrf_guard=ssrf.SsrfGuard(resolver))
    fetcher.robots = RobotsCache(lambda url: robots.append(url) or (404, b"", "HTTP 404"), UA)
    requested = []
    monkeypatch.setattr(fetcher, "_request", lambda *a, **k: requested.append(a))
    with make_client(ready_tools(registry, fetcher)) as client:
        res = client.post("/api/v1/search", json={"site": "a" * 32, "query": "gorilla"})
    assert res.status_code == 200 and res.json()["status"] == fs.STATUS_BLOCKED_ADDRESS
    assert res.json()["links"] == [] and requested == [] and robots == []


def test_rest_search_denylist(registry, tmp_path):
    deny = tmp_path / "deny.txt"
    deny.write_text("gorillas.org\n")
    fetcher = HostFetcher()
    searcher = ss.SiteSearcher(fetcher=fetcher, agent=UA, denylist=ss.Denylist.from_file(str(deny)))
    with make_client(tools_with(registry, searcher)) as client:
        res = client.post("/api/v1/search", json={"site": "a" * 32, "query": "gorilla"})
    assert res.json()["status"] == ss.STATUS_OPTED_OUT and fetcher.urls == []


def test_stream_event_order_with_one_failed_site(registry):
    fetcher = HostFetcher(fail_for="recipes.de")
    with make_client(ready_tools(registry, fetcher)) as client:
        res = client.get("/api/v1/stream", params={"q": "gorilla"})
    assert res.status_code == 200 and res.headers["content-type"].startswith("application/x-ndjson")
    events = ndjson(res)
    kinds = [e["event"] for e in events]
    assert kinds[0] == "selected" and kinds[-1] == "done"
    sites = [r["site_id"] for r in events[0]["results"]]
    assert "b" * 32 in sites and len(sites) >= 2
    assert kinds.count("site_started") == len(sites)
    assert kinds.count("site_done") + kinds.count("site_failed") == len(sites)
    for sid in sites:  # started before finished, per site
        order = [e["event"] for e in events if e.get("site_id") == sid]
        assert order[0] == "site_started" and order[1] in ("site_done", "site_failed")
    failed = [e for e in events if e["event"] == "site_failed"]
    assert [e["site_id"] for e in failed] == ["b" * 32]
    assert failed[0]["status"] == "robots_disallowed"
    ok = [e for e in events if e["event"] == "site_done"]
    assert ok and all(e["status"] == "ok" and "elapsed_ms" in e and e["links"] for e in ok)
    assert events[-1]["failed"] == 1 and events[-1]["ok"] == len(sites) - 1
    # no merged or re-scored list: the ranking is exactly the selection
    assert [r["rank"] for r in events[0]["results"]] == list(range(1, len(sites) + 1))


def test_stream_k_is_clamped_to_five(registry):
    seen = []
    tools = ready_tools(registry)
    original = tools.select_sites

    def spy(query, k=10, genre=None, language=None, client="local"):
        seen.append(k)
        return original(query, k, genre, language, client)

    tools.select_sites = spy
    with make_client(tools) as client:
        assert client.get("/api/v1/stream", params={"q": "gorilla", "k": 99}).status_code == 200
        client.get("/api/v1/stream", params={"q": "gorilla"})
        client.get("/api/v1/stream", params={"q": "gorilla", "k": 2})
        assert client.get("/api/v1/stream", params={"q": "gorilla", "k": "x"}).status_code == 400
    assert seen == [5, 5, 2]


def test_stream_select_budget_429_and_per_site_budget(registry):
    tools = ready_tools(registry, public_limits=pa.PublicLimits(select_client_per_minute=1))
    with make_client(tools) as client:
        assert client.get("/api/v1/stream", params={"q": "gorilla"}).status_code == 200
        res = client.get("/api/v1/stream", params={"q": "gorilla"})
        assert res.status_code == 429 and "retry-after" in res.headers
    searcher = ss.SiteSearcher(ss.SearchLimits(client_per_minute=1), fetcher=HostFetcher(), agent=UA)
    with make_client(tools_with(registry, searcher)) as client:
        events = ndjson(client.get("/api/v1/stream", params={"q": "gorilla"}))
        # pre-check: one search left, so k is lowered to 1 and the selected event says why
        assert events[0]["event"] == "selected" and len(events[0]["results"]) == 1
        assert events[0]["budget"] == {"requested_k": 5, "remaining": 1}
        statuses = [e["status"] for e in events if e["event"] in ("site_done", "site_failed")]
        assert statuses == ["ok"]
        res = client.get("/api/v1/stream", params={"q": "gorilla"})  # nothing left: 429 before select
        assert res.status_code == 429 and "retry-after" in res.headers
        assert "search budget exhausted" in res.json()["error"]


def test_stream_without_budget_shortage_has_no_budget_field_and_filters(registry):
    with make_client(ready_tools(registry)) as client:
        events = ndjson(client.get("/api/v1/stream", params={"q": "gorilla", "k": 2, "language": "en"}))
        assert "budget" not in events[0]
        assert events[0]["results"] and all(s["language"] == "en" for s in events[0]["results"])
        events = ndjson(client.get("/api/v1/stream", params={"q": "gorilla", "language": "xx"}))
        assert events[0]["event"] == "selected" and events[0]["results"] == []


def test_request_budget_remaining():
    now = [0.0]
    budget = ss.RequestBudget(global_per_minute=5, global_per_day=0, client_per_minute=3,
                              client_per_day=10, clock=lambda: now[0])
    assert budget.remaining("a") == 3
    budget.take("a")
    budget.take("a")
    assert budget.remaining("a") == 1 and budget.remaining("b") == 3
    budget.take("b")
    budget.take("b")
    assert budget.remaining("b") == 1  # global: 5 - 4
    budget.take("b")
    assert budget.remaining("a") == 0 and budget.remaining("c") == 0
    now[0] = 61.0
    assert budget.remaining("a") == 3
    assert ss.RequestBudget(0, 0, 0, 0).remaining("a") is None


def test_rest_log_has_no_ip_query_ua(registry, caplog):
    ident = pa.ClientIdentity(["10.42.0.0/16"])
    secret_ip, query, ua = "203.0.113.77", "zebra secret family", "SecretAgent/9.9"
    headers = {"X-Forwarded-For": secret_ip, "User-Agent": ua}
    with caplog.at_level(logging.INFO, logger=pa.ACCESS_LOGGER):
        with make_client(ready_tools(registry), peer="10.42.0.3", identity=ident) as client:
            client.get("/api/v1/select", params={"q": query}, headers=headers)
            client.post("/api/v1/search", json={"site": "a" * 32, "query": query}, headers=headers)
            client.get("/api/v1/stream", params={"q": query}, headers=headers)
    lines = [r.getMessage() for r in caplog.records if r.name == pa.ACCESS_LOGGER]
    assert len(lines) == 3
    client_id = ident.client_id("10.42.0.3", {"x-forwarded-for": secret_ip})
    for line in lines:
        for secret in (secret_ip, "10.42.0.3", "zebra", "secret", ua, "SecretAgent", client_id):
            assert secret not in line
    records = [json.loads(line) for line in lines]
    assert [r["route"] for r in records] == ["/api/v1/select", "/api/v1/search", "/api/v1/stream"]
    assert records[0]["tool"] == "select_sites" and records[1]["target_domain"] == "gorillas.org"


def test_rest_and_mcp_share_one_search_budget(registry):
    args = {"name": "search_site", "arguments": {"site_id_or_url": "a" * 32, "query": "gorilla"}}
    with make_client(ready_tools(registry)) as client:
        for _ in range(5):
            mcp_call(client, "tools/call", args)
        codes = [client.post("/api/v1/search", json={"site": "a" * 32, "query": "g"}).status_code
                 for _ in range(6)]
    assert codes == [200] * 5 + [429]


def test_extract_result_links_text_and_urls_agree():
    html = PAGE.decode()
    base = "https://www.gorillas.org/?s=x"
    pairs = coverage.extract_result_links(html, base, "gorillas.org", search_url=base)
    assert [u for u, _ in pairs] == coverage.extract_result_urls(
        html, base, "gorillas.org", search_url=base)
    assert [t for _, t in pairs] == ["A new gorilla birth", "Kwitonda family"]
