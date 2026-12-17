"""Offline tests for the public service (E42, docs/app/design.md sections 5, 6, 10): SSRF guard,
client ids and budgets, per-host daily cap, denylist, privacy log, headers and routes.
Fake resolvers, fake clocks and fake fetchers; no network."""

import json
import logging
import threading
import warnings
from urllib.error import HTTPError

import pytest

from test_mcp_server import UA, FakeFetcher, write_release
from wsa import site_registry as sr
from wsa import site_search as ss
from wsa import ssrf
from wsa.cli import fetch_sites as fs
from wsa.polite import RobotsCache

pytest.importorskip("mcp")
warnings.filterwarnings("ignore", message=".*httpx.*")
from starlette.testclient import TestClient  # noqa: E402

from wsa import mcp_server  # noqa: E402
from wsa import public_app as pa  # noqa: E402
from wsa import web_pages as wp  # noqa: E402

PUBLIC_IP = "93.184.216.34"
LEGAL = "Michael Dinzinger, Chair of Data Science, University of Passau, Innstraße 43, 94032 Passau, Germany"


@pytest.fixture()
def registry(tmp_path):
    return sr.load_registry(str(write_release(tmp_path / "release")), environ={})


def fake_resolver(table):
    calls = []

    def resolve(host, port):
        calls.append(host)
        value = table[host]
        return value.pop(0) if value and isinstance(value[0], list) else value

    resolve.calls = calls
    return resolve


# ---------------------------------------------------------------- SSRF: address policy


@pytest.mark.parametrize("address", [
    "127.0.0.1", "127.8.9.10", "10.0.0.1", "10.255.1.2", "172.16.0.1", "172.31.255.1",
    "192.168.1.1", "169.254.169.254", "100.64.0.1", "100.127.255.254", "0.0.0.0", "224.0.0.1",
    "239.1.2.3", "240.0.0.1", "255.255.255.255", "192.0.2.1", "198.18.0.1",
    "::1", "::", "fc00::1", "fd12:3456::1", "fe80::1", "ff02::1", "::ffff:127.0.0.1",
    "::ffff:10.0.0.1", "::ffff:169.254.169.254", "64:ff9b::a00:1", "2002:a00:1::1", "::10.0.0.1",
    "2001:db8::1", "not-an-ip",
])
def test_non_public_addresses_refused(address):
    assert ssrf.is_public_address(address) is False


@pytest.mark.parametrize("address", [PUBLIC_IP, "1.1.1.1", "2606:2800:220:1::1",
                                     "::ffff:93.184.216.34", "64:ff9b::5db8:d822"])
def test_public_addresses_allowed(address):
    assert ssrf.is_public_address(address) is True


@pytest.mark.parametrize("url", ["ftp://example.org/", "file:///etc/passwd", "gopher://x/",
                                 "http://example.org:8080/", "https://example.org:22/",
                                 "http://user:pw@example.org/", "http:///nohost", "javascript:alert(1)"])
def test_scheme_port_and_userinfo_refused(url):
    guard = ssrf.SsrfGuard(fake_resolver({"example.org": [PUBLIC_IP]}))
    with pytest.raises(ssrf.BlockedAddress):
        guard.check_url(url)


def test_guard_resolves_and_refuses_any_private_answer():
    guard = ssrf.SsrfGuard(fake_resolver({
        "ok.example": [PUBLIC_IP, "2606:2800:220:1::1"],
        "mixed.example": [PUBLIC_IP, "10.0.0.7"],
        "local.example": ["127.0.0.1"],
        "empty.example": [],
    }))
    assert guard.check_url("https://ok.example/x?q=1") == [PUBLIC_IP, "2606:2800:220:1::1"]
    assert guard.check_url("http://ok.example:80/") == [PUBLIC_IP, "2606:2800:220:1::1"]
    for host in ("mixed.example", "local.example", "empty.example"):
        with pytest.raises(ssrf.BlockedAddress):
            guard.check_url(f"https://{host}/")
    for literal in ("http://127.0.0.1/", "http://[::1]/", "http://169.254.169.254/latest/",
                    "http://10.1.2.3/", "http://[::ffff:10.0.0.1]/"):
        with pytest.raises(ssrf.BlockedAddress):
            guard.check_url(literal)
    infos = guard.connect_addresses("ok.example", 443)
    assert [i[4][0] for i in infos] == [PUBLIC_IP, "2606:2800:220:1::1"]


# ---------------------------------------------------------------- SSRF: fetch path


class NoSocket:
    """Stands in for socket.socket: any connect attempt fails the test."""

    created = []

    def __init__(self, *args, **kwargs):
        NoSocket.created.append(args)
        raise AssertionError("a socket was opened")


def guarded_fetcher(resolver, monkeypatch, robots_calls=None, deny=None):
    fetcher = fs.PoliteFetcher(UA, ssrf_guard=ssrf.SsrfGuard(resolver), deny_host=deny)

    def robots_fetch(url):
        if robots_calls is not None:
            robots_calls.append(url)
        return 404, b"", "HTTP 404"

    fetcher.robots = RobotsCache(robots_fetch, UA)
    monkeypatch.setattr(fs.socket, "socket", NoSocket)
    return fetcher


def test_template_resolving_to_private_is_refused_before_connect(monkeypatch):
    robots = []
    resolver = fake_resolver({"intranet.example": ["10.0.0.5"]})
    fetcher = guarded_fetcher(resolver, monkeypatch, robots)
    requested = []
    monkeypatch.setattr(fetcher, "_request", lambda *a, **k: requested.append(a))
    res = fetcher.get("https://intranet.example/search?q=x")
    assert res["status"] == fs.STATUS_BLOCKED_ADDRESS
    assert requested == [] and robots == []  # not even robots.txt was fetched


@pytest.mark.parametrize("location", ["http://127.0.0.1/admin", "http://internal.example/",
                                      "http://[::1]/", "http://169.254.169.254/latest/meta-data/",
                                      "http://public.example:8080/"])
def test_redirect_to_private_is_refused(monkeypatch, location):
    resolver = fake_resolver({"public.example": [PUBLIC_IP], "internal.example": ["10.1.2.3"]})
    fetcher = guarded_fetcher(resolver, monkeypatch)
    requested = []

    def fake_request(url, max_bytes, interval=None):
        requested.append(url)
        raise HTTPError(url, 302, "Found", {"Location": location}, None)

    monkeypatch.setattr(fetcher, "_request", fake_request)
    res = fetcher.get("https://public.example/search?q=x")
    assert res["status"] == fs.STATUS_BLOCKED_ADDRESS
    assert requested == ["https://public.example/search?q=x"]
    assert res["final_url"] == location


def test_robots_redirect_to_private_is_not_followed(monkeypatch):
    resolver = fake_resolver({"public.example": [PUBLIC_IP]})
    fetcher = fs.PoliteFetcher(UA, ssrf_guard=ssrf.SsrfGuard(resolver))
    requested = []

    def fake_request(url, max_bytes, interval=None):
        requested.append(url)
        raise HTTPError(url, 301, "Moved", {"Location": "http://10.0.0.1/robots.txt"}, None)

    monkeypatch.setattr(fetcher, "_request", fake_request)
    code, body, detail = fetcher._fetch_robots("https://public.example/robots.txt")
    assert code is None and body == b"" and "blocked" in detail
    assert requested == ["https://public.example/robots.txt"]
    assert fetcher.get("https://public.example/s?q=1")["status"] == fs.STATUS_ROBOTS_UNAVAILABLE


def test_dns_rebinding_is_caught_at_connect(monkeypatch):
    # first answer (pre-check) public, second answer (connect) private
    resolver = fake_resolver({"rebind.example": [[PUBLIC_IP], ["10.0.0.9"]]})
    fetcher = guarded_fetcher(resolver, monkeypatch)
    NoSocket.created.clear()
    res = fetcher.get("http://rebind.example/search?q=x")
    assert res["status"] == fs.STATUS_BLOCKED_ADDRESS
    assert NoSocket.created == []
    assert resolver.calls == ["rebind.example", "rebind.example"]


def test_connect_uses_only_checked_addresses(monkeypatch):
    connected = []

    class FakeSock:
        def __init__(self, family, socktype, proto):
            self.family = family

        def settimeout(self, t):
            pass

        def connect(self, sockaddr):
            connected.append(sockaddr)

    monkeypatch.setattr(fs.socket, "socket", FakeSock)
    monkeypatch.setattr(fs._THREAD_LOCAL, "ssrf_guard",
                        ssrf.SsrfGuard(fake_resolver({"ok.example": [PUBLIC_IP]})), raising=False)
    monkeypatch.setattr(fs._THREAD_LOCAL, "dns_pool", None, raising=False)
    fs._create_connection(("ok.example", 443), timeout=5)
    assert connected == [(PUBLIC_IP, 443)]
    with pytest.raises(ssrf.BlockedAddress):
        fs._create_connection(("ok.example", 8443), timeout=5)


def test_denylisted_redirect_hop_is_refused(monkeypatch):
    resolver = fake_resolver({"public.example": [PUBLIC_IP]})
    deny = ss.Denylist(["optout.example"])
    fetcher = guarded_fetcher(resolver, monkeypatch, deny=deny.blocks)

    def fake_request(url, max_bytes, interval=None):
        raise HTTPError(url, 302, "Found", {"Location": "https://www.optout.example/"}, None)

    monkeypatch.setattr(fetcher, "_request", fake_request)
    assert fetcher.get("https://public.example/s?q=1")["status"] == "site_opted_out"


def test_searcher_default_fetcher_has_guard_and_denylist():
    searcher = ss.SiteSearcher(agent=UA, denylist=ss.Denylist(["x.org"]))
    fetcher = searcher.fetcher
    assert isinstance(fetcher.ssrf_guard, ssrf.SsrfGuard)
    assert fetcher.deny_host("www.x.org") is True


# ---------------------------------------------------------------- politeness: cap, denylist, UA


def test_host_daily_cap_301st_search_is_refused(registry):
    now = [0.0]
    lim = ss.SearchLimits(global_per_minute=0, global_per_day=0, client_per_minute=0,
                          client_per_day=0, host_per_day=300)
    fetcher = FakeFetcher()
    searcher = ss.SiteSearcher(lim, fetcher=fetcher, agent=UA, clock=lambda: now[0])
    site = registry.sites["a" * 32]
    for i in range(300):
        assert searcher.search(site, f"q{i}", client=f"c{i}")["status"] == "ok"
    res = searcher.search(site, "one more", client="fresh")
    assert res["status"] == "rate_limited" and "daily limit" in res["error"]
    assert len(fetcher.urls) == 300
    assert searcher.search(registry.sites["b" * 32], "kuchen")["status"] == "ok"  # other host
    now[0] = 86400.5
    assert searcher.search(site, "next day")["status"] == "ok"


def test_denylist_returns_site_opted_out_without_fetch(registry, tmp_path):
    path = tmp_path / "denylist.txt"
    path.write_text("# operators who opted out\nGorillas.org  # mail 2026-12-01\n\n", encoding="utf-8")
    deny = ss.Denylist.from_file(str(path))
    assert deny.blocks("shop.gorillas.org") and deny.blocks("gorillas.org")
    assert not deny.blocks("notgorillas.org") and not deny.blocks("recipes.de")
    assert ss.Denylist.from_env({ss.DENYLIST_ENV: str(path)}).domains == deny.domains
    fetcher = FakeFetcher()
    searcher = ss.SiteSearcher(fetcher=fetcher, agent=UA, denylist=deny)
    for sid in ("a" * 32, "d" * 32):
        res = searcher.search(registry.sites[sid], "gorilla")
        assert res["status"] == "site_opted_out"
    assert fetcher.urls == []
    assert searcher.search(registry.sites["b" * 32], "kuchen")["status"] == "ok"


def test_user_agent_uses_public_url_about_bot():
    agent = ss.user_agent({"WSA_PUBLIC_URL": "https://wsa.example.org/"})
    assert agent == "WebSearchActionsResearchBot/1.0 (+https://wsa.example.org/about#bot)"
    assert ss.user_agent({"WSA_PUBLIC_URL": "https://a.org", "WSA_CONTACT_URL": "https://c.org"}) \
        == "WebSearchActionsResearchBot/1.0 (+https://c.org)"


def test_outbound_request_carries_research_ua(monkeypatch):
    sent = []

    class FakeOpener:
        def open(self, request, timeout):
            sent.append(request.get_header("User-agent"))
            raise HTTPError(request.full_url, 404, "nf", {}, None)

    agent = ss.user_agent({"WSA_PUBLIC_URL": "https://wsa.example.org"})
    fetcher = fs.PoliteFetcher(agent)
    monkeypatch.setattr(fs, "_opener", lambda direct=False: FakeOpener())
    with pytest.raises(HTTPError):
        fetcher._request("https://public.example/", 100)
    assert sent == [agent] and sent[0].endswith("/about#bot)")


# ---------------------------------------------------------------- budgets


def test_eleventh_search_per_minute_is_rate_limited(registry):
    now = [0.0]
    fetcher = FakeFetcher()
    searcher = ss.SiteSearcher(fetcher=fetcher, agent=UA, clock=lambda: now[0])
    site = registry.sites["a" * 32]
    for i in range(10):
        now[0] = i
        assert searcher.search(site, f"q{i}", client="c:one")["status"] == "ok"
    res = searcher.search(site, "q10", client="c:one")
    assert res["status"] == "rate_limited" and len(fetcher.urls) == 10
    assert searcher.search(site, "q10", client="c:two")["status"] == "ok"
    now[0] = 61.0
    assert searcher.search(site, "later", client="c:one")["status"] == "ok"


def test_select_budget_per_client(registry):
    now = [0.0]
    tools = mcp_server.WsaTools(sr.LazyRegistry(lambda: registry),
                                ss.SiteSearcher(fetcher=FakeFetcher(), agent=UA),
                                clock=lambda: now[0])
    for _ in range(20):
        assert "status" not in tools.select_sites("gorilla", client="c:a")
    res = tools.select_sites("gorilla", client="c:a")
    assert res["status"] == "rate_limited" and res["results"] == [] and "selections" in res["error"]
    assert tools.select_sites("gorilla", client="c:b")["results"]
    now[0] = 60.5
    assert tools.select_sites("gorilla", client="c:a")["results"]


def test_limits_from_env_for_public_limits():
    lim = pa.limits_from_env(pa.PublicLimits, {"WSA_MCP_SELECT_CLIENT_PER_MINUTE": "5",
                                               "WSA_MCP_HTTP_CLIENT_PER_MINUTE": "7"})
    assert lim.select_client_per_minute == 5 and lim.http_client_per_minute == 7
    assert mcp_server._limits_from_env({"WSA_MCP_HOST_PER_DAY": "12"}).host_per_day == 12


# ---------------------------------------------------------------- client identity


def test_client_id_trusted_and_untrusted_forwarded():
    ident = pa.ClientIdentity(["10.42.0.0/16"], clock=lambda: 0.0, salt_factory=lambda: b"s" * 32)
    xff = {"x-forwarded-for": "203.0.113.7"}
    assert ident.client_ip("10.42.1.5", xff) == "203.0.113.7"  # peer is the ingress
    assert ident.client_ip("198.51.100.9", xff) == "198.51.100.9"  # spoofed header ignored
    assert ident.client_ip("10.42.1.5", {"x-forwarded-for": "1.2.3.4, 203.0.113.7, 10.42.0.9"}) \
        == "203.0.113.7"  # right-most address outside the trusted range
    assert ident.client_ip("10.42.1.5", {"x-forwarded-for": "garbage"}) == "10.42.1.5"
    assert ident.client_ip("10.42.1.5", {}) == "10.42.1.5"
    spoof_a = ident.client_id("198.51.100.9", {"x-forwarded-for": "1.1.1.1"})
    spoof_b = ident.client_id("198.51.100.9", {"x-forwarded-for": "8.8.8.8"})
    assert spoof_a == spoof_b  # an untrusted peer cannot pick its budget key
    assert ident.client_id("10.42.1.5", {"x-forwarded-for": "1.1.1.1"}) != \
        ident.client_id("10.42.1.5", {"x-forwarded-for": "8.8.8.8"})
    # Cloudflare headers count only with trust_cloudflare
    cf = {"cf-connecting-ip": "203.0.113.9"}
    assert ident.client_ip("198.51.100.9", cf) == "198.51.100.9"
    cf_ident = pa.ClientIdentity(trust_cloudflare=True)
    assert cf_ident.client_ip("198.51.100.9", cf) == "203.0.113.9"


def test_client_id_is_salted_hash_ipv6_64_and_rotates_daily():
    now = [10.0]
    salts = iter([b"a" * 32, b"b" * 32])
    ident = pa.ClientIdentity(clock=lambda: now[0], salt_factory=lambda: next(salts))
    one = ident.client_id("2001:db8:1:2::1", {})
    assert one == ident.client_id("2001:db8:1:2:ffff::9", {})  # same /64
    assert one != ident.client_id("2001:db8:1:3::1", {})
    v4 = ident.client_id("203.0.113.7", {})
    assert "203.0.113.7" not in v4 and v4.startswith("c:") and len(v4) == 26
    assert v4 == ident.client_id("::ffff:203.0.113.7", {})
    now[0] = 86400.0 + 5  # next UTC day: new salt, new id
    assert ident.client_id("203.0.113.7", {}) != v4


# ---------------------------------------------------------------- HTTP app


def ready_tools(registry, fetcher=None, public_limits=None):
    lazy = sr.LazyRegistry(lambda: registry)
    lazy.get(5)
    return mcp_server.WsaTools(lazy, ss.SiteSearcher(fetcher=fetcher or FakeFetcher(), agent=UA),
                               public_limits)


def make_client(tools, *, peer="testclient", token=None, identity=None, environ=None, clock=None):
    server = mcp_server.build_server(tools, identity=identity, environ=environ or {})
    app = mcp_server.http_app(server, token, identity or pa.ClientIdentity(), tools.public_limits)
    if clock is not None:
        app.http_budget = ss.RequestBudget(0, 0, tools.public_limits.http_client_per_minute, 0,
                                           clock=clock)
    return TestClient(app, base_url="http://127.0.0.1:8000", client=(peer, 50000))


MCP_HEADERS = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream"}


def mcp_call(client, method, params, headers=None):
    body = {"jsonrpc": "2.0", "id": 1, "method": method, "params": params}
    res = client.post("/mcp", json=body, headers={**MCP_HEADERS, **(headers or {})})
    if res.status_code != 200:
        return res, None
    text = res.text
    if text.lstrip().startswith("{"):
        return res, json.loads(text)
    data = [line[5:].strip() for line in text.splitlines() if line.startswith("data:")]
    return res, json.loads(data[-1])


def test_mcp_over_http_tools_and_wrong_host(registry):
    fetcher = FakeFetcher()
    with make_client(ready_tools(registry, fetcher)) as client:
        res, msg = mcp_call(client, "tools/list", {})
        assert res.status_code == 200
        assert {t["name"] for t in msg["result"]["tools"]} == {"select_sites", "search_site"}
        _, msg = mcp_call(client, "tools/call",
                          {"name": "search_site", "arguments": {"site_id_or_url": "a" * 32,
                                                                "query": "gorilla"}})
        found = msg["result"]["structuredContent"]["result"]
        assert found["status"] == "ok" and "UNTRUSTED" in found["text"]
        _, msg = mcp_call(client, "tools/call",
                          {"name": "search_site", "arguments": {"site_id_or_url": "https://evil.example/",
                                                                "query": "x"}})
        assert msg["result"]["structuredContent"]["result"]["status"] == "unknown_site"
        bad = client.post("/mcp", json={"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
                          headers={**MCP_HEADERS, "Host": "evil.example"})
        assert bad.status_code in (400, 421)
    assert fetcher.urls == ["https://www.gorillas.org/?s=gorilla"]


def test_access_log_has_no_ip_query_ua_or_client_id(registry, caplog):
    ident = pa.ClientIdentity(["10.42.0.0/16"])
    tools = ready_tools(registry)
    secret_ip, query, ua, ref = "203.0.113.77", "zebra secret family", "SecretAgent/9.9", "https://ref.example/p"
    headers = {"X-Forwarded-For": secret_ip, "User-Agent": ua, "Referer": ref}
    with caplog.at_level(logging.INFO, logger=pa.ACCESS_LOGGER):
        with make_client(tools, peer="10.42.0.3", identity=ident) as client:
            mcp_call(client, "tools/call", {"name": "select_sites", "arguments": {"query": query}},
                     headers)
            mcp_call(client, "tools/call",
                     {"name": "search_site", "arguments": {"site_id_or_url": "a" * 32, "query": query}},
                     headers)
            client.get(f"/?q={query}", headers=headers)
            client.get("/nope/" + query.replace(" ", "-"), headers=headers)
    lines = [r.getMessage() for r in caplog.records if r.name == pa.ACCESS_LOGGER]
    assert len(lines) == 4
    client_id = ident.client_id("10.42.0.3", {"x-forwarded-for": secret_ip})
    for line in lines:
        for secret in (secret_ip, "10.42.0.3", "zebra", ua, "SecretAgent", ref, client_id):
            assert secret not in line
    records = [json.loads(line) for line in lines]
    assert set(records[0]) >= {"time", "route", "status", "latency_ms"}
    assert records[0]["time"].endswith("Z")
    assert records[0]["route"] == "/mcp" and records[0]["tool"] == "select_sites"
    assert records[0]["selector"] == "bm25" and records[0]["cache_hit"] is False
    assert records[1]["tool"] == "search_site" and records[1]["target_domain"] == "gorillas.org"
    assert records[2]["route"] == "/" and records[3]["route"] == "other"


def test_no_cookies_and_security_headers_on_every_route(registry):
    paths = ["/", "/api", "/about", "/index.md", "/api.md", "/about.md", "/llms.txt",
             "/robots.txt", "/healthz", "/readyz", "/mcp", "/does-not-exist", *wp.STATIC_PATHS]
    with make_client(ready_tools(registry)) as client:
        for path in paths:
            res = client.get(path)
            assert "set-cookie" not in res.headers, path
            assert res.headers["content-security-policy"].startswith("default-src 'self'"), path
            assert "frame-ancestors 'none'" in res.headers["content-security-policy"]
            assert res.headers["referrer-policy"] == "no-referrer"
            assert res.headers["x-content-type-options"] == "nosniff"
        res = client.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
                          headers=MCP_HEADERS)
        assert "set-cookie" not in res.headers and "content-security-policy" in res.headers


def test_health_ready_and_robots(registry):
    gate = threading.Event()

    def slow_loader():
        gate.wait(5)
        return registry

    lazy = sr.LazyRegistry(slow_loader).start()
    tools = mcp_server.WsaTools(lazy, ss.SiteSearcher(fetcher=FakeFetcher(), agent=UA))
    with make_client(tools) as client:
        assert client.get("/healthz").json() == {"status": "ok"}
        assert client.get("/readyz").status_code == 503
        gate.set()
        lazy.get(5)
        res = client.get("/readyz")
        assert res.status_code == 200 and res.json() == {"status": "ready"}
        robots = client.get("/robots.txt")
        assert robots.status_code == 200 and robots.headers["content-type"].startswith("text/plain")
        assert "Disallow: /api/" in robots.text and "Disallow: /?q=" in robots.text


def test_pages_link_api_and_escape_config(registry):
    env = {"WSA_PUBLIC_URL": 'https://wsa.example.org/"><script>alert(1)</script>'}
    tools = ready_tools(registry)
    with make_client(tools, environ=env) as client:
        home = client.get("/")
        assert home.status_code == 200 and 'href="/api"' in home.text
        assert home.headers["content-type"].startswith("text/html")
        api = client.get("/api").text
        assert "<script>" not in api and "&lt;script&gt;" in api
        assert "select_sites" in api and "search_site" in api and "claude mcp add" in api
        assert "/mcp" in api and '"mcpServers"' in api
        assert "<td>search_site per client</td><td>10 / minute, 200 / day</td>" in api
        assert "300 searches / day" in api
        about = client.get("/about").text
        assert 'id="bot"' in about and "WebSearchActionsResearchBot" in about
    with make_client(tools, environ={"WSA_PUBLIC_URL": "https://wsa.example.org/"}) as client:
        assert "https://wsa.example.org/mcp" in client.get("/api").text
    with make_client(tools) as client:
        assert "https://&lt;host&gt;/mcp" in client.get("/api").text


def test_markdown_twins_negotiation_and_llms_txt(registry):
    tools = ready_tools(registry)
    with make_client(tools, environ={"WSA_PUBLIC_URL": "https://wsa.example.org"}) as client:
        for path, twin in (("/", "/index.md"), ("/api", "/api.md"), ("/about", "/about.md")):
            page = client.get(path)
            assert page.headers["content-type"] == "text/html; charset=utf-8"
            assert page.headers["link"] == f'<{twin}>; rel="alternate"; type="text/markdown"'
            assert page.headers["vary"] == "Accept"
            md = client.get(twin)
            assert md.status_code == 200 and md.headers["content-type"] == "text/markdown; charset=utf-8"
            assert md.text.startswith("# ")
            neg = client.get(path, headers={"Accept": "text/markdown"})
            assert neg.headers["content-type"] == "text/markdown; charset=utf-8"
            assert neg.headers["vary"] == "Accept" and neg.text == md.text
        api_md = client.get("/api.md").text
        assert "https://wsa.example.org/mcp" in api_md and "search_site per client" in api_md
        assert LEGAL in client.get("/about.md").text
        llms = client.get("/llms.txt")
        assert llms.headers["content-type"] == "text/plain; charset=utf-8"
        for part in ("https://wsa.example.org/index.md", "https://wsa.example.org/api.md",
                     "https://wsa.example.org/about.md", "https://wsa.example.org/mcp",
                     "/api/v1/select", "/api/v1/search", "/api/v1/stream"):
            assert part in llms.text
        agent = client.get("/api?view=agent").text
        assert 'data-view="agent"' in agent and 'id="agent-md"' in agent


def test_wants_markdown():
    assert wp.wants_markdown("text/markdown")
    assert wp.wants_markdown("text/markdown, */*;q=0.8")
    assert wp.wants_markdown("text/markdown, */*")
    assert not wp.wants_markdown("text/html,application/xhtml+xml,*/*;q=0.8")
    assert not wp.wants_markdown("text/html, text/markdown")
    assert not wp.wants_markdown("*/*")
    assert not wp.wants_markdown("")
    assert not wp.wants_markdown("text/markdown;q=0")


def test_static_files_types_and_cache(registry):
    assert {"/static/wsa.css", "/static/uno.css", "/static/wsa.js",
            "/static/fonts/inter-latin-400-normal.woff2", "/static/fonts/OFL.txt"} <= set(wp.STATIC_PATHS)
    version = wp.asset_version()
    with make_client(ready_tools(registry)) as client:
        home = client.get("/").text
        assert f"/static/wsa.css?v={version}" in home and f"/static/wsa.js?v={version}" in home
        css = client.get(f"/static/wsa.css?v={version}")
        assert css.headers["content-type"] == "text/css; charset=utf-8"
        assert css.headers["cache-control"] == "public, max-age=31536000, immutable"
        assert client.get("/static/uno.css?v=old").headers["cache-control"] == "public, max-age=3600"
        js = client.get("/static/wsa.js")
        assert js.headers["content-type"] == "text/javascript; charset=utf-8"
        font = client.get("/static/fonts/inter-latin-400-normal.woff2")
        assert font.headers["content-type"] == "font/woff2" and font.content[:4] == b"wOF2"
        assert font.headers["cache-control"] == "public, max-age=604800"
        assert "SIL OPEN FONT LICENSE" in client.get("/static/fonts/OFL.txt").text.upper()
        assert client.get("/static/nope.css").status_code == 404


def test_site_count_only_when_registry_ready(registry):
    with make_client(ready_tools(registry)) as client:
        n = len(registry.sites)
        assert f'data-sites="{n:,}"' in client.get("/").text
        assert f" {n:,} searchable sites." in client.get("/index.md").text
        assert f" {n:,} searchable sites." in client.get("/llms.txt").text
    with make_client(ready_tools_stub()) as client:
        home = client.get("/")
        assert home.status_code == 200 and 'data-sites=""' in home.text
        assert "searchable sites." not in client.get("/index.md").text
        assert client.get("/about").status_code == 200


def test_pages_have_no_external_assets_or_cookies(registry):
    import re

    with make_client(ready_tools(registry)) as client:
        for path in ("/", "/api", "/about", "/?view=agent"):
            res = client.get(path)
            assert "set-cookie" not in res.headers
            assert "http" not in res.headers["content-security-policy"]
            assert not re.search(r'<(script|link|img|iframe|source)\b[^>]*(src|href)="(https?:)?//', res.text), path
            assert "style=" not in res.text and "<style" not in res.text, path  # CSP: no inline styles
            assert "a research service of the Chair of Data Science, University of Passau" in res.text
        assert LEGAL in client.get("/about").text


def test_home_empty_state_shows_overview_not_skeletons(registry):
    with make_client(ready_tools(registry)) as client:
        home = client.get("/").text
        main = home.split('id="app"', 1)[1].split("</main>", 1)[0]
        assert 'data-state="idle"' in main.split(">", 1)[0]
        # The step overview with "Need" marked as the current step.
        assert 'id="ovw"' in main and 'class="ovw-step here" aria-current="step"' in main
        for step in ("Need", "Select sites", "Search each site"):
            assert step in main
        assert main.index('id="ovw"') < main.index('id="results"')
        # No skeleton rows and no lane hint before the first search.
        assert 'class="sk' not in main and "lane-hint" not in main
        assert '<div class="sel" id="sel" aria-live="polite"></div>' in main
        assert '<div class="lanes" id="lanes"></div>' in main
        css = client.get("/static/wsa.css").text
        assert '[data-state="idle"] .results' in css and '[data-state="run"] .ovw' in css


def test_http_budget_returns_429_and_ignores_spoofed_forwarded(registry):
    now = [0.0]
    tools = ready_tools(registry, public_limits=pa.PublicLimits(http_client_per_minute=3))
    ident = pa.ClientIdentity(["10.42.0.0/16"])
    with make_client(tools, peer="198.51.100.9", identity=ident, clock=lambda: now[0]) as client:
        for i in range(3):  # a new X-Forwarded-For per request does not reset the budget
            assert client.get("/robots.txt", headers={"X-Forwarded-For": f"1.1.1.{i}"}).status_code == 200
        res = client.get("/robots.txt", headers={"X-Forwarded-For": "1.1.1.99"})
        assert res.status_code == 429 and res.headers["retry-after"] == "60"
        assert client.get("/healthz").status_code == 200  # probes are not metered
        now[0] = 61.0
        assert client.get("/robots.txt").status_code == 200
    with make_client(tools, peer="10.42.0.3", identity=ident, clock=lambda: now[0]) as client:
        for i in range(5):  # behind the trusted ingress every client has its own budget
            assert client.get("/robots.txt", headers={"X-Forwarded-For": f"1.1.1.{i}"}).status_code == 200


def test_search_rate_limited_over_mcp_per_forwarded_client(registry):
    tools = ready_tools(registry)
    ident = pa.ClientIdentity(["10.42.0.0/16"])
    args = {"name": "search_site", "arguments": {"site_id_or_url": "a" * 32, "query": "gorilla"}}
    with make_client(tools, peer="10.42.0.3", identity=ident) as client:
        statuses = [mcp_call(client, "tools/call", args, {"X-Forwarded-For": "203.0.113.5"})[1]
                    ["result"]["structuredContent"]["result"]["status"] for _ in range(11)]
        assert statuses == ["ok"] * 10 + ["rate_limited"]
        other = mcp_call(client, "tools/call", args, {"X-Forwarded-For": "203.0.113.6"})[1]
        assert other["result"]["structuredContent"]["result"]["status"] == "ok"


def test_bearer_token_protects_mcp_only(registry):
    with make_client(ready_tools(registry), token="secret-token") as client:
        res = client.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
                          headers=MCP_HEADERS)
        assert res.status_code == 401 and res.headers["www-authenticate"] == "Bearer"
        assert client.get("/healthz").status_code == 200
        res, msg = mcp_call(client, "tools/list", {}, {"Authorization": "Bearer secret-token"})
        assert res.status_code == 200 and len(msg["result"]["tools"]) == 2


def test_serve_refuses_open_bind_without_token_or_public(monkeypatch):
    from click.testing import CliRunner

    monkeypatch.delenv(mcp_server.TOKEN_ENV, raising=False)
    monkeypatch.delenv("WSA_PUBLIC_MODE", raising=False)
    monkeypatch.setattr(mcp_server, "_tools", lambda *a, **k: ready_tools_stub())
    res = CliRunner().invoke(mcp_server.main, ["--env-file", "/nonexistent", "serve", "--transport",
                                               "http", "--host", "0.0.0.0"])
    assert res.exit_code != 0 and "--public" in res.output
    res = CliRunner().invoke(mcp_server.main, ["--env-file", "/nonexistent", "serve", "--transport",
                                               "http", "--trust-forwarded", "not-a-cidr"])
    assert res.exit_code != 0


def ready_tools_stub():
    class Reg:
        def start(self):
            return self

        def ready(self):
            return False

        def failed(self):
            return False

    return mcp_server.WsaTools(Reg(), ss.SiteSearcher(fetcher=FakeFetcher(), agent=UA))
