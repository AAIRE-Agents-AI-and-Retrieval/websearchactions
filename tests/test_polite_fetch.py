import json
import threading
import time

import pytest

from wsa.cli import fetch_sites as fs
from wsa.polite import (
    ROBOTS_ALLOWED,
    ROBOTS_DISALLOWED,
    ROBOTS_UNREACHABLE,
    HostRateLimiter,
    RobotsCache,
    UserAgentError,
    origin_of,
    product_token,
    resolve_user_agent,
    robots_outcome_for_status,
)

UA = "WebSearchActionsResearchBot/1.0 (+https://example.org/about-crawl)"

ROBOTS = b"""
User-agent: *
Disallow: /private/
Disallow: /*?s=
Allow: /private/open/

User-agent: WebSearchActionsResearchBot
Disallow: /nobot/
Crawl-delay: 5

User-agent: bot
Disallow: /
"""


# ---------------------------------------------------------------- user agent


def test_resolve_user_agent():
    with pytest.raises(UserAgentError):
        resolve_user_agent({})
    assert resolve_user_agent({"WSA_CONTACT_URL": "https://c.example/x"}) == (
        "WebSearchActionsResearchBot/1.0 (+https://c.example/x)"
    )
    env = {
        "WSA_CONTACT_URL": "https://c.example/x",
        "WSA_USER_AGENT": "MyBot/2 (+https://c.example/x)",
    }
    assert resolve_user_agent(env) == "MyBot/2 (+https://c.example/x)"
    with pytest.raises(UserAgentError):
        resolve_user_agent({"WSA_CONTACT_URL": "https://c.example/x", "WSA_USER_AGENT": "MyBot/2"})
    assert product_token(UA) == "WebSearchActionsResearchBot"


# ---------------------------------------------------------------- robots


def test_robots_status_policy_rfc9309():
    assert robots_outcome_for_status(200) == "parse"
    assert robots_outcome_for_status(404) == "allow_all"
    assert robots_outcome_for_status(401) == "allow_all"
    assert robots_outcome_for_status(403) == "allow_all"
    assert robots_outcome_for_status(399) == "allow_all"  # redirect limit exceeded
    assert robots_outcome_for_status(429) == ROBOTS_UNREACHABLE
    assert robots_outcome_for_status(500) == ROBOTS_UNREACHABLE
    assert robots_outcome_for_status(503) == ROBOTS_UNREACHABLE
    assert robots_outcome_for_status(None) == ROBOTS_UNREACHABLE


def test_origin_of():
    assert origin_of("HTTPS://Ex.org:443/a?b") == "https://ex.org"
    assert origin_of("http://ex.org:8080/") == "http://ex.org:8080"
    assert origin_of("ftp://ex.org/") is None
    assert origin_of("not a url") is None


class FakeRobotsFetch:
    def __init__(self, responses):
        self.responses = responses
        self.calls = []

    def __call__(self, url):
        self.calls.append(url)
        code, body = self.responses[url]
        return code, body, f"HTTP {code}"


def test_robots_cache_decisions_and_caching():
    fake = FakeRobotsFetch(
        {
            "https://ex.org/robots.txt": (200, ROBOTS),
            "https://gone.org/robots.txt": (404, b""),
            "https://down.org/robots.txt": (503, b""),
            "https://slow.org/robots.txt": (None, b""),
        }
    )
    cache = RobotsCache(fake, UA)
    # specific group applies (longest UA match), not '*' and not 'bot' substring
    assert cache.check("https://ex.org/nobot/x").state == ROBOTS_DISALLOWED
    assert cache.check("https://ex.org/private/x").state == ROBOTS_ALLOWED
    decision = cache.check("https://ex.org/?s=websearchactions")
    assert decision.state == ROBOTS_ALLOWED and decision.crawl_delay == 5
    assert cache.check("https://gone.org/anything").allowed
    assert cache.check("https://down.org/").state == ROBOTS_UNREACHABLE
    assert cache.check("https://slow.org/").state == ROBOTS_UNREACHABLE
    assert fake.calls.count("https://ex.org/robots.txt") == 1


def test_robots_wildcards_and_longest_match_for_star_group():
    fake = FakeRobotsFetch({"https://ex.org/robots.txt": (200, ROBOTS)})
    cache = RobotsCache(fake, "OtherResearchCrawler/1.0 (+https://x)")
    assert cache.check("https://ex.org/?s=foo").state == ROBOTS_DISALLOWED
    assert cache.check("https://ex.org/private/a").state == ROBOTS_DISALLOWED
    assert cache.check("https://ex.org/private/open/a").state == ROBOTS_ALLOWED
    assert cache.check("https://ex.org/search?q=foo").state == ROBOTS_ALLOWED
    assert cache.check("https://ex.org/robots.txt").state == ROBOTS_ALLOWED


def test_robots_cache_ttl():
    now = [0.0]
    fake = FakeRobotsFetch({"https://ex.org/robots.txt": (404, b"")})
    cache = RobotsCache(fake, UA, ttl_seconds=100, clock=lambda: now[0])
    cache.check("https://ex.org/")
    now[0] = 99
    cache.check("https://ex.org/")
    now[0] = 101
    cache.check("https://ex.org/")
    assert len(fake.calls) == 2


# ---------------------------------------------------------------- rate limiter


def test_rate_limiter_reserves_slots_per_host():
    now = [100.0]
    limiter = HostRateLimiter(1.0, clock=lambda: now[0], sleep=lambda s: None)
    assert limiter.reserve("a.org") == 0
    assert limiter.reserve("A.org") == pytest.approx(1.0)
    assert limiter.reserve("a.org") == pytest.approx(2.0)
    assert limiter.reserve("b.org") == 0
    now[0] = 105.0  # slots in the past do not accumulate
    assert limiter.reserve("a.org") == 0
    assert limiter.reserve("a.org", interval=5) == pytest.approx(1.0)
    assert limiter.reserve("a.org") == pytest.approx(6.0)  # crawl-delay slot respected


def test_rate_limiter_rejects_below_one_second():
    with pytest.raises(ValueError):
        HostRateLimiter(0.5)


def test_rate_limiter_wait_sleeps_reserved_delay():
    sleeps = []
    limiter = HostRateLimiter(2.0, clock=lambda: 0.0, sleep=sleeps.append)
    limiter.wait("a.org")
    limiter.wait("a.org")
    assert sleeps == [pytest.approx(2.0)]


def test_rate_limiter_threads_get_distinct_slots():
    limiter = HostRateLimiter(1.0, clock=lambda: 0.0, sleep=lambda s: None)
    delays = []
    lock = threading.Lock()

    def worker():
        d = limiter.reserve("a.org")
        with lock:
            delays.append(d)

    threads = [threading.Thread(target=worker) for _ in range(20)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sorted(delays) == [float(i) for i in range(20)]


# ---------------------------------------------------------------- fetch-sites (offline)


class FakeFetcher:
    """Stands in for PoliteFetcher.get; maps URL -> outcome status."""

    def __init__(self, statuses):
        self.statuses = statuses
        self.calls = []

    def get(self, url):
        self.calls.append(url)
        status = self.statuses.get(url, fs.STATUS_OK)
        body = b"<html><head><title>T</title></head><body><p>Hello</p></body></html>"
        return {
            "status": status,
            "reason": status,
            "status_code": 200 if status == fs.STATUS_OK else None,
            "final_url": url,
            "redirected_url": None,
            "headers": {"Content-Type": "text/html; charset=utf-8"},
            "content_bytes": body if status == fs.STATUS_OK else b"",
        }


SITE = {
    "site_id": "s1",
    "registrable_domain": "ex.org",
    "website_url": "https://ex.org/",
    "target_url_template": "https://ex.org/?s={search_term_string}",
}


def test_fetch_site_ok_fields_compatible_with_llm():
    record = fs.fetch_site(SITE, FakeFetcher({}), "websearchactions")
    assert record["fetch_status"] == "ok"
    assert record["url_template_fetch_ok"] is True
    assert record["url_template_test_url"] == "https://ex.org/?s=websearchactions"
    assert record["website_title"] == "T"
    for key in ("website_description", "website_main_content", "url_template_test_url_redirected"):
        assert key in record


def test_fetch_site_website_blocked_skips_template():
    fake = FakeFetcher({"https://ex.org/": fs.STATUS_ROBOTS_DISALLOWED})
    record = fs.fetch_site(SITE, fake, "q")
    assert record["fetch_status"] == fs.STATUS_ROBOTS_DISALLOWED
    assert record["url_template_fetch_ok"] is None
    assert record["url_template_fetch_status"] == fs.STATUS_NOT_ATTEMPTED
    assert fake.calls == ["https://ex.org/"]


def test_fetch_site_template_error():
    fake = FakeFetcher({"https://ex.org/?s=q": fs.STATUS_HTTP_ERROR})
    record = fs.fetch_site(SITE, fake, "q")
    assert record["fetch_status"] == fs.STATUS_HTTP_ERROR
    assert record["url_template_fetch_ok"] is False


def test_polite_fetcher_get_honors_robots_without_network(monkeypatch):
    fetcher = fs.PoliteFetcher(UA)
    fetcher.robots = RobotsCache(
        FakeRobotsFetch(
            {
                "https://ex.org/robots.txt": (200, b"User-agent: *\nDisallow: /*?s=\n"),
                "https://down.org/robots.txt": (500, b""),
            }
        ),
        UA,
    )
    requested = []

    def fake_request(url, max_bytes, interval=None):
        requested.append((url, interval))
        return 200, {}, b"ok"

    monkeypatch.setattr(fetcher, "_request", fake_request)
    assert fetcher.get("https://ex.org/?s=x")["status"] == fs.STATUS_ROBOTS_DISALLOWED
    assert fetcher.get("https://down.org/")["status"] == fs.STATUS_ROBOTS_UNAVAILABLE
    assert fetcher.get("https://ex.org/search?q=x")["status"] == fs.STATUS_OK
    assert requested == [("https://ex.org/search?q=x", None)]


def test_run_fetch_one_inflight_site_per_domain():
    sites = [
        {"site_id": f"{d}{i}", "registrable_domain": d} for i in range(3) for d in ("a", "b", "c")
    ]
    active = {}
    max_active = {}
    lock = threading.Lock()

    def work(site):
        d = site["registrable_domain"]
        with lock:
            active[d] = active.get(d, 0) + 1
            max_active[d] = max(max_active.get(d, 0), active[d])
        time.sleep(0.01)
        with lock:
            active[d] -= 1
        return site

    results = []
    n = fs.run_fetch(iter(sites), work, results.append, concurrency=4)
    assert n == 9
    assert sorted(r["site_id"] for r in results) == sorted(s["site_id"] for s in sites)
    assert max_active == {"a": 1, "b": 1, "c": 1}


def test_shard_writer_rotation_and_resume(tmp_path):
    writer = fs.ShardWriter(str(tmp_path), shard_size=2)
    assert writer.recover() == set()
    for i in range(3):
        writer.write({"site_id": f"s{i}"})
    # simulate a crash: shard_00001 is still .part, with a torn last line
    part = tmp_path / "shard_00001" / "search_actions.jsonl.part"
    assert part.exists()
    with open(part, "a") as handle:
        handle.write('{"site_id": "s9"')
    writer._handle.close()

    writer2 = fs.ShardWriter(str(tmp_path), shard_size=2)
    done = writer2.recover()
    assert done == {"s0", "s1", "s2"}
    assert not part.exists()
    assert (tmp_path / "shard_00001" / "search_actions.jsonl").exists()
    writer2.write({"site_id": "s3"})
    writer2.close()
    assert (tmp_path / "shard_00002" / "search_actions.jsonl").exists()

    sites_file = tmp_path / "sites.jsonl"
    sites_file.write_text("".join(json.dumps({"site_id": f"s{i}"}) + "\n" for i in range(5)))
    remaining = [s["site_id"] for s in fs.iter_sites(str(sites_file), done | {"s3"})]
    assert remaining == ["s4"]


def test_fetch_sites_fails_fast_without_contact_url(tmp_path, monkeypatch):
    from click.testing import CliRunner

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("WSA_CONTACT_URL", raising=False)
    monkeypatch.delenv("WSA_USER_AGENT", raising=False)
    result = CliRunner().invoke(fs.fetch_sites, ["toy"])
    assert result.exit_code != 0
    assert "WSA_CONTACT_URL" in result.output


def test_llm_prompt_drops_site_bookkeeping_fields():
    from wsa.cli.llm import _prepare_record_for_prompt

    site = {**SITE, "source_record_ids": ["a"], "sample_website_urls": ["u"], "record_count": 3}
    record = fs.fetch_site(site, FakeFetcher({}), "q")
    prompt_record = _prepare_record_for_prompt(record, 100)
    for key in ("source_record_ids", "sample_website_urls", "record_count", "fetched_at"):
        assert key not in prompt_record
    assert prompt_record["target_url_template"] == SITE["target_url_template"]
    assert prompt_record["url_template_fetch_ok"] is True


# ---------------------------------------------------------------- throughput fixes (E5)


def test_limit_sites_stops_reading_input():
    consumed = []

    def source():
        for i in range(1_000):
            consumed.append(i)
            yield {"site_id": f"s{i}"}

    limited = list(fs.limit_sites(source(), 3))
    assert [s["site_id"] for s in limited] == ["s0", "s1", "s2"]
    assert len(consumed) == 3
    assert len(list(fs.limit_sites(iter([{"a": 1}] * 5), None))) == 5


def test_meta_description_and_title_extraction():
    from wsa.cli.fetch import _extract_meta_description, _extract_title

    page = (
        '<html><head><TITLE lang="en">A &amp; B</TITLE>'
        '<meta property="og:x" content="no">'
        "<meta content='Don\"t stop' NAME='Description'>"
        '<meta name="description" content="second"></head></html>'
    )
    assert _extract_title(page) == "A & B"
    assert _extract_meta_description(page) == 'Don"t stop'
    assert _extract_meta_description('<meta name="description" content="x &gt; y">') == "x > y"
    assert _extract_meta_description('<meta name="keywords" content="a">') is None
    assert _extract_title("<title>never closed") is None


def test_meta_description_is_linear_on_large_pages():
    from wsa.cli.fetch import _extract_meta_description, _extract_title

    # 2000 meta tags without a description plus ~2 MB of markup: the old regex needed
    # minutes here and held the GIL, which stalled every fetch thread.
    page = '<meta property="og:x" content="abc">' * 2000
    page += '<div class="item" data-x="1"><a href="/p">text</a></div>\n' * 35_000
    page += "<title>" * 2000
    started = time.perf_counter()
    assert _extract_meta_description(page) is None
    _extract_title(page)
    assert time.perf_counter() - started < 2.0


class _TrickleServer:
    """Loopback server (127.0.0.1 only, no real network) that answers very slowly."""

    def __init__(self, mode):
        import socket as socket_mod

        self.mode = mode
        self.sock = socket_mod.socket()
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen(8)
        self.port = self.sock.getsockname()[1]
        self.stop = threading.Event()
        threading.Thread(target=self._serve, daemon=True).start()

    def _serve(self):
        while not self.stop.is_set():
            try:
                conn, _ = self.sock.accept()
            except OSError:
                return
            threading.Thread(target=self._handle, args=(conn,), daemon=True).start()

    def _handle(self, conn):
        try:
            conn.recv(65536)
            if self.mode == "body":
                conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: 1000000\r\n\r\n")
                payload = b"x" * 1000
            else:  # headers trickle in
                payload = b"HTTP/1.1 200 OK\r\nX-Slow: " + b"y" * 1000
            for byte in payload:
                if self.stop.is_set():
                    break
                conn.sendall(bytes([byte]))
                time.sleep(0.1)
        except OSError:
            pass
        finally:
            conn.close()

    def close(self):
        self.stop.set()
        self.sock.close()


@pytest.mark.parametrize("mode", ["body", "headers"])
def test_request_deadline_stops_slow_responses(mode):
    server = _TrickleServer(mode)
    try:
        fetcher = fs.PoliteFetcher(UA, timeout=5, request_deadline=1.5)
        fetcher.robots._fetch_fn = lambda url: (404, b"", "HTTP 404")
        started = time.monotonic()
        result = fetcher.get(f"http://127.0.0.1:{server.port}/")
        elapsed = time.monotonic() - started
    finally:
        server.close()
    assert result["status"] == fs.STATUS_TIMEOUT
    assert elapsed < 4.0  # the per-operation timeout (5 s) alone would never end it


def test_dns_lookup_timeout(monkeypatch):
    import socket as socket_mod

    real = socket_mod.getaddrinfo

    def slow_getaddrinfo(host, *args, **kwargs):
        if host == "slow-dns.invalid":
            time.sleep(3)
            raise socket_mod.gaierror("no such host")
        return real(host, *args, **kwargs)

    monkeypatch.setattr(socket_mod, "getaddrinfo", slow_getaddrinfo)
    fetcher = fs.PoliteFetcher(UA, timeout=5, dns_timeout=0.3)
    fetcher.robots._fetch_fn = lambda url: (404, b"", "HTTP 404")
    started = time.monotonic()
    result = fetcher.get("http://slow-dns.invalid/")
    assert result["status"] == fs.STATUS_TIMEOUT
    assert time.monotonic() - started < 2.0


def test_progress_reporter_line():
    import io

    now = [0.0]
    reporter = fs.ProgressReporter(60, stream=io.StringIO(), clock=lambda: now[0])
    for status in ("ok", "ok", "timeout"):
        reporter.record(status)
    now[0] = 30.0
    line = reporter.line()
    assert "3 sites done" in line and "0.10 sites/s" in line
    assert "{'ok': 2, 'timeout': 1}" in line
