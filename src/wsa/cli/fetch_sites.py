"""``wsa fetch-sites``: polite, resumable fetch of deduplicated sites.

Input: ``datasets/<prefix>/sites/sites.jsonl`` from ``wsa dedup``.
Output: ``datasets/<prefix>/fetched_sites/shard_NNNNN/search_actions.jsonl`` (one line per
site, every status) plus ``skipped.jsonl`` (one line per site that is not ``ok``).
The output layout works with ``wsa llm <prefix> --source-subdir fetched_sites``.

Per site: fetch the website URL; if that is ``ok``, fetch the URL template with a test query.
Every request (each redirect hop and every robots.txt fetch too) is checked against
robots.txt of its origin and waits for the per-host rate limiter.
"""

from __future__ import annotations

import http.client
import itertools
import json
import os
import socket
import sys
import threading
import time
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from concurrent.futures import TimeoutError as FutureTimeout
from datetime import UTC, datetime
from http.client import IncompleteRead, InvalidURL
from typing import Any, Deque, Dict, Iterator, List, Optional, Set, TextIO
from urllib.error import HTTPError
from urllib.parse import urljoin, urlsplit
from urllib.request import HTTPHandler, HTTPSHandler, ProxyHandler, Request, build_opener

import click

from wsa.cli.fetch import (
    DEFAULT_MAX_CONTENT_BYTES,
    DEFAULT_MAX_REDIRECTS,
    DEFAULT_TEST_QUERY,
    DEFAULT_TIMEOUT,
    NoRedirectHandler,
    _decode_content,
    _extract_main_content,
    _extract_meta_description,
    _extract_title,
    _normalize_fetch_url,
    _replace_template_variables,
    _resolve_template_url,
)
from wsa.config import DATASETS_FOLDER
from wsa.env import load_env_file
from wsa.polite import (
    ROBOTS_MAX_BYTES,
    ROBOTS_MAX_REDIRECTS,
    ROBOTS_UNREACHABLE,
    HostRateLimiter,
    RobotsCache,
    UserAgentError,
    resolve_user_agent,
)
from wsa.ssrf import BlockedAddress, SsrfGuard

DEFAULT_CONCURRENCY = 32
DEFAULT_SHARD_SIZE = 1000
DEFAULT_MIN_INTERVAL = 1.0
DEFAULT_MAX_CRAWL_DELAY = 60.0
DEFAULT_MAX_DEFERRED = 50_000
DEFAULT_REQUEST_DEADLINE = 30.0
DEFAULT_DNS_TIMEOUT = 10.0
DEFAULT_PROGRESS_SECONDS = 60.0
OUTPUT_SUBDIR = "fetched_sites"
OUTPUT_FILENAME = "search_actions.jsonl"

# Per-request / per-site status values.
STATUS_OK = "ok"
STATUS_ROBOTS_DISALLOWED = "robots_disallowed"
STATUS_ROBOTS_UNAVAILABLE = "robots_unavailable"
STATUS_HTTP_ERROR = "http_error"
STATUS_TIMEOUT = "timeout"
STATUS_NETWORK_ERROR = "network_error"
STATUS_TOO_MANY_REDIRECTS = "too_many_redirects"
STATUS_INVALID_URL = "invalid_url"
STATUS_NO_TEMPLATE = "no_template"
STATUS_NOT_ATTEMPTED = "not_attempted"
STATUS_ERROR = "error"
STATUS_BLOCKED_ADDRESS = "blocked_address"  # SSRF guard: non-public address, scheme or port
STATUS_OPTED_OUT = "site_opted_out"  # host on the operator opt-out denylist

_THREAD_LOCAL = threading.local()


class RequestDeadlineExceeded(TimeoutError):
    """The total time budget of one request (DNS + connect + TLS + headers + body) ran out."""


class _Watchdog:
    """Shut down the socket of every connection whose request deadline has passed.

    The urllib timeout applies per socket operation, so a server that sends one byte every
    few seconds (body or headers) can hold a worker thread for hours. ``shutdown`` makes the
    blocked ``recv`` in the worker return, and the request fails as a timeout.
    """

    def __init__(self, tick: float = 0.5) -> None:
        self._tick = tick
        self._lock = threading.Lock()
        self._watched: Dict[int, tuple] = {}
        self._thread: Optional[threading.Thread] = None

    def watch(self, conn: http.client.HTTPConnection, deadline: float) -> None:
        with self._lock:
            self._watched[id(conn)] = (deadline, conn)
            if self._thread is None:
                self._thread = threading.Thread(
                    target=self._run, name="wsa-request-watchdog", daemon=True
                )
                self._thread.start()

    def unwatch(self, conn: http.client.HTTPConnection) -> None:
        with self._lock:
            self._watched.pop(id(conn), None)

    def _run(self) -> None:
        while True:
            time.sleep(self._tick)
            now = time.monotonic()
            with self._lock:
                expired = [key for key, (deadline, _) in self._watched.items() if deadline <= now]
                conns = [self._watched.pop(key)[1] for key in expired]
            for conn in conns:
                sock = getattr(conn, "sock", None)
                if sock is None:
                    continue
                try:  # base-class shutdown: also works on an SSLSocket, keeps its state
                    socket.socket.shutdown(sock, socket.SHUT_RDWR)
                except (OSError, ValueError):
                    pass


_WATCHDOG = _Watchdog()


def _resolve(host: str, port: int, timeout: float, lookup=None) -> list:
    """``getaddrinfo`` (or ``lookup()``) with a timeout (it ignores socket timeouts and can
    block for long)."""
    if lookup is None:
        def lookup():
            return socket.getaddrinfo(host, port, 0, socket.SOCK_STREAM)
    pool = getattr(_THREAD_LOCAL, "dns_pool", None)
    if pool is None:
        return lookup()
    future = pool.submit(lookup)
    try:
        return future.result(timeout=max(timeout, 0.0))
    except FutureTimeout:
        future.cancel()  # a lookup that already runs ends in its pool thread; result dropped
        raise TimeoutError(f"DNS lookup timed out after {timeout:.0f} s") from None


def _create_connection(address, timeout=socket._GLOBAL_DEFAULT_TIMEOUT, source_address=None):
    """``socket.create_connection`` with a DNS timeout bounded by the request deadline."""
    host, port = address
    dns_timeout = getattr(_THREAD_LOCAL, "dns_timeout", DEFAULT_DNS_TIMEOUT)
    deadline = getattr(_THREAD_LOCAL, "deadline", None)
    if deadline is not None:
        dns_timeout = min(dns_timeout, deadline - time.monotonic())
    error: Optional[OSError] = None
    guard: Optional[SsrfGuard] = getattr(_THREAD_LOCAL, "ssrf_guard", None)
    if guard is not None:
        # resolve, check and connect to exactly the checked addresses (DNS rebinding)
        infos = _resolve(host, port, dns_timeout, lambda: guard.connect_addresses(host, port))
    else:
        infos = _resolve(host, port, dns_timeout)
    for family, socktype, proto, _, sockaddr in infos:
        sock = None
        try:
            sock = socket.socket(family, socktype, proto)
            if timeout is not socket._GLOBAL_DEFAULT_TIMEOUT:
                sock.settimeout(timeout)
            if source_address:
                sock.bind(source_address)
            sock.connect(sockaddr)
            return sock
        except OSError as exc:
            error = exc
            if sock is not None:
                sock.close()
    raise error if error is not None else OSError("getaddrinfo returned an empty list")


def _prepare_connection(conn: http.client.HTTPConnection) -> None:
    conn._create_connection = _create_connection  # type: ignore[attr-defined]
    deadline = getattr(_THREAD_LOCAL, "deadline", None)
    if deadline is not None:
        _WATCHDOG.watch(conn, deadline)
        _THREAD_LOCAL.connections.append(conn)


class _DeadlineHTTPConnection(http.client.HTTPConnection):
    def connect(self):
        _prepare_connection(self)
        super().connect()


class _DeadlineHTTPSConnection(http.client.HTTPSConnection):
    def connect(self):
        _prepare_connection(self)
        super().connect()


class _DeadlineHTTPHandler(HTTPHandler):
    def http_open(self, req):
        return self.do_open(_DeadlineHTTPConnection, req)


class _DeadlineHTTPSHandler(HTTPSHandler):
    def https_open(self, req):
        return self.do_open(_DeadlineHTTPSConnection, req, context=self._context)


def _opener(direct: bool = False):
    """The thread's opener; ``direct`` ignores proxy environment variables (SSRF-guarded
    fetches must connect to the checked address, not to a proxy)."""
    name = "opener_direct" if direct else "opener"
    opener = getattr(_THREAD_LOCAL, name, None)
    if opener is None:
        handlers = [NoRedirectHandler(), _DeadlineHTTPHandler(), _DeadlineHTTPSHandler()]
        if direct:
            handlers.insert(0, ProxyHandler({}))
        opener = build_opener(*handlers)
        setattr(_THREAD_LOCAL, name, opener)
    return opener


def _is_timeout(exc: BaseException) -> bool:
    if isinstance(exc, (TimeoutError, socket.timeout)):
        return True
    return isinstance(getattr(exc, "reason", None), (TimeoutError, socket.timeout))


def _outcome(status, reason, url, current_url, status_code=None, headers=None, body=b""):
    return {
        "status": status,
        "reason": reason,
        "status_code": status_code,
        "final_url": current_url,
        "redirected_url": current_url if current_url != url else None,
        "headers": headers or {},
        "content_bytes": body,
    }


class PoliteFetcher:
    """HTTP GET with robots.txt checks and per-host rate limiting on every hop."""

    def __init__(
        self,
        user_agent: str,
        *,
        timeout: int = DEFAULT_TIMEOUT,
        max_redirects: int = DEFAULT_MAX_REDIRECTS,
        max_content_bytes: int = DEFAULT_MAX_CONTENT_BYTES,
        min_interval: float = DEFAULT_MIN_INTERVAL,
        max_crawl_delay: float = DEFAULT_MAX_CRAWL_DELAY,
        limiter: Optional[HostRateLimiter] = None,
        request_deadline: float = DEFAULT_REQUEST_DEADLINE,
        dns_timeout: float = DEFAULT_DNS_TIMEOUT,
        dns_threads: int = 64,
        ssrf_guard: Optional[SsrfGuard] = None,
        deny_host=None,
    ) -> None:
        """``ssrf_guard`` (public service): refuse hops to non-public addresses, other schemes
        and ports, checked before robots.txt and again at connect. ``deny_host(host) -> bool``:
        refuse hops to opted-out hosts (status ``site_opted_out``)."""
        self.user_agent = user_agent
        self.ssrf_guard = ssrf_guard
        self.deny_host = deny_host
        self.timeout = timeout
        self.request_deadline = request_deadline
        self.dns_timeout = dns_timeout
        self.dns_pool = ThreadPoolExecutor(max_workers=dns_threads, thread_name_prefix="wsa-dns")
        self.max_redirects = max_redirects
        self.max_content_bytes = max_content_bytes
        self.max_crawl_delay = max_crawl_delay
        self.limiter = limiter or HostRateLimiter(min_interval)
        self.robots = RobotsCache(self._fetch_robots, user_agent)

    # -- raw single request (no robots check), rate limited
    def _request(self, url: str, max_bytes: int, interval: Optional[float] = None):
        host = (urlsplit(url).hostname or "").lower()
        self.limiter.wait(host, interval)
        request = Request(
            url,
            headers={
                "User-Agent": self.user_agent,
                "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
                "Connection": "close",
            },
        )
        deadline = time.monotonic() + self.request_deadline
        _THREAD_LOCAL.deadline = deadline
        _THREAD_LOCAL.dns_timeout = self.dns_timeout
        _THREAD_LOCAL.dns_pool = self.dns_pool
        _THREAD_LOCAL.connections = []
        _THREAD_LOCAL.ssrf_guard = self.ssrf_guard
        try:
            with _opener(self.ssrf_guard is not None).open(request, timeout=self.timeout) as response:
                chunks: List[bytes] = []
                read = 0
                while read < max_bytes:
                    if time.monotonic() >= deadline:
                        raise RequestDeadlineExceeded("total request deadline exceeded")
                    try:
                        # read1 returns what has arrived; read(n) blocks until n bytes came.
                        chunk = response.read1(min(65536, max_bytes - read))
                    except IncompleteRead as exc:
                        chunk = exc.partial
                    if not chunk:
                        break
                    chunks.append(chunk)
                    read += len(chunk)
                return response.getcode(), dict(response.headers.items()), b"".join(chunks)
        except OSError as exc:
            if time.monotonic() >= deadline and not isinstance(exc, HTTPError):
                # the watchdog shut the socket down (or a socket timeout hit the deadline)
                raise RequestDeadlineExceeded("total request deadline exceeded") from None
            raise
        finally:
            for conn in _THREAD_LOCAL.connections:
                _WATCHDOG.unwatch(conn)
            _THREAD_LOCAL.deadline = None
            _THREAD_LOCAL.connections = []
            _THREAD_LOCAL.ssrf_guard = None

    def _hop_refusal(self, url: str) -> Optional[tuple]:
        """``(status, reason)`` if this hop must not be fetched, else None."""
        if self.deny_host is not None:
            host = (urlsplit(url).hostname or "").lower()
            if host and self.deny_host(host):
                return STATUS_OPTED_OUT, "host opted out of WebSearchActions"
        if self.ssrf_guard is not None:
            try:
                self.ssrf_guard.check_url(url)
            except BlockedAddress as exc:
                return STATUS_BLOCKED_ADDRESS, f"blocked: {exc}"
        return None

    def _fetch_robots(self, robots_url: str):
        current = robots_url
        for _ in range(ROBOTS_MAX_REDIRECTS + 1):
            refused = self._hop_refusal(current)
            if refused:
                return None, b"", refused[1]  # robots.txt unreachable: the origin is skipped
            try:
                code, _, body = self._request(current, ROBOTS_MAX_BYTES)
                return code, body, f"HTTP {code}"
            except HTTPError as exc:
                location = exc.headers.get("Location") if exc.headers else None
                if exc.code in (301, 302, 303, 307, 308) and location:
                    current = urljoin(current, location)
                    continue
                return exc.code, b"", f"HTTP {exc.code}"
            except Exception as exc:  # noqa: BLE001 - every failure is "unreachable"
                kind = "timeout" if _is_timeout(exc) else type(exc).__name__
                return None, b"", f"fetch failed ({kind})"
        return 399, b"", "too many redirects"  # RFC 9309: may be treated as unavailable

    def get(self, url: str) -> Dict[str, Any]:
        current = url
        for _ in range(self.max_redirects + 1):
            refused = self._hop_refusal(current)  # before robots.txt: no request to the host
            if refused:
                return _outcome(refused[0], refused[1], url, current)
            decision = self.robots.check(current)
            if decision.state == ROBOTS_UNREACHABLE:
                return _outcome(STATUS_ROBOTS_UNAVAILABLE, decision.reason, url, current)
            if not decision.allowed:
                return _outcome(STATUS_ROBOTS_DISALLOWED, decision.reason, url, current)
            interval = None
            if decision.crawl_delay:
                interval = min(float(decision.crawl_delay), self.max_crawl_delay)
            try:
                code, headers, body = self._request(current, self.max_content_bytes, interval)
                status = STATUS_OK if code == 200 else STATUS_HTTP_ERROR
                return _outcome(status, f"HTTP {code}", url, current, code, headers, body)
            except HTTPError as exc:
                headers = dict(exc.headers.items()) if exc.headers else {}
                location = headers.get("Location") or headers.get("location")
                if exc.code in (301, 302, 303, 307, 308) and location:
                    current = urljoin(current, location)
                    continue
                return _outcome(
                    STATUS_HTTP_ERROR, f"HTTP {exc.code}", url, current, exc.code, headers
                )
            except BlockedAddress as exc:  # connect-time re-check (DNS answer changed)
                return _outcome(STATUS_BLOCKED_ADDRESS, f"blocked: {exc}", url, current)
            except (InvalidURL, ValueError) as exc:
                return _outcome(STATUS_INVALID_URL, type(exc).__name__, url, current)
            except Exception as exc:  # noqa: BLE001
                if _is_timeout(exc):
                    return _outcome(STATUS_TIMEOUT, "timeout", url, current)
                reason = str(getattr(exc, "reason", exc))[:200]
                return _outcome(STATUS_NETWORK_ERROR, reason, url, current)
        return _outcome(STATUS_TOO_MANY_REDIRECTS, "too many redirects", url, current)


def _website_url_for(site: Dict[str, Any]) -> Optional[str]:
    website_url = site.get("website_url")
    if website_url:
        return website_url
    template = site.get("target_url_template") or ""
    try:
        parts = urlsplit(template)
    except ValueError:
        return None
    if parts.scheme and parts.netloc:
        return f"{parts.scheme}://{parts.netloc}/"
    return None


def fetch_site(site: Dict[str, Any], fetcher: PoliteFetcher, test_query: str) -> Dict[str, Any]:
    """Fetch one site and return the output record (input fields plus fetch fields)."""
    record = dict(site)
    record.update(
        {
            "website_url_redirected": None,
            "website_title": None,
            "website_description": None,
            "website_main_content": None,
            "url_template_test_query": test_query,
            "url_template_test_url": None,
            "url_template_fetch_ok": None,
            "url_template_test_url_redirected": None,
            "website_fetch_status": STATUS_NOT_ATTEMPTED,
            "website_status_code": None,
            "url_template_fetch_status": STATUS_NOT_ATTEMPTED,
            "url_template_status_code": None,
        }
    )
    website_url = _website_url_for(site)
    template = site.get("target_url_template")
    if not template:
        status, reason = STATUS_NO_TEMPLATE, "site has no target_url_template"
    elif not website_url:
        status, reason = STATUS_INVALID_URL, "no website URL"
    else:
        website = fetcher.get(_normalize_fetch_url(website_url))
        record["website_fetch_status"] = website["status"]
        record["website_status_code"] = website["status_code"]
        status, reason = website["status"], f"website: {website['reason']}"
        if website["status"] == STATUS_OK:
            html_text = _decode_content(website["content_bytes"], website["headers"])
            record["website_url_redirected"] = website["redirected_url"]
            record["website_title"] = _extract_title(html_text)
            record["website_description"] = _extract_meta_description(html_text)
            record["website_main_content"] = _extract_main_content(html_text)

            test_url = _normalize_fetch_url(
                _replace_template_variables(
                    _resolve_template_url(template, website_url), test_query
                )
            )
            record["url_template_test_url"] = test_url
            result = fetcher.get(test_url)
            record["url_template_fetch_status"] = result["status"]
            record["url_template_status_code"] = result["status_code"]
            record["url_template_fetch_ok"] = result["status"] == STATUS_OK
            record["url_template_test_url_redirected"] = result["redirected_url"]
            status, reason = result["status"], f"template: {result['reason']}"
    record["fetch_status"] = status
    record["fetch_reason"] = reason
    record["fetched_at"] = datetime.now(UTC).isoformat(timespec="seconds")
    return record


def safe_fetch_site(
    site: Dict[str, Any], fetcher: PoliteFetcher, test_query: str
) -> Dict[str, Any]:
    """``fetch_site`` that turns unexpected exceptions into an ``error`` status record."""
    try:
        return fetch_site(site, fetcher, test_query)
    except Exception as exc:  # noqa: BLE001
        record = dict(site)
        record.update(
            {
                "url_template_fetch_ok": None,
                "fetch_status": STATUS_ERROR,
                "fetch_reason": f"{type(exc).__name__}: {exc}"[:300],
                "fetched_at": datetime.now(UTC).isoformat(timespec="seconds"),
            }
        )
        return record


# ---------------------------------------------------------------- shard output / resume


class ShardWriter:
    """Append records to ``shard_NNNNN/search_actions.jsonl.part``; rotate every N records.

    A finished shard is renamed to ``search_actions.jsonl`` so downstream steps only see
    complete files. ``recover`` turns leftover ``.part`` files from a crash into final files
    (dropping a torn last line) and returns the site ids already written.
    """

    def __init__(self, root: str, shard_size: int) -> None:
        self.root = root
        self.shard_size = shard_size
        self._handle = None
        self._count = 0
        self._next_index = 0
        self._part_path: Optional[str] = None

    def _shard_dirs(self) -> List[str]:
        if not os.path.isdir(self.root):
            return []
        return sorted(
            name
            for name in os.listdir(self.root)
            if name.startswith("shard_") and os.path.isdir(os.path.join(self.root, name))
        )

    def recover(self) -> Set[str]:
        done: Set[str] = set()
        max_index = -1
        for name in self._shard_dirs():
            max_index = max(max_index, int(name.split("_", 1)[1]))
            final_path = os.path.join(self.root, name, OUTPUT_FILENAME)
            part_path = final_path + ".part"
            if os.path.isfile(part_path):
                good = []
                with open(part_path, encoding="utf-8") as handle:
                    for line in handle:
                        try:
                            json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        if line.endswith("\n"):
                            good.append(line)
                with open(part_path, "w", encoding="utf-8") as handle:
                    handle.writelines(good)
                if good:
                    os.replace(part_path, final_path)
                else:
                    os.remove(part_path)
            if os.path.isfile(final_path):
                with open(final_path, encoding="utf-8") as handle:
                    for line in handle:
                        if line.strip():
                            sid = json.loads(line).get("site_id")
                            if sid:
                                done.add(sid)
        self._next_index = max_index + 1
        return done

    def write(self, record: Dict[str, Any]) -> None:
        if self._handle is None:
            shard_dir = os.path.join(self.root, f"shard_{self._next_index:05d}")
            self._next_index += 1
            os.makedirs(shard_dir, exist_ok=True)
            self._part_path = os.path.join(shard_dir, OUTPUT_FILENAME + ".part")
            self._handle = open(self._part_path, "a", encoding="utf-8")
            self._count = 0
        self._handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        self._handle.flush()
        self._count += 1
        if self._count >= self.shard_size:
            self.close()

    def close(self) -> None:
        if self._handle is None:
            return
        self._handle.close()
        self._handle = None
        assert self._part_path is not None
        os.replace(self._part_path, self._part_path[: -len(".part")])
        self._part_path = None


def iter_sites(path: str, done: Set[str]) -> Iterator[Dict[str, Any]]:
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            site = json.loads(line)
            if site.get("site_id") in done:
                continue
            yield site


def _domain_key(site: Dict[str, Any]) -> str:
    return site.get("registrable_domain") or site.get("site_id") or ""


def limit_sites(sites: Iterator[Dict[str, Any]], limit: Optional[int]) -> Iterator[Dict[str, Any]]:
    """The first ``limit`` sites; stops reading the input after them (None = all)."""
    return sites if limit is None else itertools.islice(sites, limit)


class ProgressReporter:
    """Count finished sites by status; a background thread prints a line every N seconds."""

    def __init__(
        self,
        interval: float = DEFAULT_PROGRESS_SECONDS,
        stream: Optional[TextIO] = None,
        clock=time.monotonic,
        label: str = "fetch-sites",
    ) -> None:
        self.label = label
        self.interval = interval
        self.stream = stream
        self.clock = clock
        self.counts: Dict[str, int] = {}
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._started = clock()
        self._last = (self._started, 0)

    def record(self, status: str) -> None:
        with self._lock:
            self.counts[status] = self.counts.get(status, 0) + 1

    def line(self) -> str:
        now = self.clock()
        with self._lock:
            counts = dict(sorted(self.counts.items()))
        done = sum(counts.values())
        last_time, last_done = self._last
        self._last = (now, done)
        rate = done / max(now - self._started, 1e-9)
        recent = (done - last_done) / max(now - last_time, 1e-9)
        return (
            f"[{self.label}] {done:,} sites done, {rate:.2f} sites/s "
            f"(last {now - last_time:.0f} s: {recent:.2f}/s), status: {counts}"
        )

    def _run(self) -> None:
        while not self._stop.wait(self.interval):
            print(self.line(), file=self.stream or sys.stderr, flush=True)

    def __enter__(self) -> ProgressReporter:
        self._started = self.clock()
        self._last = (self._started, 0)
        self._thread = threading.Thread(target=self._run, name="wsa-progress", daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join()


def run_fetch(
    sites: Iterator[Dict[str, Any]],
    work,
    on_result,
    *,
    concurrency: int,
    max_deferred: int = DEFAULT_MAX_DEFERRED,
) -> int:
    """Run ``work(site)`` for every site with at most one in-flight site per domain.

    Sites whose domain is busy wait in a per-domain queue, so worker threads do not block
    on the per-host rate limiter for the same domain. Returns the number of sites done.
    """
    busy: Set[str] = set()
    deferred: Dict[str, Deque[Dict[str, Any]]] = {}
    deferred_count = 0
    inflight: Dict[Any, str] = {}
    finished = 0
    exhausted = False
    with ThreadPoolExecutor(max_workers=concurrency) as pool:

        def submit(site):
            key = _domain_key(site)
            busy.add(key)
            inflight[pool.submit(work, site)] = key

        while True:
            while not exhausted and len(inflight) < concurrency and deferred_count < max_deferred:
                try:
                    site = next(sites)
                except StopIteration:
                    exhausted = True
                    break
                key = _domain_key(site)
                if key in busy:
                    deferred.setdefault(key, deque()).append(site)
                    deferred_count += 1
                else:
                    submit(site)
            if not inflight:
                if exhausted:
                    break
                continue
            done, _ = wait(list(inflight), return_when=FIRST_COMPLETED)
            for future in done:
                key = inflight.pop(future)
                busy.discard(key)
                on_result(future.result())
                finished += 1
                queue = deferred.get(key)
                if queue:
                    submit(queue.popleft())
                    deferred_count -= 1
                    if not queue:
                        del deferred[key]
    return finished


@click.command(name="fetch-sites")
@click.argument("prefix", type=str)
@click.option(
    "--sites-file", type=str, default=None, help="Default: datasets/<prefix>/sites/sites.jsonl"
)
@click.option("--output-subdir", type=str, default=OUTPUT_SUBDIR, show_default=True)
@click.option(
    "--concurrency",
    type=int,
    default=DEFAULT_CONCURRENCY,
    show_default=True,
    help="Global number of sites fetched in parallel.",
)
@click.option(
    "--min-interval",
    type=float,
    default=DEFAULT_MIN_INTERVAL,
    show_default=True,
    help="Seconds between requests to one host (>= 1).",
)
@click.option(
    "--max-crawl-delay",
    type=float,
    default=DEFAULT_MAX_CRAWL_DELAY,
    show_default=True,
    help="Cap for a robots.txt Crawl-delay.",
)
@click.option("--shard-size", type=int, default=DEFAULT_SHARD_SIZE, show_default=True)
@click.option("--timeout", type=int, default=DEFAULT_TIMEOUT, show_default=True)
@click.option("--max-redirects", type=int, default=DEFAULT_MAX_REDIRECTS, show_default=True)
@click.option("--test-query", type=str, default=DEFAULT_TEST_QUERY, show_default=True)
@click.option("--max-content-bytes", type=int, default=DEFAULT_MAX_CONTENT_BYTES, show_default=True)
@click.option("--limit", type=int, default=None, help="Fetch at most N new sites (for trial runs).")
@click.option(
    "--request-deadline",
    type=float,
    default=DEFAULT_REQUEST_DEADLINE,
    show_default=True,
    help="Total seconds for one request (DNS, connect, TLS, headers, body); "
    "--timeout is per socket operation.",
)
@click.option(
    "--dns-timeout",
    type=float,
    default=DEFAULT_DNS_TIMEOUT,
    show_default=True,
    help="Seconds to wait for one DNS lookup.",
)
@click.option(
    "--progress-seconds",
    type=float,
    default=DEFAULT_PROGRESS_SECONDS,
    show_default=True,
    help="Print a progress line to stderr every N seconds.",
)
def fetch_sites(
    prefix: str,
    sites_file: Optional[str],
    output_subdir: str,
    concurrency: int,
    min_interval: float,
    max_crawl_delay: float,
    shard_size: int,
    timeout: int,
    max_redirects: int,
    test_query: str,
    max_content_bytes: int,
    limit: Optional[int],
    request_deadline: float,
    dns_timeout: float,
    progress_seconds: float,
) -> None:
    """
    Politely fetch deduplicated sites (robots.txt, research User-Agent, 1 req/s per host).
    """
    load_env_file()
    try:
        user_agent = resolve_user_agent()
    except UserAgentError as exc:
        raise click.ClickException(str(exc))
    if min_interval < 1.0:
        raise click.ClickException("--min-interval must be >= 1.0 (crawl rule)")

    sites_file = sites_file or os.path.join(DATASETS_FOLDER, prefix, "sites", "sites.jsonl")
    if not os.path.isfile(sites_file):
        raise click.ClickException(f"Sites file not found: {sites_file} (run `wsa dedup {prefix}`)")
    out_root = os.path.join(DATASETS_FOLDER, prefix, output_subdir)
    os.makedirs(out_root, exist_ok=True)

    writer = ShardWriter(out_root, shard_size)
    done = writer.recover()
    click.echo(f"Resuming: {len(done):,} sites already fetched in {out_root}")
    click.echo("User-Agent and contact URL taken from the environment.")

    fetcher = PoliteFetcher(
        user_agent,
        timeout=timeout,
        max_redirects=max_redirects,
        max_content_bytes=max_content_bytes,
        min_interval=min_interval,
        max_crawl_delay=max_crawl_delay,
        request_deadline=request_deadline,
        dns_timeout=dns_timeout,
        dns_threads=max(64, concurrency),
    )
    sites = limit_sites(iter_sites(sites_file, done), limit)

    progress = ProgressReporter(progress_seconds)
    skipped_path = os.path.join(out_root, "skipped.jsonl")
    with open(skipped_path, "a", encoding="utf-8") as skipped, progress:

        def on_result(record: Dict[str, Any]) -> None:
            writer.write(record)
            status = record["fetch_status"]
            progress.record(status)
            if status != STATUS_OK:
                skipped.write(
                    json.dumps(
                        {
                            "site_id": record.get("site_id"),
                            "registrable_domain": record.get("registrable_domain"),
                            "status": status,
                            "reason": record.get("fetch_reason"),
                            "website_url": record.get("website_url"),
                            "url_template_test_url": record.get("url_template_test_url"),
                            "fetched_at": record.get("fetched_at"),
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                skipped.flush()

        try:
            total = run_fetch(
                sites,
                lambda site: safe_fetch_site(site, fetcher, test_query),
                on_result,
                concurrency=concurrency,
            )
        finally:
            writer.close()
    click.echo(progress.line(), err=True)
    click.echo(f"Done. Fetched {total:,} sites: {dict(sorted(progress.counts.items()))}")
