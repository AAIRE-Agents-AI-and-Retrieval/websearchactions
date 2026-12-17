"""Polite-crawling building blocks: User-Agent, robots.txt policy, per-host rate limit.

Crawl rules (docs/spec.md section 11): honor robots.txt, send a research User-Agent with a
contact URL, at most 1 request/s per host, log skipped sites with the reason.

robots.txt handling follows RFC 9309:

- 2xx: parse the body (first 500 KiB) and apply the rules. Matching is done by ``protego``
  (longest match wins, ``Allow`` wins ties, ``*`` and ``$`` wildcards). The stdlib
  ``urllib.robotparser`` is not used: it applies first-match order and has no wildcard
  support, so ``Disallow: /*?s=`` (common for search pages) would not block ``/?s=x``.
- 3xx: redirects are followed (up to 5 hops). More hops: treated as unavailable (4xx).
- 4xx except 429: "unavailable" -> every URL on the origin is allowed.
- 429, 5xx, timeouts and network errors: "unreachable" -> the origin is skipped
  (status ``robots_unavailable``). 429 is treated like 5xx for politeness.
- Cache per origin (scheme, host, port) for at most 24 h (RFC 9309 section 2.4).
"""

from __future__ import annotations

import os
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Callable, Dict, Optional, Tuple
from urllib.parse import urlsplit

DEFAULT_USER_AGENT_TEMPLATE = "WebSearchActionsResearchBot/1.0 (+{contact_url})"
USER_AGENT_ENV = "WSA_USER_AGENT"
CONTACT_URL_ENV = "WSA_CONTACT_URL"
ROBOTS_MAX_BYTES = 500 * 1024
ROBOTS_CACHE_TTL_SECONDS = 24 * 3600
ROBOTS_MAX_REDIRECTS = 5

# Robots decision states.
ROBOTS_ALLOWED = "allowed"
ROBOTS_DISALLOWED = "disallowed"
ROBOTS_UNREACHABLE = "unreachable"


class UserAgentError(ValueError):
    pass


def resolve_user_agent(environ: Optional[Dict[str, str]] = None) -> str:
    """Build the crawler User-Agent from the environment; raise if no contact URL is set."""
    environ = os.environ if environ is None else environ
    contact_url = (environ.get(CONTACT_URL_ENV) or "").strip()
    if not contact_url:
        raise UserAgentError(
            f"{CONTACT_URL_ENV} is not set. Set it (e.g. in .env) to a page that explains the "
            "crawl and how to contact the operator."
        )
    user_agent = (environ.get(USER_AGENT_ENV) or "").strip()
    if not user_agent:
        return DEFAULT_USER_AGENT_TEMPLATE.format(contact_url=contact_url)
    if contact_url not in user_agent:
        raise UserAgentError(f"{USER_AGENT_ENV} must contain the {CONTACT_URL_ENV} value.")
    return user_agent


def product_token(user_agent: str) -> str:
    """The robots.txt product token: the User-Agent up to the first ``/`` or space."""
    token = user_agent.strip().split("/", 1)[0].split(" ", 1)[0]
    return token or user_agent


def robots_outcome_for_status(status_code: Optional[int]) -> str:
    """Map the final robots.txt HTTP status to 'parse', 'allow_all' or 'unreachable'.

    ``status_code`` is None for timeouts and network errors. A redirect status here means
    the redirect limit was exceeded, which RFC 9309 lets us treat as unavailable.
    """
    if status_code is None:
        return ROBOTS_UNREACHABLE
    if 200 <= status_code < 300:
        return "parse"
    if 300 <= status_code < 400:
        return "allow_all"
    if status_code == 429:
        return ROBOTS_UNREACHABLE
    if 400 <= status_code < 500:
        return "allow_all"
    return ROBOTS_UNREACHABLE


def origin_of(url: str) -> Optional[str]:
    """``scheme://host[:port]`` of a URL (lowercased), or None."""
    try:
        parts = urlsplit(url)
        port = parts.port
    except ValueError:
        return None
    scheme = parts.scheme.lower()
    host = (parts.hostname or "").lower()
    if scheme not in ("http", "https") or not host:
        return None
    if ":" in host:
        host = f"[{host}]"
    default = 80 if scheme == "http" else 443
    return f"{scheme}://{host}" + (f":{port}" if port and port != default else "")


@dataclass(frozen=True)
class RobotsDecision:
    state: str  # ROBOTS_ALLOWED / ROBOTS_DISALLOWED / ROBOTS_UNREACHABLE
    reason: str
    crawl_delay: Optional[float] = None

    @property
    def allowed(self) -> bool:
        return self.state == ROBOTS_ALLOWED


@dataclass
class _RobotsEntry:
    outcome: str  # 'parse' / 'allow_all' / ROBOTS_UNREACHABLE
    parser: object  # protego.Protego or None
    detail: str
    fetched_at: float


# fetch_fn(robots_url) -> (final status code or None, body bytes, detail string)
RobotsFetchFn = Callable[[str], Tuple[Optional[int], bytes, str]]


class RobotsCache:
    """Thread-safe per-origin robots.txt cache with RFC 9309 failure policy."""

    def __init__(
        self,
        fetch_fn: RobotsFetchFn,
        user_agent: str,
        *,
        ttl_seconds: float = ROBOTS_CACHE_TTL_SECONDS,
        max_entries: int = 100_000,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._fetch_fn = fetch_fn
        self._token = product_token(user_agent)
        self._ttl = ttl_seconds
        self._max_entries = max_entries
        self._clock = clock
        self._entries: OrderedDict[str, _RobotsEntry] = OrderedDict()
        self._lock = threading.Lock()
        self._origin_locks: Dict[str, threading.Lock] = {}

    def _get_entry(self, origin: str) -> _RobotsEntry:
        with self._lock:
            entry = self._entries.get(origin)
            if entry is not None and self._clock() - entry.fetched_at < self._ttl:
                self._entries.move_to_end(origin)
                return entry
            origin_lock = self._origin_locks.setdefault(origin, threading.Lock())
        with origin_lock:
            with self._lock:  # another thread may have filled it meanwhile
                entry = self._entries.get(origin)
                if entry is not None and self._clock() - entry.fetched_at < self._ttl:
                    return entry
            entry = self._load(origin)
            with self._lock:
                self._entries[origin] = entry
                self._entries.move_to_end(origin)
                while len(self._entries) > self._max_entries:
                    old_origin, _ = self._entries.popitem(last=False)
                    self._origin_locks.pop(old_origin, None)
            return entry

    def _load(self, origin: str) -> _RobotsEntry:
        status_code, body, detail = self._fetch_fn(origin + "/robots.txt")
        outcome = robots_outcome_for_status(status_code)
        parser = None
        if outcome == "parse":
            from protego import Protego

            text = body[:ROBOTS_MAX_BYTES].decode("utf-8", errors="replace")
            parser = Protego.parse(text)
        return _RobotsEntry(outcome, parser, f"robots.txt {detail}", self._clock())

    def check(self, url: str) -> RobotsDecision:
        origin = origin_of(url)
        if origin is None:
            return RobotsDecision(ROBOTS_DISALLOWED, "invalid URL for robots check")
        entry = self._get_entry(origin)
        return decide(entry.outcome, entry.parser, url, self._token, entry.detail)


def decide(outcome: str, parser: object, url: str, token: str, detail: str = "") -> RobotsDecision:
    """Turn a cached robots outcome into a decision for one URL."""
    if outcome == ROBOTS_UNREACHABLE:
        return RobotsDecision(ROBOTS_UNREACHABLE, detail or "robots.txt unreachable")
    if outcome == "allow_all" or parser is None:
        return RobotsDecision(ROBOTS_ALLOWED, detail or "robots.txt unavailable (allow all)")
    delay = parser.crawl_delay(token)  # type: ignore[attr-defined]
    if parser.can_fetch(url, token):  # type: ignore[attr-defined]
        return RobotsDecision(ROBOTS_ALLOWED, detail, delay)
    return RobotsDecision(ROBOTS_DISALLOWED, f"disallowed by {detail}", delay)


class HostRateLimiter:
    """Reserve request slots so requests to one host are at least ``interval`` s apart.

    ``reserve`` is the pure timing logic (returns the delay to wait); ``wait`` sleeps.
    """

    def __init__(
        self,
        min_interval: float = 1.0,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if min_interval < 1.0:
            raise ValueError("min_interval must be at least 1.0 s (crawl rule)")
        self.min_interval = min_interval
        self._clock = clock
        self._sleep = sleep
        self._next_slot: Dict[str, float] = {}
        self._lock = threading.Lock()
        self._reservations = 0

    def reserve(self, host: str, interval: Optional[float] = None) -> float:
        interval = max(self.min_interval, interval or 0.0)
        host = host.lower()
        with self._lock:
            now = self._clock()
            start = max(now, self._next_slot.get(host, now))
            self._next_slot[host] = start + interval
            self._reservations += 1
            if self._reservations % 10_000 == 0:
                self._prune(now)
            return start - now

    def _prune(self, now: float) -> None:
        stale = [host for host, slot in self._next_slot.items() if slot < now]
        for host in stale:
            del self._next_slot[host]

    def wait(self, host: str, interval: Optional[float] = None) -> float:
        delay = self.reserve(host, interval)
        if delay > 0:
            self._sleep(delay)
        return delay
