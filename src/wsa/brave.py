"""Brave Web Search API client with a persistent JSON cache.

The cache file (default ``evaluation/cache/brave_search.json``) is shared with
``wsa evaluate``. Keys are ``sha256("brave-web-search-v1\\0<count>\\0<normalized query>")``,
so an entry written by one command is a cache hit for the other when query and count match.
Brave is a paid API: callers must check a budget (``wsa.coverage.BudgetGuard``) before
calling ``BraveClient.search`` on a cache miss.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
from datetime import UTC, datetime
from typing import Any, Callable, Dict, List, Optional, Tuple
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

BRAVE_WEB_SEARCH_URL = "https://api.search.brave.com/res/v1/web/search"
DEFAULT_BRAVE_SEARCH_CACHE_PATH = os.path.join("evaluation", "cache", "brave_search.json")
BRAVE_MAX_COUNT = 20
DESCRIPTION_MAX_CHARS = 200


def normalize_search_query(query: str) -> str:
    return re.sub(r"\s+", " ", str(query or "").strip())


def brave_cache_key(query: str, count: int) -> str:
    raw_key = f"brave-web-search-v1\0{count}\0{normalize_search_query(query)}"
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()


def resolve_api_key(environ: Optional[Dict[str, str]] = None) -> Optional[str]:
    environ = os.environ if environ is None else environ
    return environ.get("BRAVE_API_KEY") or environ.get("BRAVE_SEARCH_API_KEY") or None


def resolve_cache_path(environ: Optional[Dict[str, str]] = None) -> str:
    environ = os.environ if environ is None else environ
    return environ.get("BRAVE_SEARCH_CACHE_PATH") or DEFAULT_BRAVE_SEARCH_CACHE_PATH


class BraveCache:
    """In-memory view of the JSON cache file; every ``put`` rewrites the file atomically."""

    def __init__(self, path: str) -> None:
        self.path = path
        self._lock = threading.Lock()
        self._data: Dict[str, Any] = {}
        if path and os.path.isfile(path):
            try:
                with open(path, encoding="utf-8") as handle:
                    payload = json.load(handle)
                if isinstance(payload, dict):
                    self._data = payload
            except (OSError, json.JSONDecodeError):
                self._data = {}

    def get(self, query: str, count: int) -> Optional[Dict[str, Any]]:
        entry = self._data.get(brave_cache_key(query, count))
        return entry if isinstance(entry, dict) else None

    def has(self, query: str, count: int) -> bool:
        return self.get(query, count) is not None

    def put(
        self, query: str, count: int, status_code: Optional[int], results: List[Dict[str, str]]
    ) -> Dict[str, Any]:
        entry = {
            "provider": "brave",
            "query": normalize_search_query(query),
            "count": count,
            "cached_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "status_code": status_code,
            "results": results,
        }
        with self._lock:
            self._data[brave_cache_key(query, count)] = entry
            directory = os.path.dirname(self.path)
            if directory:
                os.makedirs(directory, exist_ok=True)
            tmp_path = f"{self.path}.tmp"
            with open(tmp_path, "w", encoding="utf-8") as handle:
                json.dump(self._data, handle, ensure_ascii=False, indent=2, sort_keys=True)
                handle.write("\n")
            os.replace(tmp_path, self.path)
        return entry


def parse_brave_results(payload: Dict[str, Any], count: int) -> List[Dict[str, str]]:
    results: List[Dict[str, str]] = []
    for item in (payload.get("web") or {}).get("results") or []:
        url, title = item.get("url"), item.get("title")
        if not url or not title:
            continue
        description = re.sub(r"\s+", " ", str(item.get("description") or "")).strip()
        results.append(
            {
                "url": str(url),
                "title": re.sub(r"\s+", " ", str(title)).strip(),
                "description": description[:DESCRIPTION_MAX_CHARS],
            }
        )
        if len(results) >= count:
            break
    return results


class BraveError(RuntimeError):
    pass


# http_get(url, headers, timeout) -> (status_code, body bytes); raises HTTPError on 4xx/5xx
HttpGet = Callable[[str, Dict[str, str], float], Tuple[int, bytes]]


def _urlopen_get(url: str, headers: Dict[str, str], timeout: float) -> Tuple[int, bytes]:
    with urlopen(Request(url, headers=headers), timeout=timeout) as response:
        return getattr(response, "status", 200), response.read()


class BraveClient:
    """Cached Brave web search. ``on_paid_call`` runs before every billable HTTP request
    and may raise to stop (budget guard)."""

    def __init__(
        self,
        api_key: Optional[str],
        cache: BraveCache,
        *,
        on_paid_call: Callable[[], None],
        min_interval: float = 1.1,
        timeout: float = 20.0,
        max_retries: int = 3,
        http_get: HttpGet = _urlopen_get,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.api_key = api_key
        self.cache = cache
        self.on_paid_call = on_paid_call
        self.min_interval = min_interval
        self.timeout = timeout
        self.max_retries = max_retries
        self.http_get = http_get
        self.sleep = sleep
        self.clock = clock
        self._last_call = -1e18
        self.paid_calls = 0
        self.cache_hits = 0

    def search(self, query: str, count: int = BRAVE_MAX_COUNT) -> Tuple[Dict[str, Any], bool]:
        """Return (cache entry, cache_hit). Raises BraveError when the request fails."""
        query = normalize_search_query(query)
        entry = self.cache.get(query, count)
        if entry is not None:
            self.cache_hits += 1
            return entry, True
        if not self.api_key:
            raise BraveError("BRAVE_API_KEY is not set")
        url = f"{BRAVE_WEB_SEARCH_URL}?{urlencode({'q': query, 'count': count})}"
        headers = {"Accept": "application/json", "X-Subscription-Token": self.api_key}
        last_error = ""
        for attempt in range(self.max_retries + 1):
            self.on_paid_call()
            wait = self._last_call + self.min_interval - self.clock()
            if wait > 0:
                self.sleep(wait)
            self._last_call = self.clock()
            self.paid_calls += 1
            try:
                status, body = self.http_get(url, headers, self.timeout)
            except HTTPError as exc:
                last_error = f"HTTP {exc.code}"
                if exc.code == 429 or exc.code >= 500:
                    self.sleep(2.0 * (attempt + 1))
                    continue
                raise BraveError(last_error)
            except Exception as exc:  # noqa: BLE001
                last_error = type(exc).__name__
                self.sleep(2.0 * (attempt + 1))
                continue
            payload = json.loads(body.decode("utf-8", errors="replace"))
            results = parse_brave_results(payload, count)
            return self.cache.put(query, count, status, results), False
        raise BraveError(f"Brave request failed after retries ({last_error})")
