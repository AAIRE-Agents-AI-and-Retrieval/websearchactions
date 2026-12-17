"""Public-service layer of ``wsa-mcp serve --transport http`` (docs/app/design.md sections 5, 6).

Client identity
    client id = HMAC-SHA256(daily random salt, client IP), IPv6 truncated to /64. The salt is
    random, in memory only and rotates at each UTC day (lost on restart). The client IP is the
    socket peer; ``X-Forwarded-For`` counts only when the peer is in a ``--trust-forwarded``
    CIDR (the ingress controller), and then the right-most address outside the trusted CIDRs
    is used. Behind the Cloudflare Worker, ``EdgeLockMiddleware`` (env ``WSA_EDGE_SECRET_SHA256``,
    ``WSA_LOCKED_HOSTS``) takes the IP from ``x-ourrs-client-ip`` after a valid ``x-ours-edge``
    header and redirects other requests to a locked host. ``--trust-cloudflare`` keeps the Cloudflare headers (tunnel deployments).

Budgets (``PublicLimits``, env ``WSA_MCP_<FIELD>``)
    select per client 20/min and 300/day, global 60/min; any HTTP request per client 120/min
    (HTTP 429). Search budgets are in ``wsa.site_search.SearchLimits``.

Logging
    No uvicorn access log. One JSON line per request on the logger ``wsa.access``: UTC time,
    route (known routes only, else ``other``), method, status, latency, and for tool calls the
    tool, selector, cache hit, target registrable domain and result status. Never the IP, the
    client id, the query text, the User-Agent or the Referer.

Pages (``wsa.web_pages``)
    ``/healthz`` (liveness), ``/readyz`` (registry loaded), ``/robots.txt``, ``/`` (search),
    ``/api`` (MCP endpoint, client config, tools, REST, limits), ``/about`` (bot section
    ``#bot``), their markdown twins ``/index.md``, ``/api.md``, ``/about.md``, ``/llms.txt`` and
    the files under ``/static/`` (CSS, the one JS file, Inter fonts). HTML routes answer
    ``Accept: text/markdown`` with the twin (``Vary: Accept``) and link it with a ``Link``
    header; ``?view=agent`` renders the agent view. Every response gets the CSP and security
    headers; ``Set-Cookie`` is removed.
"""

from __future__ import annotations

import hashlib
import hmac
import ipaddress
import json
import logging
import os
import threading
import time
from dataclasses import dataclass, fields
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

from wsa import web_pages
from wsa.site_search import RequestBudget, SearchLimits
from wsa.web_pages import public_url  # noqa: F401  (re-export)

ACCESS_LOGGER = "wsa.access"
access_log = logging.getLogger(ACCESS_LOGGER)

SECURITY_HEADERS = {
    "content-security-policy": ("default-src 'self'; script-src 'self'; img-src 'self'; "
                                "frame-ancestors 'none'; base-uri 'none'"),
    "referrer-policy": "no-referrer",
    "x-content-type-options": "nosniff",
    "x-frame-options": "DENY",
}
PAGE_ROUTES = ("/", "/api", "/about", "/robots.txt", "/llms.txt") + tuple(web_pages.MARKDOWN_ROUTES) \
    + web_pages.STATIC_PATHS
KNOWN_ROUTES = ("/mcp", "/api/v1/select", "/api/v1/search", "/api/v1/stream", "/healthz", "/readyz") \
    + PAGE_ROUTES
UNMETERED_ROUTES = ("/healthz", "/readyz")  # probes: no HTTP budget, no bearer token
OPEN_ROUTES = ("/healthz", "/readyz") + PAGE_ROUTES
ROBOTS_TXT = "User-agent: *\nDisallow: /api/\nDisallow: /?q=\nDisallow: /mcp\n"
PUBLIC_URL_PLACEHOLDER = web_pages.PUBLIC_URL_PLACEHOLDER


# ------------------------------------------------------------------------------- limits


@dataclass
class PublicLimits:
    select_client_per_minute: int = 20
    select_client_per_day: int = 300
    select_global_per_minute: int = 60
    select_global_per_day: int = 0  # 0 = no daily cap
    http_client_per_minute: int = 120
    max_body_bytes: int = 16384  # request body of /mcp


def limits_from_env(cls, env=None):
    """A limits dataclass with fields overridden by ``WSA_MCP_<FIELD>`` variables."""
    env = os.environ if env is None else env
    lim = cls()
    for f in fields(lim):
        raw = env.get("WSA_MCP_" + f.name.upper())
        if raw:
            setattr(lim, f.name, type(getattr(lim, f.name))(raw))
    return lim


# ------------------------------------------------------------------------------- client id


def _parse_ip(text: str):
    text = (text or "").strip()
    if text.startswith("[") and "]" in text:  # [v6]:port
        text = text[1:text.index("]")]
    elif text.count(":") == 1:  # v4:port
        text = text.split(":", 1)[0]
    try:
        ip = ipaddress.ip_address(text.split("%", 1)[0])
    except ValueError:
        return None
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        return ip.ipv4_mapped
    return ip


class ClientIdentity:
    """Budget key of an HTTP caller (see the module docstring)."""

    def __init__(self, trust_forwarded: Sequence[str] = (), trust_cloudflare: bool = False,
                 clock=time.time, salt_factory=lambda: os.urandom(32)):
        self.trusted = [ipaddress.ip_network(c, strict=False) for c in trust_forwarded]
        self.trust_cloudflare = trust_cloudflare
        self._clock = clock
        self._salt_factory = salt_factory
        self._salt_day: Optional[int] = None
        self._salt = b""
        self._lock = threading.Lock()

    def _is_trusted(self, ip) -> bool:
        return ip is not None and any(ip.version == n.version and ip in n for n in self.trusted)

    def client_ip(self, peer: Optional[str], headers: Dict[str, str]) -> Optional[str]:
        """The client IP as text (not hashed); None if unknown."""
        if self.trust_cloudflare:
            cf = _parse_ip(headers.get("cf-connecting-ip", ""))
            if cf is not None:
                return str(cf)
        ip = _parse_ip(peer or "")
        if self._is_trusted(ip) and headers.get("x-forwarded-for"):
            hops = [_parse_ip(h) for h in headers["x-forwarded-for"].split(",")]
            for hop in reversed(hops):
                if hop is None:
                    break  # garbage: stop, keep the last trusted address
                if not self._is_trusted(hop):
                    return str(hop)
                ip = hop
        return str(ip) if ip is not None else None

    def _daily_salt(self) -> bytes:
        day = int(self._clock() // 86400)
        with self._lock:
            if day != self._salt_day:
                self._salt_day, self._salt = day, self._salt_factory()
            return self._salt

    def hash_key(self, key: str) -> str:
        return "c:" + hmac.new(self._daily_salt(), key.encode(), hashlib.sha256).hexdigest()[:24]

    def client_id(self, peer: Optional[str], headers: Dict[str, str]) -> str:
        if self.trust_cloudflare and headers.get("cf-access-authenticated-user-email"):
            return self.hash_key("user:" + headers["cf-access-authenticated-user-email"].lower())
        ip = _parse_ip(self.client_ip(peer, headers) or "")
        if ip is None:
            return self.hash_key("unknown")
        if isinstance(ip, ipaddress.IPv6Address):
            key = str(ipaddress.ip_network(f"{ip}/64", strict=False))
        else:
            key = str(ip)
        return self.hash_key(key)

    def from_scope(self, scope) -> str:
        headers = {k.decode("latin-1").lower(): v.decode("latin-1")
                   for k, v in scope.get("headers") or []}
        edge_ip = scope.get(EDGE_SCOPE_KEY)
        if edge_ip:  # vouched for by EdgeLockMiddleware (valid x-ours-edge)
            return self.client_id(edge_ip, {k: v for k, v in headers.items()
                                            if k != "x-forwarded-for"})
        client = scope.get("client")
        return self.client_id(client[0] if client else None, headers)


def request_state(request: Any) -> Dict[str, Any]:
    """The per-request dict the middleware put into ``scope["state"]`` (empty if none)."""
    scope = getattr(request, "scope", None)
    if not isinstance(scope, dict):
        return {}
    return scope.setdefault("state", {})


# ------------------------------------------------------------------------------- edge lock

PUBLIC_ORIGIN = "https://websearchactions.ourrs.eu"
EDGE_SCOPE_KEY = "wsa_edge_client_ip"  # scope key: client IP vouched for by a valid edge header


def split_csv(text: Optional[str]) -> list:
    return [t.strip().lower() for t in (text or "").split(",") if t.strip()]


class EdgeLockMiddleware:
    """Outermost ASGI middleware: a request to a locked host passes only with a valid
    ``x-ours-edge`` header (sha256 equals one of the configured hashes); others get a 308 to
    ``PUBLIC_ORIGIN`` with the same path and query. After a valid header, ``x-ourrs-client-ip``
    (if it parses as an IP) becomes the client IP (``scope[EDGE_SCOPE_KEY]``). That header is
    read nowhere else, so it is ignored without a valid edge header. No hashes = lock off.
    Unlocked hosts (kubelet probes on the pod IP) pass untouched."""

    def __init__(self, app, secret_hashes: Sequence[str] = (), locked_hosts: Sequence[str] = (),
                 public_origin: str = PUBLIC_ORIGIN):
        self.app = app
        self.hashes = [h.strip().lower() for h in secret_hashes if h.strip()]
        self.hosts = {h.strip().lower() for h in locked_hosts if h.strip()}
        self.public_origin = public_origin.rstrip("/")

    def _edge_ok(self, value: Optional[str]) -> bool:
        if not value:
            return False
        digest = hashlib.sha256(value.encode("latin-1")).hexdigest()
        ok = False
        for h in self.hashes:  # no early exit: constant work per hash
            ok |= hmac.compare_digest(digest, h)
        return ok

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or not self.hashes:
            await self.app(scope, receive, send)
            return
        headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope.get("headers") or []}
        scope.pop(EDGE_SCOPE_KEY, None)  # never inherited from outside
        if self._edge_ok(headers.get("x-ours-edge")):
            ip = _parse_ip(headers.get("x-ourrs-client-ip", ""))
            if ip is not None:
                scope[EDGE_SCOPE_KEY] = str(ip)
            await self.app(scope, receive, send)
            return
        host = headers.get("host", "").strip().lower()
        host = host[:host.index("]") + 1] if host.startswith("[") else host.split(":")[0]
        if host not in self.hosts:
            await self.app(scope, receive, send)
            return
        query = (scope.get("query_string") or b"").decode("latin-1")
        target = self.public_origin + (scope.get("path") or "/") + (f"?{query}" if query else "")
        await send({"type": "http.response.start", "status": 308,
                    "headers": [(b"location", target.encode("latin-1", "replace")),
                                (b"content-length", b"0"), (b"cache-control", b"no-store")]})
        await send({"type": "http.response.body", "body": b""})


# ------------------------------------------------------------------------------- middleware


def _route_of(path: str) -> str:
    path = path.rstrip("/") or "/"
    return path if path in KNOWN_ROUTES else "other"


def log_request(fields_: Dict[str, Any]) -> None:
    record = {"time": datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")}
    record.update(fields_)
    access_log.info(json.dumps(record, ensure_ascii=False, sort_keys=False))


class PublicMiddleware:
    """ASGI middleware: client id, HTTP budget, optional bearer token, security headers,
    no cookies, one privacy-preserving JSON log line per request."""

    def __init__(self, app, identity: ClientIdentity, limits: Optional[PublicLimits] = None,
                 token: Optional[str] = None, clock=time.monotonic):
        self.app = app
        self.identity = identity
        lim = limits or PublicLimits()
        self.http_budget = RequestBudget(0, 0, lim.http_client_per_minute, 0, clock=clock)
        self.expected = f"Bearer {token}".encode() if token else None

    async def _reply(self, send, status: int, body: dict, extra=()) -> None:
        headers = [(b"content-type", b"application/json")] + list(extra)
        headers += [(k.encode(), v.encode()) for k, v in SECURITY_HEADERS.items()]
        await send({"type": "http.response.start", "status": status, "headers": headers})
        await send({"type": "http.response.body", "body": json.dumps(body).encode()})

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        started = time.monotonic()
        path = scope.get("path") or "/"
        route = _route_of(path)
        state = scope.setdefault("state", {})
        client = self.identity.from_scope(scope)
        log_fields: Dict[str, Any] = {}
        state["wsa_client"] = client
        state["wsa_log"] = log_fields
        result = {"status": 500}

        async def guarded_send(message):
            if message["type"] == "http.response.start":
                result["status"] = message["status"]
                headers = [(k, v) for k, v in message.get("headers") or []
                           if k.lower() != b"set-cookie"
                           and k.lower().decode("latin-1") not in SECURITY_HEADERS]
                headers += [(k.encode(), v.encode()) for k, v in SECURITY_HEADERS.items()]
                message = {**message, "headers": headers}
            await send(message)

        try:
            if route not in UNMETERED_ROUTES and self.http_budget.take(client):
                result["status"] = 429
                await self._reply(send, 429, {"error": "too many requests; try later"},
                                  [(b"retry-after", b"60")])
                return
            if self.expected and route not in OPEN_ROUTES:
                got = dict(scope.get("headers") or []).get(b"authorization", b"")
                if not hmac.compare_digest(got, self.expected):
                    result["status"] = 401
                    await self._reply(send, 401, {"error": "unauthorized"},
                                      [(b"www-authenticate", b"Bearer")])
                    return
            await self.app(scope, receive, guarded_send)
        finally:
            entry = {"route": route, "method": scope.get("method"), "status": result["status"],
                     "latency_ms": round((time.monotonic() - started) * 1000, 1)}
            entry.update(log_fields)
            log_request(entry)


# ------------------------------------------------------------------------------- pages


def _cache_control(path: str, version: Optional[str]) -> str:
    """CSS and JS linked with the current ``?v=`` hash never change; fonts rarely do."""
    if path.endswith(".woff2"):
        return "public, max-age=604800"
    if version and version == web_pages.asset_version():
        return "public, max-age=31536000, immutable"
    return "public, max-age=3600"


def add_routes(mcp, registry, search_limits: SearchLimits, public_limits: PublicLimits,
               agent: str, environ=None) -> None:
    """Register the health, robots, page, markdown-twin, llms.txt and static routes."""
    from starlette.responses import JSONResponse, PlainTextResponse, Response

    static = {path: file.read_bytes() for path, file in web_pages.static_files().items()}
    cache: Dict[tuple, str] = {}

    def data() -> web_pages.PageData:
        """Page data; the site count only once the registry is loaded."""
        reg = registry.get(0) if registry.ready() else None
        return web_pages.page_data(search_limits, public_limits, agent, environ, reg)

    def cached(key: tuple, build) -> str:
        if key not in cache:
            if len(cache) > 64:
                cache.clear()
            cache[key] = build()
        return cache[key]

    def markdown(path: str) -> Response:
        d = data()
        body = cached(("md", path, d.site_count), lambda: web_pages.render_markdown(path, d))
        return Response(body, media_type="text/markdown; charset=utf-8",
                        headers={"cache-control": "public, max-age=300", "vary": "Accept"})

    @mcp.custom_route("/healthz", methods=["GET", "HEAD"], include_in_schema=False)
    async def healthz(request):
        return JSONResponse({"status": "ok"})

    @mcp.custom_route("/readyz", methods=["GET", "HEAD"], include_in_schema=False)
    async def readyz(request):
        if registry.ready():
            return JSONResponse({"status": "ready"})
        return JSONResponse({"status": "loading" if not registry.failed() else "failed"},
                            status_code=503)

    @mcp.custom_route("/robots.txt", methods=["GET", "HEAD"], include_in_schema=False)
    async def robots(request):
        return PlainTextResponse(ROBOTS_TXT)

    @mcp.custom_route("/llms.txt", methods=["GET", "HEAD"], include_in_schema=False)
    async def llms(request):
        d = data()
        body = cached(("llms", d.site_count), lambda: web_pages.llms_txt(d))
        return Response(body, media_type="text/plain; charset=utf-8",
                        headers={"cache-control": "public, max-age=300"})

    def page_route(path: str, twin: str):
        async def page(request):
            if web_pages.wants_markdown(request.headers.get("accept", "")):
                return markdown(path)
            view = "agent" if request.query_params.get("view") == "agent" else "human"
            d = data()
            body = cached(("html", path, view, d.site_count),
                          lambda: web_pages.render_html(path, d, view))
            return Response(body, media_type="text/html; charset=utf-8", headers={
                "cache-control": "public, max-age=300", "vary": "Accept",
                "link": f'<{twin}>; rel="alternate"; type="text/markdown"'})

        async def twin_page(request):
            return markdown(path)

        mcp.custom_route(path, methods=["GET", "HEAD"], include_in_schema=False)(page)
        mcp.custom_route(twin, methods=["GET", "HEAD"], include_in_schema=False)(twin_page)

    for path, (_, twin, _, _) in web_pages.PAGES.items():
        page_route(path, twin)

    def static_route(path: str, body: bytes):
        media = web_pages.STATIC_TYPES[Path(path).suffix]

        async def asset(request):
            return Response(body, media_type=media, headers={
                "cache-control": _cache_control(path, request.query_params.get("v"))})

        mcp.custom_route(path, methods=["GET", "HEAD"], include_in_schema=False)(asset)

    for path, body in static.items():
        static_route(path, body)
