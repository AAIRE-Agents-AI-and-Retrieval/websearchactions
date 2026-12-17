"""REST API and event stream of the public service (docs/app/design.md section 4).

Routes (all under ``/api/v1``; same budgets and same code path as the MCP tools)
    GET  /select?q=&k=&genre=&language=   ``WsaTools.select_sites``: select budget per client and global
    POST /search  {"site": ..., "query": ...}   ``WsaTools.search_site``: SSRF guard, denylist, robots,
                                           1 request/s per host, per-host, per-client and global budgets
    GET  /stream?q=&k=5&genre=&language=   NDJSON events of one query run (k at most 5)

Stream format: NDJSON (``application/x-ndjson``), one JSON object per line, field ``event``:
``selected`` (ranked sites), then for each site ``site_started`` and ``site_done`` or
``site_failed`` as the searches finish (they run concurrently), then ``done``. Sites are never
merged or re-scored. NDJSON instead of Server-Sent Events: the GUI reads it with ``fetch()``;
``EventSource`` would reconnect after a network drop and so repeat requests to third-party sites,
while a ``fetch`` reader never does. NDJSON also needs no framing for ``curl`` or ``jq``.

The stream checks the caller's search budget before it selects sites: k is lowered to the
searches left (the ``selected`` event then carries ``budget: {"requested_k", "remaining"}``);
with no search left it is HTTP 429 before any site is selected or fetched. Concurrent requests
of one client can still race past the check; such a site then fails with ``rate_limited``.

A budget hit gives HTTP 429 with ``Retry-After``. Unknown site: 404. Bad input: 400. A search that
ran but failed (robots, blocked address, timeout, opted out) is HTTP 200 with its ``status``.
Query texts are never logged (the access log gets only tool, selector and target domain).
"""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any, Callable, Dict, List, Optional

from wsa.public_app import request_state
from wsa.site_search import fill_template

STREAM_MAX_K = 5
STREAM_DEFAULT_K = 5
SELECT_MAX_K = 50


def _retry_after(message: str) -> int:
    """Seconds to wait: a day-window or host-cap refusal asks for an hour, else one minute."""
    text = (message or "").lower()
    return 3600 if ("per day" in text or "daily" in text) else 60


def _ms(started: float) -> float:
    return round((time.monotonic() - started) * 1000, 1)


def _parse_k(raw: Optional[str], default: int, maximum: int) -> int:
    if raw is None or raw == "":
        return default
    try:
        k = int(raw)
    except ValueError:
        raise ValueError("k must be an integer")
    return max(1, min(k, maximum))


def _link_details(res: Dict[str, Any]) -> List[Dict[str, str]]:
    return res.get("link_details") or [{"url": u, "text": ""} for u in res.get("links") or []]


def search_summary(res: Dict[str, Any], elapsed_ms: float) -> Dict[str, Any]:
    """The REST/stream view of a ``search_site`` result: no page text, links with link text."""
    out = {"site_id": res.get("site_id"), "domain": res.get("domain"), "query": res.get("query"),
           "url": res.get("url"), "final_url": res.get("final_url"), "status": res.get("status"),
           "http_status": res.get("http_status"), "reason": res.get("reason"),
           "title": res.get("title"), "links": _link_details(res), "elapsed_ms": elapsed_ms}
    for key in ("note", "error"):
        if res.get(key):
            out[key] = res[key]
    return out


def add_rest_routes(mcp, tools, who: Callable[[Any], str]) -> None:
    """Register the REST and stream routes on the FastMCP app. ``who(request)`` is the budget key."""
    import anyio
    from starlette.responses import JSONResponse, StreamingResponse

    def note(request, **fields):
        request_state(request).setdefault("wsa_log", {}).update(fields)

    def refused(message: str, retry: Optional[int] = None, **extra):
        retry = retry or _retry_after(message)
        return JSONResponse({"status": "rate_limited", "error": message, **extra},
                            status_code=429, headers={"retry-after": str(retry)})

    def bad(message: str, status: int = 400):
        return JSONResponse({"error": message}, status_code=status)

    def not_ready():
        if tools.registry.ready():
            return None
        return JSONResponse({"error": "the registry is still loading; try again shortly"},
                            status_code=503, headers={"retry-after": "10"})

    def check_query(text: str) -> Optional[str]:
        if not text.strip():
            return "query is empty"
        limit = tools.searcher.limits.max_query_chars
        if len(text.strip()) > limit:
            return f"query is longer than {limit} characters"
        return None

    @mcp.custom_route("/api/v1/select", methods=["GET"], include_in_schema=False)
    async def api_select(request):
        q = request.query_params.get("q", "")
        try:
            k = _parse_k(request.query_params.get("k"), 10, SELECT_MAX_K)
        except ValueError as exc:
            return bad(str(exc))
        if not q.strip():
            return bad("query is empty")
        wait = not_ready()
        if wait:
            return wait
        genre = request.query_params.get("genre") or None
        language = request.query_params.get("language") or None
        started = time.monotonic()
        res = await anyio.to_thread.run_sync(tools.select_sites, q, k, genre, language, who(request))
        note(request, tool="select_sites", selector=res.get("selector"), cache_hit=False,
             result_status=res.get("status", "ok"))
        if res.get("status") == "rate_limited":
            return refused(res.get("error", "budget exhausted"))
        return JSONResponse({**res, "elapsed_ms": _ms(started)})

    @mcp.custom_route("/api/v1/search", methods=["POST"], include_in_schema=False)
    async def api_search(request):
        raw = await request.body()
        if len(raw) > tools.public_limits.max_body_bytes:
            return bad("request body too large", 413)
        try:
            body = json.loads(raw or b"{}")
        except ValueError:
            return bad('body must be JSON: {"site": ..., "query": ...}')
        if not isinstance(body, dict):
            return bad("body must be a JSON object")
        site = body.get("site")
        query = body.get("query", body.get("q"))
        if not isinstance(site, str) or not site.strip() or not isinstance(query, str):
            return bad('fields "site" (site_id or URL) and "query" must be strings')
        problem = check_query(query)
        if problem:
            return bad(problem)
        wait = not_ready()
        if wait:
            return wait
        started = time.monotonic()
        res = await anyio.to_thread.run_sync(tools.search_site, site, query, who(request), True)
        elapsed = _ms(started)
        note(request, tool="search_site", target_domain=res.get("domain"), cache_hit=False,
             result_status=res.get("status"))
        status = res.get("status")
        if status == "unknown_site":
            return JSONResponse({"status": status, "error": res.get("error")}, status_code=404)
        if status == "rate_limited":
            return refused(res.get("error", "budget exhausted"), url=res.get("url"))
        if status == "host_busy":
            return refused(res.get("error", "host busy"), retry=5, url=res.get("url"))
        return JSONResponse(search_summary(res, elapsed))

    @mcp.custom_route("/api/v1/stream", methods=["GET"], include_in_schema=False)
    async def api_stream(request):
        q = request.query_params.get("q", "")
        try:
            k = _parse_k(request.query_params.get("k"), STREAM_DEFAULT_K, STREAM_MAX_K)
        except ValueError as exc:
            return bad(str(exc))
        problem = check_query(q)
        if problem:
            return bad(problem)
        wait = not_ready()
        if wait:
            return wait
        client = who(request)
        requested_k = k
        left = tools.searcher.budget.remaining(client)
        if left is not None and left < 1:
            note(request, tool="select_sites", result_status="search_budget")
            return refused("search budget exhausted: no search left for you or the server in "
                           "the current window; try later")
        if left is not None:
            k = min(k, left)
        genre = request.query_params.get("genre") or None
        language = request.query_params.get("language") or None
        started = time.monotonic()
        selected = await anyio.to_thread.run_sync(tools.select_sites, q, k, genre, language,
                                                  client)
        note(request, tool="select_sites", selector=selected.get("selector"), cache_hit=False,
             result_status=selected.get("status", "ok"))
        if selected.get("status") == "rate_limited":
            return refused(selected.get("error", "budget exhausted"))
        sites = selected.get("results") or []
        select_ms = _ms(started)

        def line(event: Dict[str, Any]) -> bytes:
            return (json.dumps(event, ensure_ascii=False) + "\n").encode()

        async def run_site(rank: int, site: Dict[str, Any], queue: asyncio.Queue):
            try:
                url = fill_template(site["url_template"], q)
            except Exception:  # noqa: BLE001 - a broken template is one failed site
                url = None
            queue.put_nowait({"event": "site_started", "rank": rank, "site_id": site["site_id"],
                              "url": url})
            t0 = time.monotonic()
            try:
                res = await anyio.to_thread.run_sync(tools.search_site, site["site_id"], q,
                                                     client, True)
                summary = search_summary(res, _ms(t0))
                ok = res.get("status") == "ok"
            except Exception as exc:  # noqa: BLE001
                summary = {"site_id": site["site_id"], "url": url, "status": "error",
                           "error": type(exc).__name__, "elapsed_ms": _ms(t0)}
                ok = False
            queue.put_nowait({"event": "site_done" if ok else "site_failed", "rank": rank,
                              **summary})

        async def events():
            queue: asyncio.Queue = asyncio.Queue()
            first = {"event": "selected", "query": selected.get("query"),
                     "selector": selected.get("selector"), "k": k, "elapsed_ms": select_ms,
                     "results": sites}
            if k < requested_k:
                first["budget"] = {"requested_k": requested_k, "remaining": k}
            yield line(first)
            tasks = [asyncio.ensure_future(run_site(i, s, queue)) for i, s in enumerate(sites, 1)]
            finished = ok_count = 0
            try:
                while finished < len(tasks):
                    event = await queue.get()
                    if event["event"] != "site_started":
                        finished += 1
                        ok_count += event["event"] == "site_done"
                    yield line(event)
                yield line({"event": "done", "sites": len(sites), "ok": ok_count,
                            "failed": len(sites) - ok_count, "elapsed_ms": _ms(started)})
            finally:
                for task in tasks:
                    task.cancel()

        return StreamingResponse(events(), media_type="application/x-ndjson",
                                 headers={"cache-control": "no-store", "x-accel-buffering": "no"})
