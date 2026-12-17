import json
import os
import re
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional
from urllib.parse import parse_qs, urlparse

import click

from sara.common import get_server_registry_dir, load_registry_bundle_from_dir
from wsa.text import normalize_whitespace_lower as _normalize_text

DEFAULT_DASHBOARD_HOST = "127.0.0.1"
DEFAULT_DASHBOARD_PORT = 8788
DEFAULT_DASHBOARD_PAGE_SIZE = 50
MAX_DASHBOARD_PAGE_SIZE = 200
SUMMARY_GENRE_COUNT = 12
SUMMARY_LANGUAGE_COUNT = 12


def _tokenize_query(text: str) -> List[str]:
    normalized = _normalize_text(text)
    return [token for token in re.split(r"\s+", normalized) if token]


def _json_response(
    handler: BaseHTTPRequestHandler, payload: Dict[str, Any], status: int = 200
) -> None:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json; charset=utf-8")
    handler.send_header("Content-Length", str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)


def _html_response(handler: BaseHTTPRequestHandler, body: str, status: int = 200) -> None:
    encoded = body.encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "text/html; charset=utf-8")
    handler.send_header("Content-Length", str(len(encoded)))
    handler.end_headers()
    handler.wfile.write(encoded)


def _parse_int(values: Dict[str, List[str]], key: str, default: int) -> int:
    raw_value = (values.get(key) or [str(default)])[0]
    try:
        return int(raw_value)
    except ValueError:
        return default


def _compact_entry(entry: Dict[str, Any]) -> Dict[str, Any]:
    llm_annotation = entry.get("llm_annotation") or {}
    website_url = entry.get("website_url") or ""
    parsed = urlparse(website_url)
    topics = llm_annotation.get("topics") or []
    items = llm_annotation.get("items") or []
    description = llm_annotation.get("description") or ""
    searchable_text = " ".join(
        filter(
            None,
            [
                entry.get("id"),
                website_url,
                parsed.netloc,
                entry.get("language"),
                entry.get("target_url_template"),
                entry.get("query_parameter"),
                llm_annotation.get("website_genre"),
                description,
                " ".join(topics),
                " ".join(items),
            ],
        )
    ).lower()
    return {
        "id": entry.get("id"),
        "website_url": website_url,
        "host": parsed.netloc,
        "language": entry.get("language"),
        "target_url_template": entry.get("target_url_template"),
        "query_parameter": entry.get("query_parameter"),
        "query_required": entry.get("query_required"),
        "website_genre": llm_annotation.get("website_genre"),
        "description": description,
        "topics": topics,
        "items": items,
        "search_works": llm_annotation.get("search_works"),
        "_searchable_text": searchable_text,
    }


class DashboardRegistry:
    def __init__(self, source_dir: str) -> None:
        raw_entries = load_registry_bundle_from_dir(source_dir)
        self.entries = [_compact_entry(entry) for entry in raw_entries]
        self.entry_by_id = {entry["id"]: entry for entry in self.entries if entry.get("id")}
        self.total_entries = len(self.entries)
        self.unique_hosts = len({entry["host"] for entry in self.entries if entry.get("host")})
        self.language_counts = Counter(entry["language"] or "unknown" for entry in self.entries)
        self.genre_counts = Counter(entry["website_genre"] or "unknown" for entry in self.entries)

    def get_stats(self) -> Dict[str, Any]:
        return {
            "total_entries": self.total_entries,
            "unique_hosts": self.unique_hosts,
            "languages": [
                {"value": key, "count": value}
                for key, value in self.language_counts.most_common(SUMMARY_LANGUAGE_COUNT)
            ],
            "genres": [
                {"value": key, "count": value}
                for key, value in self.genre_counts.most_common(SUMMARY_GENRE_COUNT)
            ],
        }

    def get_entry(self, entry_id: str) -> Optional[Dict[str, Any]]:
        return self.entry_by_id.get(entry_id)

    def search(
        self,
        *,
        query: str,
        language: str,
        host: str,
        genre: str,
        offset: int,
        limit: int,
    ) -> Dict[str, Any]:
        tokens = _tokenize_query(query)
        normalized_language = _normalize_text(language)
        normalized_host = _normalize_text(host)
        normalized_genre = _normalize_text(genre)

        matches: List[Dict[str, Any]] = []
        for entry in self.entries:
            if (
                normalized_language
                and _normalize_text(entry.get("language")) != normalized_language
            ):
                continue
            if normalized_host and normalized_host not in _normalize_text(entry.get("host")):
                continue
            if normalized_genre and normalized_genre not in _normalize_text(
                entry.get("website_genre")
            ):
                continue
            searchable_text = entry["_searchable_text"]
            if tokens and not all(token in searchable_text for token in tokens):
                continue
            matches.append(entry)

        total_count = len(matches)
        page = matches[offset : offset + limit]
        result_entries = []
        for entry in page:
            result = dict(entry)
            result.pop("_searchable_text", None)
            result_entries.append(result)
        return {
            "total_count": total_count,
            "offset": offset,
            "limit": limit,
            "returned": len(result_entries),
            "entries": result_entries,
        }


def _dashboard_html() -> str:
    return """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>SARA Registry Dashboard</title>
  <style>
    :root {
      --bg: #f4efe7;
      --surface: #fffdf8;
      --panel: #f8f2e9;
      --ink: #172121;
      --muted: #5d6b6b;
      --accent: #b85c38;
      --accent-soft: #f0d7c9;
      --border: #dfd1bf;
      --shadow: 0 10px 30px rgba(23, 33, 33, 0.08);
      --radius: 18px;
    }

    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: "Iowan Old Style", "Palatino Linotype", "Book Antiqua", Palatino, serif;
      color: var(--ink);
      background:
        radial-gradient(circle at top left, rgba(184, 92, 56, 0.14), transparent 32%),
        radial-gradient(circle at top right, rgba(23, 33, 33, 0.08), transparent 28%),
        linear-gradient(180deg, #fbf7f1 0%, var(--bg) 100%);
    }

    .shell {
      max-width: 1400px;
      margin: 0 auto;
      padding: 28px 20px 48px;
    }

    .hero {
      display: grid;
      gap: 14px;
      margin-bottom: 22px;
      padding: 28px;
      border: 1px solid var(--border);
      border-radius: calc(var(--radius) + 4px);
      background: linear-gradient(135deg, rgba(255, 253, 248, 0.96), rgba(240, 215, 201, 0.7));
      box-shadow: var(--shadow);
    }

    .hero h1 {
      margin: 0;
      font-size: clamp(2rem, 4vw, 3.4rem);
      line-height: 0.95;
      letter-spacing: -0.03em;
    }

    .hero p {
      margin: 0;
      max-width: 70ch;
      color: var(--muted);
      font-size: 1rem;
    }

    .layout {
      display: grid;
      gap: 18px;
      grid-template-columns: 320px minmax(0, 1fr);
      align-items: start;
    }

    .panel {
      background: rgba(255, 253, 248, 0.92);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      box-shadow: var(--shadow);
    }

    .sidebar {
      position: sticky;
      top: 20px;
      padding: 18px;
      display: grid;
      gap: 18px;
    }

    .section-title {
      margin: 0 0 10px;
      font-size: 0.85rem;
      letter-spacing: 0.08em;
      text-transform: uppercase;
      color: var(--muted);
    }

    .stats-grid {
      display: grid;
      gap: 10px;
      grid-template-columns: repeat(2, minmax(0, 1fr));
    }

    .stat-card {
      padding: 14px;
      border-radius: 14px;
      background: var(--panel);
      border: 1px solid var(--border);
    }

    .stat-card strong {
      display: block;
      font-size: 1.5rem;
      line-height: 1;
      margin-bottom: 6px;
    }

    .field {
      display: grid;
      gap: 6px;
      margin-bottom: 12px;
    }

    .field label {
      font-size: 0.9rem;
      color: var(--muted);
    }

    .field input {
      width: 100%;
      padding: 11px 12px;
      border-radius: 12px;
      border: 1px solid var(--border);
      background: #fff;
      color: var(--ink);
      font: inherit;
    }

    .actions {
      display: flex;
      gap: 10px;
      flex-wrap: wrap;
    }

    button {
      border: 0;
      cursor: pointer;
      padding: 11px 15px;
      border-radius: 999px;
      font: inherit;
    }

    .primary {
      color: #fff;
      background: var(--accent);
    }

    .secondary {
      color: var(--ink);
      background: var(--accent-soft);
    }

    .content {
      padding: 18px;
      display: grid;
      gap: 14px;
    }

    .toolbar {
      display: flex;
      justify-content: space-between;
      gap: 10px;
      align-items: center;
      flex-wrap: wrap;
    }

    .result-meta {
      color: var(--muted);
      font-size: 0.95rem;
    }

    .cards {
      display: grid;
      gap: 14px;
    }

    .entry-card {
      padding: 18px;
      border-radius: 16px;
      border: 1px solid var(--border);
      background: linear-gradient(180deg, rgba(255, 253, 248, 0.95), rgba(248, 242, 233, 0.92));
    }

    .entry-head {
      display: flex;
      justify-content: space-between;
      gap: 12px;
      align-items: start;
      flex-wrap: wrap;
      margin-bottom: 12px;
    }

    .entry-head h2 {
      margin: 0;
      font-size: 1.1rem;
      line-height: 1.15;
    }

    .entry-head a {
      color: var(--ink);
      text-decoration-color: rgba(184, 92, 56, 0.55);
      word-break: break-word;
    }

    .pill-row {
      display: flex;
      gap: 8px;
      flex-wrap: wrap;
      margin: 10px 0 12px;
    }

    .pill {
      display: inline-flex;
      align-items: center;
      padding: 6px 10px;
      border-radius: 999px;
      background: var(--panel);
      border: 1px solid var(--border);
      font-size: 0.84rem;
      color: var(--muted);
    }

    .desc {
      margin: 0 0 14px;
      color: #233030;
      line-height: 1.45;
    }

    .grid {
      display: grid;
      gap: 12px;
      grid-template-columns: repeat(2, minmax(0, 1fr));
    }

    .mini {
      padding: 12px;
      border-radius: 14px;
      background: rgba(255,255,255,0.7);
      border: 1px solid var(--border);
    }

    .mini strong {
      display: block;
      margin-bottom: 7px;
      font-size: 0.82rem;
      color: var(--muted);
      text-transform: uppercase;
      letter-spacing: 0.06em;
    }

    .token-list {
      display: flex;
      gap: 7px;
      flex-wrap: wrap;
    }

    .token {
      padding: 5px 8px;
      border-radius: 999px;
      background: #fff;
      border: 1px solid var(--border);
      font-size: 0.82rem;
    }

    .pagination {
      display: flex;
      justify-content: space-between;
      gap: 10px;
      align-items: center;
      flex-wrap: wrap;
      padding-top: 8px;
      border-top: 1px solid var(--border);
    }

    .summary-list {
      display: grid;
      gap: 8px;
    }

    .summary-item {
      display: flex;
      justify-content: space-between;
      gap: 10px;
      padding: 9px 10px;
      background: var(--panel);
      border-radius: 12px;
      border: 1px solid var(--border);
      font-size: 0.9rem;
    }

    .empty, .loading {
      padding: 28px;
      text-align: center;
      color: var(--muted);
      border: 1px dashed var(--border);
      border-radius: 16px;
      background: rgba(255, 253, 248, 0.66);
    }

    @media (max-width: 980px) {
      .layout { grid-template-columns: 1fr; }
      .sidebar { position: static; }
      .grid { grid-template-columns: 1fr; }
    }
  </style>
</head>
<body>
  <div class="shell">
    <section class="hero">
      <h1>SARA Registry Dashboard</h1>
      <p>Developer-focused overview of the built registry. Filter websites, inspect search templates, and scan the distribution of languages and genres without touching the agent-facing SARA HTTP endpoints.</p>
    </section>

    <div class="layout">
      <aside class="panel sidebar">
        <section>
          <h2 class="section-title">Registry Stats</h2>
          <div class="stats-grid" id="stats-cards"></div>
        </section>

        <section>
          <h2 class="section-title">Filters</h2>
          <div class="field">
            <label for="query">Free-text query</label>
            <input id="query" name="query" placeholder="keyboard, politics, tutorial, raspberry pico">
          </div>
          <div class="field">
            <label for="language">Language</label>
            <input id="language" name="language" placeholder="en, de, it">
          </div>
          <div class="field">
            <label for="host">Hostname</label>
            <input id="host" name="host" placeholder="newstatesman.com">
          </div>
          <div class="field">
            <label for="genre">Genre</label>
            <input id="genre" name="genre" placeholder="News, Store, Blog">
          </div>
          <div class="actions">
            <button class="primary" id="apply-filters">Apply Filters</button>
            <button class="secondary" id="reset-filters">Reset</button>
          </div>
        </section>

        <section>
          <h2 class="section-title">Top Languages</h2>
          <div class="summary-list" id="language-summary"></div>
        </section>

        <section>
          <h2 class="section-title">Top Genres</h2>
          <div class="summary-list" id="genre-summary"></div>
        </section>
      </aside>

      <main class="panel content">
        <div class="toolbar">
          <div class="result-meta" id="result-meta">Loading registry overview...</div>
          <div class="actions">
            <button class="secondary" id="prev-page">Previous</button>
            <button class="secondary" id="next-page">Next</button>
          </div>
        </div>
        <div id="results" class="cards"></div>
        <div class="pagination">
          <div class="result-meta" id="page-meta"></div>
          <div class="actions">
            <button class="secondary" id="copy-url">Copy Filtered URL</button>
          </div>
        </div>
      </main>
    </div>
  </div>

  <script>
    const state = {
      q: "",
      language: "",
      host: "",
      genre: "",
      offset: 0,
      limit: 50,
      totalCount: 0,
    };

    const statsCards = document.getElementById("stats-cards");
    const languageSummary = document.getElementById("language-summary");
    const genreSummary = document.getElementById("genre-summary");
    const resultsNode = document.getElementById("results");
    const resultMeta = document.getElementById("result-meta");
    const pageMeta = document.getElementById("page-meta");

    function escapeHtml(text) {
      return text
        .replaceAll("&", "&amp;")
        .replaceAll("<", "&lt;")
        .replaceAll(">", "&gt;");
    }

    function readFilters() {
      state.q = document.getElementById("query").value.trim();
      state.language = document.getElementById("language").value.trim();
      state.host = document.getElementById("host").value.trim();
      state.genre = document.getElementById("genre").value.trim();
    }

    function writeFiltersFromUrl() {
      const params = new URLSearchParams(window.location.search);
      document.getElementById("query").value = params.get("q") || "";
      document.getElementById("language").value = params.get("language") || "";
      document.getElementById("host").value = params.get("host") || "";
      document.getElementById("genre").value = params.get("genre") || "";
      state.offset = Number(params.get("offset") || 0);
      readFilters();
    }

    function updateUrl() {
      const params = new URLSearchParams();
      if (state.q) params.set("q", state.q);
      if (state.language) params.set("language", state.language);
      if (state.host) params.set("host", state.host);
      if (state.genre) params.set("genre", state.genre);
      if (state.offset) params.set("offset", String(state.offset));
      history.replaceState(null, "", `${window.location.pathname}?${params.toString()}`);
    }

    async function loadStats() {
      const response = await fetch("/api/stats");
      const payload = await response.json();
      statsCards.innerHTML = `
        <div class="stat-card"><strong>${payload.total_entries.toLocaleString()}</strong><span>Entries</span></div>
        <div class="stat-card"><strong>${payload.unique_hosts.toLocaleString()}</strong><span>Hosts</span></div>
      `;
      languageSummary.innerHTML = payload.languages.map(item => `
        <div class="summary-item"><span>${escapeHtml(item.value)}</span><strong>${item.count.toLocaleString()}</strong></div>
      `).join("");
      genreSummary.innerHTML = payload.genres.map(item => `
        <div class="summary-item"><span>${escapeHtml(item.value)}</span><strong>${item.count.toLocaleString()}</strong></div>
      `).join("");
    }

    function renderEntries(entries) {
      if (!entries.length) {
        resultsNode.innerHTML = '<div class="empty">No entries matched the current filters.</div>';
        return;
      }
      resultsNode.innerHTML = entries.map(entry => `
        <article class="entry-card">
          <div class="entry-head">
            <div>
              <h2><a href="${escapeHtml(entry.website_url)}" target="_blank" rel="noreferrer">${escapeHtml(entry.website_url || entry.id)}</a></h2>
              <div class="result-meta">Entry ID: <code>${escapeHtml(entry.id || "")}</code></div>
            </div>
            <div class="pill-row">
              <span class="pill">Host: ${escapeHtml(entry.host || "n/a")}</span>
              <span class="pill">Language: ${escapeHtml(entry.language || "unknown")}</span>
              <span class="pill">Query param: ${escapeHtml(entry.query_parameter || "n/a")}</span>
              <span class="pill">Search works: ${escapeHtml(String(entry.search_works))}</span>
            </div>
          </div>
          <p class="desc">${escapeHtml(entry.description || "No description available.")}</p>
          <div class="grid">
            <section class="mini">
              <strong>Genre</strong>
              <div>${escapeHtml(entry.website_genre || "unknown")}</div>
            </section>
            <section class="mini">
              <strong>Target URL Template</strong>
              <div><code>${escapeHtml(entry.target_url_template || "n/a")}</code></div>
            </section>
            <section class="mini">
              <strong>Topics</strong>
              <div class="token-list">
                ${(entry.topics || []).slice(0, 10).map(topic => `<span class="token">${escapeHtml(topic)}</span>`).join("") || '<span class="result-meta">n/a</span>'}
              </div>
            </section>
            <section class="mini">
              <strong>Items</strong>
              <div class="token-list">
                ${(entry.items || []).slice(0, 10).map(item => `<span class="token">${escapeHtml(item)}</span>`).join("") || '<span class="result-meta">n/a</span>'}
              </div>
            </section>
          </div>
        </article>
      `).join("");
    }

    async function loadEntries() {
      resultsNode.innerHTML = '<div class="loading">Loading filtered entries...</div>';
      const params = new URLSearchParams({
        q: state.q,
        language: state.language,
        host: state.host,
        genre: state.genre,
        offset: String(state.offset),
        limit: String(state.limit),
      });
      const response = await fetch(`/api/entries?${params.toString()}`);
      const payload = await response.json();
      state.totalCount = payload.total_count;
      renderEntries(payload.entries);
      const start = payload.total_count === 0 ? 0 : payload.offset + 1;
      const end = payload.offset + payload.returned;
      resultMeta.textContent = `Showing ${start.toLocaleString()}-${end.toLocaleString()} of ${payload.total_count.toLocaleString()} matching entries`;
      pageMeta.textContent = `Offset ${payload.offset.toLocaleString()} • Page size ${payload.limit.toLocaleString()}`;
      document.getElementById("prev-page").disabled = payload.offset <= 0;
      document.getElementById("next-page").disabled = payload.offset + payload.returned >= payload.total_count;
      updateUrl();
    }

    function applyFilters() {
      readFilters();
      state.offset = 0;
      loadEntries();
    }

    function resetFilters() {
      document.getElementById("query").value = "";
      document.getElementById("language").value = "";
      document.getElementById("host").value = "";
      document.getElementById("genre").value = "";
      state.offset = 0;
      readFilters();
      loadEntries();
    }

    document.getElementById("apply-filters").addEventListener("click", applyFilters);
    document.getElementById("reset-filters").addEventListener("click", resetFilters);
    document.getElementById("prev-page").addEventListener("click", () => {
      state.offset = Math.max(0, state.offset - state.limit);
      loadEntries();
    });
    document.getElementById("next-page").addEventListener("click", () => {
      state.offset = state.offset + state.limit;
      loadEntries();
    });
    document.getElementById("copy-url").addEventListener("click", async () => {
      await navigator.clipboard.writeText(window.location.href);
    });
    ["query", "language", "host", "genre"].forEach(id => {
      document.getElementById(id).addEventListener("keydown", event => {
        if (event.key === "Enter") {
          applyFilters();
        }
      });
    });

    writeFiltersFromUrl();
    loadStats();
    loadEntries();
  </script>
</body>
</html>
"""


def _make_handler(registry: DashboardRegistry):
    class DashboardHandler(BaseHTTPRequestHandler):
        server_version = "SARADashboard/0.1"

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            query = parse_qs(parsed.query)

            if parsed.path in ("", "/"):
                _html_response(self, _dashboard_html())
                return

            if parsed.path == "/api/stats":
                _json_response(self, registry.get_stats())
                return

            if parsed.path == "/api/entries":
                offset = max(0, _parse_int(query, "offset", 0))
                limit = _parse_int(query, "limit", DEFAULT_DASHBOARD_PAGE_SIZE)
                limit = max(1, min(limit, MAX_DASHBOARD_PAGE_SIZE))
                payload = registry.search(
                    query=(query.get("q") or [""])[0],
                    language=(query.get("language") or [""])[0],
                    host=(query.get("host") or [""])[0],
                    genre=(query.get("genre") or [""])[0],
                    offset=offset,
                    limit=limit,
                )
                _json_response(self, payload)
                return

            if parsed.path == "/api/entry":
                entry_id = (query.get("id") or [""])[0]
                entry = registry.get_entry(entry_id)
                if not entry:
                    _json_response(self, {"error": f"Entry not found: {entry_id}"}, status=404)
                    return
                payload = dict(entry)
                payload.pop("_searchable_text", None)
                _json_response(self, payload)
                return

            _html_response(
                self,
                (
                    "<!doctype html><html><body style='font-family: sans-serif; padding: 2rem;'>"
                    "<h1>SARA Registry Dashboard</h1>"
                    "<p>Unknown path.</p>"
                    "<p>Try <a href='/'>/</a>, <a href='/api/stats'>/api/stats</a>, or <a href='/api/entries'>/api/entries</a>.</p>"
                    "</body></html>"
                ),
                status=404,
            )

        def log_message(self, format: str, *args: Any) -> None:
            return

    return DashboardHandler


@click.command(name="dashboard")
@click.option("--host", type=str, default=DEFAULT_DASHBOARD_HOST, show_default=True)
@click.option("--port", type=int, default=DEFAULT_DASHBOARD_PORT, show_default=True)
@click.option("--source-dir", type=str, default=None, show_default="~/.sara/server")
def dashboard(host: str, port: int, source_dir: Optional[str]) -> None:
    """
    Run a developer-facing local dashboard for browsing the built SARA registry.
    """
    resolved_source_dir = source_dir or get_server_registry_dir()
    if not os.path.isdir(resolved_source_dir):
        raise click.ClickException(
            f"SARA source directory not found: {resolved_source_dir}. Run `wsa sara-build <prefix>` first or pass `--source-dir`."
        )
    registry = DashboardRegistry(resolved_source_dir)
    server = ThreadingHTTPServer((host, port), _make_handler(registry))
    click.echo(f"SARA dashboard listening on http://{host}:{port}")
    click.echo(f"Reading registry bundle from: {os.path.abspath(resolved_source_dir)}")
    click.echo(
        "This dashboard is developer-focused and separate from the agent-facing `sara server` HTTP API."
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        click.echo("Stopping SARA dashboard.")
    finally:
        server.server_close()
