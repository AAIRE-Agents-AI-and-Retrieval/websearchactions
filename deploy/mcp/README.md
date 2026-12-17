# Hosting the WebSearchActions MCP server behind Cloudflare

This folder describes how to run `wsa-mcp` as a public, remote MCP server (streamable HTTP)
behind a Cloudflare Tunnel (for the FAITH cluster see `deploy/k8s/`). Nothing here is deployed automatically. You need a machine with
about 3 GB of free RAM, a Cloudflare account and a domain on Cloudflare.

```
MCP client ──HTTPS──> Cloudflare (WAF rate limit, optional Access) ──tunnel──> cloudflared
                                                                        │
                                                       127.0.0.1:8000 wsa-mcp serve --transport http
```

The server never listens on a public interface. `cloudflared` opens an outbound tunnel, so the
machine needs no open port.

## 1. Run the server locally

With uv:

```bash
uv sync --extra mcp
export WSA_MCP_BEARER_TOKEN="$(openssl rand -hex 32)"   # keep it in .env, never commit it
export WSA_CONTACT_URL="https://example.org/websearchactions-bot"   # page that explains the bot
uv run wsa-mcp serve --transport http --host 127.0.0.1 --port 8000 \
    --allowed-host mcp.example.org --trust-cloudflare
```

Or with Docker (build from the repository root):

```bash
docker build -f deploy/mcp/Dockerfile -t websearchactions-mcp .
docker run -d --name wsa-mcp --restart unless-stopped -p 127.0.0.1:8000:8000 \
    -v wsa-cache:/cache -e WSA_PUBLIC_HOST=mcp.example.org \
    -e WSA_TRUST_CLOUDFLARE=1 -e WSA_MCP_BEARER_TOKEN -e WSA_CONTACT_URL websearchactions-mcp
```

The first start downloads the release files from Hugging Face (about 180 MB) and builds the
BM25 index (about 20 s). Until then, tool calls wait for the index.

Options:

- `--allowed-host`: the public host name. The server rejects other `Host` headers (DNS
  rebinding protection). Repeat the option for more names.
- `--trust-cloudflare`: count the request budget per `Cf-Access-Authenticated-User-Email`
  (with Cloudflare Access) or per `CF-Connecting-IP`. Use it only when the port is reachable
  through the tunnel alone; else a client can forge these headers. Without it, every caller
  behind the tunnel shares one budget (the peer address of `cloudflared`).
- `--trust-forwarded <CIDR>`: read `X-Forwarded-For` only from peers in this range (the
  reverse proxy or ingress controller; repeatable). The client is the right-most address
  outside the trusted ranges. Other peers' headers are ignored.
- `--public` (or `WSA_PUBLIC_MODE=1`): serve on a non-loopback address without a bearer token.
  Without `--public` and without a token the server refuses to listen on a public address.
- `WSA_MCP_BEARER_TOKEN`: if set, `/mcp` and the pages need `Authorization: Bearer <token>`;
  `/healthz`, `/readyz`, `/robots.txt` stay open.
- `WSA_PUBLIC_URL`: public base URL, shown on `/api` and used for the bot contact URL
  `<WSA_PUBLIC_URL>/about#bot` unless `WSA_CONTACT_URL` is set.
- Privacy: no uvicorn access log; one JSON line per request on stdout (time, route, status,
  latency, tool, selector, target domain) without IP, client id, query, User-Agent or Referer.
  Client ids for budgets are HMACs of the IP (IPv6 /64) with a random salt that changes daily.
- `WSA_DATA_DIR`: read the release from a local folder instead of Hugging Face;
  `WSA_HF_REVISION` pins a dataset revision.
- `WSA_EMBED_BASE_URL` / `WSA_EMBED_API_KEY` / `WSA_EMBED_MODEL` and `WSA_RERANK_BASE_URL` /
  `WSA_RERANK_API_KEY` / `WSA_RERANK_MODEL`: dense ranking and LLM reranking for `select_sites`
  through OpenAI-compatible endpoints. Without them `select_sites` uses BM25. The first start
  with dense embeds all 130,484 site documents once (cached in `WSA_CACHE_DIR`).

Check it from the same machine:

```bash
curl -s -X POST http://127.0.0.1:8000/mcp \
    -H "Authorization: Bearer $WSA_MCP_BEARER_TOKEN" \
    -H "Content-Type: application/json" -H "Accept: application/json, text/event-stream" \
    -H "Host: mcp.example.org" \
    -d '{"jsonrpc":"2.0","id":1,"method":"tools/list","params":{}}'
```

## 2. Server-side limits for `search_site`

`search_site` fetches a live page from a third-party website. The server is not an open proxy:
it only fetches the search URL of sites in the registry, obeys robots.txt, sends the research
User-Agent `WebSearchActionsResearchBot/1.0 (+<WSA_CONTACT_URL or WSA_PUBLIC_URL/about#bot>)` and waits at least 1 s
between requests to one host. Further limits, all set by environment variables:

| variable | default | meaning |
|---|---|---|
| `WSA_MCP_GLOBAL_PER_MINUTE` | 60 | searches per minute, whole server |
| `WSA_MCP_GLOBAL_PER_DAY` | 5000 | searches per day, whole server |
| `WSA_MCP_CLIENT_PER_MINUTE` | 10 | searches per minute, per client |
| `WSA_MCP_CLIENT_PER_DAY` | 200 | searches per day, per client |
| `WSA_MCP_HOST_PER_DAY` | 300 | searches per target host per 24 h |
| `WSA_MCP_MAX_CONCURRENT_FETCHES` | 16 | outbound fetches at once, whole server |
| `WSA_MCP_SELECT_CLIENT_PER_MINUTE` | 20 | `select_sites` per minute, per client |
| `WSA_MCP_SELECT_CLIENT_PER_DAY` | 300 | `select_sites` per day, per client |
| `WSA_MCP_SELECT_GLOBAL_PER_MINUTE` | 60 | `select_sites` per minute, whole server |
| `WSA_MCP_SELECT_GLOBAL_PER_DAY` | 0 | `select_sites` per day, whole server |
| `WSA_MCP_HTTP_CLIENT_PER_MINUTE` | 120 | HTTP requests per minute, per client (else 429) |
| `WSA_MCP_MAX_BODY_BYTES` | 16384 | request body of `/mcp` |
| `WSA_MCP_MAX_PENDING_PER_HOST` | 2 | searches waiting for one host; more get `host_busy` |
| `WSA_MCP_MAX_PAGE_BYTES` | 2000000 | bytes read per page |
| `WSA_MCP_TIMEOUT` | 15 | seconds per socket operation |
| `WSA_MCP_REQUEST_DEADLINE` | 20 | seconds per fetch, redirects included |
| `WSA_MCP_MAX_TEXT_CHARS` | 6000 | page text returned |
| `WSA_MCP_MAX_LINKS` | 20 | result links returned |
| `WSA_MCP_MAX_QUERY_CHARS` | 300 | query length |

A value of 0 switches a budget off. Budgets are kept in memory and reset when the server
restarts. Requests over the budget return `status: rate_limited` without a fetch.

Every hop (first URL, redirects, robots.txt) passes an SSRF guard: only http/https on ports
80/443, and the host must resolve to public addresses only (no loopback, private, link-local,
CGNAT, multicast or reserved ranges, IPv6 included); the connection goes to the checked
address (DNS rebinding). Refused hops return `blocked_address`. Domains in the denylist file
(`--denylist` / `WSA_DENYLIST_FILE`, one registrable domain per line, `#` comments) return
`site_opted_out`.

## 2a. REST API and event stream

The same server offers the two tools as JSON under `/api/v1` (GUI and `curl`; no CORS). They use
the same code path and the same budgets as the MCP tools: one pool per client, so MCP and REST
calls count together. A budget hit gives HTTP 429 with `Retry-After` (60 s for per-minute
limits, 3600 s for day limits, 5 s for `host_busy`). Unknown site: 404, bad input: 400,
registry still loading: 503. A search that ran and failed (robots, blocked address, opt-out,
timeout) is HTTP 200 with its `status`. With a bearer token set, `/api/v1/*` needs it like `/mcp`.

```bash
curl -s 'http://127.0.0.1:8000/api/v1/select?q=gorilla+births&k=5&language=en'
curl -s -X POST http://127.0.0.1:8000/api/v1/search -H 'Content-Type: application/json' \
    -d '{"site": "<site_id or URL>", "query": "gorilla births"}'
curl -sN 'http://127.0.0.1:8000/api/v1/stream?q=gorilla+births&k=5'
```

- `GET /api/v1/select?q=&k=&genre=&language=`: the `select_sites` result plus `elapsed_ms`.
  Select budget (per client and global).
- `POST /api/v1/search {"site", "query"}`: `site_id`, `domain`, `query`, `url` (exact URL
  sent), `final_url`, `status`, `http_status`, `reason`, `title`, `links` (list of
  `{url, text}`, text is the anchor text), `elapsed_ms`. No page text (use the MCP tool).
  `GET` returns 405.
- `GET /api/v1/stream?q=&k=5` (k at most 5): NDJSON, one JSON object per line, `event` is
  `selected` (ranked sites), then per site `site_started` and `site_done` or `site_failed` in
  the order the concurrent searches finish, then `done` (counts, `elapsed_ms`). Results of
  different sites are not merged or re-scored. Disable proxy buffering for this route (the
  server sets `X-Accel-Buffering: no`). A select-budget hit gives 429 before the stream starts;
  a search-budget hit inside a run is a `site_failed` event with `status: rate_limited`.
- The access log has only route, status, latency, tool, selector and target domain: no IP,
  client id, query or User-Agent, also for these routes.

## 3. Cloudflare Tunnel

```bash
cloudflared tunnel login
cloudflared tunnel create websearchactions-mcp
cloudflared tunnel route dns websearchactions-mcp mcp.example.org
cp deploy/mcp/cloudflared.example.yml ~/.cloudflared/config.yml   # fill in tunnel ID and host
cloudflared tunnel run websearchactions-mcp
```

Run `cloudflared` as a service (`sudo cloudflared service install`) for a permanent setup.
The example configuration forwards only `/mcp` and answers 404 for every other path.

## 4. Cloudflare rate limiting

In the Cloudflare dashboard: Security > WAF > Rate limiting rules, create a rule:

- If incoming requests match: `http.host eq "mcp.example.org" and starts_with(http.request.uri.path, "/mcp")`
- Count by: IP (or, with Access, the header `Cf-Access-Authenticated-User-Email`)
- Rate: 60 requests per 1 minute; action: Block for 1 minute

One MCP tool call is one or two HTTP requests (the server runs stateless), so 60 requests per
minute leave room for normal agent use and stop loops early. The server budget in section 2
still applies behind it.

## 5. Access control: Cloudflare Access or a bearer token

Choose at least one.

- **Bearer token** (simplest, works with every MCP client that can send headers): set
  `WSA_MCP_BEARER_TOKEN` on the server and give the token to the users. Rotate it by restarting
  the server with a new value.
- **Cloudflare Access**: Zero Trust > Access > Applications > Self-hosted, application domain
  `mcp.example.org`, path `/mcp`. For people, allow e-mail addresses or an identity provider; for
  agents, create a service token and a policy with action *Service Auth*. Clients then send
  `CF-Access-Client-Id` and `CF-Access-Client-Secret`. With `--trust-cloudflare` the budget is
  counted per signed-in user.

## 6. Client configuration

Claude Code:

```bash
claude mcp add --transport http websearchactions https://mcp.example.org/mcp \
    --header "Authorization: Bearer <token>"
```

Other clients (JSON configuration with remote servers):

```json
{
  "mcpServers": {
    "websearchactions": {
      "type": "http",
      "url": "https://mcp.example.org/mcp",
      "headers": { "Authorization": "Bearer <token>" }
    }
  }
}
```

## Checklist before going public

- `WSA_CONTACT_URL` points to a page that explains the bot and gives a contact address.
- The port is bound to 127.0.0.1 (or the Docker port is published on 127.0.0.1 only).
- A bearer token or Cloudflare Access protects `/mcp`; a WAF rate-limiting rule is active.
- `--allowed-host` names the public host; `--trust-cloudflare` is set only behind the tunnel.
- Logs (`docker logs wsa-mcp`) show the start line `MCP endpoint: ...` and `ready (bm25)`.
