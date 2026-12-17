# WebSearchActions public service: MCP endpoint /mcp, pages /, /api, /about, probes /healthz and
# /readyz (streamable HTTP on port 8000).
#
# Build from the repository root:
#   docker build -f deploy/mcp/Dockerfile -t websearchactions-mcp .
# Run locally in public mode (no token; budgets, SSRF guard and privacy log on):
#   docker run --rm -p 127.0.0.1:8000:8000 -v wsa-cache:/cache \
#       -e WSA_PUBLIC_HOST=localhost -e WSA_PUBLIC_URL=http://localhost:8000 websearchactions-mcp
#
# The image holds no data and no secrets. The release (about 180 MB) is downloaded from Hugging
# Face on the first start into the /cache volume; the BM25 index is built in memory at start
# (about 20 s, 2 GB RAM). The container runs as uid 10001 and works with a read-only root file
# system (writable: /cache and /tmp).

FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.13.13 /uv /usr/local/bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    HF_HOME=/cache/huggingface \
    WSA_CACHE_DIR=/cache/websearchactions \
    HOME=/tmp \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
RUN uv sync --frozen --no-dev --no-editable --extra mcp \
    && useradd --no-create-home --uid 10001 wsa \
    && mkdir -p /cache && chown 10001 /cache

USER 10001
VOLUME ["/cache"]
EXPOSE 8000

# Inside the container --host 0.0.0.0. Settings come from the environment:
#   WSA_PUBLIC_HOST      public host name (DNS rebinding check, --allowed-host)
#   WSA_TRUST_FORWARDED  CIDR of the reverse proxy / ingress controller whose X-Forwarded-For
#                        is trusted (empty: use the TCP peer address)
#   WSA_TRUST_CLOUDFLARE=1  trust CF-Connecting-IP (only behind a Cloudflare Tunnel)
#   WSA_PUBLIC_MODE=1    serve without a bearer token (set WSA_MCP_BEARER_TOKEN instead to
#                        require a token)
#   WSA_EDGE_SECRET_SHA256  edge lock: comma-separated SHA-256 hex of the secret the Cloudflare
#                        Worker sends as x-ours-edge (two during a rotation). Empty (default) =
#                        lock off. Read by wsa-mcp directly (click envvar), no CMD flag needed.
#   WSA_LOCKED_HOSTS     comma-separated Host values the lock applies to; there a request without a
#                        valid x-ours-edge gets a 308 to https://websearchactions.ourrs.eu. Other
#                        hosts (probes on the pod IP) pass. A valid request takes the client IP
#                        from x-ourrs-client-ip.
#   WSA_PUBLIC_URL, WSA_DENYLIST_FILE, WSA_HF_REVISION, WSA_MCP_* limits: see deploy/k8s.
ENV WSA_PUBLIC_HOST=localhost \
    WSA_TRUST_FORWARDED= \
    WSA_PUBLIC_MODE=1
CMD ["sh", "-c", "exec /app/.venv/bin/wsa-mcp --env-file /dev/null serve --transport http --host 0.0.0.0 --port 8000 --allowed-host \"$WSA_PUBLIC_HOST\" ${WSA_TRUST_FORWARDED:+--trust-forwarded \"$WSA_TRUST_FORWARDED\"}"]
