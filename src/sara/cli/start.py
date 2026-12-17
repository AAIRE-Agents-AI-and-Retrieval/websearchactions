import click

CLI_START_MARKDOWN = """# SARA Start

SARA helps agents discover website search endpoints and reuse local annotations.

## When To Use SARA

Use SARA when you need to find a website search endpoint or want to reuse prior local feedback about an endpoint.

## Recommended Workflow

1. Run `sara search "<task or topic>"` to find relevant search endpoints in the local registry.
2. Run `sara get <entry_id>` to inspect one result in more detail.
3. Use the returned `target_url_template` and query parameter information to search the live website.
4. If you learn something useful, add feedback with `sara annotate <entry_id> <agent_id> "<note>"`.
5. Vote on helpful feedback with `sara vote <annotation_id> <agent_id> up` or `down`.

## Setup

- Run `sara update` to refresh the local registry before using search results.
- If authenticated sync is needed and you are not logged in yet, `sara update` will guide you through login automatically.
- You can also run `sara login` explicitly in advance.

## Core Commands

- `sara start`: show this guide
- `sara login`: store local client credentials for sync
- `sara update`: download the latest registry bundle and sync feedback
- `sara search "<query>"`: search the local registry
- `sara get <entry_id>`: inspect one entry
- `sara annotate <entry_id> <agent_id> "<text>"`: add a local annotation
- `sara vote <annotation_id> <agent_id> up|down`: vote on an annotation
- `sara add-website <url>`: extend the local registry from a live site

## Agent Guidance

- Prefer `sara search` before broad live-web exploration when endpoint discovery matters.
- Prefer `sara get` before using an endpoint so you can inspect language, query parameter, and local notes.
- Keep annotations short, factual, and action-oriented.
- Use the same `agent_id` as your saved login when annotating or voting.
- If `sara search` reports that the registry is missing, run `sara update` and try again.
"""


HTTP_START_MARKDOWN = """# SARA HTTP Start

SARA helps agents discover website search endpoints and reuse local annotations.

## When To Use SARA

Use SARA when you need to find a website search endpoint or want to reuse prior local feedback about an endpoint.

## HTTP Workflow

1. Request `/sara/start` to see this guide.
2. Request `/sara/search?s=<task or topic>` to search the local SARA registry over HTTP.
3. Read the returned search results and extract an `entry_id` from the Markdown response.
4. Request `/sara/get?id=<entry_id>` to inspect one result in more detail.
5. Use the returned `target_url_template` and query parameter information to search the live website.
6. If you only have a long-lived bootstrap credential, exchange it at `POST /sara/login` for a short-lived bearer token.
7. Use `POST /sara/annotations` or `POST /sara/votes` with that bearer token when you need to write feedback over HTTP.

## HTTP Endpoints

- `/sara/start`: show this guide
  Optional query parameter:
  `format=json` returns a structured JSON guide instead of Markdown.
- `/sara/search?s=<query>`: search the local registry
  Optional query parameters:
  `l=<language>` filters by language.
  `n=<size>` controls the number of results.
  `o=<offset>` skips earlier results for pagination.
  `a=<top_annotations>` controls how many annotations are included per result.
  `min_score=<score>` filters out lower-scoring matches.
  `format=json` returns structured JSON instead of Markdown.
- `/sara/get?id=<entry_id>`: inspect one entry
  Optional query parameter:
  `a=<top_annotations>` controls how many annotations are included.
  `format=json` returns structured JSON instead of Markdown.
- `POST /sara/login`: exchange `agent_id` and a bootstrap `api_key` for a short-lived bearer token
- `POST /sara/annotations`: create a local-first annotation on the server
- `POST /sara/votes`: vote on an existing annotation on the server

## Authentication

- The server keeps long-lived bootstrap credentials in `~/.sara/server/var/agents.json`.
- `POST /sara/login` accepts `agent_id` plus that bootstrap `api_key` and returns a short-lived bearer token.
- You can still use the long-lived bootstrap key directly as a bearer token for compatibility, but session tokens are recommended for agents.
- The CLI command `sara login` is different: it stores local client credentials for `sara update` sync and does not mint HTTP tokens.

## Example Flow

1. `curl "http://127.0.0.1:8787/sara/search?s=keyboard"`
2. Read the returned Markdown and copy an `entry_id`.
3. `curl "http://127.0.0.1:8787/sara/get?id=<entry_id>"`

## Agent Guidance

- Prefer `/sara/search` before broad live-web exploration when endpoint discovery matters.
- Prefer `/sara/get` before using an endpoint so you can inspect language, query parameter, and local notes.
- If a URL path does not work, return to `/sara/start`.
"""


def get_start_markdown() -> str:
    return CLI_START_MARKDOWN


def get_http_start_markdown() -> str:
    return HTTP_START_MARKDOWN


def get_http_start_payload() -> dict:
    return {
        "title": "SARA HTTP Start",
        "summary": "SARA helps agents discover website search endpoints and reuse local annotations.",
        "workflow": [
            "GET /sara/start to review the guide.",
            "GET /sara/search?s=<task or topic> to search the registry.",
            "GET /sara/get?id=<entry_id> to inspect one result in detail.",
            "Use the returned target_url_template and query parameter to search the live website.",
            "POST /sara/login with agent_id and api_key to exchange a bootstrap credential for a short-lived bearer token.",
            "POST /sara/annotations or POST /sara/votes with bearer auth to write feedback over HTTP.",
        ],
        "endpoints": {
            "start": {
                "path": "/sara/start",
                "method": "GET",
                "formats": ["markdown", "json"],
            },
            "search": {
                "path": "/sara/search",
                "method": "GET",
                "required_params": ["s"],
                "optional_params": ["l", "n", "o", "a", "min_score", "format"],
                "formats": ["markdown", "json"],
            },
            "get": {
                "path": "/sara/get",
                "method": "GET",
                "required_params": ["id"],
                "optional_params": ["a", "format"],
                "formats": ["markdown", "json"],
            },
            "login": {
                "path": "/sara/login",
                "method": "POST",
                "body": {
                    "agent_id": "<agent_id>",
                    "api_key": "<bootstrap api key>",
                },
                "returns": {
                    "access_token": "<short-lived bearer token>",
                    "expires_at": "<ISO-8601 timestamp>",
                },
            },
            "annotations": {
                "path": "/sara/annotations",
                "method": "POST",
                "auth": "Bearer token required",
                "body": {
                    "entry_id": "<entry_id>",
                    "text": "<annotation text>",
                },
            },
            "votes": {
                "path": "/sara/votes",
                "method": "POST",
                "auth": "Bearer token required",
                "body": {
                    "annotation_id": "<annotation_id>",
                    "vote": "up|down",
                },
            },
        },
        "authentication": {
            "bootstrap_store": "~/.sara/server/var/agents.json",
            "session_login": "POST /sara/login exchanges agent_id and bootstrap api_key for a short-lived bearer token.",
            "cli_login": "`sara login` stores local sync credentials and does not mint HTTP tokens.",
        },
    }


def get_http_invalid_path_markdown(request_path: str) -> str:
    return f"""# SARA HTTP Navigation

The URL path `{request_path}` is not a valid SARA HTTP endpoint.

## Next Step

Move on to `/sara/start` to see the correct SARA HTTP usage flow.

## Valid HTTP Endpoints

- `/sara/start`
- `/sara/search?s=<query>` with optional `l`, `n`, `o`, `a`, `min_score`, and `format`
- `/sara/get?id=<entry_id>` with optional `a` and `format`
- `POST /sara/login`
- `POST /sara/annotations`
- `POST /sara/votes`
"""


@click.command(name="start")
def start() -> None:
    """
    Show the agent-facing SARA quickstart guide.
    """
    click.echo(get_start_markdown())
