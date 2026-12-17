import json
import mimetypes
import os
import uuid
from datetime import UTC, datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Tuple
from urllib.parse import parse_qs, unquote, urlparse

import click

from sara.cli.start import (
    get_http_invalid_path_markdown,
    get_http_start_markdown,
    get_http_start_payload,
)
from sara.common import (
    build_entry_response_payload,
    build_feedback_event,
    build_search_response_payload,
    get_annotations_for_endpoint,
    get_annotations_for_endpoints,
    get_entry_from_dir,
    get_server_agents_path,
    get_server_registry_dir,
    get_server_var_dir,
    load_registry_bundle_from_dir,
    load_search_index_from_dir,
    materialize_feedback_records,
    render_entry_markdown,
    render_search_results_markdown,
    search_registry_page_entries,
)
from sara.sync import validate_feedback_event

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8787
DEFAULT_SESSION_TTL_HOURS = 12


def _read_json(path: str, default: Any) -> Any:
    if not os.path.isfile(path):
        return default
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def _write_json(path: str, payload: Any) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def _load_agents(agents_path: str) -> Dict[str, Dict[str, Any]]:
    payload = _read_json(agents_path, {"agents": []})
    mapping = {}
    for entry in payload.get("agents", []):
        api_key = entry.get("api_key")
        if not api_key:
            continue
        mapping[api_key] = entry
    return mapping


def _storage_paths(data_dir: str) -> Dict[str, str]:
    return {
        "events": os.path.join(data_dir, "events.json"),
        "rejections": os.path.join(data_dir, "rejections.json"),
        "sessions": os.path.join(data_dir, "sessions.json"),
    }


def _load_events(data_dir: str) -> List[Dict[str, Any]]:
    return _read_json(_storage_paths(data_dir)["events"], [])


def _save_events(data_dir: str, events: List[Dict[str, Any]]) -> None:
    _write_json(_storage_paths(data_dir)["events"], events)


def _load_rejections(data_dir: str) -> List[Dict[str, Any]]:
    return _read_json(_storage_paths(data_dir)["rejections"], [])


def _save_rejections(data_dir: str, rejections: List[Dict[str, Any]]) -> None:
    _write_json(_storage_paths(data_dir)["rejections"], rejections)


def _authorized_agent(
    handler: BaseHTTPRequestHandler, agents: Dict[str, Dict[str, Any]]
) -> Tuple[str, Dict[str, Any]]:
    auth_header = handler.headers.get("Authorization", "")
    claimed_agent_id = handler.headers.get("X-SARA-Agent-ID", "")
    if not auth_header.startswith("Bearer "):
        raise PermissionError("Missing bearer token.")
    bearer_token = auth_header.split(" ", 1)[1].strip()
    session = _get_active_session(get_server_var_dir(), bearer_token)
    if session is not None:
        agent_id = session.get("agent_id")
        agent = {
            "agent_id": agent_id,
            "active": True,
            "auth_type": "session",
            "session_id": session.get("session_id"),
            "expires_at": session.get("expires_at"),
        }
    else:
        agent = agents.get(bearer_token)
        if not agent or agent.get("active", True) is not True:
            raise PermissionError("Invalid, expired, or inactive bearer token.")
        agent = dict(agent)
        agent["auth_type"] = "api_key"
    agent_id = agent.get("agent_id")
    if not agent_id:
        raise PermissionError("Agent record is missing agent_id.")
    if claimed_agent_id and claimed_agent_id != agent_id:
        raise PermissionError("Claimed agent_id does not match API key.")
    return agent_id, agent


def _load_sessions(data_dir: str) -> List[Dict[str, Any]]:
    return _read_json(_storage_paths(data_dir)["sessions"], [])


def _save_sessions(data_dir: str, sessions: List[Dict[str, Any]]) -> None:
    _write_json(_storage_paths(data_dir)["sessions"], sessions)


def _parse_iso8601(value: str | None) -> datetime | None:
    if not value:
        return None
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def _prune_sessions(data_dir: str) -> List[Dict[str, Any]]:
    now = datetime.now(UTC)
    active_sessions = []
    changed = False
    for session in _load_sessions(data_dir):
        expires_at = _parse_iso8601(session.get("expires_at"))
        if expires_at is None or expires_at <= now:
            changed = True
            continue
        active_sessions.append(session)
    if changed:
        _save_sessions(data_dir, active_sessions)
    return active_sessions


def _get_active_session(data_dir: str, token: str) -> Dict[str, Any] | None:
    for session in _prune_sessions(data_dir):
        if session.get("token") == token:
            return session
    return None


def _create_login_session(
    *,
    data_dir: str,
    agent_id: str,
) -> Dict[str, Any]:
    now = datetime.now(UTC).replace(microsecond=0)
    expires_at = now + timedelta(hours=DEFAULT_SESSION_TTL_HOURS)
    sessions = _prune_sessions(data_dir)
    session = {
        "session_id": str(uuid.uuid4()),
        "token": str(uuid.uuid4()),
        "agent_id": agent_id,
        "created_at": now.isoformat(),
        "expires_at": expires_at.isoformat(),
    }
    sessions.append(session)
    _save_sessions(data_dir, sessions)
    return session


def _login_with_bootstrap_secret(
    *,
    data_dir: str,
    agents_path: str,
    payload: Dict[str, Any],
) -> Dict[str, Any]:
    agent_id = (payload.get("agent_id") or "").strip()
    api_key = (payload.get("api_key") or "").strip()
    if not agent_id:
        raise click.ClickException("Missing required JSON field `agent_id`.")
    if not api_key:
        raise click.ClickException("Missing required JSON field `api_key`.")
    agent = _load_agents(agents_path).get(api_key)
    if not agent or agent.get("active", True) is not True:
        raise click.ClickException("Invalid or inactive bootstrap credential.")
    if agent.get("agent_id") != agent_id:
        raise click.ClickException("Provided agent_id does not match the bootstrap credential.")
    session = _create_login_session(data_dir=data_dir, agent_id=agent_id)
    return {
        "agent_id": agent_id,
        "token_type": "Bearer",
        "access_token": session["token"],
        "expires_at": session["expires_at"],
        "issued_at": session["created_at"],
        "auth_mode": "session",
    }


def _process_sync_request(
    *,
    data_dir: str,
    payload: Dict[str, Any],
    agent_id: str,
) -> Dict[str, Any]:
    existing_events = _load_events(data_dir)
    accepted: List[Dict[str, Any]] = []
    rejected: List[Dict[str, Any]] = []

    next_seq = 1
    if existing_events:
        next_seq = max(event.get("remote_seq", 0) for event in existing_events) + 1

    batch_events = payload.get("events") or []
    processing_events = list(existing_events)
    for candidate in batch_events:
        server_received_at = datetime.now(UTC).replace(microsecond=0).isoformat()
        candidate = dict(candidate)
        candidate["created_at"] = server_received_at
        normalized_event, reason = validate_feedback_event(
            candidate,
            agent_id=agent_id,
            existing_events=processing_events,
        )
        if normalized_event is None:
            rejected.append(
                {
                    "event_id": candidate.get("event_id"),
                    "reason": reason,
                }
            )
            continue
        normalized_event["remote_seq"] = next_seq
        normalized_event["server_received_at"] = server_received_at
        next_seq += 1
        accepted.append(normalized_event)
        processing_events.append(normalized_event)

    if accepted:
        existing_events.extend(accepted)
        _save_events(data_dir, existing_events)
    if rejected:
        rejection_log = _load_rejections(data_dir)
        rejection_log.extend(rejected)
        _save_rejections(data_dir, rejection_log)

    since_seq = int(payload.get("since_seq") or 0)
    events_since = [
        event for event in _load_events(data_dir) if int(event.get("remote_seq") or 0) > since_seq
    ]
    next_since_seq = since_seq
    if events_since:
        next_since_seq = max(int(event.get("remote_seq") or 0) for event in events_since)

    return {
        "accepted": accepted,
        "rejected": rejected,
        "events": events_since,
        "next_since_seq": next_since_seq,
    }


def _safe_source_path(source_dir: str, request_path: str) -> str | None:
    normalized_path = unquote(request_path.split("?", 1)[0])
    if normalized_path == "/":
        return None
    relative_path = normalized_path.lstrip("/")
    if not relative_path:
        return None
    candidate_path = os.path.abspath(os.path.join(source_dir, relative_path))
    source_root = os.path.abspath(source_dir)
    if not candidate_path.startswith(source_root + os.sep) and candidate_path != source_root:
        return None
    return candidate_path


def _first_param(params: Dict[str, List[str]], *names: str) -> str | None:
    for name in names:
        values = params.get(name)
        if values:
            value = values[0].strip()
            if value:
                return value
    return None


def _parse_positive_int(
    params: Dict[str, List[str]],
    *,
    default: int,
    field_name: str,
    aliases: tuple[str, ...],
) -> int:
    raw_value = _first_param(params, *aliases)
    if raw_value is None:
        return default
    try:
        value = int(raw_value)
    except ValueError as exc:
        raise click.ClickException(f"Invalid integer for `{field_name}`: `{raw_value}`.") from exc
    if value < 1:
        raise click.ClickException(f"`{field_name}` must be at least 1.")
    return value


def _parse_optional_positive_int(
    params: Dict[str, List[str]],
    *,
    field_name: str,
    aliases: tuple[str, ...],
) -> int | None:
    raw_value = _first_param(params, *aliases)
    if raw_value is None:
        return None
    try:
        value = int(raw_value)
    except ValueError as exc:
        raise click.ClickException(f"Invalid integer for `{field_name}`: `{raw_value}`.") from exc
    if value < 1:
        raise click.ClickException(f"`{field_name}` must be at least 1.")
    return value


def _parse_optional_float(
    params: Dict[str, List[str]],
    *,
    field_name: str,
    aliases: tuple[str, ...],
) -> float | None:
    raw_value = _first_param(params, *aliases)
    if raw_value is None:
        return None
    try:
        return float(raw_value)
    except ValueError as exc:
        raise click.ClickException(f"Invalid number for `{field_name}`: `{raw_value}`.") from exc


def _parse_nonnegative_int(
    params: Dict[str, List[str]],
    *,
    default: int,
    field_name: str,
    aliases: tuple[str, ...],
) -> int:
    raw_value = _first_param(params, *aliases)
    if raw_value is None:
        return default
    try:
        value = int(raw_value)
    except ValueError as exc:
        raise click.ClickException(f"Invalid integer for `{field_name}`: `{raw_value}`.") from exc
    if value < 0:
        raise click.ClickException(f"`{field_name}` must be at least 0.")
    return value


def _wants_json(params: Dict[str, List[str]]) -> bool:
    return (_first_param(params, "format") or "").lower() == "json"


def _next_remote_seq(existing_events: List[Dict[str, Any]]) -> int:
    if not existing_events:
        return 1
    return max(int(event.get("remote_seq") or 0) for event in existing_events) + 1


def _load_server_feedback(data_dir: str) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    return materialize_feedback_records(_load_events(data_dir))


def _build_http_search_payload(
    *,
    source_dir: str,
    data_dir: str,
    query_text: str,
    language: str | None,
    size: int,
    offset: int,
    top_annotations: int,
    min_score: float | None,
) -> Dict[str, Any]:
    entries = load_registry_bundle_from_dir(source_dir)
    search_index = load_search_index_from_dir(source_dir)
    results, total_count, next_offset = search_registry_page_entries(
        query_text,
        size,
        language=language,
        min_score=min_score,
        offset=offset,
        entries=entries,
        search_index=search_index,
    )
    annotations, votes = _load_server_feedback(data_dir)
    entry_ids = [result["id"] for result in results if result.get("id")]
    annotations_by_entry = get_annotations_for_endpoints(
        entry_ids,
        top_annotations,
        annotations=annotations,
        votes=votes,
    )
    return build_search_response_payload(
        query_text,
        results,
        annotations_by_entry,
        language=language,
        size=size,
        offset=offset,
        top_annotations=top_annotations,
        min_score=min_score,
        total_count=total_count,
        next_offset=next_offset,
    )


def _build_http_search_markdown(payload: Dict[str, Any]) -> str:
    navigation = [
        "# SARA HTTP Search",
        "",
        "Use `/sara/get?id=<entry_id>&a=<top_annotations>` to inspect one result in more detail.",
        "Use `format=json` when you need structured results.",
        "Use `/sara/start` to review the HTTP usage flow.",
        "",
    ]
    annotations_by_entry = {
        result.get("id"): result.get("annotations") or [] for result in payload.get("results", [])
    }
    search_markdown = render_search_results_markdown(
        payload.get("query") or "",
        payload.get("results") or [],
        annotations_by_entry,
        offset=int(payload.get("offset") or 0),
        size=payload.get("size"),
        total_count=payload.get("total_count"),
        next_offset=payload.get("next_offset"),
    )
    return "\n".join(navigation) + search_markdown


def _build_http_entry_payload(
    *,
    source_dir: str,
    data_dir: str,
    entry_id: str,
    top_annotations: int | None,
) -> Dict[str, Any]:
    entry = get_entry_from_dir(entry_id, source_dir)
    annotations, votes = _load_server_feedback(data_dir)
    entry_annotations = get_annotations_for_endpoint(
        entry_id,
        top_annotations,
        annotations=annotations,
        votes=votes,
    )
    return build_entry_response_payload(entry, entry_annotations)


def _build_http_entry_markdown(payload: Dict[str, Any]) -> str:
    navigation = [
        "# SARA HTTP Entry",
        "",
        "Use `/sara/search?s=<query>&l=<language>&n=<size>&a=<top_annotations>` to search for more endpoints.",
        "Use `format=json` when you need structured output.",
        "Use `/sara/start` to review the HTTP usage flow.",
        "",
    ]
    entry_markdown = render_entry_markdown(payload, payload.get("annotations") or [])
    return "\n".join(navigation) + entry_markdown


def _store_server_feedback_event(
    *,
    data_dir: str,
    candidate: Dict[str, Any],
    agent_id: str,
) -> Dict[str, Any]:
    existing_events = _load_events(data_dir)
    server_received_at = datetime.now(UTC).replace(microsecond=0).isoformat()
    submitted_event = dict(candidate)
    submitted_event["created_at"] = server_received_at
    normalized_event, reason = validate_feedback_event(
        submitted_event,
        agent_id=agent_id,
        existing_events=existing_events,
    )
    if normalized_event is None:
        rejection_log = _load_rejections(data_dir)
        rejection_log.append(
            {
                "event_id": submitted_event.get("event_id"),
                "reason": reason,
            }
        )
        _save_rejections(data_dir, rejection_log)
        raise click.ClickException(reason or "Feedback event rejected.")

    normalized_event["remote_seq"] = _next_remote_seq(existing_events)
    normalized_event["server_received_at"] = server_received_at
    existing_events.append(normalized_event)
    _save_events(data_dir, existing_events)
    return normalized_event


def _make_handler(data_dir: str, agents_path: str, source_dir: str):
    class SARAServerHandler(BaseHTTPRequestHandler):
        server_version = "SARAServer/0.1"

        def _send_json(self, status_code: int, payload: Dict[str, Any]) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_markdown(self, status_code: int, markdown: str) -> None:
            body = markdown.encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "text/markdown; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_file(self, path: str) -> None:
            if not os.path.isfile(path):
                self._send_json(404, {"error": "Not found"})
                return
            content_type, _ = mimetypes.guess_type(path)
            with open(path, "rb") as handle:
                body = handle.read()
            self.send_response(200)
            self.send_header("Content-Type", content_type or "application/octet-stream")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path == "/":
                self._send_markdown(200, get_http_invalid_path_markdown("/"))
                return
            if parsed.path == "/health":
                self._send_json(200, {"ok": True})
                return
            if parsed.path == "/sara/start":
                params = parse_qs(parsed.query)
                if _wants_json(params):
                    self._send_json(200, get_http_start_payload())
                    return
                self._send_markdown(200, get_http_start_markdown())
                return
            if parsed.path == "/sara/search":
                params = parse_qs(parsed.query)
                query_text = _first_param(params, "s", "q", "query")
                if not query_text:
                    self._send_json(400, {"error": "Missing required query parameter `s`."})
                    return
                language = _first_param(params, "l", "language")
                try:
                    size = _parse_positive_int(
                        params,
                        default=10,
                        field_name="n",
                        aliases=("n", "size"),
                    )
                    offset = _parse_nonnegative_int(
                        params,
                        default=0,
                        field_name="o",
                        aliases=("o", "offset"),
                    )
                    top_annotations = _parse_positive_int(
                        params,
                        default=3,
                        field_name="a",
                        aliases=("a", "top_annotations", "top-annotations"),
                    )
                    min_score = _parse_optional_float(
                        params,
                        field_name="min_score",
                        aliases=("min_score", "min-score"),
                    )
                    payload = _build_http_search_payload(
                        source_dir=source_dir,
                        data_dir=data_dir,
                        query_text=query_text,
                        language=language,
                        size=size,
                        offset=offset,
                        top_annotations=top_annotations,
                        min_score=min_score,
                    )
                except click.ClickException as exc:
                    self._send_json(400, {"error": str(exc)})
                    return
                if _wants_json(params):
                    self._send_json(200, payload)
                    return
                self._send_markdown(200, _build_http_search_markdown(payload))
                return
            if parsed.path == "/sara/get":
                params = parse_qs(parsed.query)
                entry_id = _first_param(params, "id", "i")
                if not entry_id:
                    self._send_json(400, {"error": "Missing required query parameter `id`."})
                    return
                try:
                    top_annotations = _parse_optional_positive_int(
                        params,
                        field_name="a",
                        aliases=("a", "top_annotations", "top-annotations"),
                    )
                    payload = _build_http_entry_payload(
                        source_dir=source_dir,
                        data_dir=data_dir,
                        entry_id=entry_id,
                        top_annotations=top_annotations,
                    )
                except click.ClickException as exc:
                    self._send_json(404, {"error": str(exc)})
                    return
                if _wants_json(params):
                    self._send_json(200, payload)
                    return
                self._send_markdown(200, _build_http_entry_markdown(payload))
                return
            if parsed.path == "/v1/feedback/events":
                try:
                    _authorized_agent(self, _load_agents(agents_path))
                except PermissionError as exc:
                    self._send_json(401, {"error": str(exc)})
                    return
                params = parse_qs(parsed.query)
                since_seq = int((params.get("since_seq") or ["0"])[0])
                events = [
                    event
                    for event in _load_events(data_dir)
                    if int(event.get("remote_seq") or 0) > since_seq
                ]
                next_since_seq = since_seq
                if events:
                    next_since_seq = max(int(event.get("remote_seq") or 0) for event in events)
                self._send_json(
                    200,
                    {
                        "events": events,
                        "next_since_seq": next_since_seq,
                    },
                )
                return

            source_path = _safe_source_path(source_dir, parsed.path)
            if source_path is not None:
                self._send_file(source_path)
                return

            self._send_markdown(404, get_http_invalid_path_markdown(parsed.path))

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            content_length = int(self.headers.get("Content-Length", "0"))
            try:
                payload = json.loads(self.rfile.read(content_length).decode("utf-8"))
            except json.JSONDecodeError:
                self._send_json(400, {"error": "Invalid JSON body"})
                return
            if parsed.path == "/v1/feedback/sync":
                try:
                    agent_id, _ = _authorized_agent(self, _load_agents(agents_path))
                except PermissionError as exc:
                    self._send_json(401, {"error": str(exc)})
                    return

                response_payload = _process_sync_request(
                    data_dir=data_dir,
                    payload=payload,
                    agent_id=agent_id,
                )
                self._send_json(200, response_payload)
                return

            if parsed.path == "/sara/login":
                try:
                    response_payload = _login_with_bootstrap_secret(
                        data_dir=data_dir,
                        agents_path=agents_path,
                        payload=payload,
                    )
                except click.ClickException as exc:
                    self._send_json(401, {"error": str(exc)})
                    return
                self._send_json(200, response_payload)
                return

            if parsed.path == "/sara/annotations":
                try:
                    agent_id, _ = _authorized_agent(self, _load_agents(agents_path))
                    entry_id = (payload.get("entry_id") or "").strip()
                    annotation_text = (payload.get("text") or "").strip()
                    if not entry_id:
                        raise click.ClickException("Missing required JSON field `entry_id`.")
                    if not annotation_text:
                        raise click.ClickException("Missing required JSON field `text`.")
                    get_entry_from_dir(entry_id, source_dir)
                    event = build_feedback_event(
                        event_type="annotation_created",
                        agent_id=agent_id,
                        payload={
                            "annotation_id": None,
                            "entry_id": entry_id,
                            "text": annotation_text,
                        },
                        event_id=str(uuid.uuid4()),
                        source="server",
                        sync_status="synced",
                    )
                    event["payload"]["annotation_id"] = event["event_id"]
                    stored_event = _store_server_feedback_event(
                        data_dir=data_dir,
                        candidate=event,
                        agent_id=agent_id,
                    )
                    annotations, votes = _load_server_feedback(data_dir)
                    annotation_count = len(
                        get_annotations_for_endpoint(
                            entry_id,
                            annotations=annotations,
                            votes=votes,
                        )
                    )
                except PermissionError as exc:
                    self._send_json(401, {"error": str(exc)})
                    return
                except click.ClickException as exc:
                    self._send_json(400, {"error": str(exc)})
                    return
                self._send_json(
                    201,
                    {
                        "annotation_id": stored_event["payload"]["annotation_id"],
                        "entry_id": entry_id,
                        "agent_id": agent_id,
                        "text": annotation_text,
                        "created_at": stored_event["created_at"],
                        "remote_seq": stored_event["remote_seq"],
                        "annotation_count_for_entry": annotation_count,
                    },
                )
                return

            if parsed.path == "/sara/votes":
                try:
                    agent_id, _ = _authorized_agent(self, _load_agents(agents_path))
                    annotation_id = (payload.get("annotation_id") or "").strip()
                    raw_vote = (payload.get("vote") or "").strip().lower()
                    if not annotation_id:
                        raise click.ClickException("Missing required JSON field `annotation_id`.")
                    if raw_vote not in {"up", "down"}:
                        raise click.ClickException("JSON field `vote` must be `up` or `down`.")
                    annotations, _ = _load_server_feedback(data_dir)
                    annotation = None
                    for item in annotations:
                        if item.get("annotation_id") == annotation_id:
                            annotation = item
                            break
                    if annotation is None:
                        raise click.ClickException(
                            f"Annotation id not found in SARA registry: {annotation_id}"
                        )
                    vote_value = 1 if raw_vote == "up" else -1
                    event = build_feedback_event(
                        event_type="vote_set",
                        agent_id=agent_id,
                        payload={
                            "vote_id": f"{annotation_id}::{agent_id}",
                            "annotation_id": annotation_id,
                            "entry_id": annotation["entry_id"],
                            "vote": vote_value,
                        },
                        event_id=str(uuid.uuid4()),
                        source="server",
                        sync_status="synced",
                    )
                    stored_event = _store_server_feedback_event(
                        data_dir=data_dir,
                        candidate=event,
                        agent_id=agent_id,
                    )
                    updated_annotations, updated_votes = _load_server_feedback(data_dir)
                    updated_annotation = None
                    for item in get_annotations_for_endpoint(
                        annotation["entry_id"],
                        annotations=updated_annotations,
                        votes=updated_votes,
                    ):
                        if item.get("annotation_id") == annotation_id:
                            updated_annotation = item
                            break
                    counts = {
                        "upvotes": 0,
                        "downvotes": 0,
                        "score": 0,
                    }
                    if updated_annotation is not None:
                        counts = {
                            "upvotes": updated_annotation.get("upvotes", 0),
                            "downvotes": updated_annotation.get("downvotes", 0),
                            "score": updated_annotation.get("score", 0),
                        }
                except PermissionError as exc:
                    self._send_json(401, {"error": str(exc)})
                    return
                except click.ClickException as exc:
                    self._send_json(400, {"error": str(exc)})
                    return
                self._send_json(
                    201,
                    {
                        "vote_id": stored_event["payload"]["vote_id"],
                        "annotation_id": annotation_id,
                        "entry_id": annotation["entry_id"],
                        "agent_id": agent_id,
                        "vote": vote_value,
                        "created_at": stored_event["created_at"],
                        "remote_seq": stored_event["remote_seq"],
                        "upvotes": counts["upvotes"],
                        "downvotes": counts["downvotes"],
                        "score": counts["score"],
                    },
                )
                return

            self._send_json(404, {"error": "Not found"})

        def log_message(self, format: str, *args: Any) -> None:
            return

    return SARAServerHandler


@click.command(name="sara-server")
@click.option("--host", type=str, default=DEFAULT_HOST, show_default=True)
@click.option("--port", type=int, default=DEFAULT_PORT, show_default=True)
@click.option("--source-dir", type=str, default=None, show_default="~/.sara/server")
def sara_server(host: str, port: int, source_dir: str | None) -> None:
    """
    Run a unified SARA server for registry downloads and feedback sync.
    """
    resolved_source_dir = source_dir or get_server_registry_dir()
    data_dir = get_server_var_dir()
    agents_file = get_server_agents_path()
    os.makedirs(data_dir, exist_ok=True)
    if not os.path.isdir(resolved_source_dir):
        raise click.ClickException(
            f"SARA source directory not found: {resolved_source_dir}. Run `wsa sara-build <prefix>` first or pass `--source-dir`."
        )
    if not os.path.isfile(agents_file):
        template = {
            "agents": [
                {
                    "agent_id": "agent-alpha",
                    "api_key": "replace-this-with-a-real-secret",
                    "active": True,
                    "note": "Use this bootstrap key with POST /sara/login to obtain a short-lived bearer token.",
                }
            ]
        }
        _write_json(agents_file, template)
        raise click.ClickException(
            f"Created template agents file at {agents_file}. Edit it and restart the server."
        )

    handler = _make_handler(data_dir, agents_file, resolved_source_dir)
    server = ThreadingHTTPServer((host, port), handler)
    click.echo(f"SARA server listening on http://{host}:{port}")
    click.echo(f"Serving bundle files from: {os.path.abspath(resolved_source_dir)}")
    click.echo("The same base URL now serves registry downloads and feedback sync.")
    click.echo("Deploy it behind HTTPS in production.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        click.echo("Stopping SARA server.")
    finally:
        server.server_close()
