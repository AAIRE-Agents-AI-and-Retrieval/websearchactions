import json
from datetime import UTC, datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urljoin
from urllib.request import Request, urlopen

from sara.common import (
    MAX_ANNOTATION_LENGTH,
    MIN_ANNOTATION_LENGTH,
    get_local_agent_identity,
    get_source_url,
    get_sync_state_path,
    load_sync_state,
    mark_synced_events,
    merge_feedback_events,
    normalize_annotation_text,
    pending_feedback_events,
    save_sync_state,
)

ANNOTATIONS_PER_HOUR = 5
ANNOTATIONS_PER_DAY = 20
VOTES_PER_HOUR = 30
VOTES_PER_DAY = 100
VOTE_FLIPS_PER_DAY = 20
DEFAULT_SYNC_TIMEOUT = 30
DEFAULT_SYNC_USER_AGENT = "WebSearchActionsBot/0.1 (+https://github.com/michaeldinzinger)"


def parse_iso8601(value: Optional[str]) -> datetime:
    if not value:
        return datetime.now(UTC)
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def _events_in_window(
    events: List[Dict[str, Any]],
    *,
    agent_id: str,
    event_type: str,
    now: datetime,
    seconds: int,
) -> List[Dict[str, Any]]:
    lower = now - timedelta(seconds=seconds)
    matched = []
    for event in events:
        if event.get("agent_id") != agent_id or event.get("event_type") != event_type:
            continue
        created_at = parse_iso8601(event.get("created_at"))
        if created_at >= lower:
            matched.append(event)
    return matched


def validate_feedback_event(
    event: Dict[str, Any],
    *,
    agent_id: str,
    existing_events: List[Dict[str, Any]],
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    event_type = event.get("event_type")
    event_id = event.get("event_id")
    payload = event.get("payload") or {}
    created_at = event.get("created_at")

    if event_type not in {"annotation_created", "vote_set"}:
        return None, "Unsupported event_type."
    if not event_id:
        return None, "Missing event_id."

    now = parse_iso8601(created_at)

    if event_type == "annotation_created":
        annotation_id = payload.get("annotation_id")
        entry_id = payload.get("entry_id")
        text = (payload.get("text") or "").strip()

        if annotation_id != event_id:
            return None, "annotation_id must equal event_id."
        if not entry_id:
            return None, "Missing entry_id."
        if len(text) < MIN_ANNOTATION_LENGTH:
            return None, f"Annotation text must be at least {MIN_ANNOTATION_LENGTH} characters."
        if len(text) > MAX_ANNOTATION_LENGTH:
            return None, f"Annotation text must be at most {MAX_ANNOTATION_LENGTH} characters."

        normalized_text = normalize_annotation_text(text)
        for existing in existing_events:
            if existing.get("event_type") != "annotation_created":
                continue
            existing_payload = existing.get("payload") or {}
            if existing.get("agent_id") != agent_id:
                continue
            if existing_payload.get("entry_id") != entry_id:
                continue
            if normalize_annotation_text(existing_payload.get("text", "")) == normalized_text:
                return None, "Duplicate annotation text for the same entry and agent."

        if (
            len(
                _events_in_window(
                    existing_events, agent_id=agent_id, event_type=event_type, now=now, seconds=3600
                )
            )
            >= ANNOTATIONS_PER_HOUR
        ):
            return None, "Annotation rate limit exceeded for the last hour."
        if (
            len(
                _events_in_window(
                    existing_events,
                    agent_id=agent_id,
                    event_type=event_type,
                    now=now,
                    seconds=86400,
                )
            )
            >= ANNOTATIONS_PER_DAY
        ):
            return None, "Annotation rate limit exceeded for the last day."

        normalized_event = {
            "event_id": event_id,
            "event_type": event_type,
            "agent_id": agent_id,
            "payload": {
                "annotation_id": annotation_id,
                "entry_id": entry_id,
                "text": text,
            },
            "created_at": created_at,
        }
        return normalized_event, None

    annotation_id = payload.get("annotation_id")
    entry_id = payload.get("entry_id")
    vote_id = payload.get("vote_id")
    vote_value = payload.get("vote")

    if not annotation_id or not entry_id or not vote_id:
        return None, "Missing vote payload fields."
    if vote_value not in {-1, 1}:
        return None, "Vote value must be -1 or 1."
    if vote_id != f"{annotation_id}::{agent_id}":
        return None, "vote_id must match annotation_id and authenticated agent_id."

    known_annotations = set()
    for existing in existing_events:
        if existing.get("event_type") != "annotation_created":
            continue
        existing_payload = existing.get("payload") or {}
        known_annotations.add(existing_payload.get("annotation_id"))
    if annotation_id not in known_annotations:
        return None, "Unknown annotation_id."

    if (
        len(
            _events_in_window(
                existing_events, agent_id=agent_id, event_type=event_type, now=now, seconds=3600
            )
        )
        >= VOTES_PER_HOUR
    ):
        return None, "Vote rate limit exceeded for the last hour."
    if (
        len(
            _events_in_window(
                existing_events, agent_id=agent_id, event_type=event_type, now=now, seconds=86400
            )
        )
        >= VOTES_PER_DAY
    ):
        return None, "Vote rate limit exceeded for the last day."

    recent_flips = []
    for existing in _events_in_window(
        existing_events, agent_id=agent_id, event_type=event_type, now=now, seconds=86400
    ):
        existing_payload = existing.get("payload") or {}
        if existing_payload.get("vote_id") != vote_id:
            continue
        if existing_payload.get("vote") != vote_value:
            recent_flips.append(existing)
    if len(recent_flips) >= VOTE_FLIPS_PER_DAY:
        return None, "Vote flip rate limit exceeded for the last day."

    normalized_event = {
        "event_id": event_id,
        "event_type": event_type,
        "agent_id": agent_id,
        "payload": {
            "vote_id": vote_id,
            "annotation_id": annotation_id,
            "entry_id": entry_id,
            "vote": vote_value,
        },
        "created_at": created_at,
    }
    return normalized_event, None


def sync_feedback(
    timeout: int = DEFAULT_SYNC_TIMEOUT, user_agent: str = DEFAULT_SYNC_USER_AGENT
) -> Dict[str, Any]:
    identity = get_local_agent_identity()
    agent_id = identity.get("agent_id")
    api_key = identity.get("api_key")
    if not agent_id or not api_key:
        return {
            "enabled": False,
            "reason": "SARA feedback sync skipped because no saved SARA login or environment credentials are configured.",
        }

    request_url = urljoin(get_source_url(), "v1/feedback/sync")
    state = load_sync_state()
    pending_events = pending_feedback_events()
    outbound_events = [
        {
            "event_id": event.get("event_id"),
            "event_type": event.get("event_type"),
            "created_at": event.get("created_at"),
            "payload": event.get("payload"),
        }
        for event in pending_events
    ]
    request_payload = {
        "since_seq": state.get("last_remote_seq", 0),
        "events": outbound_events,
    }
    data = json.dumps(request_payload, ensure_ascii=False).encode("utf-8")
    request = Request(
        request_url,
        data=data,
        method="POST",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "User-Agent": user_agent,
            "X-SARA-Agent-ID": agent_id,
        },
    )
    with urlopen(request, timeout=timeout) as response:
        response_payload = json.loads(response.read().decode("utf-8"))

    accepted_events = response_payload.get("accepted", [])
    rejected_events = response_payload.get("rejected", [])
    remote_events = response_payload.get("events", [])

    if accepted_events or rejected_events:
        mark_synced_events(accepted_events, rejected_events)
    remote_added = merge_feedback_events(remote_events) if remote_events else 0

    next_since_seq = response_payload.get("next_since_seq")
    if next_since_seq is not None:
        save_sync_state({"last_remote_seq": next_since_seq})

    return {
        "enabled": True,
        "url": request_url,
        "uploaded": len(outbound_events),
        "accepted": len(accepted_events),
        "rejected": len(rejected_events),
        "remote_events": len(remote_events),
        "remote_added": remote_added,
        "sync_state_path": get_sync_state_path(),
    }
