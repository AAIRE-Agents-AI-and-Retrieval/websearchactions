import json
import math
import os
import re
import uuid
from collections import defaultdict
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional
from urllib.parse import urlparse

import click

from sara.internal_config import DEFAULT_SOURCE_URL
from wsa.config import DATASETS_FOLDER
from wsa.env import load_env_file

DEFAULT_SOURCE_SUBDIR = "llm_annotated"
DEFAULT_BATCH_SIZE = 500
DEFAULT_SEARCH_SIZE = 10
DEFAULT_ANNOTATION_SIZE = 3
INDEX_VERSION = "1.0.0"
BM25_K1 = 1.5
BM25_B = 0.75
FIELD_WEIGHTS = {
    "website_genre": 4.0,
    "description": 5.0,
    "topics": 4.0,
    "items": 3.0,
}
STOP_WORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "in",
    "into",
    "is",
    "it",
    "of",
    "on",
    "or",
    "that",
    "the",
    "this",
    "to",
    "with",
}
# Off-list genre labels seen in the core annotation (E7), mapped to the fixed 26-label list.
GENRE_ALIASES = {
    "Music, Film & Video": "Music, Radio, Film & Video",
    "Reference & Documentation": "Wikis, Reference & Documentation",
}
MAX_ANNOTATION_LENGTH = 1000
MIN_ANNOTATION_LENGTH = 8


def get_source_root(prefix: str) -> str:
    return os.path.join(DATASETS_FOLDER, prefix, DEFAULT_SOURCE_SUBDIR)


def iter_jsonl_records(source_root: str) -> Iterable[Dict[str, Any]]:
    for root, _, files in os.walk(source_root):
        for filename in sorted(files):
            if filename != "search_actions.jsonl":
                continue
            path = os.path.join(root, filename)
            with open(path, "r", encoding="utf-8") as handle:
                for line in handle:
                    line = line.strip()
                    if not line:
                        continue
                    yield json.loads(line)


def get_sara_home() -> str:
    return os.path.join(os.path.expanduser("~"), ".sara")


def get_local_registry_dir() -> str:
    return os.path.join(get_sara_home(), "local")


def get_server_registry_dir() -> str:
    return os.path.join(get_sara_home(), "server")


def get_server_var_dir() -> str:
    return os.path.join(get_server_registry_dir(), "var")


def get_server_agents_path() -> str:
    return os.path.join(get_server_var_dir(), "agents.json")


def get_registry_dir() -> str:
    return get_local_registry_dir()


def get_sara_config_path() -> str:
    return os.path.join(get_sara_home(), "config.json")


def get_sara_auth_path() -> str:
    return os.path.join(get_sara_home(), "auth.json")


def get_registry_path() -> str:
    return os.path.join(get_registry_dir(), "registry.json")


def get_search_index_path() -> str:
    return os.path.join(get_registry_dir(), "search-index.json")


def get_entries_dir() -> str:
    return os.path.join(get_registry_dir(), "entries")


def get_entry_path(entry_id: str) -> str:
    return os.path.join(get_entries_dir(), f"{entry_id}.json")


def get_annotations_path() -> str:
    return os.path.join(get_registry_dir(), "annotations.json")


def get_votes_path() -> str:
    return os.path.join(get_registry_dir(), "votes.json")


def get_feedback_events_path() -> str:
    return os.path.join(get_registry_dir(), "feedback-events.json")


def get_sync_state_path() -> str:
    return os.path.join(get_registry_dir(), "sync-state.json")


def ensure_registry_dir() -> str:
    path = get_registry_dir()
    os.makedirs(path, exist_ok=True)
    return path


def default_sara_config() -> Dict[str, Any]:
    return {
        "source_url": DEFAULT_SOURCE_URL.strip() or None,
    }


def load_sara_config() -> Dict[str, Any]:
    ensure_registry_dir()
    config_path = get_sara_config_path()
    default_config = default_sara_config()
    if not os.path.isfile(config_path):
        write_json_file(config_path, default_config)
        return default_config

    config = read_json_file(config_path, {})
    merged_config = dict(default_config)
    merged_config.update(
        {key: value for key, value in config.items() if key in merged_config and value is not None}
    )
    if merged_config != config:
        write_json_file(config_path, merged_config)
    return merged_config


def _normalize_remote_base_url(raw_url: str, *, field_name: str) -> str:
    normalized_url = raw_url.strip()
    if not normalized_url:
        return ""

    parsed = urlparse(normalized_url)
    if not parsed.scheme:
        raise click.ClickException(
            f"Invalid SARA {field_name}: `{raw_url}`. "
            "Use a full URL such as `https://example.org/sara/` or a `file:///...` URL."
        )

    if parsed.scheme != "file" and not parsed.netloc:
        raise click.ClickException(
            f"Invalid SARA {field_name}: `{raw_url}`. The URL is missing a host name."
        )

    for suffix in (
        "/registry.json",
        "/search-index.json",
        "/bundle.tar.gz",
        "/v1/feedback/sync",
        "/v1/feedback/events",
        "/feedback",
    ):
        if parsed.path.endswith(suffix):
            normalized_url = normalized_url[: -len(suffix)]
            break

    if not normalized_url.endswith("/"):
        normalized_url += "/"
    return normalized_url


def get_source_url() -> str:
    source_url = (load_sara_config().get("source_url") or "").strip()
    if not source_url:
        raise click.ClickException(
            f"No SARA source URL configured. Set `source_url` in `{get_sara_config_path()}`."
        )
    return _normalize_remote_base_url(source_url, field_name="source_url")


def save_local_agent_identity(agent_id: str, api_key: str) -> None:
    write_json_file(
        get_sara_auth_path(),
        {
            "agent_id": agent_id.strip(),
            "api_key": api_key.strip(),
        },
    )


def is_logged_in() -> bool:
    identity = get_local_agent_identity()
    return bool(identity.get("agent_id") and identity.get("api_key"))


def prompt_login(
    *,
    agent_id: Optional[str] = None,
    api_key: Optional[str] = None,
    announce: bool = True,
) -> Dict[str, str]:
    if api_key and not agent_id:
        api_key = None

    resolved_agent_id = (agent_id or "").strip()
    resolved_api_key = (api_key or "").strip()

    if not resolved_agent_id:
        resolved_agent_id = click.prompt("SARA agent id", type=str).strip()
        resolved_api_key = ""
    if not resolved_api_key:
        resolved_api_key = click.prompt("SARA API key", type=str, hide_input=True).strip()

    if not resolved_agent_id or not resolved_api_key:
        raise click.ClickException("SARA login requires both an agent id and an API key.")

    save_local_agent_identity(resolved_agent_id, resolved_api_key)
    if announce:
        click.echo(f"Saved SARA login for agent `{resolved_agent_id}` in `{get_sara_auth_path()}`.")
    return {
        "agent_id": resolved_agent_id,
        "api_key": resolved_api_key,
    }


def get_local_agent_identity() -> Dict[str, Optional[str]]:
    auth_payload = read_json_file(get_sara_auth_path(), {})
    auth_agent_id = (auth_payload.get("agent_id") or "").strip()
    auth_api_key = (auth_payload.get("api_key") or "").strip()
    if auth_agent_id and auth_api_key:
        return {
            "agent_id": auth_agent_id,
            "api_key": auth_api_key,
        }

    load_env_file()
    return {
        "agent_id": os.getenv("SARA_AGENT_ID"),
        "api_key": os.getenv("SARA_API_KEY"),
    }


def validate_agent_id(agent_id: str) -> None:
    identity = get_local_agent_identity()
    configured_agent_id = identity.get("agent_id")
    if configured_agent_id and configured_agent_id != agent_id:
        raise click.ClickException(
            f"Configured SARA_AGENT_ID is `{configured_agent_id}`, but command used `{agent_id}`."
        )


def read_json_file(path: str, default: Any) -> Any:
    if not os.path.isfile(path):
        return default
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json_file(path: str, payload: Any) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def compact_record(record: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    llm_annotation = record.get("llm_annotation")
    if not llm_annotation:
        return None
    if llm_annotation.get("search_works") is not True:
        return None
    genre = llm_annotation.get("website_genre")
    if genre in GENRE_ALIASES:
        llm_annotation = {**llm_annotation, "website_genre": GENRE_ALIASES[genre]}

    return {
        "id": record.get("id"),
        "website_url": record.get("website_url"),
        "language": record.get("language"),
        "target_url_template": record.get("target_url_template"),
        "query_parameter": record.get("query_parameter"),
        "query_required": record.get("query_required"),
        "llm_annotation": llm_annotation,
    }


def load_registry_bundle_from_dir(registry_dir: str) -> List[Dict[str, Any]]:
    registry_path = os.path.join(registry_dir, "registry.json")
    if not os.path.isfile(registry_path):
        raise click.ClickException(
            f"SARA registry not found: {registry_path}. Run `sara update` first."
        )
    payload = read_json_file(registry_path, {})
    return payload.get("entries", [])


def load_search_index_from_dir(registry_dir: str) -> Optional[Dict[str, Any]]:
    search_index_path = os.path.join(registry_dir, "search-index.json")
    if not os.path.isfile(search_index_path):
        return None
    return read_json_file(search_index_path, None)


def get_entry_from_dir(entry_id: str, registry_dir: str) -> Dict[str, Any]:
    entry_path = os.path.join(registry_dir, "entries", f"{entry_id}.json")
    if os.path.isfile(entry_path):
        return read_json_file(entry_path, {})
    entries = load_registry_bundle_from_dir(registry_dir)
    for entry in entries:
        if entry.get("id") == entry_id:
            return entry
    raise click.ClickException(f"SARA entry not found: {entry_id}")


def tokenize(text: Optional[str]) -> List[str]:
    if not text:
        return []
    normalized = re.sub(r"[^\w\s/-]", " ", text.lower(), flags=re.UNICODE)
    normalized = normalized.replace("/", " ").replace("-", " ")
    tokens = re.split(r"\s+", normalized)
    return [token for token in tokens if len(token) > 1 and token not in STOP_WORDS]


def build_search_tokens(entry: Dict[str, Any]) -> Dict[str, List[str]]:
    llm_annotation = entry.get("llm_annotation") or {}
    return {
        "website_genre": tokenize(llm_annotation.get("website_genre")),
        "description": tokenize(llm_annotation.get("description")),
        "topics": tokenize(" ".join(llm_annotation.get("topics") or [])),
        "items": tokenize(" ".join(llm_annotation.get("items") or [])),
    }


def build_search_index(entries: List[Dict[str, Any]]) -> Dict[str, Any]:
    documents = []
    doc_count = 0
    field_lengths: Dict[str, List[int]] = {field: [] for field in FIELD_WEIGHTS}
    document_frequencies: Dict[str, int] = defaultdict(int)

    for entry in entries:
        entry_id = entry.get("id")
        if not entry_id:
            continue
        tokens = build_search_tokens(entry)
        documents.append(
            {
                "id": entry_id,
                "tokens": tokens,
            }
        )
        doc_count += 1
        all_terms = set()
        for field, field_tokens in tokens.items():
            field_lengths[field].append(len(field_tokens))
            all_terms.update(field_tokens)
        for term in all_terms:
            document_frequencies[term] += 1

    avg_field_lengths = {}
    for field, lengths in field_lengths.items():
        avg_field_lengths[field] = sum(lengths) / len(lengths) if lengths else 0.0

    idf = {}
    for term, df in document_frequencies.items():
        idf[term] = math.log((doc_count - df + 0.5) / (df + 0.5) + 1.0) if doc_count else 0.0

    return {
        "version": INDEX_VERSION,
        "algorithm": "bm25",
        "params": {
            "k1": BM25_K1,
            "b": BM25_B,
            "field_weights": FIELD_WEIGHTS,
        },
        "total_docs": doc_count,
        "avg_field_lengths": avg_field_lengths,
        "idf": idf,
        "documents": documents,
    }


def load_registry_bundle() -> List[Dict[str, Any]]:
    return load_registry_bundle_from_dir(get_registry_dir())


def write_registry_bundle(
    target_dir: str,
    *,
    entries: List[Dict[str, Any]],
    prefix: Optional[str] = None,
) -> None:
    os.makedirs(target_dir, exist_ok=True)
    entries_dir = os.path.join(target_dir, "entries")
    os.makedirs(entries_dir, exist_ok=True)
    for filename in os.listdir(entries_dir):
        if filename.endswith(".json"):
            os.remove(os.path.join(entries_dir, filename))

    sorted_entries = sorted(entries, key=lambda entry: entry.get("id") or "")
    registry_payload = {
        "version": "1.0.0",
        "prefix": prefix,
        "generated_at": utcnow_iso(),
        "entry_count": len(sorted_entries),
        "entries": sorted_entries,
    }
    search_index = build_search_index(sorted_entries)

    write_json_file(os.path.join(target_dir, "registry.json"), registry_payload)
    write_json_file(os.path.join(target_dir, "search-index.json"), search_index)

    for entry in sorted_entries:
        entry_id = entry.get("id")
        if not entry_id:
            continue
        write_json_file(os.path.join(entries_dir, f"{entry_id}.json"), entry)


def load_search_index() -> Optional[Dict[str, Any]]:
    return load_search_index_from_dir(get_registry_dir())


def bm25_search(
    query_text: str,
    search_index: Dict[str, Any],
    limit: int,
    allowed_ids: Optional[set[str]] = None,
) -> List[Dict[str, Any]]:
    query_tokens = tokenize(query_text)
    if not query_tokens:
        return []

    k1 = search_index["params"]["k1"]
    b = search_index["params"]["b"]
    field_weights = search_index["params"]["field_weights"]
    avg_field_lengths = search_index["avg_field_lengths"]
    idf = search_index["idf"]

    scored_results = []
    for document in search_index["documents"]:
        if allowed_ids is not None and document["id"] not in allowed_ids:
            continue
        score = 0.0
        for field, field_tokens in document["tokens"].items():
            if not field_tokens:
                continue
            field_length = len(field_tokens)
            avg_length = avg_field_lengths.get(field, 0.0) or 1.0
            tf_counts = defaultdict(int)
            for token in field_tokens:
                tf_counts[token] += 1
            field_score = 0.0
            for token in query_tokens:
                tf = tf_counts.get(token, 0)
                if tf == 0:
                    continue
                token_idf = idf.get(token, 0.0)
                numerator = tf * (k1 + 1.0)
                denominator = tf + k1 * (1.0 - b + b * (field_length / avg_length))
                field_score += token_idf * (numerator / denominator)
            score += field_score * field_weights.get(field, 1.0)
        if score > 0.0:
            scored_results.append(
                {
                    "id": document["id"],
                    "score": score,
                }
            )

    scored_results.sort(key=lambda item: item["score"], reverse=True)
    return scored_results[:limit]


def fallback_search(
    query_text: str, entries: List[Dict[str, Any]], limit: int
) -> List[Dict[str, Any]]:
    query_tokens = tokenize(query_text)
    if not query_tokens:
        return []

    scored_results = []
    for entry in entries:
        llm_annotation = entry.get("llm_annotation") or {}
        haystack_parts = [
            llm_annotation.get("website_genre") or "",
            llm_annotation.get("description") or "",
            " ".join(llm_annotation.get("topics") or []),
            " ".join(llm_annotation.get("items") or []),
        ]
        haystack = " ".join(haystack_parts).lower()
        score = 0.0
        for token in query_tokens:
            score += haystack.count(token)
        if score > 0:
            scored_results.append(
                {
                    "id": entry["id"],
                    "score": score,
                }
            )
    scored_results.sort(key=lambda item: item["score"], reverse=True)
    return scored_results[:limit]


def _rank_registry_entries(
    query_text: str,
    *,
    language: Optional[str],
    min_score: Optional[float],
    entries: List[Dict[str, Any]],
    search_index: Optional[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    if language is not None:
        entries = [entry for entry in entries if entry.get("language") == language]
    entry_by_id = {entry["id"]: entry for entry in entries if entry.get("id")}

    ranked_limit = len(entry_by_id)
    if search_index:
        ranked = bm25_search(query_text, search_index, ranked_limit, allowed_ids=set(entry_by_id))
    else:
        ranked = fallback_search(query_text, entries, ranked_limit)

    results = []
    for item in ranked:
        entry = entry_by_id.get(item["id"])
        if not entry:
            continue
        result = dict(entry)
        result["registry_score"] = item["score"]
        if min_score is not None and result["registry_score"] < min_score:
            continue
        results.append(result)
    return results


def search_registry(
    query_text: str,
    limit: int,
    language: Optional[str] = None,
    min_score: Optional[float] = None,
    offset: int = 0,
) -> List[Dict[str, Any]]:
    results, _, _ = search_registry_page_entries(
        query_text,
        limit,
        language=language,
        min_score=min_score,
        offset=offset,
        entries=load_registry_bundle(),
        search_index=load_search_index(),
    )
    return results


def search_registry_page_entries(
    query_text: str,
    limit: int,
    *,
    language: Optional[str] = None,
    min_score: Optional[float] = None,
    offset: int = 0,
    entries: List[Dict[str, Any]],
    search_index: Optional[Dict[str, Any]],
) -> tuple[List[Dict[str, Any]], int, int | None]:
    ranked_results = _rank_registry_entries(
        query_text,
        language=language,
        min_score=min_score,
        entries=entries,
        search_index=search_index,
    )
    total_count = len(ranked_results)
    page_results = ranked_results[offset : offset + limit]
    next_offset = None
    if offset + len(page_results) < total_count:
        next_offset = offset + len(page_results)
    return page_results, total_count, next_offset


def search_registry_entries(
    query_text: str,
    limit: int,
    *,
    language: Optional[str] = None,
    min_score: Optional[float] = None,
    offset: int = 0,
    entries: List[Dict[str, Any]],
    search_index: Optional[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    results, _, _ = search_registry_page_entries(
        query_text,
        limit,
        language=language,
        min_score=min_score,
        offset=offset,
        entries=entries,
        search_index=search_index,
    )
    return results


def get_entry(entry_id: str) -> Dict[str, Any]:
    return get_entry_from_dir(entry_id, get_registry_dir())


def load_annotations() -> List[Dict[str, Any]]:
    return read_json_file(get_annotations_path(), [])


def save_annotations(annotations: List[Dict[str, Any]]) -> None:
    write_json_file(get_annotations_path(), annotations)


def load_votes() -> List[Dict[str, Any]]:
    return read_json_file(get_votes_path(), [])


def save_votes(votes: List[Dict[str, Any]]) -> None:
    write_json_file(get_votes_path(), votes)


def load_feedback_events() -> List[Dict[str, Any]]:
    return read_json_file(get_feedback_events_path(), [])


def save_feedback_events(events: List[Dict[str, Any]]) -> None:
    write_json_file(get_feedback_events_path(), events)


def load_sync_state() -> Dict[str, Any]:
    return read_json_file(get_sync_state_path(), {"last_remote_seq": 0})


def save_sync_state(state: Dict[str, Any]) -> None:
    write_json_file(get_sync_state_path(), state)


def utcnow_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def normalize_annotation_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip()).lower()


def validate_annotation_text(text: str) -> None:
    normalized = text.strip()
    if len(normalized) < MIN_ANNOTATION_LENGTH:
        raise click.ClickException(
            f"Annotation text is too short. Use at least {MIN_ANNOTATION_LENGTH} characters."
        )
    if len(normalized) > MAX_ANNOTATION_LENGTH:
        raise click.ClickException(
            f"Annotation text is too long. Use at most {MAX_ANNOTATION_LENGTH} characters."
        )


def ensure_no_duplicate_annotation(entry_id: str, agent_id: str, annotation_text: str) -> None:
    target = normalize_annotation_text(annotation_text)
    for annotation in load_annotations():
        if annotation.get("entry_id") != entry_id:
            continue
        if annotation.get("agent_id") != agent_id:
            continue
        if normalize_annotation_text(annotation.get("text", "")) == target:
            raise click.ClickException(
                "A very similar annotation from the same agent already exists for this entry."
            )


def build_feedback_event(
    *,
    event_type: str,
    agent_id: str,
    payload: Dict[str, Any],
    event_id: Optional[str] = None,
    source: str = "local",
    sync_status: str = "pending",
) -> Dict[str, Any]:
    return {
        "event_id": event_id or str(uuid.uuid4()),
        "event_type": event_type,
        "agent_id": agent_id,
        "payload": payload,
        "created_at": utcnow_iso(),
        "source": source,
        "sync_status": sync_status,
        "remote_seq": None,
    }


def append_feedback_event(event: Dict[str, Any]) -> None:
    events = load_feedback_events()
    events.append(event)
    save_feedback_events(events)
    materialize_feedback_state(events)


def materialize_feedback_records(
    events: List[Dict[str, Any]],
) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    annotations: List[Dict[str, Any]] = []
    votes_by_id: Dict[str, Dict[str, Any]] = {}

    ordered_events = sorted(
        events,
        key=lambda item: (
            item.get("remote_seq") if item.get("remote_seq") is not None else 10**18,
            item.get("created_at") or "",
            item.get("event_id") or "",
        ),
    )

    for event in ordered_events:
        payload = event.get("payload") or {}
        if event.get("event_type") == "annotation_created":
            annotations.append(
                {
                    "annotation_id": payload.get("annotation_id"),
                    "entry_id": payload.get("entry_id"),
                    "agent_id": event.get("agent_id"),
                    "text": payload.get("text"),
                    "created_at": event.get("created_at"),
                }
            )
        elif event.get("event_type") == "vote_set":
            vote_id = payload.get("vote_id")
            if not vote_id:
                continue
            votes_by_id[vote_id] = {
                "vote_id": vote_id,
                "annotation_id": payload.get("annotation_id"),
                "entry_id": payload.get("entry_id"),
                "agent_id": event.get("agent_id"),
                "vote": payload.get("vote"),
                "created_at": event.get("created_at"),
            }

    annotations.sort(
        key=lambda item: (item.get("created_at") or "", item.get("annotation_id") or "")
    )
    votes = sorted(votes_by_id.values(), key=lambda item: item.get("vote_id") or "")
    return annotations, votes


def materialize_feedback_state(events: Optional[List[Dict[str, Any]]] = None) -> None:
    if events is None:
        events = load_feedback_events()
    annotations, votes = materialize_feedback_records(events)
    save_annotations(annotations)
    save_votes(votes)


def merge_feedback_events(remote_events: List[Dict[str, Any]]) -> int:
    existing_events = load_feedback_events()
    existing_ids = {event.get("event_id") for event in existing_events}
    appended = 0
    for event in remote_events:
        event_id = event.get("event_id")
        if event_id in existing_ids:
            for local_event in existing_events:
                if local_event.get("event_id") != event_id:
                    continue
                local_event["remote_seq"] = event.get("remote_seq")
                local_event["sync_status"] = "synced"
                local_event.pop("sync_error", None)
                break
            continue
        copied_event = dict(event)
        copied_event["source"] = "remote"
        copied_event["sync_status"] = "synced"
        existing_events.append(copied_event)
        existing_ids.add(event_id)
        appended += 1
    save_feedback_events(existing_events)
    materialize_feedback_state(existing_events)
    return appended


def mark_synced_events(
    accepted_events: List[Dict[str, Any]], rejected_events: List[Dict[str, Any]]
) -> None:
    events = load_feedback_events()
    accepted_by_id = {event["event_id"]: event for event in accepted_events}
    rejected_by_id = {event["event_id"]: event for event in rejected_events}

    for event in events:
        event_id = event.get("event_id")
        if event_id in accepted_by_id:
            event["sync_status"] = "synced"
            event["remote_seq"] = accepted_by_id[event_id].get("remote_seq")
            event.pop("sync_error", None)
        elif event_id in rejected_by_id:
            event["sync_status"] = "rejected"
            event["sync_error"] = rejected_by_id[event_id].get("reason")

    save_feedback_events(events)
    materialize_feedback_state(events)


def pending_feedback_events() -> List[Dict[str, Any]]:
    return [event for event in load_feedback_events() if event.get("sync_status") == "pending"]


def vote_counts_by_annotation(
    votes: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Dict[str, int]]:
    counts: Dict[str, Dict[str, int]] = defaultdict(
        lambda: {"upvotes": 0, "downvotes": 0, "score": 0}
    )
    for vote in votes if votes is not None else load_votes():
        annotation_id = vote["annotation_id"]
        if vote["vote"] > 0:
            counts[annotation_id]["upvotes"] += 1
        elif vote["vote"] < 0:
            counts[annotation_id]["downvotes"] += 1
        counts[annotation_id]["score"] = (
            counts[annotation_id]["upvotes"] - counts[annotation_id]["downvotes"]
        )
    return counts


def get_annotations_for_endpoint(
    entry_id: str,
    limit: Optional[int] = None,
    *,
    annotations: Optional[List[Dict[str, Any]]] = None,
    votes: Optional[List[Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    counts = vote_counts_by_annotation(votes)
    filtered_annotations = []
    for annotation in annotations if annotations is not None else load_annotations():
        if annotation["entry_id"] != entry_id:
            continue
        enriched = dict(annotation)
        enriched.update(
            counts.get(annotation["annotation_id"], {"upvotes": 0, "downvotes": 0, "score": 0})
        )
        filtered_annotations.append(enriched)
    filtered_annotations.sort(
        key=lambda item: (item["score"], item["upvotes"], item["created_at"]), reverse=True
    )
    if limit is not None:
        return filtered_annotations[:limit]
    return filtered_annotations


def get_annotations_for_endpoints(
    entry_ids: List[str],
    limit: int,
    *,
    annotations: Optional[List[Dict[str, Any]]] = None,
    votes: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, List[Dict[str, Any]]]:
    return {
        entry_id: get_annotations_for_endpoint(
            entry_id,
            limit,
            annotations=annotations,
            votes=votes,
        )
        for entry_id in entry_ids
    }


def serialize_search_result(
    result: Dict[str, Any],
    annotations: List[Dict[str, Any]],
) -> Dict[str, Any]:
    llm_annotation = result.get("llm_annotation") or {}
    query_parameter_details = build_query_parameter_details(
        result.get("target_url_template"),
        result.get("query_parameter"),
    )
    return {
        "id": result.get("id"),
        "website_url": result.get("website_url"),
        "language": result.get("language"),
        "target_url_template": result.get("target_url_template"),
        "query_parameter": result.get("query_parameter"),
        "query_parameter_details": query_parameter_details,
        "query_required": result.get("query_required"),
        "registry_score": result.get("registry_score"),
        "llm_annotation": {
            "website_genre": llm_annotation.get("website_genre"),
            "description": llm_annotation.get("description"),
            "topics": llm_annotation.get("topics") or [],
            "items": llm_annotation.get("items") or [],
            "search_steps": llm_annotation.get("search_steps") or [],
        },
        "annotations": annotations,
    }


def build_search_response_payload(
    query_text: str,
    results: List[Dict[str, Any]],
    annotations_by_entry: Dict[str, List[Dict[str, Any]]],
    *,
    language: Optional[str] = None,
    size: Optional[int] = None,
    offset: int = 0,
    top_annotations: Optional[int] = None,
    min_score: Optional[float] = None,
    total_count: Optional[int] = None,
    next_offset: Optional[int] = None,
) -> Dict[str, Any]:
    return {
        "query": query_text,
        "language": language,
        "size": size,
        "offset": offset,
        "top_annotations": top_annotations,
        "min_score": min_score,
        "returned_count": len(results),
        "total_count": total_count if total_count is not None else len(results),
        "next_offset": next_offset,
        "results": [
            serialize_search_result(result, annotations_by_entry.get(result.get("id"), []))
            for result in results
        ],
    }


def build_entry_response_payload(
    entry: Dict[str, Any],
    annotations: List[Dict[str, Any]],
) -> Dict[str, Any]:
    payload = serialize_search_result(entry, annotations)
    payload["entry_id"] = payload["id"]
    return payload


def render_search_results_markdown(
    query_text: str,
    results: List[Dict[str, Any]],
    annotations_by_entry: Dict[str, List[Dict[str, Any]]],
    *,
    offset: int = 0,
    size: Optional[int] = None,
    total_count: Optional[int] = None,
    next_offset: Optional[int] = None,
) -> str:
    if not results:
        return f"# SARA Search Results\n\nQuery: `{query_text}`\n\nNo matching entries found."

    lines = [
        "# SARA Search Results",
        "",
        f"Query: `{query_text}`",
        "",
    ]
    if total_count is not None:
        lines.append(
            f"Showing `{len(results)}` result(s) starting at offset `{offset}` out of `{total_count}` total match(es)."
        )
        lines.append("")
    for rank, result in enumerate(results, start=offset + 1):
        llm_annotation = result.get("llm_annotation") or {}
        topics = llm_annotation.get("topics") or []
        items = llm_annotation.get("items") or []
        search_steps = llm_annotation.get("search_steps") or []
        annotations = annotations_by_entry.get(result.get("id"), [])

        lines.extend(
            [
                f"## Result {rank}",
                f"- Entry ID: `{result.get('id')}`",
                f"- Score: `{result.get('registry_score')}`",
                f"- Website URL: `{result.get('website_url')}`",
                f"- Language: `{result.get('language')}`",
                "",
                "### LLM Annotation",
                f"- Website Genre: {llm_annotation.get('website_genre') or 'n/a'}",
                f"- Topics: {', '.join(topics) if topics else 'n/a'}",
                f"- Items: {', '.join(items) if items else 'n/a'}",
                "- Search Steps:",
            ]
        )
        if search_steps:
            for step in search_steps:
                lines.append(f"  - {step}")
        else:
            lines.append("  - n/a")
        lines.extend(
            [
                "",
                "### Description",
                llm_annotation.get("description") or "n/a",
            ]
        )
        if annotations:
            lines.extend(
                [
                    "",
                    "### Local Annotations",
                ]
            )
            for annotation in annotations:
                lines.append(
                    "- "
                    f"[score={annotation.get('score', 0)}, "
                    f"upvotes={annotation.get('upvotes', 0)}, "
                    f"downvotes={annotation.get('downvotes', 0)}] "
                    f"{annotation.get('text', '')}"
                )
        lines.append("")
    if next_offset is not None:
        next_size = size if size is not None else len(results)
        lines.extend(
            [
                f"Next page: request the same search with `o={next_offset}&n={next_size}`.",
            ]
        )
    return "\n".join(lines).rstrip()


def extract_template_variables(target_url_template: Optional[str]) -> List[str]:
    if not target_url_template:
        return []
    variables = re.findall(r"\{([^{}]+)\}", target_url_template)
    seen = set()
    ordered = []
    for variable in variables:
        if variable in seen:
            continue
        seen.add(variable)
        ordered.append(variable)
    return ordered


def build_query_parameter_details(
    target_url_template: Optional[str],
    query_parameter: Optional[str],
) -> Dict[str, Any]:
    template_variables = extract_template_variables(target_url_template)
    parameter_name = (query_parameter or "").strip() or None
    matches_template_variable = parameter_name in template_variables if parameter_name else False

    if parameter_name and matches_template_variable:
        guidance = (
            "The query_parameter matches a variable already present in the target_url_template. "
            "Use it as the placeholder name when filling the template."
        )
    elif parameter_name and template_variables:
        guidance = (
            "The query_parameter is distinct from the variables found in the target_url_template. "
            "Prefer the explicit query_parameter value when constructing requests."
        )
    elif parameter_name:
        guidance = "The query_parameter is provided separately and no template variables were detected in the target_url_template."
    elif template_variables:
        guidance = "No separate query_parameter was extracted. Fill one of the template variables directly."
    else:
        guidance = "No query_parameter or template variables were extracted."

    return {
        "name": parameter_name,
        "template_variables": template_variables,
        "matches_template_variable": matches_template_variable,
        "guidance": guidance,
    }


def render_entry_markdown(
    entry: Dict[str, Any],
    annotations: List[Dict[str, Any]],
) -> str:
    llm_annotation = entry.get("llm_annotation") or {}
    query_parameter_details = build_query_parameter_details(
        entry.get("target_url_template"),
        entry.get("query_parameter"),
    )
    topics = llm_annotation.get("topics") or []
    items = llm_annotation.get("items") or []
    search_steps = llm_annotation.get("search_steps") or []

    lines = [
        "# SARA Entry",
        "",
        f"Entry ID: `{entry.get('id')}`",
        "",
        "## Endpoint",
        f"- Website URL: `{entry.get('website_url')}`",
        f"- Language: `{entry.get('language')}`",
        f"- Target URL Template: `{entry.get('target_url_template')}`",
        f"- Query Parameter: `{entry.get('query_parameter')}`",
        f"- Template Variables: {', '.join(f'`{value}`' for value in query_parameter_details['template_variables']) if query_parameter_details['template_variables'] else 'n/a'}",
        f"- Query Parameter Matches Template Variable: `{query_parameter_details['matches_template_variable']}`",
        f"- Query Required: `{entry.get('query_required')}`",
        "",
        "### Query Parameter Guidance",
        query_parameter_details["guidance"],
        "",
        "## LLM Annotation",
        f"- Website Genre: {llm_annotation.get('website_genre') or 'n/a'}",
        f"- Topics: {', '.join(topics) if topics else 'n/a'}",
        f"- Items: {', '.join(items) if items else 'n/a'}",
        "- Search Steps:",
    ]
    if search_steps:
        for step in search_steps:
            lines.append(f"  - {step}")
    else:
        lines.append("  - n/a")
    lines.extend(
        [
            "",
            "### Description",
            llm_annotation.get("description") or "n/a",
            "",
            "## Local Annotations",
        ]
    )
    if annotations:
        for annotation in annotations:
            lines.append(
                "- "
                f"`{annotation.get('annotation_id')}` "
                f"[score={annotation.get('score', 0)}, "
                f"upvotes={annotation.get('upvotes', 0)}, "
                f"downvotes={annotation.get('downvotes', 0)}] "
                f"{annotation.get('text', '')}"
            )
    else:
        lines.append("- None")
    return "\n".join(lines).rstrip()
