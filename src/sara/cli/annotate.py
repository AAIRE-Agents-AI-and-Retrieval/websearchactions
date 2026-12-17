import json

import click

from sara.common import (
    append_feedback_event,
    build_feedback_event,
    ensure_no_duplicate_annotation,
    get_annotations_for_endpoint,
    get_entry,
    validate_agent_id,
    validate_annotation_text,
)


@click.command(name="annotate")
@click.argument("entry_id", type=str)
@click.argument("agent_id", type=str)
@click.argument("annotation_text", type=str)
def annotate(
    entry_id: str,
    agent_id: str,
    annotation_text: str,
) -> None:
    """
    Add a local agent annotation to a SARA endpoint entry.
    """
    get_entry(entry_id)
    validate_agent_id(agent_id)
    validate_annotation_text(annotation_text)
    ensure_no_duplicate_annotation(entry_id, agent_id, annotation_text)

    event = build_feedback_event(
        event_type="annotation_created",
        agent_id=agent_id,
        payload={
            "annotation_id": None,
            "entry_id": entry_id,
            "text": annotation_text.strip(),
        },
    )
    event["payload"]["annotation_id"] = event["event_id"]
    append_feedback_event(event)

    payload = {
        "annotation_id": event["payload"]["annotation_id"],
        "entry_id": entry_id,
        "agent_id": agent_id,
        "text": annotation_text.strip(),
        "created_at": event["created_at"],
        "sync_status": event["sync_status"],
    }
    payload["annotation_count_for_entry"] = len(get_annotations_for_endpoint(entry_id))
    click.echo(json.dumps(payload, ensure_ascii=False, indent=2))
