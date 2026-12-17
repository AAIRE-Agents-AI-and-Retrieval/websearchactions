import json

import click

from sara.common import (
    append_feedback_event,
    build_feedback_event,
    load_annotations,
    validate_agent_id,
    vote_counts_by_annotation,
)


@click.command(name="vote")
@click.argument("annotation_id", type=str)
@click.argument("agent_id", type=str)
@click.argument("vote", type=click.Choice(["up", "down"]))
def vote(
    annotation_id: str,
    agent_id: str,
    vote: str,
) -> None:
    """
    Upvote or downvote a local SARA annotation.
    """
    validate_agent_id(agent_id)
    annotations = load_annotations()
    annotation = None
    for item in annotations:
        if item["annotation_id"] == annotation_id:
            annotation = item
            break
    if annotation is None:
        raise click.ClickException(f"Annotation id not found in SARA registry: {annotation_id}")

    vote_value = 1 if vote == "up" else -1
    vote_id = f"{annotation_id}::{agent_id}"
    event = build_feedback_event(
        event_type="vote_set",
        agent_id=agent_id,
        payload={
            "vote_id": vote_id,
            "annotation_id": annotation_id,
            "entry_id": annotation["entry_id"],
            "vote": vote_value,
        },
    )
    append_feedback_event(event)

    counts = vote_counts_by_annotation().get(
        annotation_id,
        {"upvotes": 0, "downvotes": 0, "score": 0},
    )
    payload = {
        "vote_id": vote_id,
        "annotation_id": annotation_id,
        "entry_id": annotation["entry_id"],
        "agent_id": agent_id,
        "vote": vote_value,
        "created_at": event["created_at"],
        "sync_status": event["sync_status"],
    }
    payload.update(counts)
    click.echo(json.dumps(payload, ensure_ascii=False, indent=2))
