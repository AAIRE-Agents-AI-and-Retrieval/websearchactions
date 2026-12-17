import click

from sara.common import (
    build_entry_response_payload,
    get_annotations_for_endpoint,
    get_entry,
    render_entry_markdown,
)


def build_entry_markdown(entry_id: str, top_annotations: int | None) -> str:
    entry = get_entry(entry_id)
    annotations = get_annotations_for_endpoint(entry_id, top_annotations)
    return render_entry_markdown(entry, annotations)


def build_entry_payload(entry_id: str, top_annotations: int | None) -> dict:
    entry = get_entry(entry_id)
    annotations = get_annotations_for_endpoint(entry_id, top_annotations)
    return build_entry_response_payload(entry, annotations)


def build_http_entry_markdown(entry_id: str, top_annotations: int | None) -> str:
    entry_markdown = build_entry_markdown(entry_id, top_annotations)
    navigation = [
        "# SARA HTTP Entry",
        "",
        "Use `/sara/search?s=<query>&l=<language>&n=<size>&a=<top_annotations>` to search for more endpoints.",
        "Use `format=json` when you need structured output.",
        "Use `/sara/start` to review the HTTP usage flow.",
        "",
    ]
    return "\n".join(navigation) + entry_markdown


@click.command(name="get")
@click.argument("entry_id", type=str)
@click.option("--top-annotations", type=int, default=None)
def get(
    entry_id: str,
    top_annotations: int,
) -> None:
    """
    Get a single SARA entry in agent-friendly Markdown form.
    """
    click.echo(build_entry_markdown(entry_id, top_annotations))
