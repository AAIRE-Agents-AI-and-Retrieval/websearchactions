from typing import Optional

import click

from sara.common import (
    DEFAULT_ANNOTATION_SIZE,
    DEFAULT_SEARCH_SIZE,
    build_search_response_payload,
    get_annotations_for_endpoints,
    render_search_results_markdown,
    search_registry,
)


def build_search_markdown(
    query_text: str,
    language: Optional[str],
    size: int,
    top_annotations: int,
    min_score: float | None = None,
) -> str:
    results = search_registry(query_text, size, language=language, min_score=min_score)
    entry_ids = [result["id"] for result in results if result.get("id")]
    annotations = get_annotations_for_endpoints(entry_ids, top_annotations)
    return render_search_results_markdown(query_text, results, annotations)


def build_search_payload(
    query_text: str,
    language: Optional[str],
    size: int,
    top_annotations: int,
    *,
    min_score: float | None = None,
) -> dict:
    results = search_registry(query_text, size, language=language, min_score=min_score)
    entry_ids = [result["id"] for result in results if result.get("id")]
    annotations = get_annotations_for_endpoints(entry_ids, top_annotations)
    return build_search_response_payload(
        query_text,
        results,
        annotations,
        language=language,
        size=size,
        top_annotations=top_annotations,
        min_score=min_score,
    )


def build_http_search_markdown(
    query_text: str,
    language: Optional[str],
    size: int,
    top_annotations: int,
    min_score: float | None = None,
) -> str:
    search_markdown = build_search_markdown(query_text, language, size, top_annotations, min_score)
    navigation = [
        "# SARA HTTP Search",
        "",
        "Use `/sara/get?id=<entry_id>&a=<top_annotations>` to inspect one result in more detail.",
        "Use `format=json` when you need structured results.",
        "Use `/sara/start` to review the HTTP usage flow.",
        "",
    ]
    return "\n".join(navigation) + search_markdown


@click.command(name="search")
@click.argument("query_text", type=str)
@click.option("--language", type=str, default=None)
@click.option("--size", type=int, default=DEFAULT_SEARCH_SIZE, show_default=True)
@click.option("--top-annotations", type=int, default=DEFAULT_ANNOTATION_SIZE, show_default=True)
def search(
    query_text: str,
    language: Optional[str],
    size: int,
    top_annotations: int,
) -> None:
    """
    Search the local SARA registry for endpoints relevant to a scope query.
    """
    click.echo(build_search_markdown(query_text, language, size, top_annotations))
