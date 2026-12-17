import hashlib
import json
import os
import re
from typing import Any, Dict, List, Optional

import click

from sara.common import (
    ensure_registry_dir,
    get_registry_dir,
    load_registry_bundle,
    write_registry_bundle,
)
from wsa.cli.extract import _parse_query_input
from wsa.cli.fetch import (
    DEFAULT_MAX_CONTENT_BYTES,
    DEFAULT_MAX_REDIRECTS,
    DEFAULT_TEST_QUERY,
    DEFAULT_TIMEOUT,
    DEFAULT_USER_AGENT,
    _decode_content,
    _extract_main_content,
    _extract_meta_description,
    _extract_title,
    _fetch_url,
    _normalize_fetch_url,
    _replace_template_variables,
    _resolve_template_url,
)
from wsa.cli.llm import (
    DEFAULT_LLM_MAX_TOKENS,
    DEFAULT_LLM_MODEL,
    DEFAULT_LLM_TEMPERATURE,
    DEFAULT_MAIN_CONTENT_CHARS,
    _annotate_single_record,
    _load_default_prompt,
)
from wsa.env import load_env_file


def _extract_jsonld_blocks(html_text: str) -> List[str]:
    pattern = re.compile(
        r'<script[^>]+type=["\']application/ld\+json["\'][^>]*>(.*?)</script>',
        flags=re.IGNORECASE | re.DOTALL,
    )
    return [match.group(1).strip() for match in pattern.finditer(html_text)]


def _schema_type_names(raw_type: Any) -> List[str]:
    values = raw_type if isinstance(raw_type, list) else [raw_type]
    names = []
    for value in values:
        if not isinstance(value, str):
            continue
        names.append(value.rsplit("/", 1)[-1])
    return names


def _flatten_jsonld_nodes(payload: Any) -> Dict[str, Dict[str, Any]]:
    nodes: Dict[str, Dict[str, Any]] = {}
    counter = 0

    def walk(obj: Any) -> Optional[str]:
        nonlocal counter
        if isinstance(obj, list):
            for item in obj:
                walk(item)
            return None
        if not isinstance(obj, dict):
            return None

        node_id = obj.get("@id")
        if not node_id:
            node_id = f"_anon_{counter}"
            counter += 1

        nodes[node_id] = obj

        graph = obj.get("@graph")
        if isinstance(graph, list):
            for item in graph:
                walk(item)

        for value in obj.values():
            if isinstance(value, dict):
                walk(value)
            elif isinstance(value, list):
                for item in value:
                    if isinstance(item, dict):
                        walk(item)
        return node_id

    walk(payload)
    return nodes


def _resolve_node(nodes: Dict[str, Dict[str, Any]], value: Any) -> Any:
    if isinstance(value, dict) and set(value.keys()) == {"@id"}:
        return nodes.get(value["@id"], value)
    if isinstance(value, str) and value in nodes:
        return nodes[value]
    return value


def _normalize_query_input(value: Any, nodes: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    value = _resolve_node(nodes, value)
    if isinstance(value, str):
        parsed = _parse_query_input(value)
        return parsed
    if isinstance(value, dict):
        value_name = value.get("valueName") or value.get("name")
        value_required = value.get("valueRequired")
        raw_parts = []
        if value_required is True:
            raw_parts.append("required")
        elif value_required is False:
            raw_parts.append("optional")
        if value_name:
            raw_parts.append(f"name={value_name}")
        raw_value = " ".join(raw_parts) or json.dumps(value, ensure_ascii=False)
        parsed = _parse_query_input(raw_value)
        if value_name and not parsed.get("parameter"):
            parsed["parameter"] = value_name
            parsed["parameters"] = [value_name]
        if value_required in {True, False} and parsed.get("required") is None:
            parsed["required"] = value_required
        return parsed
    return {
        "raw": None,
        "values": [],
        "parameter": None,
        "parameters": [],
        "required": None,
    }


def _extract_search_action_record(website_url: str, html_text: str) -> Dict[str, Any]:
    blocks = _extract_jsonld_blocks(html_text)
    nodes: Dict[str, Dict[str, Any]] = {}
    for block in blocks:
        try:
            payload = json.loads(block)
        except json.JSONDecodeError:
            continue
        nodes.update(_flatten_jsonld_nodes(payload))

    search_actions = []
    for node_id, node in nodes.items():
        if "SearchAction" in _schema_type_names(node.get("@type")):
            search_actions.append((node_id, node))
    if not search_actions:
        raise click.ClickException(f"No schema.org SearchAction annotation found on {website_url}")

    search_action_id, search_action = search_actions[0]
    target = _resolve_node(nodes, search_action.get("target"))
    target_url_template = None
    if isinstance(target, dict):
        target_url_template = target.get("urlTemplate") or target.get("url")
    elif isinstance(target, str):
        target_url_template = target

    query_input = _normalize_query_input(
        search_action.get("query-input") or search_action.get("query"), nodes
    )
    language = None
    for _, node in nodes.items():
        if "WebSite" in _schema_type_names(node.get("@type")):
            language = node.get("inLanguage") or language
            if not target_url_template:
                potential_action = _resolve_node(nodes, node.get("potentialAction"))
                if isinstance(potential_action, dict) and potential_action == search_action:
                    target = _resolve_node(nodes, potential_action.get("target"))
                    if isinstance(target, dict):
                        target_url_template = target.get("urlTemplate") or target.get("url")

    if not target_url_template:
        raise click.ClickException(
            f"Could not resolve target URL template for SearchAction on {website_url}"
        )

    record_id = hashlib.md5(
        json.dumps(
            {
                "website_url": website_url,
                "target_url_template": target_url_template,
                "query_parameter": query_input.get("parameter"),
            },
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()

    normalized_language = None
    if isinstance(language, str) and language:
        normalized_language = language.split("-", 1)[0].lower()

    return {
        "id": record_id,
        "website_url": website_url,
        "language": normalized_language,
        "target_url_template": target_url_template,
        "query_parameter": query_input.get("parameter"),
        "query_required": query_input.get("required"),
    }


def _fallback_llm_annotation(record: Dict[str, Any]) -> Dict[str, Any]:
    description = (
        record.get("website_description")
        or record.get("website_title")
        or "No description available."
    )
    search_steps = []
    if record.get("target_url_template"):
        search_steps.append(
            f"Use the search URL template {record['target_url_template']} with the query parameter "
            f"{record.get('query_parameter') or 'provided by the template'}."
        )
    return {
        "website_genre": record.get("website_title"),
        "topics": [],
        "items": [],
        "search_steps": search_steps,
        "description": description,
        "search_works": record.get("url_template_fetch_ok"),
    }


@click.command(name="add-website")
@click.argument("website_url", type=str)
@click.option("--test-query", type=str, default=DEFAULT_TEST_QUERY, show_default=True)
@click.option("--timeout", type=int, default=DEFAULT_TIMEOUT, show_default=True)
@click.option("--max-redirects", type=int, default=DEFAULT_MAX_REDIRECTS, show_default=True)
@click.option("--user-agent", type=str, default=DEFAULT_USER_AGENT, show_default=True)
@click.option("--max-content-bytes", type=int, default=DEFAULT_MAX_CONTENT_BYTES, show_default=True)
@click.option("--model", type=str, default=DEFAULT_LLM_MODEL, show_default=True)
@click.option("--api-key", type=str, default=None)
@click.option("--base-url", type=str, default=None)
@click.option("--temperature", type=float, default=DEFAULT_LLM_TEMPERATURE, show_default=True)
@click.option("--max-tokens", type=int, default=DEFAULT_LLM_MAX_TOKENS, show_default=True)
@click.option(
    "--max-main-content-chars", type=int, default=DEFAULT_MAIN_CONTENT_CHARS, show_default=True
)
def add_website(
    website_url: str,
    test_query: str,
    timeout: int,
    max_redirects: int,
    user_agent: str,
    max_content_bytes: int,
    model: str,
    api_key: Optional[str],
    base_url: Optional[str],
    temperature: float,
    max_tokens: int,
    max_main_content_chars: int,
) -> None:
    """
    Add a single live website to a local SARA registry.
    """
    website_fetch = _fetch_url(
        website_url,
        timeout=timeout,
        max_redirects=max_redirects,
        user_agent=user_agent,
        max_content_bytes=max_content_bytes,
    )
    if not website_fetch.get("ok"):
        raise click.ClickException(f"Could not fetch website URL successfully: {website_url}")

    html_text = _decode_content(website_fetch["content_bytes"], website_fetch["headers"])
    record = _extract_search_action_record(website_url, html_text)
    record["website_url_redirected"] = website_fetch["redirected_url"]
    record["website_title"] = _extract_title(html_text)
    record["website_description"] = _extract_meta_description(html_text)
    record["website_main_content"] = _extract_main_content(html_text)

    resolved_target_url_template = _resolve_template_url(record["target_url_template"], website_url)
    test_url = _normalize_fetch_url(
        _replace_template_variables(resolved_target_url_template, test_query)
    )
    template_fetch = _fetch_url(
        test_url,
        timeout=timeout,
        max_redirects=max_redirects,
        user_agent=user_agent,
        max_content_bytes=max_content_bytes,
    )
    record["url_template_test_query"] = test_query
    record["url_template_test_url"] = test_url
    record["url_template_fetch_ok"] = template_fetch.get("ok")
    record["url_template_test_url_redirected"] = template_fetch.get("redirected_url")

    load_env_file()
    if api_key is None:
        api_key = os.getenv("API_KEY") or os.getenv("OPENAI_API_KEY")
    if base_url is None:
        base_url = os.getenv("BASE_URL") or os.getenv("OPENAI_BASE_URL")

    if api_key:
        annotated_record = _annotate_single_record(
            record,
            system_prompt=_load_default_prompt("system_prompt.txt"),
            prompt_template=_load_default_prompt("user_prompt.txt"),
            model=model,
            api_key=api_key,
            base_url=base_url,
            temperature=temperature,
            max_tokens=max_tokens,
            max_main_content_chars=max_main_content_chars,
        )
        compact_entry = {
            "id": annotated_record["id"],
            "website_url": annotated_record["website_url"],
            "language": annotated_record.get("language"),
            "target_url_template": annotated_record.get("target_url_template"),
            "query_parameter": annotated_record.get("query_parameter"),
            "query_required": annotated_record.get("query_required"),
            "llm_annotation": annotated_record.get("llm_annotation")
            or _fallback_llm_annotation(record),
        }
    else:
        compact_entry = {
            "id": record["id"],
            "website_url": record["website_url"],
            "language": record.get("language"),
            "target_url_template": record.get("target_url_template"),
            "query_parameter": record.get("query_parameter"),
            "query_required": record.get("query_required"),
            "llm_annotation": _fallback_llm_annotation(record),
        }

    ensure_registry_dir()
    try:
        existing_entries = load_registry_bundle()
    except click.ClickException:
        existing_entries = []
    existing_entries = [
        entry for entry in existing_entries if entry.get("id") != compact_entry["id"]
    ]
    existing_entries.append(compact_entry)
    existing_entries.sort(key=lambda entry: entry["id"])
    write_registry_bundle(
        get_registry_dir(),
        entries=existing_entries,
        prefix=None,
    )

    click.echo(f"Added website {website_url} to local SARA registry as entry {compact_entry['id']}")
