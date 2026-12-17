import gzip
import hashlib
import html
import json
import os
import re
import sys
import time
from collections import defaultdict
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

import click
from resiliparse.extract.html2text import extract_plain_text
from resiliparse.parse.html import HTMLTree
from tqdm import tqdm

from wsa.config import DATASETS_FOLDER

TYPE_PREDICATES = [
    "http://www.w3.org/1999/02/22-rdf-syntax-ns#type",
    "http://schema.org/type",
    "https://schema.org/type",
]
KEEP_TYPES = [
    "http://schema.org/SearchAction",
    "https://schema.org/SearchAction",
]
POTENTIAL_ACTION_PREDICATES = [
    "http://schema.org/potentialAction",
    "https://schema.org/potentialAction",
]
TARGET_PREDICATES = [
    "http://schema.org/target",
    "https://schema.org/target",
]
QUERY_INPUT_PREDICATES = [
    "http://schema.org/query-input",
    "https://schema.org/query-input",
    "http://schema.org/query",
    "https://schema.org/query",
]
VALUE_NAME_PREDICATES = [
    "http://schema.org/valueName",
    "https://schema.org/valueName",
]
VALUE_REQUIRED_PREDICATES = [
    "http://schema.org/valueRequired",
    "https://schema.org/valueRequired",
]
NAME_PREDICATES = [
    "http://schema.org/name",
    "https://schema.org/name",
]
DESCRIPTION_PREDICATES = [
    "http://schema.org/description",
    "https://schema.org/description",
]
LANGUAGE_PREDICATES = [
    "http://schema.org/inLanguage",
    "https://schema.org/inLanguage",
]
URL_PREDICATES = [
    "http://schema.org/url",
    "https://schema.org/url",
]
URL_TEMPLATE_PREDICATES = [
    "http://schema.org/urlTemplate",
    "https://schema.org/urlTemplate",
]
HTTP_METHOD_PREDICATES = [
    "http://schema.org/httpMethod",
    "https://schema.org/httpMethod",
]
ENCODING_TYPE_PREDICATES = [
    "http://schema.org/encodingType",
    "https://schema.org/encodingType",
]
CONTENT_TYPE_PREDICATES = [
    "http://schema.org/contentType",
    "https://schema.org/contentType",
]
ACTION_PLATFORM_PREDICATES = [
    "http://schema.org/actionPlatform",
    "https://schema.org/actionPlatform",
]
KEEP_TYPES_LOWER = {value.lower() for value in KEEP_TYPES}


def create_entities_file(input_path: str, entities_path: str) -> None:
    """
    Create a subject-keyed entity map grouped by graph URL.

    The input is assumed to be grouped by graph URL, as is typical for the WDC
    schema.org dumps.
    """
    entities: Dict[str, Dict[str, Dict[str, Any]]] = defaultdict(dict)
    num_lines = sum(1 for _ in gzip.open(input_path, "rt", encoding="utf-8"))

    with tqdm(total=num_lines, mininterval=10, file=sys.stdout) as pbar:
        with gzip.open(input_path, "rt", encoding="utf-8") as file:
            current_graph = ""
            current_graph_quads: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

            for line in file:
                pbar.update(1)
                quad = _parse_quad_line(line.strip())
                if not quad:
                    continue

                if quad["graph"] != current_graph:
                    for subject, quads in current_graph_quads.items():
                        entity = _create_entity(quads)
                        if entity:
                            entities[current_graph][subject] = entity

                    current_graph = quad["graph"]
                    current_graph_quads.clear()

                current_graph_quads[quad["subject"]].append(quad)

            for subject, quads in current_graph_quads.items():
                entity = _create_entity(quads)
                if entity:
                    entities[current_graph][subject] = entity

    click.echo("Sorting entities by graph URL")
    sorted_entities = dict(sorted(entities.items(), key=lambda item: item[0]))

    click.echo(f"Writing entities to file: {entities_path}")
    with gzip.open(entities_path, "wt", encoding="utf-8") as file:
        json.dump(sorted_entities, file, indent=2)


def _normalize_newlines(text: str) -> str:
    normalized_text = re.sub(r"\\r\\n|\\n", r"\n", text).strip()
    while True:
        updated = re.sub(r"\s*\n+\s*", r"\n", normalized_text)
        if updated == normalized_text:
            break
        normalized_text = updated
    return normalized_text


def _parse_quad_line(line: str) -> Optional[Dict[str, Any]]:
    line = line.strip()

    nquad_regex = re.compile(
        r"^(<[^>]+>|_:[a-zA-Z0-9]+)\s"
        r"(<[^>]+>)\s"
        r'(<[^>]+>|".*"(?:\^\^<[^>]+>)?(?:\@[^\s]+(?:\sclass=)?)?|_:[a-zA-Z0-9]+)\s'
        r"(<[^>]+>)\s\s\s\.$"
    )

    match = nquad_regex.match(line)
    if not match:
        return None

    subject, predicate, obj, graph = match.groups()

    if obj.startswith('"'):
        literal_regex = re.compile(r'^"(.*)"(?:\^\^<[^>]+>)?(?:\@[^\s]+(?:\sclass=)?)?$')
        literal_match = literal_regex.match(obj)
        if not literal_match:
            raise ValueError(f"Invalid literal object: {obj}")

        literal_string = literal_match.group(1).strip()
        literal_string = html.unescape(literal_string)
        literal_string = re.sub(r"\\t", " ", literal_string)
        tree = HTMLTree.parse(literal_string)
        literal_string = extract_plain_text(
            tree,
            main_content=False,
            alt_texts=False,
            preserve_formatting=False,
            noscript=True,
        )
        literal_string = re.sub(r"\\\"", '"', literal_string)
        obj = _normalize_newlines(literal_string)

    return {
        "graph": graph.strip("<>"),
        "subject": subject.strip("<>"),
        "predicate": predicate.strip("<>"),
        "object": obj.strip("<>"),
    }


def _create_entity(quads: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    assert quads, "Quads list cannot be empty"
    graph_url = quads[0]["graph"]
    subject = quads[0]["subject"]
    predicate_type = None

    properties: Dict[str, List[str]] = defaultdict(list)
    for quad in quads:
        assert quad["graph"] == graph_url, "Quads must belong to the same graph"
        assert quad["subject"] == subject, "Quads must belong to the same subject"

        predicate = quad["predicate"]
        obj = quad["object"]
        if predicate in TYPE_PREDICATES:
            predicate_type = obj
        else:
            properties[predicate].append(obj)

    if not predicate_type:
        return None

    return {
        "type": predicate_type,
        "properties": dict(properties),
    }


def _get_values(entity: Optional[Dict[str, Any]], predicates: List[str]) -> List[str]:
    if not entity:
        return []

    values: List[str] = []
    properties = entity.get("properties", {})
    for predicate in predicates:
        values.extend(properties.get(predicate, []))
    return values


def _get_first_value(entity: Optional[Dict[str, Any]], predicates: List[str]) -> Optional[str]:
    values = _get_values(entity, predicates)
    return values[0] if values else None


def _normalize_language_tag(language: Optional[str]) -> Optional[str]:
    if not language:
        return None
    language = language.strip().replace("_", "-")
    if not language:
        return None

    parts = [part for part in language.split("-") if part]
    if not parts:
        return None

    normalized = [parts[0].lower()]
    for part in parts[1:]:
        if len(part) == 2 and part.isalpha():
            normalized.append(part.upper())
        else:
            normalized.append(part)
    return "-".join(normalized)


def _parse_query_input(raw_value: str) -> Dict[str, Any]:
    raw_value = raw_value.strip()
    required: Optional[bool] = None

    if re.search(r"\brequired\b", raw_value, flags=re.IGNORECASE):
        required = True
    elif re.search(r"\boptional\b", raw_value, flags=re.IGNORECASE):
        required = False

    parameter_names = []
    for match in re.finditer(r"\bname=([^\s,;]+)", raw_value):
        parameter_names.append(match.group(1).strip())

    return {
        "raw": raw_value,
        "required": required,
        "parameter_names": sorted(set(parameter_names)),
    }


def _parse_boolean_literal(raw_value: str) -> Optional[bool]:
    normalized = raw_value.strip().lower()
    if normalized in {"true", "1"}:
        return True
    if normalized in {"false", "0"}:
        return False
    return None


def _format_query_input(required: Optional[bool], parameter_names: List[str]) -> Optional[str]:
    parts = []
    if required is True:
        parts.append("required")
    elif required is False:
        parts.append("optional")

    parts.extend(f"name={parameter_name}" for parameter_name in parameter_names)
    if not parts:
        return None
    return " ".join(parts)


def _resolve_query_inputs(
    action_entity: Dict[str, Any],
    entity_map: Dict[str, Dict[str, Any]],
) -> List[Dict[str, Any]]:
    parsed_query_inputs: List[Dict[str, Any]] = []

    for query_input_value in _get_values(action_entity, QUERY_INPUT_PREDICATES):
        query_input_entity = entity_map.get(query_input_value)
        if not query_input_entity:
            parsed_query_inputs.append(_parse_query_input(query_input_value))
            continue

        parameter_names = sorted(
            set(value for value in _get_values(query_input_entity, VALUE_NAME_PREDICATES) if value)
        )
        required_values = [
            _parse_boolean_literal(value)
            for value in _get_values(query_input_entity, VALUE_REQUIRED_PREDICATES)
        ]
        required = next((value for value in required_values if value is not None), None)
        raw_value = _format_query_input(required, parameter_names) or query_input_value

        parsed_query_inputs.append(
            {
                "raw": raw_value,
                "required": required,
                "parameter_names": parameter_names,
            }
        )

    return parsed_query_inputs


def _resolve_targets(
    action_entity: Dict[str, Any],
    entity_map: Dict[str, Dict[str, Any]],
) -> Dict[str, List[str]]:
    url_templates: List[str] = []
    urls: List[str] = []
    http_methods: List[str] = []
    encoding_types: List[str] = []
    content_types: List[str] = []
    action_platforms: List[str] = []

    target_values = _get_values(action_entity, TARGET_PREDICATES)
    for target in target_values:
        target_entity = entity_map.get(target)
        if target_entity:
            url_templates.extend(_get_values(target_entity, URL_TEMPLATE_PREDICATES))
            urls.extend(_get_values(target_entity, URL_PREDICATES))
            http_methods.extend(_get_values(target_entity, HTTP_METHOD_PREDICATES))
            encoding_types.extend(_get_values(target_entity, ENCODING_TYPE_PREDICATES))
            content_types.extend(_get_values(target_entity, CONTENT_TYPE_PREDICATES))
            action_platforms.extend(_get_values(target_entity, ACTION_PLATFORM_PREDICATES))
        else:
            if "{" in target and "}" in target:
                url_templates.append(target)
            else:
                urls.append(target)

    if not url_templates:
        url_templates.extend(_get_values(action_entity, URL_TEMPLATE_PREDICATES))
    if not urls:
        urls.extend(_get_values(action_entity, URL_PREDICATES))

    return {
        "url_templates": sorted(set(value for value in url_templates if value)),
        "urls": sorted(set(value for value in urls if value)),
        "http_methods": sorted(set(value for value in http_methods if value)),
        "encoding_types": sorted(set(value for value in encoding_types if value)),
        "content_types": sorted(set(value for value in content_types if value)),
        "action_platforms": sorted(set(value for value in action_platforms if value)),
    }


def _make_owner_record(subject: str, entity: Dict[str, Any]) -> Dict[str, Optional[str]]:
    return {
        "subject": subject,
        "type": entity.get("type"),
        "name": _get_first_value(entity, NAME_PREDICATES),
        "description": _get_first_value(entity, DESCRIPTION_PREDICATES),
        "in_language": _get_first_value(entity, LANGUAGE_PREDICATES),
        "url": _get_first_value(entity, URL_PREDICATES),
    }


def _select_primary_owner(
    owners: List[Dict[str, Optional[str]]],
) -> Optional[Dict[str, Optional[str]]]:
    if not owners:
        return None

    owner_priority = {
        "http://schema.org/WebSite": 0,
        "https://schema.org/WebSite": 0,
        "http://schema.org/WebPage": 1,
        "https://schema.org/WebPage": 1,
    }
    return sorted(owners, key=lambda owner: owner_priority.get(owner.get("type"), 99))[0]


def _build_record(
    graph_url: str,
    subject: str,
    action_entity: Dict[str, Any],
    entity_map: Dict[str, Dict[str, Any]],
    owners: List[Dict[str, Optional[str]]],
) -> Optional[Dict[str, Any]]:
    target_data = _resolve_targets(action_entity, entity_map)
    parsed_query_inputs = _resolve_query_inputs(action_entity, entity_map)

    if not target_data["url_templates"] and not target_data["urls"]:
        return None

    primary_owner = _select_primary_owner(owners)
    primary_language = _normalize_language_tag(
        (primary_owner or {}).get("in_language")
        or _get_first_value(entity_map.get(graph_url), LANGUAGE_PREDICATES)
    )
    webpage_name = _get_first_value(entity_map.get(graph_url), NAME_PREDICATES)

    parsed_graph_url = urlparse(graph_url)
    host = parsed_graph_url.hostname or "-"

    target_key = target_data["url_templates"] or target_data["urls"]
    parameter_names = sorted(
        {
            parameter_name
            for parsed_query in parsed_query_inputs
            for parameter_name in parsed_query["parameter_names"]
        }
    )
    required_values = [
        parsed_query["required"]
        for parsed_query in parsed_query_inputs
        if parsed_query["required"] is not None
    ]
    query_required = required_values[0] if required_values else None

    dedupe_payload = {
        "host": host,
        "website_url": (primary_owner or {}).get("url"),
        "target": target_key,
        "query_inputs": sorted(parsed_query["raw"] for parsed_query in parsed_query_inputs),
    }
    record_id = hashlib.md5(json.dumps(dedupe_payload, sort_keys=True).encode("utf-8")).hexdigest()

    return {
        "id": record_id,
        "website_url": (primary_owner or {}).get("url"),
        "webpage_name": webpage_name,
        "language": primary_language.split("-")[0] if primary_language else None,
        "in_language": primary_language,
        "target_url_template": target_data["url_templates"][0]
        if target_data["url_templates"]
        else None,
        "target_url_templates": target_data["url_templates"],
        "target_urls": target_data["urls"],
        "http_methods": target_data["http_methods"],
        "encoding_types": target_data["encoding_types"],
        "content_types": target_data["content_types"],
        "action_platforms": target_data["action_platforms"],
        "query_input": parsed_query_inputs[0]["raw"] if parsed_query_inputs else None,
        "query_inputs": [parsed_query["raw"] for parsed_query in parsed_query_inputs],
        "query_parameter": parameter_names[0] if parameter_names else None,
        "query_parameters": parameter_names,
        "query_required": query_required,
        "_host": host,
        "_source_urls": [graph_url],
    }


def _merge_records(existing: Dict[str, Any], candidate: Dict[str, Any]) -> None:
    existing["_source_urls"] = sorted(set(existing["_source_urls"] + candidate["_source_urls"]))

    for field in [
        "target_url_templates",
        "target_urls",
        "http_methods",
        "encoding_types",
        "content_types",
        "action_platforms",
        "query_inputs",
        "query_parameters",
    ]:
        existing[field] = sorted(set(existing[field] + candidate[field]))

    if not existing.get("target_url_template") and candidate.get("target_url_template"):
        existing["target_url_template"] = candidate["target_url_template"]
    if not existing.get("query_input") and candidate.get("query_input"):
        existing["query_input"] = candidate["query_input"]
    if not existing.get("query_parameter") and candidate.get("query_parameter"):
        existing["query_parameter"] = candidate["query_parameter"]
    if existing.get("query_required") is None and candidate.get("query_required") is not None:
        existing["query_required"] = candidate["query_required"]
    if not existing.get("website_url") and candidate.get("website_url"):
        existing["website_url"] = candidate["website_url"]
    if not existing.get("webpage_name") and candidate.get("webpage_name"):
        existing["webpage_name"] = candidate["webpage_name"]
    if not existing.get("in_language") and candidate.get("in_language"):
        existing["in_language"] = candidate["in_language"]
    if not existing.get("language") and candidate.get("language"):
        existing["language"] = candidate["language"]


def _to_public_record(record: Dict[str, Any]) -> Dict[str, Any]:
    return {key: value for key, value in record.items() if not key.startswith("_")}


def parse_entities_file(entities_file_path: str, output_path: str) -> None:
    aggregated_records: Dict[str, Dict[str, Any]] = {}

    with gzip.open(entities_file_path, "rt", encoding="utf-8") as entities_file:
        click.echo(f"Reading entities from file: {entities_file_path}")
        start = time.time()
        entities = json.load(entities_file)
        click.echo(
            f"Read {len(entities)} graphs in {time.time() - start:.2f} seconds from file: {entities_file_path}"
        )

        with tqdm(total=len(entities), mininterval=10, file=sys.stdout) as pbar:
            for graph_url, entity_map in entities.items():
                pbar.update(1)

                action_owners: Dict[str, List[Dict[str, Optional[str]]]] = defaultdict(list)
                for owner_subject, entity in entity_map.items():
                    for predicate in POTENTIAL_ACTION_PREDICATES:
                        for action_subject in entity.get("properties", {}).get(predicate, []):
                            action_owners[action_subject].append(
                                _make_owner_record(owner_subject, entity)
                            )

                for subject, entity in entity_map.items():
                    if str(entity.get("type", "")).lower() not in KEEP_TYPES_LOWER:
                        continue

                    record = _build_record(
                        graph_url, subject, entity, entity_map, action_owners.get(subject, [])
                    )
                    if not record:
                        continue

                    existing = aggregated_records.get(record["id"])
                    if existing:
                        _merge_records(existing, record)
                    else:
                        aggregated_records[record["id"]] = record

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as output_file:
        for record_id in sorted(aggregated_records):
            output_file.write(
                json.dumps(_to_public_record(aggregated_records[record_id]), ensure_ascii=False)
                + "\n"
            )


def process(input_path: str, entities_path: str, output_path: str) -> None:
    if not os.path.exists(entities_path):
        create_entities_file(input_path, entities_path)

    parse_entities_file(entities_path, output_path)
    click.echo(f"Processed file: {input_path}")


@click.command()
@click.argument("prefix", type=str)
def extract(prefix: str) -> None:
    """
    Extract SearchAction records from a WDC schema.org dump prefix.
    """
    downloads_path = os.path.join(DATASETS_FOLDER, "downloads")
    if not os.path.isdir(downloads_path):
        raise click.ClickException(
            f"Downloads directory not found: {downloads_path}. Place one or more .gz WDC files there first."
        )

    files = []
    for filename in os.listdir(downloads_path):
        input_path = os.path.join(downloads_path, filename)
        if os.path.isfile(input_path) and filename.startswith(prefix) and filename.endswith(".gz"):
            files.append(input_path)

    click.echo(f"Found {len(files)} files to process")
    if not files:
        return

    for input_path in sorted(files):
        click.echo(f"Processing file: {input_path}")
        input_name = os.path.basename(input_path).replace(".gz", "")
        entities_path = os.path.join(
            DATASETS_FOLDER, prefix, "entities", f"entities_{input_name}.json.gz"
        )
        output_path = os.path.join(
            DATASETS_FOLDER, prefix, "results", input_name, "search_actions.jsonl"
        )
        os.makedirs(os.path.dirname(entities_path), exist_ok=True)

        process(input_path, entities_path, output_path)

    click.echo("Done")
