import json
import os
import shutil
import tempfile
from datetime import date
from typing import Any, Dict, List, Set

import click
from huggingface_hub import HfApi

from wsa.config import DATASETS_FOLDER
from wsa.language import normalize_language

DEFAULT_SOURCE_SUBDIR = "llm_annotated"
DEFAULT_LICENSE = "mit"
DEFAULT_PRETTY_NAME = "WebSearchActions"
DEFAULT_COMMIT_MESSAGE = "Upload WebSearchActions dataset"
DEFAULT_CARD_TAGS = [
    "search",
    "schema-org",
    "structured-data",
    "web",
]


def _read_jsonl(path: str) -> List[Dict[str, Any]]:
    records = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return records


def _collect_dataset_stats(source_root: str) -> Dict[str, Any]:
    jsonl_files: List[str] = []
    languages: Set[str] = set()
    record_count = 0
    annotated_record_count = 0

    for root, _, files in os.walk(source_root):
        for filename in files:
            if not filename.endswith(".jsonl"):
                continue
            path = os.path.join(root, filename)
            jsonl_files.append(path)
            for record in _read_jsonl(path):
                record_count += 1
                language = normalize_language(record.get("language") or record.get("in_language"))
                if language:
                    languages.add(language)
                if "website_main_content" in record:
                    annotated_record_count += 1

    return {
        "jsonl_files": sorted(jsonl_files),
        "record_count": record_count,
        "languages": sorted(languages),
        "annotated_record_count": annotated_record_count,
    }


def _build_dataset_card(
    *,
    repo_id: str,
    pretty_name: str,
    license_id: str,
    source_subdir: str,
    stats: Dict[str, Any],
) -> str:
    language_yaml = ""
    if stats["languages"]:
        language_yaml = (
            "language:\n" + "\n".join(f'- "{language}"' for language in stats["languages"]) + "\n"
        )

    tags_yaml = "tags:\n" + "\n".join(f"- {tag}" for tag in DEFAULT_CARD_TAGS)

    return f"""---
pretty_name: "{pretty_name}"
license: "{license_id}"
{language_yaml}{tags_yaml}
---

# {pretty_name}

This dataset repository was uploaded from the `WebSearchActions` construction pipeline.

## Repository contents

- `README.md`: dataset card shown on the Hugging Face Hub
- `data/`: uploaded dataset files copied from `datasets/<prefix>/{source_subdir}/`

## Summary

- Repository id: `{repo_id}`
- Upload date: `{date.today().isoformat()}`
- Source subdirectory: `{source_subdir}`
- JSONL files: `{len(stats["jsonl_files"])}`
- Records: `{stats["record_count"]}`
- Annotated records detected: `{stats["annotated_record_count"]}`

## Fields

The dataset originates from schema.org `SearchAction` annotations collected from Web Data Commons dumps. Depending on the pipeline stage uploaded, records may include:

- extraction fields such as `website_url`, `webpage_name`, `target_url_template`, `query_input`, `query_parameter`, `query_required`, `language`, and `in_language`
- annotation fields such as `website_url_redirected`, `website_title`, `website_description`, `website_main_content`, `url_template_test_query`, and `url_template_fetch_ok`
- LLM fields such as `llm_annotation_raw` and `llm_annotation`

## Construction

The data was constructed with the local `WebSearchActions` tooling in this repository. Extraction starts from WDC N-Quads grouped by graph URL and resolves `SearchAction` objects, including linked `EntryPoint` targets and `query-input` specifications. Optional later stages fetch website content and produce non-agentic LLM annotations from the fetched evidence.

## Notes

- This card was generated automatically during upload.
- Please enrich this card further on the Hub with licensing, intended use, and caveats if needed.
"""


def _stage_upload_directory(source_root: str, readme_text: str) -> str:
    staging_root = tempfile.mkdtemp(prefix="websearchactions_hf_upload_")
    data_root = os.path.join(staging_root, "data")
    os.makedirs(data_root, exist_ok=True)

    with open(os.path.join(staging_root, "README.md"), "w", encoding="utf-8") as handle:
        handle.write(readme_text)

    for entry in sorted(os.listdir(source_root)):
        source_path = os.path.join(source_root, entry)
        target_path = os.path.join(data_root, entry)
        if os.path.isdir(source_path):
            shutil.copytree(source_path, target_path)
        else:
            shutil.copy2(source_path, target_path)

    return staging_root


@click.command(name="upload-hf")
@click.argument("prefix", type=str)
@click.argument("repo_id", type=str)
@click.option("--source-subdir", type=str, default=DEFAULT_SOURCE_SUBDIR, show_default=True)
@click.option("--pretty-name", type=str, default=DEFAULT_PRETTY_NAME, show_default=True)
@click.option("--license-id", type=str, default=DEFAULT_LICENSE, show_default=True)
@click.option("--private/--public", default=False, show_default=True)
@click.option("--token", type=str, default=None)
@click.option("--commit-message", type=str, default=DEFAULT_COMMIT_MESSAGE, show_default=True)
def upload_hf(
    prefix: str,
    repo_id: str,
    source_subdir: str,
    pretty_name: str,
    license_id: str,
    private: bool,
    token: str,
    commit_message: str,
) -> None:
    """
    Upload a dataset folder to a Hugging Face dataset repository.
    """
    source_root = os.path.join(DATASETS_FOLDER, prefix, source_subdir)
    if not os.path.isdir(source_root):
        raise click.ClickException(f"Dataset directory not found: {source_root}")

    stats = _collect_dataset_stats(source_root)
    if not stats["jsonl_files"]:
        raise click.ClickException(f"No JSONL files found under: {source_root}")

    readme_text = _build_dataset_card(
        repo_id=repo_id,
        pretty_name=pretty_name,
        license_id=license_id,
        source_subdir=source_subdir,
        stats=stats,
    )

    staging_root = _stage_upload_directory(source_root, readme_text)
    api = HfApi(token=token)

    try:
        api.create_repo(
            repo_id=repo_id,
            repo_type="dataset",
            private=private,
            exist_ok=True,
        )
        api.upload_folder(
            folder_path=staging_root,
            repo_id=repo_id,
            repo_type="dataset",
            commit_message=commit_message,
        )
    finally:
        shutil.rmtree(staging_root, ignore_errors=True)

    click.echo(f"Uploaded dataset to https://huggingface.co/datasets/{repo_id}")
