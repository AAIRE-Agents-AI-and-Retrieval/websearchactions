import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional

import click
from openai import OpenAI

from wsa.config import DATASETS_FOLDER
from wsa.endpoints import DEFAULT_ENDPOINT, ENDPOINTS, resolve_endpoint
from wsa.env import load_env_file

DEFAULT_LLM_SOURCE_SUBDIR = "fetched"
DEFAULT_LLM_OUTPUT_SUBDIR = "llm_annotated"
DEFAULT_LLM_MODEL = (
    "gemma4-31b-it"  # annotation model; fallback when neither --model nor MODEL is set
)
FAIL_FAST_CALLS = 20
DEFAULT_LLM_TEMPERATURE = 0.0
DEFAULT_LLM_MAX_TOKENS = 4000
DEFAULT_LLM_WORKERS = 20
DEFAULT_MAIN_CONTENT_CHARS = 12000
PROMPT_DIR = Path(__file__).with_name("llm_prompts")
_THREAD_LOCAL = threading.local()
# Site-level provenance and fetch bookkeeping from `wsa dedup` / `wsa fetch-sites`:
# kept in the output record, but not sent to the LLM (saves tokens, no signal).
PROMPT_EXCLUDED_FIELDS = frozenset(
    {
        "source_record_ids",
        "source_record_ids_total",
        "sample_website_urls",
        "website_urls_total",
        "target_url_templates_total",
        "language_distribution",
        "in_language_distribution",
        "record_count",
        "hosts",
        "fetched_at",
        "fetch_reason",
        "website_status_code",
        "url_template_status_code",
    }
)


def _read_jsonl(path: str) -> List[Dict[str, Any]]:
    records = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return records


def _write_jsonl(path: str, records: List[Dict[str, Any]]) -> None:
    """Write atomically (temp file + rename) so a crash never leaves a partial shard."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp_path = f"{path}.tmp"
    try:
        with open(tmp_path, "w", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        os.replace(tmp_path, path)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def _load_text(path: str) -> str:
    with open(path, encoding="utf-8") as handle:
        return handle.read()


def _load_default_prompt(name: str) -> str:
    return (PROMPT_DIR / name).read_text(encoding="utf-8")


def _load_prompt_template(prompt_file: Optional[str]) -> str:
    return _load_text(prompt_file) if prompt_file else _load_default_prompt("user_prompt.txt")


def _truncate_text(text: Optional[str], max_chars: int) -> Optional[str]:
    if text is None:
        return None
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rstrip() + "... [truncated]"


def _prepare_record_for_prompt(
    record: Dict[str, Any], max_main_content_chars: int
) -> Dict[str, Any]:
    prompt_record = {
        key: value for key, value in record.items() if key not in PROMPT_EXCLUDED_FIELDS
    }
    prompt_record["website_main_content"] = _truncate_text(
        prompt_record.get("website_main_content"),
        max_main_content_chars,
    )
    return prompt_record


def _render_prompt(prompt_template: str, record: Dict[str, Any]) -> str:
    record_json = json.dumps(record, ensure_ascii=False, indent=2)
    return prompt_template.replace("{record_json}", record_json).replace(
        "{result_json}", record_json
    )


def _extract_json_object(raw_text: str) -> Optional[Dict[str, Any]]:
    try:
        return json.loads(raw_text)
    except json.JSONDecodeError:
        pass

    match = re.search(r"```json\s*(\{.*?\})\s*```", raw_text, flags=re.DOTALL)
    if match:
        try:
            return json.loads(match.group(1))
        except json.JSONDecodeError:
            return None

    match = re.search(r"(\{.*\})", raw_text, flags=re.DOTALL)
    if match:
        try:
            return json.loads(match.group(1))
        except json.JSONDecodeError:
            return None

    return None


def _annotate_single_record(
    record: Dict[str, Any],
    *,
    system_prompt: str,
    prompt_template: str,
    model: str,
    api_key: str,
    base_url: Optional[str],
    temperature: float,
    max_tokens: int,
    max_main_content_chars: int,
) -> Dict[str, Any]:
    client = getattr(_THREAD_LOCAL, "openai_client", None)
    client_key = getattr(_THREAD_LOCAL, "openai_client_key", None)
    if client is None or client_key != (api_key, base_url):
        client = OpenAI(
            api_key=api_key,
            base_url=base_url,
        )
        _THREAD_LOCAL.openai_client = client
        _THREAD_LOCAL.openai_client_key = (api_key, base_url)
    prompt_record = _prepare_record_for_prompt(record, max_main_content_chars)
    prompt = _render_prompt(prompt_template, prompt_record)
    completion = client.chat.completions.create(
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ],
    )

    raw_output = completion.choices[0].message.content or ""
    parsed_output = _extract_json_object(raw_output)
    if parsed_output is not None:
        parsed_output["search_works"] = record.get("url_template_fetch_ok")

    enriched_record = dict(record)
    enriched_record["llm_annotation_raw"] = raw_output
    enriched_record["llm_annotation"] = parsed_output
    if parsed_output is None:
        enriched_record["llm_annotation_error"] = "unparseable JSON output"
    return enriched_record


@click.command(name="llm")
@click.argument("prefix", type=str)
@click.option("--source-subdir", type=str, default=DEFAULT_LLM_SOURCE_SUBDIR, show_default=True)
@click.option("--output-subdir", type=str, default=DEFAULT_LLM_OUTPUT_SUBDIR, show_default=True)
@click.option("--prompt-file", type=str, default=None)
@click.option("--system-prompt", type=str, default=None, show_default="built-in prompt")
@click.option(
    "--model",
    type=str,
    default=None,
    show_default=f"MODEL env var, else {DEFAULT_LLM_MODEL}",
)
@click.option(
    "--endpoint",
    type=click.Choice(sorted(ENDPOINTS)),
    default=DEFAULT_ENDPOINT,
    show_default=True,
    help="Named endpoint; its key is read from the env var in wsa.endpoints.ENDPOINTS.",
)
@click.option("--api-key", type=str, default=None)
@click.option("--base-url", type=str, default=None)
@click.option("--temperature", type=float, default=DEFAULT_LLM_TEMPERATURE, show_default=True)
@click.option("--max-tokens", type=int, default=DEFAULT_LLM_MAX_TOKENS, show_default=True)
@click.option(
    "--max-main-content-chars", type=int, default=DEFAULT_MAIN_CONTENT_CHARS, show_default=True
)
@click.option("--workers", type=int, default=DEFAULT_LLM_WORKERS, show_default=True)
@click.option(
    "--limit",
    type=int,
    default=None,
    help="Maximum number of records to annotate PER INPUT FILE (not global).",
)
@click.option(
    "--retry-errors",
    is_flag=True,
    help="Re-annotate only records with llm_annotation_error in existing output shards.",
)
def llm(
    prefix: str,
    source_subdir: str,
    output_subdir: str,
    prompt_file: Optional[str],
    system_prompt: str,
    model: str,
    endpoint: str,
    api_key: Optional[str],
    base_url: Optional[str],
    temperature: float,
    max_tokens: int,
    max_main_content_chars: int,
    workers: int,
    limit: Optional[int],
    retry_errors: bool,
) -> None:
    """
    Use a direct LLM call to annotate fetched SearchAction records.
    """
    load_env_file()

    if not model:
        model = os.getenv("MODEL") or DEFAULT_LLM_MODEL
    api_key, base_url = resolve_endpoint(endpoint, api_key, base_url)
    if not api_key:
        raise click.ClickException(
            f"No API key for endpoint {endpoint!r}. Set {ENDPOINTS[endpoint][1]} in .env or pass --api-key."
        )

    source_root = os.path.join(DATASETS_FOLDER, prefix, source_subdir)
    if not os.path.isdir(source_root):
        raise click.ClickException(f"Input directory not found: {source_root}")

    input_files: List[str] = []
    for root, _, files in os.walk(source_root):
        for filename in files:
            if filename == "search_actions.jsonl":
                input_files.append(os.path.join(root, filename))

    click.echo(f"Found {len(input_files)} input files for LLM annotation")
    if not input_files:
        return

    system_prompt = system_prompt or _load_default_prompt("system_prompt.txt")
    prompt_template = _load_prompt_template(prompt_file)

    total_ok = 0
    total_error = 0
    run_calls = 0
    run_ok = 0
    started = time.monotonic()

    def _annotate_batch(shard_records: List[Dict[str, Any]], label: str) -> List[Dict[str, Any]]:
        nonlocal run_calls, run_ok
        results: List[Optional[Dict[str, Any]]] = [None] * len(shard_records)
        pool = ThreadPoolExecutor(max_workers=workers)
        try:
            futures = {
                pool.submit(
                    _annotate_single_record,
                    record,
                    system_prompt=system_prompt,
                    prompt_template=prompt_template,
                    model=model,
                    api_key=api_key,
                    base_url=base_url,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    max_main_content_chars=max_main_content_chars,
                ): index
                for index, record in enumerate(shard_records)
            }
            first_error: Optional[str] = None
            with click.progressbar(length=len(shard_records), label=label) as progress_bar:
                for future in as_completed(futures):
                    index = futures[future]
                    run_calls += 1
                    try:
                        results[index] = future.result()
                        run_ok += 1
                    except Exception as exc:
                        failed_record = dict(shard_records[index])
                        failed_record["llm_annotation_raw"] = None
                        failed_record["llm_annotation"] = None
                        failed_record["llm_annotation_error"] = str(exc)
                        results[index] = failed_record
                        if first_error is None:
                            first_error = str(exc)
                    progress_bar.update(1)
                    if run_ok == 0 and run_calls >= FAIL_FAST_CALLS:
                        raise click.ClickException(
                            f"First {run_calls} LLM calls all failed; aborting without writing "
                            f"this shard. First error: {first_error}"
                        )
            if run_ok == 0 and run_calls > 0:
                raise click.ClickException(
                    f"All {run_calls} LLM calls of this run failed; aborting without writing "
                    f"this shard. First error: {first_error}"
                )
        finally:
            pool.shutdown(wait=True, cancel_futures=True)
        return [r for r in results if r is not None]

    for input_path in sorted(input_files):
        rel_path = os.path.relpath(input_path, source_root)
        output_path = os.path.join(DATASETS_FOLDER, prefix, output_subdir, rel_path)
        exists = os.path.isfile(output_path)
        if exists and not retry_errors:
            click.echo(f"Skipping existing LLM output: {output_path}")
            continue
        click.echo(f"LLM annotating file: {input_path}")

        if exists:
            existing = _read_jsonl(output_path)
            # llm_annotation None also covers parse failures in shards written before they set an error.
            todo_idx = [
                i
                for i, r in enumerate(existing)
                if r.get("llm_annotation_error") or r.get("llm_annotation") is None
            ]
            if not todo_idx:
                click.echo(f"No errors to retry in {output_path}")
                continue
            retry_inputs = []
            for i in todo_idx:
                record = dict(existing[i])
                for key in ("llm_annotation_raw", "llm_annotation", "llm_annotation_error"):
                    record.pop(key, None)
                retry_inputs.append(record)
            redone = _annotate_batch(retry_inputs, "LLM retrying errors")
            output_records = list(existing)
            for i, new_record in zip(todo_idx, redone, strict=True):
                output_records[i] = new_record
        else:
            records = _read_jsonl(input_path)
            # fetch_status only exists in `wsa fetch-sites` output; legacy records pass.
            records = [
                record
                for record in records
                if record.get("url_template_fetch_ok") is True
                and record.get("fetch_status", "ok") == "ok"
            ]
            if limit is not None:
                records = records[:limit]
            output_records = _annotate_batch(records, "LLM annotating records")

        _write_jsonl(output_path, output_records)
        n_error = sum(1 for r in output_records if r.get("llm_annotation_error"))
        n_ok = len(output_records) - n_error
        total_ok += n_ok
        total_error += n_error
        elapsed = max(time.monotonic() - started, 1e-9)
        click.echo(
            f"Wrote LLM annotations to {output_path}: ok={n_ok} error={n_error} "
            f"({run_calls / elapsed:.1f} records/s)"
        )

    click.echo(f"Done: ok={total_ok} error={total_error}")
