import asyncio
import json
import os
import re
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlencode, urlparse, urlunparse
from urllib.request import Request, urlopen

import click

from sara.common import (
    get_entry,
    render_entry_markdown,
    render_search_results_markdown,
    search_registry,
)
from wsa.brave import BRAVE_WEB_SEARCH_URL, DEFAULT_BRAVE_SEARCH_CACHE_PATH
from wsa.brave import brave_cache_key as _brave_search_cache_key
from wsa.brave import normalize_search_query as _normalize_search_query
from wsa.cli.fetch import (
    DEFAULT_MAX_CONTENT_BYTES,
    DEFAULT_MAX_REDIRECTS,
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
from wsa.env import load_env_file
from wsa.text import normalize_text as _normalize_text

DEFAULT_EVAL_MODEL = "gpt-4o-mini"
DEFAULT_EVAL_DATASET = os.path.join("evaluation", "sample_eval.json")
DEFAULT_EVAL_OUTPUT_DIR = os.path.join("evaluation", "results")
DEFAULT_EVAL_CACHE_DIR = os.path.join("evaluation", "cache")
DEFAULT_EVAL_TIMEOUT = DEFAULT_TIMEOUT
DEFAULT_EVAL_MAX_REDIRECTS = DEFAULT_MAX_REDIRECTS
DEFAULT_EVAL_USER_AGENT = DEFAULT_USER_AGENT
DEFAULT_EVAL_MAX_CONTENT_BYTES = DEFAULT_MAX_CONTENT_BYTES
DEFAULT_EVAL_WEB_SEARCH_RESULTS = 5
DEFAULT_EVAL_SARA_RESULTS = 5
DEFAULT_EVAL_MAX_TOOL_ITERATIONS = 8
DEFAULT_EVAL_PARALLEL_EXAMPLES = 1
PROMPT_DIR = Path(__file__).with_name("evaluation_prompts")
_BRAVE_SEARCH_CACHE_LOCK = threading.Lock()
DEFAULT_CUSTOM_MODEL_INFO = {
    "vision": False,
    "function_calling": True,
    "json_output": False,
    "family": "unknown",
    "structured_output": False,
}


def _import_autogen():
    try:
        from autogen_agentchat.agents import AssistantAgent
        from autogen_ext.models.openai import OpenAIChatCompletionClient
    except Exception as exc:
        raise click.ClickException(
            "The evaluate command requires the optional AutoGen dependencies. "
            "Install them with `poetry install -E eval`. "
            f"Python executable: {sys.executable}. "
            f"Original import error: {exc!r}"
        ) from exc
    return AssistantAgent, OpenAIChatCompletionClient


def _is_likely_openai_model(model: str) -> bool:
    normalized = (model or "").strip().lower()
    return normalized.startswith(("gpt-", "o1", "o3", "o4"))


def _parse_model_info_json(raw_value: Optional[str]) -> Optional[Dict[str, Any]]:
    if not raw_value:
        return None
    try:
        payload = json.loads(raw_value)
    except json.JSONDecodeError as exc:
        raise click.ClickException(f"Invalid --model-info-json value: {exc}") from exc
    if not isinstance(payload, dict):
        raise click.ClickException("--model-info-json must decode to a JSON object.")
    return payload


def _build_model_client_kwargs(
    *,
    model: str,
    api_key: str,
    base_url: Optional[str],
    model_info_json: Optional[str],
) -> Dict[str, Any]:
    client_kwargs: Dict[str, Any] = {
        "model": model,
        "api_key": api_key,
    }
    if base_url:
        client_kwargs["base_url"] = base_url

    explicit_model_info = _parse_model_info_json(model_info_json)
    if explicit_model_info is not None:
        client_kwargs["model_info"] = explicit_model_info
    elif base_url or not _is_likely_openai_model(model):
        client_kwargs["model_info"] = dict(DEFAULT_CUSTOM_MODEL_INFO)
    return client_kwargs


def _source_url_from_example(example: Dict[str, Any]) -> Optional[str]:
    return _canonical_url(example.get("expected_source_url"))


def _is_paired_eval_item(example: Dict[str, Any]) -> bool:
    return bool(example.get("known_site_question") or example.get("unknown_site_question"))


def _expand_paired_eval_item(example: Dict[str, Any]) -> List[Dict[str, Any]]:
    base_id = str(example.get("id") or "example")
    common = {
        "expected_answer": example.get("expected_answer"),
        "expected_keywords": example.get("expected_keywords") or [],
        "expected_entry_id": example.get("expected_entry_id"),
        "expected_website_url": example.get("expected_website_url"),
        "expected_source_url": _source_url_from_example(example),
        "target_domain": example.get("target_domain"),
        "language": example.get("language"),
    }
    expanded: List[Dict[str, Any]] = []
    for scenario_type, question_key in (
        ("known_site", "known_site_question"),
        ("unknown_site", "unknown_site_question"),
    ):
        question = str(example.get(question_key) or "").strip()
        if not question:
            raise click.ClickException(
                f"Paired evaluation item {base_id!r} is missing `{question_key}`."
            )
        record = dict(common)
        record.update(
            {
                "id": f"{base_id}-{scenario_type}",
                "question": question,
                "scenario_type": scenario_type,
            }
        )
        expanded.append(record)
    return expanded


def _normalize_eval_examples(
    records: List[Dict[str, Any]], *, limit: Optional[int]
) -> List[Dict[str, Any]]:
    limited_records = records[:limit] if limit is not None else records
    examples: List[Dict[str, Any]] = []
    for record in limited_records:
        if not isinstance(record, dict):
            raise click.ClickException("Evaluation records must be JSON objects.")
        if _is_paired_eval_item(record):
            examples.extend(_expand_paired_eval_item(record))
        else:
            normalized = dict(record)
            normalized["expected_source_url"] = _source_url_from_example(normalized)
            examples.append(normalized)
    return examples


def _read_dataset(path: str, *, limit: Optional[int] = None) -> List[Dict[str, Any]]:
    if path.endswith(".json"):
        with open(path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
        if isinstance(payload, list):
            return _normalize_eval_examples(payload, limit=limit)
        if isinstance(payload, dict) and isinstance(payload.get("examples"), list):
            return _normalize_eval_examples(payload["examples"], limit=limit)
        raise click.ClickException(
            "JSON evaluation datasets must be either a list of examples or an object with an `examples` list."
        )

    records = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return _normalize_eval_examples(records, limit=limit)


def _write_json(path: str, payload: Any) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def _write_jsonl(path: str, records: List[Dict[str, Any]]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def _read_json_object(path: str) -> Dict[str, Any]:
    if not path or not os.path.isfile(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except Exception:
        return {}
    if isinstance(payload, dict):
        return payload
    return {}


def _write_json_object(path: str, payload: Dict[str, Any]) -> None:
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(tmp_path, path)


def _keyword_recall(answer: Optional[str], keywords: List[str]) -> Optional[float]:
    if not keywords:
        return None
    normalized_answer = _normalize_text(answer)
    matched = 0
    for keyword in keywords:
        if _normalize_text(keyword) in normalized_answer:
            matched += 1
    return matched / len(keywords)


def _compact_trace_text(*values: Optional[str], max_chars: int = 1000) -> str:
    text = " ".join(str(value or "") for value in values)
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rsplit(" ", 1)[0].rstrip() + "..."


def _canonical_url(value: Optional[str]) -> Optional[str]:
    if not value:
        return None
    raw_value = str(value).strip()
    if not raw_value:
        return None
    parsed = urlparse(raw_value)
    if not parsed.scheme or not parsed.netloc:
        return raw_value.rstrip("/") or raw_value
    path = parsed.path or "/"
    if path != "/":
        path = path.rstrip("/")
    return urlunparse(
        (
            parsed.scheme.lower(),
            parsed.netloc.lower(),
            path,
            "",
            parsed.query,
            "",
        )
    )


def _format_web_search_results(query: str, results: List[Dict[str, str]]) -> str:
    if not results:
        return f"No web search results found for query: {query}"
    lines = [f"Web search results for `{query}`:"]
    for index, result in enumerate(results, start=1):
        description = f" - {result['description']}" if result.get("description") else ""
        lines.append(f"{index}. {result['title']}{description} - {result['url']}")
    return "\n".join(lines)


class ToolTracer:
    def __init__(
        self,
        *,
        timeout: int,
        max_redirects: int,
        user_agent: str,
        max_content_bytes: int,
        web_search_results: int,
        sara_results: int,
        brave_api_key: Optional[str],
        brave_search_cache_path: str,
    ) -> None:
        self.timeout = timeout
        self.max_redirects = max_redirects
        self.user_agent = user_agent
        self.max_content_bytes = max_content_bytes
        self.web_search_results = web_search_results
        self.sara_results = sara_results
        self.brave_api_key = brave_api_key
        self.brave_search_cache_path = brave_search_cache_path
        self.tool_calls: List[Dict[str, Any]] = []

    def _record(self, name: str, arguments: Dict[str, Any], result_meta: Dict[str, Any]) -> None:
        self.tool_calls.append(
            {
                "tool": name,
                "arguments": arguments,
                "result_meta": result_meta,
            }
        )

    def _read_brave_cache_entry(self, query: str) -> Optional[Dict[str, Any]]:
        cache_key = _brave_search_cache_key(query, self.web_search_results)
        with _BRAVE_SEARCH_CACHE_LOCK:
            cache = _read_json_object(self.brave_search_cache_path)
            entry = cache.get(cache_key)
        if isinstance(entry, dict):
            return entry
        return None

    def _write_brave_cache_entry(
        self,
        *,
        query: str,
        status_code: Optional[int],
        results: List[Dict[str, str]],
    ) -> None:
        cache_key = _brave_search_cache_key(query, self.web_search_results)
        entry = {
            "provider": "brave",
            "query": _normalize_search_query(query),
            "count": self.web_search_results,
            "cached_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "status_code": status_code,
            "results": results,
        }
        with _BRAVE_SEARCH_CACHE_LOCK:
            cache = _read_json_object(self.brave_search_cache_path)
            cache[cache_key] = entry
            _write_json_object(self.brave_search_cache_path, cache)

    def _record_web_search_result(
        self,
        *,
        query: str,
        status_code: Optional[int],
        results: List[Dict[str, str]],
        cache_hit: bool,
    ) -> None:
        self._record(
            "web_search",
            {"query": query},
            {
                "ok": True,
                "provider": "brave",
                "cache_hit": cache_hit,
                "status_code": status_code,
                "result_urls": [item["url"] for item in results],
                "retrieved_text": _compact_trace_text(
                    " ".join(item["title"] for item in results),
                    " ".join(item.get("description") or "" for item in results),
                    " ".join(item["url"] for item in results),
                ),
            },
        )

    def web_search(self, query: str) -> str:
        query = _normalize_search_query(query)
        cached_entry = self._read_brave_cache_entry(query)
        if cached_entry is not None:
            cached_results = cached_entry.get("results") or []
            results = [
                {
                    "url": str(item.get("url") or ""),
                    "title": str(item.get("title") or ""),
                    "description": str(item.get("description") or ""),
                }
                for item in cached_results
                if isinstance(item, dict) and item.get("url") and item.get("title")
            ]
            self._record_web_search_result(
                query=query,
                status_code=cached_entry.get("status_code"),
                results=results,
                cache_hit=True,
            )
            return _format_web_search_results(query, results)

        if not self.brave_api_key:
            message = "Brave web search is not configured. Set BRAVE_API_KEY in .env."
            self._record("web_search", {"query": query}, {"ok": False, "error": message})
            return message

        params = urlencode({"q": query, "count": self.web_search_results})
        search_url = f"{BRAVE_WEB_SEARCH_URL}?{params}"
        request = Request(
            search_url,
            headers={
                "Accept": "application/json",
                "User-Agent": self.user_agent,
                "X-Subscription-Token": self.brave_api_key,
            },
        )
        try:
            with urlopen(request, timeout=self.timeout) as response:
                status_code = getattr(response, "status", None)
                payload = json.loads(response.read().decode("utf-8", errors="replace"))
        except Exception as exc:
            self._record("web_search", {"query": query}, {"ok": False, "error": str(exc)})
            return f"Web search failed: {exc}"

        results: List[Dict[str, str]] = []
        for item in (payload.get("web") or {}).get("results") or []:
            url = item.get("url")
            title = item.get("title")
            if not url or not title:
                continue
            results.append(
                {
                    "url": str(url),
                    "title": re.sub(r"\s+", " ", str(title)).strip(),
                    "description": re.sub(r"\s+", " ", str(item.get("description") or "")).strip(),
                }
            )
            if len(results) >= self.web_search_results:
                break
        self._write_brave_cache_entry(
            query=query,
            status_code=status_code,
            results=results,
        )
        self._record_web_search_result(
            query=query,
            status_code=status_code,
            results=results,
            cache_hit=False,
        )
        return _format_web_search_results(query, results)

    def fetch_url(self, url: str) -> str:
        fetch_result = _fetch_url(
            url,
            timeout=self.timeout,
            max_redirects=self.max_redirects,
            user_agent=self.user_agent,
            max_content_bytes=self.max_content_bytes,
        )
        if not fetch_result.get("ok"):
            self._record(
                "fetch_url",
                {"url": url},
                {
                    "ok": fetch_result.get("ok"),
                    "final_url": fetch_result.get("final_url"),
                    "redirected_url": fetch_result.get("redirected_url"),
                    "status_code": fetch_result.get("status_code"),
                },
            )
            return json.dumps(
                {
                    "ok": False,
                    "status_code": fetch_result.get("status_code"),
                    "final_url": fetch_result.get("final_url"),
                    "redirected_url": fetch_result.get("redirected_url"),
                },
                ensure_ascii=False,
            )

        html_text = _decode_content(fetch_result["content_bytes"], fetch_result["headers"])
        payload = {
            "ok": True,
            "status_code": fetch_result.get("status_code"),
            "final_url": fetch_result.get("final_url"),
            "redirected_url": fetch_result.get("redirected_url"),
            "title": _extract_title(html_text),
            "description": _extract_meta_description(html_text),
            "main_content": _extract_main_content(html_text),
        }
        self._record(
            "fetch_url",
            {"url": url},
            {
                "ok": fetch_result.get("ok"),
                "final_url": fetch_result.get("final_url"),
                "redirected_url": fetch_result.get("redirected_url"),
                "status_code": fetch_result.get("status_code"),
                "retrieved_text": _compact_trace_text(
                    payload.get("title"),
                    payload.get("description"),
                    payload.get("main_content"),
                ),
            },
        )
        return json.dumps(payload, ensure_ascii=False)

    def search_website(
        self, target_url_template: str, query: str, website_url: Optional[str] = None
    ) -> str:
        resolved_template = _resolve_template_url(target_url_template, website_url)
        test_url = _normalize_fetch_url(_replace_template_variables(resolved_template, query))
        fetch_result = _fetch_url(
            test_url,
            timeout=self.timeout,
            max_redirects=self.max_redirects,
            user_agent=self.user_agent,
            max_content_bytes=self.max_content_bytes,
        )
        payload = {
            "ok": fetch_result.get("ok"),
            "status_code": fetch_result.get("status_code"),
            "test_url": test_url,
            "final_url": fetch_result.get("final_url"),
            "redirected_url": fetch_result.get("redirected_url"),
        }
        if fetch_result.get("ok"):
            html_text = _decode_content(fetch_result["content_bytes"], fetch_result["headers"])
            payload["title"] = _extract_title(html_text)
            payload["description"] = _extract_meta_description(html_text)
            payload["main_content"] = _extract_main_content(html_text)
        self._record(
            "search_website",
            {
                "target_url_template": target_url_template,
                "query": query,
                "website_url": website_url,
            },
            {
                "ok": fetch_result.get("ok"),
                "test_url": test_url,
                "final_url": fetch_result.get("final_url"),
                "redirected_url": fetch_result.get("redirected_url"),
                "status_code": fetch_result.get("status_code"),
                "retrieved_text": _compact_trace_text(
                    payload.get("title"),
                    payload.get("description"),
                    payload.get("main_content"),
                ),
            },
        )
        return json.dumps(payload, ensure_ascii=False)

    def sara_search(self, query: str) -> str:
        results = search_registry(query, self.sara_results)
        annotations: Dict[str, List[Dict[str, Any]]] = {}
        markdown = render_search_results_markdown(query, results, annotations)
        self._record(
            "sara_search",
            {"query": query},
            {
                "result_website_urls": [item.get("website_url") for item in results],
                "retrieved_text": _compact_trace_text(markdown),
            },
        )
        return markdown

    def sara_get(self, entry_id: str) -> str:
        entry = get_entry(entry_id)
        markdown = render_entry_markdown(entry, [])
        self._record(
            "sara_get",
            {"entry_id": entry_id},
            {
                "entry_id": entry_id,
                "website_url": entry.get("website_url"),
                "retrieved_text": _compact_trace_text(markdown),
            },
        )
        return markdown


def _extract_final_answer(run_result: Any) -> str:
    messages = getattr(run_result, "messages", None)
    if messages:
        for message in reversed(messages):
            content = getattr(message, "content", None)
            if isinstance(content, str) and content.strip():
                return content.strip()
            if isinstance(content, list):
                parts = []
                for item in content:
                    if isinstance(item, str):
                        parts.append(item)
                    elif isinstance(item, dict) and "text" in item:
                        parts.append(str(item["text"]))
                joined = "\n".join(part for part in parts if part).strip()
                if joined:
                    return joined
    return str(run_result)


def _read_prompt(name: str) -> str:
    return (PROMPT_DIR / name).read_text(encoding="utf-8").strip()


def _build_task_prompt(example: Dict[str, Any]) -> str:
    template = _read_prompt("task.txt")
    return template.format(question=example.get("question", "").strip())


def _build_system_prompt(arm: str) -> str:
    return _read_prompt(f"system_{arm}.txt")


async def _run_single_agent(
    *,
    arm: str,
    example: Dict[str, Any],
    model: str,
    api_key: str,
    base_url: Optional[str],
    timeout: int,
    max_redirects: int,
    user_agent: str,
    max_content_bytes: int,
    max_tool_iterations: int,
    model_info_json: Optional[str],
    brave_api_key: Optional[str],
    brave_search_cache_path: str,
) -> Dict[str, Any]:
    assistant_cls, model_client_cls = _import_autogen()
    tracer = ToolTracer(
        timeout=timeout,
        max_redirects=max_redirects,
        user_agent=user_agent,
        max_content_bytes=max_content_bytes,
        web_search_results=DEFAULT_EVAL_WEB_SEARCH_RESULTS,
        sara_results=DEFAULT_EVAL_SARA_RESULTS,
        brave_api_key=brave_api_key,
        brave_search_cache_path=brave_search_cache_path,
    )

    tools = []
    if arm == "web_search_agent":
        tools.extend([tracer.web_search, tracer.fetch_url])
    if arm == "sara_agent":
        tools.extend([tracer.sara_search, tracer.sara_get, tracer.search_website, tracer.fetch_url])

    client_kwargs = _build_model_client_kwargs(
        model=model,
        api_key=api_key,
        base_url=base_url,
        model_info_json=model_info_json,
    )
    model_client = model_client_cls(**client_kwargs)
    agent = assistant_cls(
        name=f"{arm}_agent",
        model_client=model_client,
        tools=tools,
        system_message=_build_system_prompt(arm),
        max_tool_iterations=max_tool_iterations,
    )

    started = time.perf_counter()
    try:
        run_result = await agent.run(task=_build_task_prompt(example))
        latency_seconds = time.perf_counter() - started
        answer = _extract_final_answer(run_result)
    finally:
        close_method = getattr(model_client, "close", None)
        if callable(close_method):
            maybe_awaitable = close_method()
            if asyncio.iscoroutine(maybe_awaitable):
                await maybe_awaitable

    result = {
        "answer": answer,
        "latency_seconds": round(latency_seconds, 3),
    }
    if arm != "plain_llm":
        result["tool_calls"] = tracer.tool_calls
    return result


async def _evaluate_single_example(
    *,
    example: Dict[str, Any],
    index: int,
    total: int,
    model: str,
    api_key: str,
    base_url: Optional[str],
    timeout: int,
    max_redirects: int,
    user_agent: str,
    max_content_bytes: int,
    max_tool_iterations: int,
    model_info_json: Optional[str],
    brave_api_key: Optional[str],
    brave_search_cache_path: str,
) -> Dict[str, Any]:
    example_id = example.get("id") or f"example-{index}"
    click.echo(f"Evaluating {example_id} ({index}/{total})")

    plain_llm_run, web_search_run, sara_run = await asyncio.gather(
        _run_single_agent(
            arm="plain_llm",
            example=example,
            model=model,
            api_key=api_key,
            base_url=base_url,
            timeout=timeout,
            max_redirects=max_redirects,
            user_agent=user_agent,
            max_content_bytes=max_content_bytes,
            max_tool_iterations=max_tool_iterations,
            model_info_json=model_info_json,
            brave_api_key=brave_api_key,
            brave_search_cache_path=brave_search_cache_path,
        ),
        _run_single_agent(
            arm="web_search_agent",
            example=example,
            model=model,
            api_key=api_key,
            base_url=base_url,
            timeout=timeout,
            max_redirects=max_redirects,
            user_agent=user_agent,
            max_content_bytes=max_content_bytes,
            max_tool_iterations=max_tool_iterations,
            model_info_json=model_info_json,
            brave_api_key=brave_api_key,
            brave_search_cache_path=brave_search_cache_path,
        ),
        _run_single_agent(
            arm="sara_agent",
            example=example,
            model=model,
            api_key=api_key,
            base_url=base_url,
            timeout=timeout,
            max_redirects=max_redirects,
            user_agent=user_agent,
            max_content_bytes=max_content_bytes,
            max_tool_iterations=max_tool_iterations,
            model_info_json=model_info_json,
            brave_api_key=brave_api_key,
            brave_search_cache_path=brave_search_cache_path,
        ),
    )

    plain_llm_run["scores"] = _score_run(example, plain_llm_run, arm="plain_llm")
    web_search_run["scores"] = _score_run(example, web_search_run, arm="web_search_agent")
    sara_run["scores"] = _score_run(example, sara_run, arm="sara_agent")
    expected_website_url = _canonical_url(example.get("expected_website_url"))
    return {
        "id": example_id,
        "scenario_type": example.get("scenario_type"),
        "question": example.get("question"),
        "gold": {
            "expected_answer": example.get("expected_answer"),
            "expected_keywords": example.get("expected_keywords") or [],
            "expected_entry_id": example.get("expected_entry_id"),
            "expected_website_url": expected_website_url,
            "expected_source_url": example.get("expected_source_url"),
        },
        "plain_llm": plain_llm_run,
        "web_search_agent": web_search_run,
        "sara_agent": sara_run,
    }


async def _evaluate_examples(
    *,
    examples: List[Dict[str, Any]],
    model: str,
    api_key: str,
    base_url: Optional[str],
    timeout: int,
    max_redirects: int,
    user_agent: str,
    max_content_bytes: int,
    max_tool_iterations: int,
    model_info_json: Optional[str],
    parallel_examples: int,
    brave_api_key: Optional[str],
    brave_search_cache_path: str,
) -> List[Dict[str, Any]]:
    total = len(examples)
    semaphore = asyncio.Semaphore(parallel_examples)
    ordered_results: List[Optional[Dict[str, Any]]] = [None] * total

    async def _worker(zero_based_index: int, example: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        async with semaphore:
            result = await _evaluate_single_example(
                example=example,
                index=zero_based_index + 1,
                total=total,
                model=model,
                api_key=api_key,
                base_url=base_url,
                timeout=timeout,
                max_redirects=max_redirects,
                user_agent=user_agent,
                max_content_bytes=max_content_bytes,
                max_tool_iterations=max_tool_iterations,
                model_info_json=model_info_json,
                brave_api_key=brave_api_key,
                brave_search_cache_path=brave_search_cache_path,
            )
            return zero_based_index, result

    tasks = [asyncio.create_task(_worker(index, example)) for index, example in enumerate(examples)]
    for task in asyncio.as_completed(tasks):
        index, result = await task
        ordered_results[index] = result

    return [result for result in ordered_results if result is not None]


def _score_run(example: Dict[str, Any], run: Dict[str, Any], *, arm: str) -> Dict[str, Any]:
    answer = run.get("answer")
    tool_calls = run.get("tool_calls") or []
    expected_keywords = example.get("expected_keywords") or []

    sara_search_call_count = 0
    sara_get_call_count = 0
    search_website_call_count = 0
    search_website_success_count = 0
    for call in tool_calls:
        meta = call.get("result_meta") or {}
        if call.get("tool") == "sara_search":
            sara_search_call_count += 1
        elif call.get("tool") == "sara_get":
            sara_get_call_count += 1
        elif call.get("tool") == "search_website":
            search_website_call_count += 1
            if meta.get("ok"):
                search_website_success_count += 1

    keyword_recall = _keyword_recall(answer, expected_keywords)

    scores = {
        "keyword_recall": keyword_recall,
    }
    if arm != "plain_llm":
        scores["tool_call_count"] = len(tool_calls)
    if arm == "sara_agent":
        scores.update(
            {
                "sara_search_call_count": sara_search_call_count,
                "sara_get_call_count": sara_get_call_count,
                "sara_registry_call_count": sara_search_call_count + sara_get_call_count,
                "used_sara_registry": bool(sara_search_call_count or sara_get_call_count),
                "used_sara_search": bool(sara_search_call_count),
                "used_sara_get": bool(sara_get_call_count),
                "search_website_call_count": search_website_call_count,
                "search_website_success_count": search_website_success_count,
            }
        )
    return scores


def _aggregate_summary(results: List[Dict[str, Any]], arm: str) -> Dict[str, Any]:
    runs = [item[arm] for item in results]
    count = len(runs)
    if count == 0:
        return {"avg_latency_seconds": None}

    def _mean(values: List[float]) -> Optional[float]:
        filtered = [value for value in values if value is not None]
        if not filtered:
            return None
        return sum(filtered) / len(filtered)

    summary = {
        "avg_keyword_recall": _mean([run["scores"]["keyword_recall"] for run in runs]),
    }
    if arm != "plain_llm":
        summary.update(
            {
                "avg_tool_call_count": _mean(
                    [float(run["scores"]["tool_call_count"]) for run in runs]
                ),
            }
        )
    if arm == "sara_agent":
        summary.update(
            {
                "sara_registry_usage_rate": _mean(
                    [1.0 if run["scores"]["used_sara_registry"] else 0.0 for run in runs]
                ),
                "sara_search_usage_rate": _mean(
                    [1.0 if run["scores"]["used_sara_search"] else 0.0 for run in runs]
                ),
                "sara_get_usage_rate": _mean(
                    [1.0 if run["scores"]["used_sara_get"] else 0.0 for run in runs]
                ),
                "avg_sara_registry_call_count": _mean(
                    [float(run["scores"]["sara_registry_call_count"]) for run in runs]
                ),
                "avg_sara_search_call_count": _mean(
                    [float(run["scores"]["sara_search_call_count"]) for run in runs]
                ),
                "avg_sara_get_call_count": _mean(
                    [float(run["scores"]["sara_get_call_count"]) for run in runs]
                ),
                "search_website_usage_rate": _mean(
                    [1.0 if run["scores"]["search_website_call_count"] > 0 else 0.0 for run in runs]
                ),
                "avg_search_website_call_count": _mean(
                    [float(run["scores"]["search_website_call_count"]) for run in runs]
                ),
                "search_website_success_rate": _mean(
                    [
                        (
                            run["scores"]["search_website_success_count"]
                            / run["scores"]["search_website_call_count"]
                        )
                        for run in runs
                        if run["scores"]["search_website_call_count"] > 0
                    ]
                ),
            }
        )
    summary["avg_latency_seconds"] = _mean([run["latency_seconds"] for run in runs])
    return summary


@click.command(name="evaluate")
@click.argument("dataset_path", type=str, required=False, default=DEFAULT_EVAL_DATASET)
@click.option("--output-dir", type=str, default=DEFAULT_EVAL_OUTPUT_DIR, show_default=True)
@click.option("--model", type=str, default=DEFAULT_EVAL_MODEL, show_default=True)
@click.option("--api-key", type=str, default=None)
@click.option("--base-url", type=str, default=None)
@click.option("--timeout", type=int, default=DEFAULT_EVAL_TIMEOUT, show_default=True)
@click.option("--max-redirects", type=int, default=DEFAULT_EVAL_MAX_REDIRECTS, show_default=True)
@click.option("--user-agent", type=str, default=DEFAULT_EVAL_USER_AGENT, show_default=True)
@click.option(
    "--max-content-bytes", type=int, default=DEFAULT_EVAL_MAX_CONTENT_BYTES, show_default=True
)
@click.option(
    "--max-tool-iterations", type=int, default=DEFAULT_EVAL_MAX_TOOL_ITERATIONS, show_default=True
)
@click.option(
    "--parallel-examples", type=int, default=DEFAULT_EVAL_PARALLEL_EXAMPLES, show_default=True
)
@click.option("--model-info-json", type=str, default=None)
@click.option("--limit", type=int, default=None)
def evaluate(
    dataset_path: str,
    output_dir: str,
    model: str,
    api_key: Optional[str],
    base_url: Optional[str],
    timeout: int,
    max_redirects: int,
    user_agent: str,
    max_content_bytes: int,
    max_tool_iterations: int,
    parallel_examples: int,
    model_info_json: Optional[str],
    limit: Optional[int],
) -> None:
    """
    Run an A/B/C evaluation of plain LLM, web-search-agent, and SARA-agent arms.
    """
    load_env_file()
    if api_key is None:
        api_key = os.getenv("API_KEY") or os.getenv("OPENAI_API_KEY")
    if base_url is None:
        base_url = os.getenv("BASE_URL") or os.getenv("OPENAI_BASE_URL")
    brave_api_key = os.getenv("BRAVE_API_KEY") or os.getenv("BRAVE_SEARCH_API_KEY")
    brave_search_cache_path = (
        os.getenv("BRAVE_SEARCH_CACHE_PATH") or DEFAULT_BRAVE_SEARCH_CACHE_PATH
    )
    if not api_key:
        raise click.ClickException("No API key provided. Set API_KEY in .env or pass --api-key.")
    if not os.path.isfile(dataset_path):
        raise click.ClickException(f"Evaluation dataset not found: {dataset_path}")
    if parallel_examples <= 0:
        raise click.ClickException("--parallel-examples must be at least 1.")

    examples = _read_dataset(dataset_path, limit=limit)
    if not examples:
        raise click.ClickException("Evaluation dataset is empty.")

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    click.echo(
        "Running evaluation with concurrent arms per example"
        + (
            f" and up to {parallel_examples} example(s) in parallel."
            if parallel_examples > 1
            else "."
        )
    )
    results = asyncio.run(
        _evaluate_examples(
            examples=examples,
            model=model,
            api_key=api_key,
            base_url=base_url,
            timeout=timeout,
            max_redirects=max_redirects,
            user_agent=user_agent,
            max_content_bytes=max_content_bytes,
            max_tool_iterations=max_tool_iterations,
            model_info_json=model_info_json,
            parallel_examples=parallel_examples,
            brave_api_key=brave_api_key,
            brave_search_cache_path=brave_search_cache_path,
        )
    )

    summary = {
        "dataset_path": dataset_path,
        "model": model,
        "base_url": base_url,
        "brave_search_cache_path": brave_search_cache_path,
        "examples": len(results),
        "plain_llm": _aggregate_summary(results, "plain_llm"),
        "web_search_agent": _aggregate_summary(results, "web_search_agent"),
        "sara_agent": _aggregate_summary(results, "sara_agent"),
    }

    os.makedirs(output_dir, exist_ok=True)
    json_path = os.path.join(output_dir, f"evaluate_{timestamp}.json")
    jsonl_path = os.path.join(output_dir, f"evaluate_{timestamp}.jsonl")
    _write_json(json_path, {"summary": summary, "results": results})
    _write_jsonl(jsonl_path, results)

    click.echo(json.dumps(summary, ensure_ascii=False, indent=2))
    click.echo(f"Detailed results written to {json_path}")
    click.echo(f"Per-example JSONL written to {jsonl_path}")
