import json
import os
import re
import threading
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from html import unescape
from http.client import IncompleteRead, InvalidURL
from typing import Any, Dict, List, Optional, Tuple
from urllib.error import HTTPError, URLError
from urllib.parse import quote, quote_plus, urljoin, urlsplit, urlunsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

import click
from resiliparse.extract.html2text import extract_plain_text
from resiliparse.parse.html import HTMLTree
from tqdm import tqdm

from wsa.config import DATASETS_FOLDER

DEFAULT_FETCHER_THREADS = 96
DEFAULT_PARSER_THREADS = 12
DEFAULT_TIMEOUT = 20
DEFAULT_MAX_REDIRECTS = 5
DEFAULT_TEST_QUERY = "websearchactions"
DEFAULT_USER_AGENT = "WebSearchActionsBot/0.1 (+https://github.com/michaeldinzinger)"
DEFAULT_MAX_CONTENT_BYTES = 2_000_000
FETCH_QUEUE_FACTOR = 2
_THREAD_LOCAL = threading.local()


class NoRedirectHandler(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _normalize_whitespace(text: Optional[str]) -> Optional[str]:
    if text is None:
        return None
    text = re.sub(r"\s+", " ", text).strip()
    return text or None


# The regexes below must stay linear in the page size: ``re`` holds the GIL, so one slow
# match on a 2 MB page stalls every fetch thread (fetch throughput test).
# Every repeat is bounded or cannot cross a tag boundary.
_TITLE_RE = re.compile(r"<title\b[^>]{0,2000}>(.{0,20000}?)</title>", re.IGNORECASE | re.DOTALL)
_META_TAG_RE = re.compile(r"<meta\b([^>]{0,20000})>", re.IGNORECASE)
_ATTR_RE = re.compile(
    r"""([a-zA-Z_:][-a-zA-Z0-9_:.]*)\s*=\s*(?:"([^"]*)"|'([^']*)')""", re.IGNORECASE
)


def _extract_title(html_text: str) -> Optional[str]:
    match = _TITLE_RE.search(html_text)
    if not match:
        return None
    title = re.sub(r"<[^>]+>", " ", match.group(1))
    return _normalize_whitespace(unescape(title))


def _extract_meta_description(html_text: str) -> Optional[str]:
    """``content`` of the first ``<meta name="description" content="...">`` tag.

    Scans tag by tag (linear time). Attribute values must be quoted, as before.
    """
    for tag in _META_TAG_RE.finditer(html_text):
        attrs = {}
        for name, double, single in _ATTR_RE.findall(tag.group(1)):
            attrs.setdefault(name.lower(), double or single)
        if attrs.get("name", "").lower() == "description" and "content" in attrs:
            return _normalize_whitespace(unescape(attrs["content"]))
    return None


def _extract_main_content(html_text: str) -> Optional[str]:
    try:
        tree = HTMLTree.parse(html_text)
        text = extract_plain_text(
            tree,
            main_content=True,
            alt_texts=False,
            preserve_formatting=False,
            noscript=True,
        )
        return _normalize_whitespace(text)
    except Exception:
        return None


def _replace_template_variables(url_template: str, query: str) -> str:
    encoded_query = quote_plus(query)
    return re.sub(r"\{[^{}]+\}", encoded_query, url_template)


def _resolve_template_url(target_url_template: str, website_url: Optional[str]) -> str:
    if re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", target_url_template):
        return target_url_template
    if website_url:
        return urljoin(website_url, target_url_template)
    return target_url_template


def _normalize_fetch_url(url: str) -> str:
    parts = urlsplit(url)
    path = quote(parts.path, safe="/%:@")
    query = quote(parts.query, safe="=&%:@/?+")
    fragment = quote(parts.fragment, safe="%:@/?+")
    return urlunsplit((parts.scheme, parts.netloc, path, query, fragment))


def _fetch_url(
    url: str,
    *,
    timeout: int,
    max_redirects: int,
    user_agent: str,
    max_content_bytes: int,
) -> Dict[str, Any]:
    opener = getattr(_THREAD_LOCAL, "opener", None)
    if opener is None:
        opener = build_opener(NoRedirectHandler())
        _THREAD_LOCAL.opener = opener
    current_url = url
    redirects = 0

    while True:
        try:
            request = Request(
                current_url,
                headers={
                    "User-Agent": user_agent,
                    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
                    "Connection": "close",
                },
            )
            with opener.open(request, timeout=timeout) as response:
                raw_chunks = []
                bytes_read = 0
                chunk_size = 65536

                while bytes_read < max_content_bytes:
                    try:
                        chunk = response.read(min(chunk_size, max_content_bytes - bytes_read))
                    except IncompleteRead as exc:
                        chunk = exc.partial

                    if not chunk:
                        break

                    raw_chunks.append(chunk)
                    bytes_read += len(chunk)

                raw_bytes = b"".join(raw_chunks)
                final_url = response.geturl()
                return {
                    "ok": response.getcode() == 200,
                    "status_code": response.getcode(),
                    "final_url": final_url,
                    "redirected_url": final_url if final_url != url else None,
                    "headers": dict(response.headers.items()),
                    "content_bytes": raw_bytes,
                }
        except HTTPError as exc:
            if exc.code in {301, 302, 303, 307, 308}:
                location = exc.headers.get("Location")
                if not location or redirects >= max_redirects:
                    return {
                        "ok": False,
                        "status_code": exc.code,
                        "final_url": current_url,
                        "redirected_url": current_url if current_url != url else None,
                        "headers": dict(exc.headers.items()),
                        "content_bytes": b"",
                    }
                current_url = urljoin(current_url, location)
                redirects += 1
                continue

            return {
                "ok": False,
                "status_code": exc.code,
                "final_url": current_url,
                "redirected_url": current_url if current_url != url else None,
                "headers": dict(exc.headers.items()),
                "content_bytes": b"",
            }
        except (InvalidURL, ValueError, URLError, TimeoutError, OSError):
            return {
                "ok": False,
                "status_code": None,
                "final_url": current_url,
                "redirected_url": current_url if current_url != url else None,
                "headers": {},
                "content_bytes": b"",
            }


def _decode_content(content_bytes: bytes, headers: Dict[str, str]) -> str:
    content_type = headers.get("Content-Type", "")
    charset_match = re.search(r"charset=([^\s;]+)", content_type, flags=re.IGNORECASE)
    encoding = charset_match.group(1).strip("\"'") if charset_match else "utf-8"
    try:
        return content_bytes.decode(encoding, errors="replace")
    except LookupError:
        return content_bytes.decode("utf-8", errors="replace")


def _fetch_record(
    index: int,
    record: Dict[str, Any],
    *,
    timeout: int,
    max_redirects: int,
    user_agent: str,
    test_query: str,
    max_content_bytes: int,
) -> Dict[str, Any]:
    website_url = record.get("website_url")
    target_url_template = record.get("target_url_template")

    website_fetch = None
    if website_url:
        website_fetch = _fetch_url(
            website_url,
            timeout=timeout,
            max_redirects=max_redirects,
            user_agent=user_agent,
            max_content_bytes=max_content_bytes,
        )

    template_test_url = None
    template_fetch = None
    if target_url_template:
        resolved_target_url_template = _resolve_template_url(target_url_template, website_url)
        template_test_url = _normalize_fetch_url(
            _replace_template_variables(resolved_target_url_template, test_query)
        )
        template_fetch = _fetch_url(
            template_test_url,
            timeout=timeout,
            max_redirects=max_redirects,
            user_agent=user_agent,
            max_content_bytes=max_content_bytes,
        )

    return {
        "index": index,
        "record": record,
        "website_fetch": website_fetch,
        "template_test_url": template_test_url,
        "template_fetch": template_fetch,
        "test_query": test_query,
    }


def _parse_record(fetch_result: Dict[str, Any]) -> Optional[Tuple[int, Dict[str, Any]]]:
    record = dict(fetch_result["record"])
    website_fetch = fetch_result["website_fetch"]

    if not website_fetch or not website_fetch.get("ok"):
        return None

    html_text = _decode_content(website_fetch["content_bytes"], website_fetch["headers"])
    record["website_url_redirected"] = website_fetch["redirected_url"]
    record["website_title"] = _extract_title(html_text)
    record["website_description"] = _extract_meta_description(html_text)
    record["website_main_content"] = _extract_main_content(html_text)

    template_fetch = fetch_result["template_fetch"]
    record["url_template_test_query"] = fetch_result["test_query"]
    record["url_template_test_url"] = fetch_result["template_test_url"]
    record["url_template_fetch_ok"] = template_fetch.get("ok") if template_fetch else None
    record["url_template_test_url_redirected"] = (
        template_fetch.get("redirected_url") if template_fetch else None
    )

    return fetch_result["index"], record


def _fetch_records(
    records: List[Dict[str, Any]],
    *,
    fetcher_threads: int,
    parser_threads: int,
    timeout: int,
    max_redirects: int,
    user_agent: str,
    test_query: str,
    max_content_bytes: int,
) -> List[Dict[str, Any]]:
    fetched_records: List[Optional[Dict[str, Any]]] = [None] * len(records)

    with (
        ThreadPoolExecutor(max_workers=fetcher_threads) as fetch_pool,
        ThreadPoolExecutor(max_workers=parser_threads) as parse_pool,
    ):
        fetch_futures = {}
        parse_futures = set()
        next_index = 0
        max_inflight_fetches = max(fetcher_threads * FETCH_QUEUE_FACTOR, 1)

        with tqdm(total=len(records), mininterval=5) as pbar:
            while next_index < len(records) or fetch_futures or parse_futures:
                while next_index < len(records) and len(fetch_futures) < max_inflight_fetches:
                    future = fetch_pool.submit(
                        _fetch_record,
                        next_index,
                        records[next_index],
                        timeout=timeout,
                        max_redirects=max_redirects,
                        user_agent=user_agent,
                        test_query=test_query,
                        max_content_bytes=max_content_bytes,
                    )
                    fetch_futures[future] = next_index
                    next_index += 1

                done_fetch, _ = (
                    wait(fetch_futures, timeout=0.1, return_when=FIRST_COMPLETED)
                    if fetch_futures
                    else (set(), set())
                )
                for future in done_fetch:
                    del fetch_futures[future]
                    try:
                        fetch_result = future.result()
                    except Exception:
                        pbar.update(1)
                        continue
                    parse_futures.add(parse_pool.submit(_parse_record, fetch_result))

                done_parse, _ = (
                    wait(parse_futures, timeout=0.1, return_when=FIRST_COMPLETED)
                    if parse_futures
                    else (set(), set())
                )
                for future in done_parse:
                    parse_futures.remove(future)
                    try:
                        parsed_result = future.result()
                    except Exception:
                        pbar.update(1)
                        continue
                    if parsed_result is not None:
                        index, record = parsed_result
                        fetched_records[index] = record
                    pbar.update(1)

    return [record for record in fetched_records if record is not None]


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
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


@click.command(name="fetch")
@click.argument("prefix", type=str)
@click.option("--fetcher-threads", type=int, default=DEFAULT_FETCHER_THREADS, show_default=True)
@click.option("--parser-threads", type=int, default=DEFAULT_PARSER_THREADS, show_default=True)
@click.option("--timeout", type=int, default=DEFAULT_TIMEOUT, show_default=True)
@click.option("--max-redirects", type=int, default=DEFAULT_MAX_REDIRECTS, show_default=True)
@click.option("--test-query", type=str, default=DEFAULT_TEST_QUERY, show_default=True)
@click.option("--user-agent", type=str, default=DEFAULT_USER_AGENT, show_default=True)
@click.option("--max-content-bytes", type=int, default=DEFAULT_MAX_CONTENT_BYTES, show_default=True)
@click.option("--overwrite", is_flag=True, default=False)
def fetch(
    prefix: str,
    fetcher_threads: int,
    parser_threads: int,
    timeout: int,
    max_redirects: int,
    test_query: str,
    user_agent: str,
    max_content_bytes: int,
    overwrite: bool,
) -> None:
    """
    Fetch and enrich extracted SearchAction result files.
    """
    results_root = os.path.join(DATASETS_FOLDER, prefix, "results")
    if not os.path.isdir(results_root):
        raise click.ClickException(f"Results directory not found: {results_root}")

    result_files: List[str] = []
    for root, _, files in os.walk(results_root):
        for filename in files:
            if filename == "search_actions.jsonl":
                # if root < "datasets/part/results/part_2000":
                #     click.echo(f"Skipping file in subdirectory: {os.path.join(root, filename)}")
                #     continue
                result_files.append(os.path.join(root, filename))

    click.echo(f"Found {len(result_files)} result files to fetch")
    if not result_files:
        return

    processed_files = 0
    skipped_files = 0
    for input_path in sorted(result_files):
        rel_path = os.path.relpath(input_path, results_root)
        output_path = os.path.join(DATASETS_FOLDER, prefix, "fetched", rel_path)
        if os.path.isfile(output_path) and not overwrite:
            skipped_files += 1
            click.echo(f"Skipping already fetched file: {output_path}")
            continue

        click.echo(f"Fetching file: {input_path}")
        records = _read_jsonl(input_path)
        fetched_records = _fetch_records(
            records,
            fetcher_threads=fetcher_threads,
            parser_threads=parser_threads,
            timeout=timeout,
            max_redirects=max_redirects,
            user_agent=user_agent,
            test_query=test_query,
            max_content_bytes=max_content_bytes,
        )
        _write_jsonl(output_path, fetched_records)
        processed_files += 1
        click.echo(f"Wrote {len(fetched_records)} fetched records to {output_path}")

    click.echo(
        f"Done. Processed {processed_files} file(s), skipped {skipped_files} existing file(s)."
    )
