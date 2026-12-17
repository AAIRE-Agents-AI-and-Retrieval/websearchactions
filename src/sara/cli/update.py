import os
import tarfile
from urllib.error import HTTPError, URLError
from urllib.parse import urljoin
from urllib.request import Request, urlopen

import click

from sara.common import (
    get_registry_dir,
    get_source_url,
    is_logged_in,
    prompt_login,
)
from sara.sync import sync_feedback

DEFAULT_TIMEOUT = 30
DEFAULT_USER_AGENT = "WebSearchActionsBot/0.1 (+https://github.com/michaeldinzinger)"


def _download_bytes(url: str, timeout: int, user_agent: str) -> bytes:
    request = Request(url, headers={"User-Agent": user_agent})
    with urlopen(request, timeout=timeout) as response:
        return response.read()


@click.command(name="update")
@click.option("--full/--compact", default=False, show_default=True)
@click.option("--timeout", type=int, default=DEFAULT_TIMEOUT, show_default=True)
@click.option("--user-agent", type=str, default=DEFAULT_USER_AGENT, show_default=True)
def update(
    full: bool,
    timeout: int,
    user_agent: str,
) -> None:
    """
    Update a local SARA registry from a remote compact registry or full bundle,
    and sync local annotations and votes with the centralized feedback service.
    """
    if not is_logged_in():
        click.echo("No saved SARA login found. Starting interactive login before update.")
        prompt_login()

    resolved_source_url = get_source_url()
    registry_dir = get_registry_dir()
    os.makedirs(registry_dir, exist_ok=True)

    if full:
        bundle_url = urljoin(resolved_source_url, "bundle.tar.gz")
        bundle_bytes = _download_bytes(bundle_url, timeout, user_agent)
        bundle_path = os.path.join(registry_dir, "bundle.tar.gz")
        with open(bundle_path, "wb") as handle:
            handle.write(bundle_bytes)
        with tarfile.open(bundle_path, "r:gz") as archive:
            archive.extractall(path=registry_dir)
        click.echo(
            f"Downloaded and extracted full SARA bundle from {bundle_url} into {registry_dir}"
        )
    else:
        registry_url = urljoin(resolved_source_url, "registry.json")
        registry_bytes = _download_bytes(registry_url, timeout, user_agent)
        with open(os.path.join(registry_dir, "registry.json"), "wb") as handle:
            handle.write(registry_bytes)

        search_index_url = urljoin(resolved_source_url, "search-index.json")
        try:
            search_index_bytes = _download_bytes(search_index_url, timeout, user_agent)
        except Exception:
            search_index_bytes = None
        if search_index_bytes is not None:
            with open(os.path.join(registry_dir, "search-index.json"), "wb") as handle:
                handle.write(search_index_bytes)

        click.echo(f"Updated compact SARA registry from {resolved_source_url} into {registry_dir}")

    try:
        feedback_status = sync_feedback(timeout=timeout, user_agent=user_agent)
    except (HTTPError, URLError, OSError, ValueError) as exc:
        click.echo(f"SARA feedback sync failed: {exc}")
        return

    if not feedback_status.get("enabled"):
        click.echo(feedback_status.get("reason"))
        return

    click.echo(
        "SARA feedback sync completed: "
        f"uploaded={feedback_status['uploaded']}, "
        f"accepted={feedback_status['accepted']}, "
        f"rejected={feedback_status['rejected']}, "
        f"remote_events={feedback_status['remote_events']}, "
        f"remote_added={feedback_status['remote_added']}"
    )
