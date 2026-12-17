"""Named OpenAI-compatible LLM endpoints. Keys come from the environment (.env), never from code."""

from __future__ import annotations

import os
from typing import Dict, Mapping, Optional, Tuple

# name -> (base URL, env var with the API key). `<NAME>_BASE_URL` in the environment overrides the
# base URL (e.g. INNKUBE_BASE_URL); an endpoint with an empty base URL needs it.
ENDPOINTS: Dict[str, Tuple[str, str]] = {
    "innkube": ("", "INNKUBE_API_KEY"),
    "fau": ("https://hub.nhr.fau.de/api/llmgw/v1", "FAU_API_KEY"),
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
}
DEFAULT_ENDPOINT = "innkube"


def resolve_endpoint(
    name: Optional[str],
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    environ: Optional[Mapping[str, str]] = None,
) -> Tuple[Optional[str], Optional[str]]:
    """Return (api_key, base_url). Explicit values win; then the named endpoint; then the legacy
    API_KEY/BASE_URL (or OPENAI_*) variables when no endpoint name is given."""
    env = os.environ if environ is None else environ
    if name:
        if name not in ENDPOINTS:
            raise ValueError(f"unknown endpoint {name!r}; known: {', '.join(ENDPOINTS)}")
        url, key_var = ENDPOINTS[name]
        url = base_url or env.get(f"{name.upper()}_BASE_URL") or url
        if not url:
            raise ValueError(f"endpoint {name!r} has no base URL; set {name.upper()}_BASE_URL")
        return api_key or env.get(key_var), url
    return (
        api_key or env.get("API_KEY") or env.get("OPENAI_API_KEY"),
        base_url or env.get("BASE_URL") or env.get("OPENAI_BASE_URL"),
    )
