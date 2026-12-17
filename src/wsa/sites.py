"""Site keys for the record unit: (registrable domain, normalized URL template).

Pure helpers used by ``wsa dedup`` (and tests). No network access: the public-suffix list
comes from the snapshot bundled with ``tldextract``.

Template normalization rules (documented in README.md, keep both in sync):

1. Strip surrounding whitespace. Empty templates are invalid.
2. Decode percent-encoded braces only: ``%7B`` -> ``{`` and ``%7D`` -> ``}`` (any case).
3. Resolve a scheme-less (relative or protocol-relative) template against ``website_url``
   with ``urljoin``. Without a usable ``website_url`` the template is invalid.
4. The scheme is lowercased and must be ``http`` or ``https``. ``http`` and ``https``
   stay distinct.
5. The host is lowercased, a trailing dot is removed, and exactly one leading ``www.`` is
   removed. Userinfo is dropped. A port is kept unless it is the default port of the scheme.
6. Path, query and fragment are kept verbatim (case, parameter order, encoding), except
   that every placeholder ``{...}`` is replaced by ``{q}``. An empty path becomes ``/``.

The registrable domain is computed from the normalized host with the public-suffix list,
including its private section (``foo.blogspot.com`` is its own registrable domain).
IP addresses and hosts without a public suffix use the host itself.
"""

from __future__ import annotations

import hashlib
import re
from functools import lru_cache
from typing import NamedTuple, Optional
from urllib.parse import urljoin, urlsplit

PLACEHOLDER_RE = re.compile(r"\{[^{}]*\}")
UNIFIED_PLACEHOLDER = "{q}"
_ENCODED_OPEN_RE = re.compile(r"%7b", flags=re.IGNORECASE)
_ENCODED_CLOSE_RE = re.compile(r"%7d", flags=re.IGNORECASE)
_SCHEME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*:")
_DEFAULT_PORTS = {"http": 80, "https": 443}

_EXTRACTOR = None


class NormalizedTemplate(NamedTuple):
    template: str  # normalized template
    scheme: str
    host: str  # normalized host (no www., no port)
    raw_host: str  # lowercased host as written (may keep www.)


def _extractor():
    global _EXTRACTOR
    if _EXTRACTOR is None:
        import tldextract

        # suffix_list_urls=() and cache_dir=None: use the bundled PSL snapshot, never the network.
        _EXTRACTOR = tldextract.TLDExtract(
            suffix_list_urls=(), cache_dir=None, include_psl_private_domains=True
        )
    return _EXTRACTOR


@lru_cache(maxsize=500_000)
def registrable_domain(host: Optional[str]) -> Optional[str]:
    """Registrable domain (eTLD+1) of ``host`` per the bundled public-suffix list."""
    if not host:
        return None
    host = host.strip().lower().rstrip(".")
    if host.startswith("[") or re.fullmatch(r"[0-9.]+", host):
        return host  # IP literal
    if ":" in host:
        host = host.split(":", 1)[0]
    result = _extractor()(host)
    domain = getattr(result, "top_domain_under_public_suffix", None)
    if domain is None:  # older tldextract
        domain = result.registered_domain
    return domain or host or None


def normalize_template(
    template: Optional[str], website_url: Optional[str] = None
) -> Optional[NormalizedTemplate]:
    """Normalize a SearchAction URL template; return None when it is not usable."""
    if not template or not isinstance(template, str):
        return None
    text = template.strip()
    if not text:
        return None
    text = _ENCODED_CLOSE_RE.sub("}", _ENCODED_OPEN_RE.sub("{", text))

    if not _SCHEME_RE.match(text) or text.startswith("//"):
        if not website_url or not isinstance(website_url, str):
            return None
        try:
            text = urljoin(website_url.strip(), text)
        except ValueError:
            return None

    try:
        parts = urlsplit(text)
        port = parts.port
    except ValueError:
        return None
    scheme = parts.scheme.lower()
    if scheme not in _DEFAULT_PORTS:
        return None
    raw_host = (parts.hostname or "").rstrip(".")
    if not raw_host:
        return None
    host = raw_host[4:] if raw_host.startswith("www.") else raw_host
    if not host:
        return None

    netloc = host
    if ":" in host and not host.startswith("["):  # bare IPv6 from hostname
        netloc = f"[{host}]"
    if port is not None and port != _DEFAULT_PORTS[scheme]:
        netloc = f"{netloc}:{port}"

    path = PLACEHOLDER_RE.sub(UNIFIED_PLACEHOLDER, parts.path) or "/"
    normalized = f"{scheme}://{netloc}{path}"
    if parts.query:
        normalized += "?" + PLACEHOLDER_RE.sub(UNIFIED_PLACEHOLDER, parts.query)
    if parts.fragment:
        normalized += "#" + PLACEHOLDER_RE.sub(UNIFIED_PLACEHOLDER, parts.fragment)
    return NormalizedTemplate(normalized, scheme, host, raw_host)


def site_id(domain: str, normalized_template: str) -> str:
    """Stable id of a site key: md5 hex of ``domain + "\\n" + normalized_template``."""
    return hashlib.md5(f"{domain}\n{normalized_template}".encode()).hexdigest()


def shard_of(domain: str, num_shards: int) -> int:
    """Stable shard number for a registrable domain (all sites of a domain share a shard)."""
    digest = hashlib.md5(domain.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") % num_shards
