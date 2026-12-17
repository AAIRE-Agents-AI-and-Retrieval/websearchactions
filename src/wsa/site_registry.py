"""Site registry for agents: load the released core and rank its sites for an information need.

Data
    Two files of the public Hugging Face release (``aaire/websearchactions``):
    ``registry/core_sites.parquet`` (URL templates) and ``benchmark/site_documents.parquet``
    (the site text the benchmark selectors index). Every core site passed robots.txt, the
    homepage fetch and one test query on its template, and carries an LLM annotation.
    Without a local path the two files are downloaded once with ``huggingface_hub`` and kept
    in its cache (``~/.cache/huggingface``). A local path is a folder with the same layout,
    for example the output of ``huggingface-cli download ... --local-dir``.

Selectors (the benchmark code in ``wsa.benchmark``)
    bm25    default; no GPU, no network. About 20 s and 2 GB RAM to index 130,484 sites.
    dense   if ``WSA_EMBED_BASE_URL`` is set (OpenAI-compatible ``/v1/embeddings``, key in
            ``WSA_EMBED_API_KEY``, model in ``WSA_EMBED_MODEL``). The first start embeds every
            site document once and caches the matrix (``--cache-dir``).
    rerank  if ``WSA_RERANK_BASE_URL`` is set (``POST /v1/rerank``, key in
            ``WSA_RERANK_API_KEY``, model in ``WSA_RERANK_MODEL``). Reranks the union of the
            BM25 top 50 and, if configured, the dense top 50, as in the benchmark.

Filters
    ``genre``: case-insensitive substring of the site genre (26 genres, ``GENRES``).
    ``language``: ISO 639-1 code of the site (``en``, ``de``, ...); sites with an unknown
    language are dropped when the filter is set.
"""

from __future__ import annotations

import os
import re
import sys
import threading
import uuid
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
from urllib.parse import urlsplit

from wsa.benchmark.selectors import BM25Selector
from wsa.cli.fetch import _resolve_template_url
from wsa.sites import registrable_domain

HF_REPO = "aaire/websearchactions"
CORE_FILE = "registry/core_sites.parquet"
DOCS_FILE = "benchmark/site_documents.parquet"
DATA_ENV = "WSA_DATA_DIR"
REVISION_ENV = "WSA_HF_REVISION"
DEFAULT_CACHE_DIR = os.path.join(os.path.expanduser("~"), ".cache", "websearchactions")
MAX_K = 50
CANDIDATE_DEPTH = 50  # per first-stage run, as in the benchmark rerank

CORE_COLUMNS = ["site_id", "registrable_domain", "target_url_template", "website_url", "hosts",
                "tranco_rank"]
DOC_COLUMNS = ["site_id", "domain", "url", "language", "title", "genre", "description", "text"]

# The 26 genres of the annotation prompt.
GENRES = tuple(
    line.strip()
    for line in (Path(__file__).parent / "cli" / "llm_prompts" / "genres.txt").read_text(encoding="utf-8").splitlines()
    if line.strip()
)
# Off-list labels in the release (4 sites), mapped as in sara.common.GENRE_ALIASES.
GENRE_ALIASES = {
    "Music, Film & Video": "Music, Radio, Film & Video",
    "Reference & Documentation": "Wikis, Reference & Documentation",
}
_SITE_ID = re.compile(r"^[0-9a-f]{32}$")
_PLACEHOLDER = re.compile(r"\{[^{}]+\}")


def _log(msg: str) -> None:
    print(f"websearchactions: {msg}", file=sys.stderr, flush=True)


def resolve_data_files(data: Optional[str] = None, environ: Optional[Mapping[str, str]] = None
                       ) -> Tuple[str, str]:
    """Local paths of (core_sites.parquet, site_documents.parquet).

    ``data`` (or ``WSA_DATA_DIR``) is a folder with the release layout. Without it, the files
    are downloaded from Hugging Face once and then read from the hub cache.
    """
    env = os.environ if environ is None else environ
    data = data or env.get(DATA_ENV)
    if data:
        root = Path(data).expanduser()
        core, docs = root / CORE_FILE, root / DOCS_FILE
        missing = [str(p) for p in (core, docs) if not p.is_file()]
        if missing:
            raise FileNotFoundError(f"missing release files: {', '.join(missing)}")
        return str(core), str(docs)
    from huggingface_hub import hf_hub_download

    revision = env.get(REVISION_ENV) or None
    _log(f"loading {HF_REPO} from the Hugging Face cache (first run downloads about 180 MB)")
    core = hf_hub_download(HF_REPO, CORE_FILE, repo_type="dataset", revision=revision)
    docs = hf_hub_download(HF_REPO, DOCS_FILE, repo_type="dataset", revision=revision)
    return core, docs


def url_template(core_row: Mapping[str, Any]) -> Optional[str]:
    """The template as the crawler tested it: declared template resolved against the website
    URL, every placeholder written as ``{q}``."""
    template = core_row.get("target_url_template")
    if not template:
        return None
    return _PLACEHOLDER.sub("{q}", _resolve_template_url(template, core_row.get("website_url")))


def read_release(core_path: str, docs_path: str) -> Tuple[Dict[str, Dict[str, Any]], List[Dict[str, Any]]]:
    """(sites by site_id, site documents) from the two release Parquet files."""
    import pyarrow.parquet as pq

    core = {r["site_id"]: r for r in pq.read_table(core_path, columns=CORE_COLUMNS).to_pylist()}
    docs = pq.read_table(docs_path, columns=DOC_COLUMNS).to_pylist()
    sites: Dict[str, Dict[str, Any]] = {}
    kept_docs = []
    for d in docs:
        c = core.get(d["site_id"])
        template = url_template(c) if c else None
        if not template:
            continue
        sites[d["site_id"]] = {
            "site_id": d["site_id"],
            "domain": c.get("registrable_domain") or d.get("domain"),
            "url": d.get("url") or c.get("website_url"),
            "title": d.get("title"),
            "genre": GENRE_ALIASES.get(d.get("genre"), d.get("genre")),
            "language": d.get("language"),
            "description": d.get("description"),
            "url_template": template,
            "hosts": list(c.get("hosts") or []),
            "tranco_rank": c.get("tranco_rank"),
        }
        kept_docs.append({"site_id": d["site_id"], "domain": d.get("domain"), "text": d.get("text") or ""})
    return sites, kept_docs


def _host(value: str) -> str:
    value = value.strip()
    if "://" not in value:
        value = "http://" + value
    try:
        host = (urlsplit(value).hostname or "").lower()
    except ValueError:
        return ""
    return host[4:] if host.startswith("www.") else host


class SiteRegistry:
    """The validated core: site lookup and ranking for an information need."""

    def __init__(self, sites: Dict[str, Dict[str, Any]], docs: Sequence[Dict[str, Any]], *,
                 dense=None, rerank=None):
        self.sites = sites
        self._docs = docs
        self._bm25: Optional[BM25Selector] = None
        self._bm25_lock = threading.Lock()
        self.dense = dense
        self.rerank = rerank
        self._by_host: Dict[str, List[str]] = {}
        self._by_domain: Dict[str, List[str]] = {}
        for sid, s in sites.items():
            hosts = {_host(h) for h in s["hosts"]} | {_host(s["url"] or ""), _host(s["url_template"])}
            for h in hosts - {""}:
                self._by_host.setdefault(h, []).append(sid)
            if s["domain"]:
                self._by_domain.setdefault(s["domain"], []).append(sid)

    @property
    def bm25(self) -> BM25Selector:
        """The BM25 index, built on first use (about 20 s for the full core)."""
        with self._bm25_lock:
            if self._bm25 is None:
                self._bm25 = BM25Selector(self._docs)
            return self._bm25

    @property
    def selector(self) -> str:
        return "rerank" if self.rerank else "dense" if self.dense else "bm25"

    # ---------------------------------------------------------------- lookup
    def resolve(self, site_id_or_url: str) -> Optional[Dict[str, Any]]:
        """A site by site_id, URL, host or registrable domain (the best-ranked site of the
        domain if it holds several)."""
        key = (site_id_or_url or "").strip()
        if _SITE_ID.match(key.lower()):
            return self.sites.get(key.lower())
        host = _host(key)
        if not host:
            return None
        cands = self._by_host.get(host) or self._by_domain.get(registrable_domain(host) or host) or []
        if not cands:
            return None
        path = urlsplit(key if "://" in key else "http://" + key).path.rstrip("/")

        def order(sid: str):
            s = self.sites[sid]
            same_path = bool(path) and urlsplit(s["url"] or "").path.rstrip("/") == path
            rank = s["tranco_rank"] if s["tranco_rank"] is not None else 10**9
            return (not same_path, rank, sid)

        return self.sites[min(cands, key=order)]

    # ---------------------------------------------------------------- ranking
    def _allowed(self, genre: Optional[str], language: Optional[str]):
        g = (genre or "").strip().lower()
        lang = (language or "").strip().lower().split("-")[0]
        if not g and not lang:
            return None

        def ok(sid: str) -> bool:
            s = self.sites[sid]
            if g and g not in (s["genre"] or "").lower():
                return False
            return not lang or (s["language"] or "").lower() == lang

        return ok

    @staticmethod
    def _ids(rows: Sequence[Dict[str, Any]], allowed) -> List[Tuple[str, float]]:
        return [(r["site_id"], r["score"]) for r in rows if allowed is None or allowed(r["site_id"])]

    def select(self, query: str, k: int = 10, genre: Optional[str] = None,
               language: Optional[str] = None) -> Dict[str, Any]:
        query = (query or "").strip()
        if not query:
            raise ValueError("query is empty")
        k = max(1, min(int(k), MAX_K))
        allowed = self._allowed(genre, language)
        depth = max(k, CANDIDATE_DEPTH) if allowed is None else len(self.sites)
        q = {"query_id": "q-" + uuid.uuid4().hex, "text": query}
        bm = self._ids(self.bm25.rank([q], depth), allowed)
        dn = self._ids(self.dense.rank([q], depth), allowed) if self.dense else []
        if self.rerank:
            cands: List[str] = []
            for sid, _ in bm[:CANDIDATE_DEPTH] + dn[:CANDIDATE_DEPTH]:
                if sid not in cands:
                    cands.append(sid)
            self.rerank.candidates[q["query_id"]] = cands
            try:
                ranked = [(r["site_id"], r["score"]) for r in self.rerank.rank_one(q, k)]
            finally:
                self.rerank.candidates.pop(q["query_id"], None)
        else:
            ranked = (dn if self.dense else bm)[:k]
        results = []
        for rank, (sid, score) in enumerate(ranked, 1):
            s = self.sites[sid]
            results.append({"rank": rank, "site_id": sid, "url": s["url"], "title": s["title"],
                            "genre": s["genre"], "language": s["language"],
                            "description": s["description"], "url_template": s["url_template"],
                            "score": score})
        return {"query": query, "selector": self.selector, "genre": genre, "language": language,
                "results": results}


# -------------------------------------------------------------------- configuration from env


def _dense_from_env(docs, env: Mapping[str, str], cache_dir: str):
    base = env.get("WSA_EMBED_BASE_URL")
    if not base:
        return None
    from openai import OpenAI

    from wsa.benchmark.dense import EMBEDDING_MODEL, REQUEST_TIMEOUT, DenseSelector

    base = base.rstrip("/")
    client = OpenAI(api_key=env.get("WSA_EMBED_API_KEY") or "none",
                    base_url=base if base.endswith("/v1") else base + "/v1",
                    max_retries=0, timeout=REQUEST_TIMEOUT)
    model = env.get("WSA_EMBED_MODEL") or EMBEDDING_MODEL
    _log(f"dense selector: model {model}; the first start embeds {len(docs)} site documents")
    return DenseSelector(docs, cache_dir=os.path.join(cache_dir, "dense"), client=client, model=model)


def _rerank_from_env(docs, env: Mapping[str, str]):
    base = env.get("WSA_RERANK_BASE_URL")
    if not base:
        return None
    from wsa.benchmark.rerank import RERANK_MODEL, RerankClient, RerankSelector

    client = RerankClient(endpoint=None, api_key=env.get("WSA_RERANK_API_KEY") or "none", base_url=base)
    model = env.get("WSA_RERANK_MODEL") or RERANK_MODEL
    _log(f"rerank selector: model {model}")
    return RerankSelector(docs, candidates={}, client=client, model=model)


def load_registry(data: Optional[str] = None, environ: Optional[Mapping[str, str]] = None,
                  cache_dir: Optional[str] = None, index: bool = True) -> SiteRegistry:
    """Load the release; with ``index`` also build the ranking indexes now (else on first use;
    ``search_site`` alone needs none)."""
    env = os.environ if environ is None else environ
    core_path, docs_path = resolve_data_files(data, env)
    sites, docs = read_release(core_path, docs_path)
    cache_dir = cache_dir or env.get("WSA_CACHE_DIR") or DEFAULT_CACHE_DIR
    if not index:
        return SiteRegistry(sites, docs)
    _log(f"indexing {len(sites)} sites")
    dense = _dense_from_env(docs, env, cache_dir)
    rerank = _rerank_from_env(docs, env)
    reg = SiteRegistry(sites, docs, dense=dense, rerank=rerank)
    reg.bm25  # noqa: B018 - build the index now
    _log(f"ready ({reg.selector})")
    return reg


class LazyRegistry:
    """Loads the registry in a background thread; ``get`` waits for it."""

    def __init__(self, loader):
        self._loader = loader
        self._done = threading.Event()
        self._value: Optional[SiteRegistry] = None
        self._error: Optional[BaseException] = None
        self._started = False
        self._lock = threading.Lock()

    def start(self) -> LazyRegistry:
        with self._lock:
            if not self._started:
                self._started = True
                threading.Thread(target=self._run, name="wsa-registry-load", daemon=True).start()
        return self

    def _run(self) -> None:
        try:
            self._value = self._loader()
        except BaseException as exc:  # noqa: BLE001 - reported to every caller
            self._error = exc
            _log(f"registry load failed: {type(exc).__name__}: {exc}")
        finally:
            self._done.set()

    def ready(self) -> bool:
        """True once the registry is loaded without error (``/readyz``)."""
        return self._done.is_set() and self._error is None

    def failed(self) -> bool:
        return self._done.is_set() and self._error is not None

    def get(self, timeout: Optional[float] = None) -> SiteRegistry:
        self.start()
        if not self._done.wait(timeout):
            raise TimeoutError("the registry is still loading; try again in a few seconds")
        if self._error is not None:
            raise RuntimeError(f"registry load failed: {self._error}")
        assert self._value is not None
        return self._value
