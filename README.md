# WebSearchActions

**Which websites can an AI agent search directly, and which site should it search for a given need?**

WebSearchActions is a registry of 7,941,993 websites that declare a site search endpoint (a
schema.org `SearchAction` URL template), an annotated and checked core of 130,484 sites, and a
benchmark for *site selection*. On 583 judged queries, an LLM reranker reaches **nDCG@10 0.669**;
dense retrieval reaches 0.503, **BM25 0.276** and a popularity floor 0.193.

- Live demo and hosted MCP endpoint: https://websearchactions.ourrs.eu
- Data (CC BY 4.0): https://huggingface.co/datasets/aaire/websearchactions
- Paper: *WebSearchActions: Harnessing Site Search Endpoints for Agentic and Federated
  Search*. Michael Dinzinger, Saber Zerhoudi, Michael Granitzer. arXiv:2612.26861
  (https://arxiv.org/abs/2612.26861).

This repository holds the pipeline that built the dataset (`wsa`), the benchmark tools
(`wsa bench`), the scripts behind the paper tables, and `reproduce.py`, which rebuilds the
benchmark tables from the released files.

## Install

```bash
uv sync                      # Python 3.12; installs the `wsa` and `sara` commands
uv run pytest -q             # offline tests
```

## Reproduce the benchmark tables

```bash
huggingface-cli download aaire/websearchactions --repo-type dataset \
    --include "benchmark/*" --local-dir websearchactions-data
uv run python reproduce.py --list
uv run python reproduce.py rq2 --data websearchactions-data
uv run python reproduce.py all --data websearchactions-data      # all offline experiments
```

`reproduce.py` converts the Parquet files to JSONL in `reproduce_work/` and writes its output
to `reproduce_results/`. No API key and no network are needed, except for `bm25_errors`: it
needs the real query texts, which we do not redistribute (`--fetch` downloads them from the
original TREC FedWeb 2014 and ORCAS-I files, see the dataset card).

| experiment | paper item | command | output |
|---|---|---|---|
| `rq2` | Table 2: nDCG@10, recall@10 per selector and slice | `python reproduce.py rq2` | `reproduce_results/bench_rq2.md` |
| `steps` | paired tests popularity < BM25 < dense < rerank | `python reproduce.py steps` | `reproduce_results/bench_rq2_steps.txt` |
| `robustness` | single-judge labels, leave-one-run-out pool | `python reproduce.py robustness` | `reproduce_results/bench_rq2_robustness.md` |
| `cap1` | one site per registrable domain | `python reproduce.py cap1` | `reproduce_results/bench_cap1.md` |
| `representation` | annotation vs homepage text vs query-based sampling | `python reproduce.py representation` | `reproduce_results/bench_representation.txt` |
| `agreement` | judge agreement with Claude Opus 5.5 and an expert (kappa) | `python reproduce.py agreement` | `reproduce_results/bench_judge_agreement.md` |
| `bm25_errors` | where BM25 loses against the reranker | `python reproduce.py bm25_errors --fetch` | `reproduce_results/bench_bm25_errors.md` |

Expected `rq2` result (all queries): popularity 0.193, BM25 0.276, dense 0.503, rerank 0.669.

## Use it from an agent

`wsa-mcp` serves the registry to LLM agents as an MCP server with two tools:
`select_sites(query, k, genre, language)` ranks the 130,484 core sites for an information need
(BM25 over the site documents; dense or rerank if `WSA_EMBED_BASE_URL` / `WSA_RERANK_BASE_URL`
name OpenAI-compatible endpoints), and `search_site(site_id_or_url, query)` fills the site's
URL template, fetches the result page (robots.txt, one request per second per host) and returns
the page text, marked as untrusted, and the result links. The release files are downloaded from
Hugging Face on first use (or `--data <folder>`).

```bash
uv sync --extra mcp
uv run wsa-mcp select "birth records of mountain gorilla families" -k 5   # plain CLI
uv run wsa-mcp search <site_id|url|domain> "gorilla birth"
uv run wsa-mcp serve                                       # MCP over stdio
uv run wsa-mcp serve --transport http --port 8000          # streamable HTTP at /mcp
```

Claude Code, hosted endpoint (no install; rate-limited research service):

```bash
claude mcp add --transport http websearchactions https://websearchactions.ourrs.eu/mcp
```

Claude Code, local server (run in this repository):

```bash
claude mcp add websearchactions -- uv run --directory "$PWD" --extra mcp wsa-mcp serve
```

Claude Desktop (`claude_desktop_config.json`):

```json
{
  "mcpServers": {
    "websearchactions": {
      "command": "uv",
      "args": ["run", "--directory", "/path/to/websearchactions", "--extra", "mcp",
               "wsa-mcp", "serve"],
      "env": { "WSA_CONTACT_URL": "https://example.org/about-your-agent" }
    }
  }
}
```

`skills/websearchactions/SKILL.md` is an agent skill that explains when and how to use the two
tools. `deploy/mcp/` holds a Dockerfile and a guide for a hosted endpoint behind a Cloudflare
Tunnel (rate limits, bearer token or Cloudflare Access).

## Pipeline (builds the dataset; long-running, needs crawl access and LLM endpoints)

| step | command | output |
|---|---|---|
| extract SearchActions from WDC N-Quads | `wsa extract <prefix>` | `datasets/<prefix>/results/` |
| de-duplicate into one row per site | `wsa dedup <prefix>` | `datasets/<prefix>/sites/` |
| select the core (Tranco + random) | `python scripts/select_core_sites.py` | core site ID list |
| polite crawl: robots.txt, homepage, test query | `wsa fetch-sites <prefix>` | fetched sites |
| LLM annotation | `wsa llm <prefix>` | annotated sites |
| site documents | `wsa bench docs --out docs_core.jsonl` | benchmark documents |
| runs | `wsa bench run --selector bm25\|dense ...`, `wsa bench rerank ...` | `runs/*.jsonl` |
| pool and judge | `wsa bench pool ...`, `wsa bench judge ...` | `judgments.jsonl` |
| evaluate | `wsa bench eval`, `wsa bench compare` | nDCG@10, paired tests |

`wsa --help` and `wsa bench --help` list all options. LLM endpoints are read from environment
variables (`<NAME>_BASE_URL`, `<NAME>_API_KEY`, see `src/wsa/endpoints.py`); put them in a
`.env` file, which git ignores. The judge prompt is `JUDGE_PROMPT` in
`src/wsa/benchmark/judges.py`; the dataset ships the same text in `benchmark/judge_prompt.txt`.

The crawler obeys robots.txt, sends the User-Agent `WebSearchActionsResearchBot/1.0` and makes
at most one request per second per host. Please keep these settings if you re-crawl.

## Citation

```bibtex
@misc{dinzinger2026websearchactions,
  title         = {WebSearchActions: Harnessing Site Search Endpoints for Agentic and Federated Search},
  author        = {Dinzinger, Michael and Zerhoudi, Saber and Granitzer, Michael},
  year          = {2026},
  eprint        = {2612.26861},
  archivePrefix = {arXiv},
  primaryClass  = {cs.IR},
  url           = {https://arxiv.org/abs/2612.26861}
}
```

## Licence

Code: MIT (see `LICENSE`). Data: CC BY 4.0 (see the dataset card).
