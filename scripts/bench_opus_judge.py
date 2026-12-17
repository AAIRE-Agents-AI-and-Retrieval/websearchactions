"""Extra judge for judge validation: label sampled pairs with one OpenRouter model, same judge prompt.

Writes rows {query_id, site_id, label, judge: <model>, raw: {<model>: label}} so that
`wsa bench kappa --human <this file>` compares it with the FAU judges (resumable, append-only).
Budget: the per-call price is an upper bound (longest prompt, max output tokens); the run stops
before it passes $20 or the day's remainder of $30 (from docs/costs.csv). One ledger row per run.

Usage (from the repo root):
    uv run python scripts/bench_opus_judge.py --sample data/bench_human_sample.jsonl \
        --docs datasets/part/bench/label_kit/docs_sample.jsonl \
        --queries datasets/part/bench/label_kit/queries_sample.jsonl \
        --out datasets/part/bench/opus_labels.jsonl [--limit 5] [--dry-run]
"""

import json
import os
import time

import click
import httpx

from wsa.benchmark.judges import JUDGE_PROMPT, TEMPERATURE, parse_label, render_prompt
from wsa.coverage import BudgetExceeded, BudgetGuard, append_ledger_row, ledger_spend_on, utc_today

URL = "https://openrouter.ai/api/v1/chat/completions"
MAX_OUT = 1024
CHARS_PER_TOKEN = 3.0  # conservative for the upper bound


def load(path: str) -> list:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


@click.command()
@click.option("--sample", required=True)
@click.option("--docs", required=True)
@click.option("--queries", required=True)
@click.option("--out", required=True)
@click.option("--model", default="anthropic/claude-opus-5.5", show_default=True)
@click.option(
    "--price-in", type=float, default=4e-6, show_default=True, help="USD per input token."
)
@click.option(
    "--price-out", type=float, default=2e-5, show_default=True, help="USD per output token."
)
@click.option(
    "--limit", type=int, default=None, help="Judge only the first N pending pairs (pilot)."
)
@click.option("--experiment", default="bench-opus-judge", show_default=True)
@click.option("--ledger", default="docs/costs.csv", show_default=True)
@click.option("--dry-run", is_flag=True)
def main(
    sample, docs, queries, out, model, price_in, price_out, limit, experiment, ledger, dry_run
):
    pairs = [(r["query_id"], r["site_id"]) for r in load(sample)]
    d = {r["site_id"]: r for r in load(docs)}
    q = {r["query_id"]: r for r in load(queries)}
    done = {(r["query_id"], r["site_id"]) for r in load(out)} if os.path.isfile(out) else set()
    pending = [p for p in pairs if p not in done][:limit]
    prompts = {p: render_prompt(q[p[0]]["text"], d[p[1]]) for p in pending}
    max_in = max((len(s) for s in prompts.values()), default=0) / CHARS_PER_TOKEN
    price_call = max_in * price_in + MAX_OUT * price_out
    guard = BudgetGuard(price_call, ledger_spend_on([ledger], utc_today()))
    try:
        est = guard.check_plan(len(pending))
    except BudgetExceeded as exc:
        raise click.ClickException(f"budget guard: {exc}") from exc
    click.echo(
        f"pairs {len(pairs)} done {len(done)} pending {len(pending)}; upper bound ${est:.2f} "
        f"(${price_call:.4f}/call); spent today ${guard.spent_today:.2f}",
        err=True,
    )
    if dry_run or not pending:
        return
    key = os.environ["OPENROUTER_API_KEY"]
    tok_in = tok_out = calls = fails = 0
    cost = 0.0
    try:
        with httpx.Client(timeout=120) as http, open(out, "a", encoding="utf-8") as fh:
            for p, prompt in prompts.items():
                label = None
                for attempt in range(3):
                    guard.charge()
                    calls += 1
                    try:
                        r = http.post(
                            URL,
                            headers={"Authorization": f"Bearer {key}"},
                            json={
                                "model": model,
                                "temperature": TEMPERATURE,
                                "max_tokens": MAX_OUT,
                                "messages": [{"role": "user", "content": prompt}],
                                "usage": {"include": True},
                            },
                        )
                        r.raise_for_status()
                        body = r.json()
                    except (httpx.HTTPError, ValueError):
                        time.sleep(2 * (attempt + 1))
                        continue
                    u = body.get("usage") or {}
                    tok_in += u.get("prompt_tokens", 0)
                    tok_out += u.get("completion_tokens", 0)
                    cost += float(u.get("cost") or 0)
                    label = parse_label(body["choices"][0]["message"].get("content"))
                    if label is not None:
                        break
                if label is None:
                    fails += 1
                    continue
                fh.write(
                    json.dumps(
                        {
                            "query_id": p[0],
                            "site_id": p[1],
                            "label": label,
                            "judge": model,
                            "raw": {model: label},
                        }
                    )
                    + "\n"
                )
                fh.flush()
    except BudgetExceeded as exc:
        click.echo(f"stopped: {exc}", err=True)
    finally:
        if calls:
            append_ledger_row(
                ledger,
                {
                    "date": utc_today(),
                    "experiment": experiment,
                    "service": "openrouter",
                    "model": model,
                    "calls": calls,
                    "input_tokens": tok_in,
                    "output_tokens": tok_out,
                    "usd": f"{cost:.4f}",
                    "usd_kind": "reported",
                    "output_path": out,
                },
            )
        click.echo(
            f"calls {calls} failures {fails} tokens in {tok_in} out {tok_out} usd {cost:.4f}",
            err=True,
        )


assert "Labels:" in JUDGE_PROMPT  # same prompt as the FAU judges

if __name__ == "__main__":
    main()
