import json
import math
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import click

DEFAULT_RESULTS_DIR = os.path.join("evaluation", "results")
DEFAULT_PLOTS_DIR = os.path.join(DEFAULT_RESULTS_DIR, "plots")
ARMS = ("plain_llm", "web_search_agent", "sara_agent")
ARM_LABELS = {
    "plain_llm": "Plain LLM",
    "web_search_agent": "Web Search Agent",
    "sara_agent": "SARA Agent",
}
COLORS = {
    "keyword_recall": "#0f766e",
    "latency_seconds": "#7c3aed",
}


def _read_results(path: str) -> List[Dict[str, Any]]:
    if path.endswith(".json"):
        with open(path, encoding="utf-8") as handle:
            payload = json.load(handle)
        if isinstance(payload, dict) and isinstance(payload.get("results"), list):
            return payload["results"]
        if isinstance(payload, list):
            return payload
        raise click.ClickException("JSON result files must contain a `results` list or be a list.")

    records: List[Dict[str, Any]] = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def _latest_result_file(results_dir: str) -> str:
    candidates = [path for path in Path(results_dir).glob("evaluate_*.json") if path.is_file()]
    if not candidates:
        candidates = [path for path in Path(results_dir).glob("evaluate_*.jsonl") if path.is_file()]
    if not candidates:
        raise click.ClickException(
            f"No evaluate_*.json or evaluate_*.jsonl files found in {results_dir}."
        )
    return str(max(candidates, key=lambda path: path.stat().st_mtime))


def _mean(values: List[float]) -> Optional[float]:
    if not values:
        return None
    return sum(values) / len(values)


def _std(values: List[float]) -> Optional[float]:
    if not values:
        return None
    if len(values) == 1:
        return 0.0
    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / (len(values) - 1)
    return math.sqrt(variance)


def _score_value(run: Dict[str, Any], key: str) -> Optional[float]:
    scores = run.get("scores") or {}
    value = scores.get(key)
    if value is None:
        return None
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    return float(value)


def _latency_value(run: Dict[str, Any]) -> Optional[float]:
    value = run.get("latency_seconds")
    if value is None:
        return None
    return float(value)


def _series(results: List[Dict[str, Any]], arm: str, metric: str) -> List[float]:
    values: List[float] = []
    for row in results:
        if arm not in row:
            continue
        if metric == "latency_seconds":
            value = _latency_value(row[arm])
        else:
            value = _score_value(row[arm], metric)
        if value is not None:
            values.append(value)
    return values


def _collect_stats(
    results: List[Dict[str, Any]],
) -> Dict[str, Dict[str, Dict[str, Optional[float]]]]:
    stats: Dict[str, Dict[str, Dict[str, Optional[float]]]] = {}
    for arm in ARMS:
        stats[arm] = {}
        for metric in ("keyword_recall", "latency_seconds"):
            values = _series(results, arm, metric)
            stats[arm][metric] = {
                "mean": _mean(values),
                "std": _std(values),
            }
    return stats


def _metric_arrays(
    stats: Dict[str, Dict[str, Dict[str, Optional[float]]]],
    metric: str,
) -> Tuple[List[float], List[float]]:
    means = [stats[arm][metric]["mean"] or 0.0 for arm in ARMS]
    stds = [stats[arm][metric]["std"] or 0.0 for arm in ARMS]
    return means, stds


def _load_matplotlib() -> Any:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        raise click.ClickException(
            "The visualize-results command requires matplotlib. "
            "Install the evaluation extra with `poetry install -E eval` "
            "or install matplotlib in the active environment. "
            f"Original import error: {exc!r}"
        ) from exc
    return plt


def _plot_results(
    stats: Dict[str, Dict[str, Dict[str, Optional[float]]]],
    *,
    result_path: str,
    output_file: str,
    dpi: int,
) -> None:
    plt = _load_matplotlib()
    x = list(range(len(ARMS)))
    labels = [ARM_LABELS[arm] for arm in ARMS]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.8), dpi=dpi)
    fig.suptitle(
        f"SARA Evaluation Results: {Path(result_path).name}", fontsize=14, fontweight="bold"
    )

    keyword_means, keyword_stds = _metric_arrays(stats, "keyword_recall")
    width = 0.52
    axes[0].bar(
        x,
        keyword_means,
        width,
        yerr=keyword_stds,
        capsize=5,
        color=COLORS["keyword_recall"],
    )
    axes[0].set_title("Answer Keyword Recall")
    axes[0].set_ylabel("Expected keyword ratio")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=12, ha="right")
    axes[0].set_ylim(0, 1.05)
    axes[0].grid(axis="y", alpha=0.25)

    latency_means, latency_stds = _metric_arrays(stats, "latency_seconds")
    axes[1].bar(
        x,
        latency_means,
        width=0.52,
        yerr=latency_stds,
        capsize=5,
        color=COLORS["latency_seconds"],
    )
    axes[1].set_title("Average Latency")
    axes[1].set_ylabel("Seconds")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=12, ha="right")
    axes[1].grid(axis="y", alpha=0.25)

    for axis in axes:
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)

    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(output_file, bbox_inches="tight")
    plt.close(fig)


@click.command(name="visualize-results")
@click.argument("result_path", type=str, required=False, default=None)
@click.option("--output-dir", type=str, default=DEFAULT_PLOTS_DIR, show_default=True)
@click.option("--output-file", type=str, default=None)
@click.option("--dpi", type=int, default=160, show_default=True)
def visualize_results(
    result_path: Optional[str],
    output_dir: str,
    output_file: Optional[str],
    dpi: int,
) -> None:
    """
    Create a Matplotlib plot for answer keyword recall and latency.
    """
    if result_path is None:
        result_path = _latest_result_file(DEFAULT_RESULTS_DIR)
    if not os.path.isfile(result_path):
        raise click.ClickException(f"Evaluation result file not found: {result_path}")
    if dpi <= 0:
        raise click.ClickException("--dpi must be greater than 0.")

    results = _read_results(result_path)
    if not results:
        raise click.ClickException("Evaluation result file is empty.")

    stats = _collect_stats(results)
    os.makedirs(output_dir, exist_ok=True)
    if output_file is None:
        output_file = os.path.join(output_dir, f"{Path(result_path).stem}_summary.png")

    _plot_results(stats, result_path=result_path, output_file=output_file, dpi=dpi)
    click.echo(f"Wrote plot to {output_file}")
    click.echo(
        json.dumps(
            {
                "result_path": result_path,
                "output_file": output_file,
                "generated_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "stats": stats,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
