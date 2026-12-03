"""Aggregate fixed-budget and DynamicTokenGate NIAH runs into a Pareto plot.

Each point combines the same input IDs across prespecified training seeds.
Latency is the mean of per-input timing medians; accuracy counts inputs once.
The command reads saved results and never launches model inference.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib.text import Text


def pareto_indices(points: list[dict]) -> list[int]:
    """Return nondominated indices sorted by increasing latency.

    A setting dominates another when it is no slower and no less accurate,
    with at least one strict improvement. Equal points both remain eligible.
    """
    frontier = []
    for index, point in enumerate(points):
        dominated = any(
            other["latency_ms"] <= point["latency_ms"]
            and other["accuracy"] >= point["accuracy"]
            and (
                other["latency_ms"] < point["latency_ms"]
                or other["accuracy"] > point["accuracy"]
            )
            for other in points
        )
        if not dominated:
            frontier.append(index)
    return sorted(frontier, key=lambda index: points[index]["latency_ms"])


def _read_run(path: Path) -> tuple[dict, dict]:
    manifest = json.loads((path / "manifest.json").read_text())
    if manifest["status"] != "complete":
        raise ValueError(f"{path}: incomplete benchmark")
    ids = manifest["ids"]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError(f"{path}: missing or duplicate input IDs")
    rows = defaultdict(dict)
    for line in (path / "measurements.jsonl").read_text().splitlines():
        row = json.loads(line)
        key = (row["method"], str(row["budget"]))
        if row["id"] in rows[key]:
            raise ValueError(f"{path}: duplicate input in {key}")
        repeats = np.asarray(row["ttft_repeats_s"], dtype=float)
        if (
            len(repeats) != manifest["config"].get("repeats", 1)
            or not np.isfinite(repeats).all()
            or (repeats <= 0).any()
            or row["acc"] not in (0, 1)
        ):
            raise ValueError(f"{path}: invalid timings or NIAH accuracy")
        row["ttft_s"] = float(np.median(repeats))
        rows[key][row["id"]] = row
    expected = {("fixed", str(k)) for k in manifest["config"]["k_values"]}
    expected |= {("fixed", "full"), ("dynamic", "full"), ("dynamic", "automatic")}
    if set(rows) != expected or any(set(group) != set(ids) for group in rows.values()):
        raise ValueError(f"{path}: every arm must cover all declared input IDs")
    revisions = {
        row.get("base_revision") for group in rows.values() for row in group.values()
    }
    if len(revisions) != 1:
        raise ValueError(f"{path}: fixed and dynamic base-model revisions differ")
    reference_groups = [rows[("fixed", "full")][key]["group"] for key in ids]
    if any(
        [group[key]["group"] for key in ids] != reference_groups
        for group in rows.values()
    ):
        raise ValueError(f"{path}: bootstrap groups differ across methods")
    return manifest, rows


def summarize_runs(paths: list[Path], bootstrap_samples: int = 2000) -> list[dict]:
    """Aggregate matched runs with paired group/seed bootstrap intervals.

    Args:
        paths: One completed benchmark directory per training seed.
        bootstrap_samples: Number of deterministic bootstrap replicates.

    Returns:
        One summary per method and budget. Repeated NIAH queries form bootstrap
        clusters; timing repetitions never increase the accuracy sample count.

    Raises:
        ValueError: Runs are incomplete, duplicated, or use mismatched inputs.
    """
    if not paths or bootstrap_samples < 1:
        raise ValueError("at least one run and one bootstrap replicate are required")
    runs = [_read_run(Path(path)) for path in paths]
    first = runs[0][0]
    signatures = set()
    for manifest, _ in runs:
        for key in ("ids", "input_sha256", "split", "limited", "source_sha256"):
            if manifest[key] != first[key]:
                raise ValueError(f"runs disagree on {key}")
        for key in (
            "base_model",
            "task",
            "gate_layer",
            "gate_attn",
            "k_values",
            "max_new_tokens",
        ):
            if manifest["config"][key] != first["config"][key]:
                raise ValueError(f"runs disagree on {key}")
        seed = manifest["config"].get("seed", 0)
        if seed in signatures:
            raise ValueError(
                "duplicate training seed; do not count a rerun as another seed"
            )
        signatures.add(seed)
    ids = first["ids"]
    groups = defaultdict(list)
    for index, sample_id in enumerate(ids):
        groups[runs[0][1][("fixed", "full")][sample_id]["group"]].append(index)
    clusters = list(groups.values())
    rng = np.random.default_rng(0)
    draws = [
        (
            rng.integers(len(runs), size=len(runs)),
            np.concatenate(
                [
                    clusters[index]
                    for index in rng.integers(len(clusters), size=len(clusters))
                ]
            ),
        )
        for _ in range(bootstrap_samples)
    ]
    summaries = []
    for method, budget in runs[0][1]:
        rows = [
            [run[(method, budget)][sample_id] for sample_id in ids] for _, run in runs
        ]
        values = np.array(
            [
                [[row["ttft_s"] * 1000, row["acc"] * 100] for row in seed_rows]
                for seed_rows in rows
            ]
        )
        means = values.mean(axis=(0, 1))
        bootstrap = np.array(
            [values[seeds][:, inputs].mean(axis=(0, 1)) for seeds, inputs in draws]
        )
        lower, upper = np.quantile(bootstrap, [0.025, 0.975], axis=0)
        flat = [row for seed_rows in rows for row in seed_rows]
        agreement = [row["agreement"] for row in flat if row["agreement"] is not None]
        summaries.append(
            {
                "method": method,
                "budget": budget,
                "samples": len(ids),
                "seeds": len(runs),
                "split": first["split"],
                "limited": first["limited"],
                "latency_ms": float(means[0]),
                "accuracy": float(means[1]),
                "latency_interval": [float(lower[0]), float(upper[0])],
                "accuracy_interval": [float(lower[1]), float(upper[1])],
                "mean_retained": float(np.mean([row["n_retained"] for row in flat])),
                "retained_quantiles": np.quantile(
                    [row["n_retained"] for row in flat], [0.1, 0.5, 0.9]
                ).tolist(),
                "agreement": float(np.mean(agreement)) if agreement else None,
                "agreement_inputs": len(agreement),
                "final_ms": float(
                    np.mean([np.median(row["final_repeats_s"]) * 1000 for row in flat])
                ),
                "mean_output_tokens": float(
                    np.mean([len(row["token_ids"]) for row in flat])
                ),
            }
        )
    return summaries


def plot_results(summaries: list[dict], output: Path) -> None:
    """Save measured fixed-budget frontier and automatic-retention point."""
    fixed = [row for row in summaries if row["method"] == "fixed"]
    dynamic = next(
        row
        for row in summaries
        if row["method"] == "dynamic" and row["budget"] == "automatic"
    )
    frontier = pareto_indices(fixed)
    with (
        sns.axes_style("ticks"),
        sns.plotting_context("paper", font_scale=1.15),
        plt.rc_context(
            {"font.family": "serif", "pdf.fonttype": 42, "svg.fonttype": "none"}
        ),
    ):
        fig, axis = plt.subplots(figsize=(6.8, 4.0), layout="constrained")
        axis.plot(
            [fixed[index]["latency_ms"] for index in frontier],
            [fixed[index]["accuracy"] for index in frontier],
            color="#0072B2",
            linewidth=1.4,
        )
        annotations = []
        fastest = min(row["latency_ms"] for row in fixed)
        for index, row in enumerate(fixed + [dynamic]):
            automatic = row is dynamic
            color = "#009E73" if automatic else "#0072B2"
            alpha = 1 if automatic or index in frontier else 0.35
            x, y = row["latency_ms"], row["accuracy"]
            # Percentile intervals need not contain the estimate on tiny samples.
            axis.hlines(
                y, *row["latency_interval"], color=color, alpha=alpha, linewidth=0.8
            )
            axis.vlines(
                x, *row["accuracy_interval"], color=color, alpha=alpha, linewidth=0.8
            )
            axis.plot(
                x,
                y,
                marker="D",
                markersize=6,
                markerfacecolor="white",
                markeredgecolor=color,
                alpha=alpha,
                linestyle="none",
                label="DynamicTokenGate"
                if automatic
                else "TokenGate"
                if index == 0
                else None,
            )
            label = (
                f"Mean retained = {row['mean_retained']:.0f}"
                if automatic
                else "Full"
                if row["budget"] == "full"
                else f"k = {int(row['budget']):,}"
            )
            below = y >= 8
            left = not automatic and x <= fastest * 1.01
            x_offset = -6 if left else 5
            annotation = axis.annotate(
                label,
                (x, y),
                xytext=(x_offset, -12 if below else 7),
                textcoords="offset points",
                horizontalalignment="right" if left else "left",
                verticalalignment="top" if below else "bottom",
                fontsize=8,
                arrowprops={"arrowstyle": "-", "color": color, "linewidth": 0.5},
            )
            annotations.append((annotation, below, x_offset))
        axis.set(
            xlabel="Time to first token (ms)", ylabel="NIAH retrieval accuracy (%)"
        )
        axis.set_ylim(-3, 106)
        axis.margins(x=0.15)
        axis.legend(frameon=False, loc="lower right")
        axis.set_title(
            f"Qwen3.5-2B | {dynamic['split']}"
            + (" subset" if dynamic["limited"] else "")
        )
        sns.despine(ax=axis)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        occupied = []
        for annotation, below, x_offset in annotations:
            for offset in range(12, 141, 16):
                annotation.set_position((x_offset, -offset if below else offset))
                # Check the text rather than its leader line when separating labels.
                bounds = Text.get_window_extent(annotation, renderer).expanded(
                    1.05, 1.15
                )
                if not any(bounds.overlaps(previous) for previous in occupied):
                    break
            occupied.append(bounds)
        output.mkdir(parents=True, exist_ok=True)
        for extension in ("png", "pdf", "svg"):
            fig.savefig(
                output / f"accuracy_latency.{extension}", dpi=600, bbox_inches="tight"
            )
        plt.close(fig)
    (output / "summary.json").write_text(json.dumps(summaries, indent=2) + "\n")


def main() -> None:
    """Render a comparison from saved, complete measurement directories."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plot_results(summarize_runs(args.runs), args.output)


if __name__ == "__main__":
    main()
