"""Summarize a completed fixed-budget sweep and its optimistic selector."""

import argparse
import json
import math
import statistics
from pathlib import Path


def summarize(path: Path) -> dict:
    """Validate all inputs/arms before comparing fixed and per-input budgets."""
    manifest = json.loads((path / "manifest.json").read_text())
    if manifest["status"] != "complete":
        raise ValueError("the sweep must finish before estimating opportunity")
    ids = manifest["ids"]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("sweep IDs must be nonempty and unique")
    budgets = ["full", *manifest["config"]["k_values"]]
    groups = {budget: {} for budget in budgets}
    for line in (path / "measurements.jsonl").read_text().splitlines():
        row = json.loads(line)
        budget, sample_id = row["budget"], row["id"]
        if (
            row["method"] != "fixed"
            or budget not in groups
            or sample_id in groups[budget]
        ):
            raise ValueError("unexpected method/budget or duplicate input")
        times = row["ttft_repeats_s"]
        if len(times) != manifest["config"]["repeats"] or not all(
            math.isfinite(value) and value > 0 for value in times
        ):
            raise ValueError("invalid timing repetitions")
        row["ttft_s"] = statistics.median(times)
        groups[budget][sample_id] = row
    if any(set(group) != set(ids) for group in groups.values()):
        raise ValueError("every arm must cover exactly the declared IDs")
    if not all(
        row["reference_complete"] and row["agreement"]
        for row in groups["full"].values()
    ):
        raise ValueError("full-retention references must be complete")
    for group in groups.values():
        for sample_id, row in group.items():
            agrees = row["token_ids"] == groups["full"][sample_id]["token_ids"]
            if row["agreement"] != agrees:
                raise ValueError(
                    "stored agreement differs from complete token equality"
                )

    def aggregate(rows):
        return {
            "accuracy": statistics.mean(row["acc"] for row in rows),
            "agreement": statistics.mean(row["agreement"] for row in rows),
            "ttft_ms": 1000 * statistics.mean(row["ttft_s"] for row in rows),
            "retained_tokens": statistics.mean(row["n_retained"] for row in rows),
        }

    selected = [
        min(
            (
                group[sample_id]
                for group in groups.values()
                if group[sample_id]["agreement"]
            ),
            key=lambda row: (row["n_retained"], row["ttft_s"]),
        )
        for sample_id in ids
    ]
    fixed = [
        {"budget": budget, **aggregate(list(group.values()))}
        for budget, group in groups.items()
    ]
    matching = min(
        (row for row in fixed if row["agreement"] == 1), key=lambda row: row["ttft_ms"]
    )
    optimistic = aggregate(selected)
    return {
        "samples": len(ids),
        "split": manifest["split"],
        "fixed": fixed,
        "optimistic": optimistic,
        "fastest_fully_matching_fixed": matching,
        "optimistic_speedup": matching["ttft_ms"] / optimistic["ttft_ms"],
        "selected_budgets": {row["id"]: row["budget"] for row in selected},
        "interpretation": "Smallest tested matching count, using reference answers unavailable to an inference selector.",
    }


def compare_selection(
    path: Path, summary: dict, bootstrap_samples: int = 10000
) -> dict:
    """Compare paired latencies, resampling question groups rather than repeats.

    Intervals condition on the selected fixed budget and the observed successful
    sets. They describe this sweep, not a trained selector's generalization.
    """
    import numpy as np

    if bootstrap_samples < 1:
        raise ValueError("bootstrap_samples must be positive")
    rows = [
        json.loads(line)
        for line in (path / "measurements.jsonl").read_text().splitlines()
    ]
    arms = {}
    for row in rows:
        arms.setdefault(row["budget"], {})[row["id"]] = row
    ids = list(summary["selected_budgets"])
    budget = summary["fastest_fully_matching_fixed"]["budget"]
    fixed = [arms[budget][sample_id] for sample_id in ids]
    selected = [
        arms[summary["selected_budgets"][sample_id]][sample_id] for sample_id in ids
    ]
    groups = list(dict.fromkeys(row["group"] for row in fixed))
    clusters = [
        [i for i, row in enumerate(fixed) if row["group"] == group] for group in groups
    ]
    result = {
        "fixed_budget": budget,
        "question_groups": len(groups),
        "bootstrap_samples": bootstrap_samples,
    }
    for field, label in (
        ("ttft_repeats_s", "ttft"),
        ("final_repeats_s", "time_to_final_token"),
    ):
        a = np.array([statistics.median(row[field]) * 1000 for row in selected])
        b = np.array([statistics.median(row[field]) * 1000 for row in fixed])
        if not np.isfinite([a, b]).all() or (a <= 0).any() or (b <= 0).any():
            raise ValueError("comparison requires positive finite timing measurements")
        rng = np.random.default_rng(0)
        differences, ratios = [], []
        for _ in range(bootstrap_samples):
            indices = np.concatenate(
                [clusters[i] for i in rng.integers(0, len(groups), len(groups))]
            )
            differences.append((a[indices] - b[indices]).mean())
            ratios.append(b[indices].mean() / a[indices].mean())
        result[label] = {
            "fixed_ms": float(b.mean()),
            "optimistic_ms": float(a.mean()),
            "speedup": float(b.mean() / a.mean()),
            "difference_ms_ci95": np.quantile(differences, [0.025, 0.975]).tolist(),
            "speedup_ci95": np.quantile(ratios, [0.025, 0.975]).tolist(),
        }
    result["interval_scope"] = (
        "Paired question-group bootstrap, conditional on measured budget selection; not a guarantee for unseen inputs."
    )
    return result


def plot_opportunity(summary: dict, output: Path) -> None:
    """Plot response preservation and latency against retained-token count."""
    import matplotlib.pyplot as plt
    import seaborn as sns
    from matplotlib.lines import Line2D

    sns.set_theme(context="paper", style="whitegrid", font="serif", font_scale=1.15)
    plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none"})
    fixed = sorted(summary["fixed"], key=lambda row: row["retained_tokens"])
    optimistic = summary["optimistic"]
    best = summary["fastest_fully_matching_fixed"]
    blue, green = "#0072B2", "#009E73"
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.7), constrained_layout=True)
    for ax, field, scale, title, ylabel in (
        (
            axes[0],
            "agreement",
            100,
            "(a) Response preservation",
            "Reference agreement (%)",
        ),
        (axes[1], "ttft_ms", 1, "(b) Time to first token", "Time to first token (ms)"),
    ):
        ax.plot(
            [row["retained_tokens"] for row in fixed],
            [scale * row[field] for row in fixed],
            color=blue,
            marker="D",
            markersize=4.5,
            markerfacecolor="white",
            linewidth=1.4,
        )
        ax.scatter(
            [optimistic["retained_tokens"]],
            [scale * optimistic[field]],
            color=green,
            marker="D",
            s=85,
            facecolors="white",
            linewidths=2,
            zorder=4,
        )
        ax.axvline(best["retained_tokens"], color="0.5", linestyle="--", linewidth=1)
        ax.set_xscale("symlog", linthresh=1)
        ax.set_xlim(-0.08, fixed[-1]["retained_tokens"] * 1.55)
        ticks = [0, 1, 16, 64, 512, 2048, fixed[-1]["retained_tokens"]]
        ax.set_xticks(ticks, ["0", "1", "16", "64", "512", "2,048", "Full"])
        ax.set(xlabel="Retained prunable tokens", ylabel=ylabel, title=title)
        ax.grid(axis="x", visible=False)
        sns.despine(ax=ax)
    axes[0].set_ylim(-3, 110)
    axes[1].set_ylim(0, max(row["ttft_ms"] for row in fixed) * 1.13)
    axes[1].annotate(
        f"Same TTFT\n{optimistic['retained_tokens']:.1f} versus {best['budget']} tokens",
        (optimistic["retained_tokens"], optimistic["ttft_ms"]),
        xytext=(0.22, 0.57),
        textcoords="axes fraction",
        fontsize=9,
        arrowprops={"arrowstyle": "-", "color": "0.4"},
    )
    fig.legend(
        handles=[
            Line2D(
                [],
                [],
                color=blue,
                marker="D",
                markerfacecolor="white",
                label="Fixed-budget TokenGate",
            ),
            Line2D(
                [],
                [],
                color=green,
                marker="D",
                markerfacecolor="white",
                linestyle="none",
                label="Optimistic selection using known responses",
            ),
            Line2D(
                [], [], color="0.5", linestyle="--", label=f"Fixed K={best['budget']}"
            ),
        ],
        loc="outside upper center",
        ncol=3,
        frameon=False,
        fontsize=9,
    )
    output.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "pdf", "svg"):
        fig.savefig(
            output / f"retention_opportunity.{extension}", dpi=600, bbox_inches="tight"
        )
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument(
        "--figures",
        type=Path,
        help="Also export the comparison figure and paired uncertainty.",
    )
    args = parser.parse_args()
    result = summarize(args.run)
    (args.run / "opportunity.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    if args.figures is not None:
        plot_opportunity(result, args.figures)
        (args.figures / "comparison.json").write_text(
            json.dumps(compare_selection(args.run, result), indent=2) + "\n"
        )


if __name__ == "__main__":
    main()
