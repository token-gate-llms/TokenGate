"""Compare retention pilots against the frozen checkpoint's complete responses."""

import argparse
import json
from pathlib import Path

import numpy as np

from benchmarks.adaptive_results import _read_run


def summarize(path: Path) -> dict:
    """Verify a completed run and compare every arm with the frozen reference.

    A dynamic model may change its full-retention answer while agreeing with
    itself under pruning. That self-agreement is insufficient for this check.
    """
    manifest, groups = _read_run(path)
    if manifest["split"] != "val" or manifest["limited"]:
        raise ValueError("pilot decisions require complete validation partitions")
    ids = manifest["ids"]
    reference = groups[("fixed", "full")]
    complete = [key for key in ids if reference[key].get("reference_complete")]
    reference_correct = [key for key in complete if reference[key]["acc"] == 1]
    arms = []
    for (method, budget), rows in groups.items():
        matches = sum(
            rows[key]["token_ids"] == reference[key]["token_ids"] for key in complete
        )
        arms.append(
            {
                "method": method,
                "budget": budget,
                "reference_matches": matches,
                "reference_inputs": len(complete),
                "reference_agreement": matches / len(complete) if complete else None,
                "reference_correct_inputs": len(reference_correct),
                "reference_correct_preserved": sum(
                    rows[key]["token_ids"] == reference[key]["token_ids"]
                    for key in reference_correct
                ),
                "accuracy": float(np.mean([rows[key]["acc"] for key in ids])),
                "mean_retained": float(
                    np.mean([rows[key]["n_retained"] for key in ids])
                ),
                "retained_quantiles": np.quantile(
                    [rows[key]["n_retained"] for key in ids], [0, 0.1, 0.5, 0.9, 1]
                ).tolist(),
                "ttft_ms": float(np.mean([rows[key]["ttft_s"] * 1000 for key in ids])),
                "peak_allocated_gib": max(
                    rows[key].get("peak_allocated_bytes", 0) for key in ids
                )
                / 2**30
                or None,
            }
        )
    return {
        "path": str(path),
        "samples": len(ids),
        "incomplete_references": len(ids) - len(complete),
        "input_sha256": manifest["input_sha256"],
        "arms": arms,
    }


def select(pilots: dict[str, dict]) -> dict:
    """Select on preservation and retention; never read final test responses."""

    def arm(summary, budget):
        return next(
            row
            for row in summary["arms"]
            if row["method"] == "dynamic" and row["budget"] == budget
        )

    eligible = []
    for name, partitions in pilots.items():
        validation = partitions["validation"]
        automatic = arm(validation, "automatic")
        full = arm(validation, "full")
        development = partitions["development"]
        if validation["samples"] != 50 or development["samples"] != 180:
            raise ValueError(
                "each pilot requires all 50 validation and 180 development inputs"
            )
        passed = (
            not validation["incomplete_references"]
            and not development["incomplete_references"]
            and automatic["reference_matches"] == 50
            and full["reference_matches"] == 50
            and arm(development, "full")["reference_matches"] == 180
            and automatic["mean_retained"] < 512
        )
        if passed:
            eligible.append(name)
    selected = (
        min(
            eligible,
            key=lambda name: (
                -arm(pilots[name]["development"], "automatic")["reference_agreement"],
                arm(pilots[name]["validation"], "automatic")["mean_retained"],
                arm(pilots[name]["development"], "automatic")["mean_retained"],
                name,
            ),
        )
        if eligible
        else None
    )
    return {
        "selected": selected,
        "eligible": eligible,
        "decision": "advance" if selected is not None else "investigate_before_scaling",
        "pilots": pilots,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runs",
        required=True,
        type=Path,
        help="JSON mapping recipe names to validation/development directories",
    )
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    paths = json.loads(args.runs.read_text())
    if len(paths) != 5:
        raise ValueError("the controlled comparison requires all five pilots")
    pilots = {
        name: {split: summarize(Path(path)) for split, path in partitions.items()}
        for name, partitions in paths.items()
    }
    for partition in ("validation", "development"):
        if len({pilot[partition]["input_sha256"] for pilot in pilots.values()}) != 1:
            raise ValueError("pilots were evaluated on different inputs")
    args.output.write_text(json.dumps(select(pilots), indent=2) + "\n")


if __name__ == "__main__":
    main()
