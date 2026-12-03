"""Guard sweep coverage and nonmonotone oracle selection."""

import json

import pytest

from benchmarks.retention_opportunity import summarize


def test_smallest_success_is_not_assumed_monotone(tmp_path):
    manifest = {
        "status": "complete",
        "ids": ["x"],
        "split": "val",
        "config": {"k_values": [0, 64, 100, 200], "repeats": 3},
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    rows = [
        {
            "method": "fixed",
            "budget": budget,
            "id": "x",
            "reference_complete": True,
            "agreement": budget in (64, 200, "full"),
            "token_ids": [7, 2] if budget in (64, 200, "full") else [8, 2],
            "ttft_repeats_s": [0.1, 0.2, 0.3],
            "acc": 1,
            "n_retained": count,
        }
        for budget, count in [("full", 1000), (0, 0), (64, 64), (100, 100), (200, 200)]
    ]
    output = tmp_path / "measurements.jsonl"
    output.write_text("\n".join(map(json.dumps, rows)))
    result = summarize(tmp_path)
    assert result["selected_budgets"] == {"x": 64}
    output.write_text("\n".join(map(json.dumps, rows[:-1])))
    with pytest.raises(ValueError, match="every arm"):
        summarize(tmp_path)
