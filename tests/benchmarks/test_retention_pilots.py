"""Pilot decisions use frozen answers and complete validation evidence."""

import copy
import json

import pytest

from benchmarks.retention_pilots import select, summarize
from tests.benchmarks.test_adaptive_results import write_run


def test_self_agreement_does_not_hide_changed_reference(tmp_path):
    path = tmp_path / "run"
    rows = write_run(path)
    manifest = json.loads((path / "manifest.json").read_text())
    manifest["split"] = "val"
    (path / "manifest.json").write_text(json.dumps(manifest))
    for row in rows:
        row["reference_complete"] = True
        row["agreement"] = True
        if row["method"] == "dynamic" and row["id"] == "a":
            row["token_ids"] = [99, 2]
    (path / "measurements.jsonl").write_text("\n".join(map(json.dumps, rows)))
    result = summarize(path)
    dynamic = [row for row in result["arms"] if row["method"] == "dynamic"]
    assert all(row["reference_agreement"] == 0.5 for row in dynamic)
    manifest["split"] = "test"
    (path / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="validation"):
        summarize(path)


def pilot(count=40, development_matches=170):
    def partition(n, matches):
        return {
            "samples": n,
            "incomplete_references": 0,
            "arms": [
                {"method": "dynamic", "budget": "full", "reference_matches": n},
                {
                    "method": "dynamic",
                    "budget": "automatic",
                    "reference_matches": matches,
                    "reference_agreement": matches / n,
                    "mean_retained": count,
                },
            ],
        }

    return {
        "validation": partition(50, 50),
        "development": partition(180, development_matches),
    }


def test_preservation_precedes_retention_and_full_regressions_fail():
    good = pilot(count=100, development_matches=175)
    shorter = pilot(count=20, development_matches=170)
    regressed = copy.deepcopy(shorter)
    regressed["validation"]["arms"][0]["reference_matches"] = 49
    outcome = select({"good": good, "shorter": shorter, "regressed": regressed})
    assert outcome["selected"] == "good"
    assert set(outcome["eligible"]) == {"good", "shorter"}
    assert select({"regressed": regressed})["decision"] == "investigate_before_scaling"
