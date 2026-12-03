"""Input-level accuracy, timing aggregation, and empirical Pareto membership."""

import json

import pytest

from benchmarks.adaptive_results import pareto_indices, summarize_runs


def write_run(path):
    path.mkdir()
    manifest = {
        "status": "complete",
        "ids": ["a", "b"],
        "input_sha256": "inputs",
        "source_sha256": {"runner": "source"},
        "split": "test",
        "limited": False,
        "config": {
            "base_model": "Qwen/Qwen3.5-2B",
            "task": "niah_kamradt",
            "gate_layer": 3,
            "gate_attn": "flex",
            "k_values": [64],
            "max_new_tokens": 20,
            "repeats": 3,
            "seed": 0,
        },
    }
    (path / "manifest.json").write_text(json.dumps(manifest))
    rows = []
    for method, budget in [
        ("fixed", 64),
        ("fixed", "full"),
        ("dynamic", "full"),
        ("dynamic", "automatic"),
    ]:
        for sample_id, times, correct in [
            ("a", [0.1, 0.2, 0.9], 1),
            ("b", [0.3, 0.4, 0.8], 0),
        ]:
            rows.append(
                {
                    "id": sample_id,
                    "group": sample_id,
                    "method": method,
                    "budget": budget,
                    "ttft_repeats_s": times,
                    "final_repeats_s": times,
                    "acc": correct,
                    "n_retained": 64,
                    "agreement": bool(correct),
                    "token_ids": [1, 2],
                }
            )
    (path / "measurements.jsonl").write_text("\n".join(map(json.dumps, rows)))
    return rows


def test_input_means_and_medians(tmp_path):
    path = tmp_path / "run"
    write_run(path)
    summaries = summarize_runs([path], bootstrap_samples=30)
    assert len(summaries) == 4
    for row in summaries:
        assert row["samples"] == 2 and row["accuracy"] == 50
        assert row["latency_ms"] == pytest.approx(300)
        assert row["agreement"] == 0.5


def test_nonmonotone_frontier():
    points = [
        {"latency_ms": x, "accuracy": y}
        for x, y in [(10, 70), (20, 60), (30, 90), (40, 90), (5, 50)]
    ]
    assert pareto_indices(points) == [4, 0, 2]


@pytest.mark.parametrize("problem", ["missing", "duplicate", "timing"])
def test_invalid_evidence_fails(tmp_path, problem):
    path = tmp_path / "run"
    rows = write_run(path)
    if problem == "missing":
        rows.pop()
    elif problem == "duplicate":
        rows.append(rows[0])
    else:
        rows[0]["ttft_repeats_s"][0] = float("nan")
    (path / "measurements.jsonl").write_text("\n".join(map(json.dumps, rows)))
    with pytest.raises(ValueError):
        summarize_runs([path])


def test_seed_reruns_are_not_independent(tmp_path):
    path = tmp_path / "run"
    write_run(path)
    with pytest.raises(ValueError, match="duplicate training seed"):
        summarize_runs([path, path])


def test_benchmark_worker_uses_explicit_modes_and_raw_ids(monkeypatch):
    from types import SimpleNamespace

    from benchmarks import run_benchmark as runner
    from tokengate.e2e_gate.bench import benchmark_gate_e2e
    from tokengate.e2e_gate.decode import gate_decode

    gate = SimpleNamespace(selection_mode="nonnegative")
    monkeypatch.setattr(
        benchmark_gate_e2e, "load_gate_model", lambda *a, **kw: (None, gate, None)
    )
    monkeypatch.setattr(runner, "_TOK", SimpleNamespace(eos_token_id=2), raising=False)
    modes = []
    memory_resets = []
    monkeypatch.setattr(
        runner.torch.cuda,
        "reset_peak_memory_stats",
        lambda: memory_resets.append(len(modes)),
    )
    monkeypatch.setattr(runner.torch.cuda, "max_memory_allocated", lambda: 1024)

    def generate(*args, **kwargs):
        modes.append(kwargs["selection_mode"])
        return SimpleNamespace(
            token_ids=[[7, 2]],
            answers=["answer"],
            K_clampeds=[1],
            n_kepts=[3],
            prefill_s=0.1,
            decode_s=0.2,
        )

    monkeypatch.setattr(gate_decode, "generate_batch", generate)
    meta = {
        "prompt_ids": [1, 2, 3, 4],
        "article_start": 1,
        "article_end": 3,
        "sample": {
            "id": "a",
            "article": "context\nQuestion: query",
            "target": "answer",
        },
    }
    task = SimpleNamespace(evaluate=lambda answer, target: float(answer == target))
    result = runner._tokengate_arm(
        "Qwen",
        "gate.pt",
        3,
        "flex",
        [meta],
        task,
        [],
        3,
        dynamic=True,
        repeats=2,
        warmups=1,
        measure_memory=True,
    )
    assert modes == ["full"] * 3 + ["nonnegative"] * 3
    assert result["automatic"][0]["agreement"] is True
    assert result["automatic"][0]["n_retained"] == 1
    assert memory_resets == [1, 4]
    assert result["automatic"][0]["peak_allocated_bytes"] == 1024
