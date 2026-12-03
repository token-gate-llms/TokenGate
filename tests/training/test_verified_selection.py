"""Verified candidate labels, objective gradients, and restorable sampling."""

import random
from unittest.mock import patch

import pytest
import torch

from tokengate.e2e_gate.train import verified_selection as verified


def test_nonmonotone_correctness_selects_smallest_success():
    candidates = [torch.arange(count) for count in [200, 100, 64]]
    checked = []

    def generate(indices):
        checked.append(indices.numel())
        return [7, 2] if indices.numel() != 100 else [8, 2]

    result = verified.verify_candidates(
        [7, 2], candidates, generate, full_count=200, eos_token_id=2
    )
    assert result.selected.numel() == 64
    assert checked == [200, 100, 64]


def test_truncated_reference_has_no_labels():
    def generate(_):
        raise AssertionError("candidates must not run against an incomplete reference")

    result = verified.verify_candidates(
        [7], [torch.arange(3)], generate, full_count=3, eos_token_id=2
    )
    assert result.selected is None and result.correct == []


def test_full_retention_mismatch_stops_verification():
    with pytest.raises(ValueError, match="own reference"):
        verified.verify_candidates(
            [7, 2], [torch.arange(3)], lambda _: [8, 2], full_count=3, eos_token_id=2
        )


def test_candidate_sampling_restores_and_uses_score_ranking():
    scores = torch.arange(-10, 11).float() / 5
    rng = random.Random(14)
    saved = rng.getstate()
    first = verified.propose_candidates(scores, rng)
    rng.setstate(saved)
    second = verified.propose_candidates(scores, rng)
    assert [item.tolist() for item in first] == [item.tolist() for item in second]
    counts = [item.numel() for item in first]
    assert {11, 5, 21} <= set(counts)
    assert len(counts) == len(set(counts))
    for indices in first:
        assert indices.tolist() == list(range(21 - indices.numel(), 21))


def test_frozen_reference_regression_does_not_create_false_labels():
    result = verified.verify_candidates(
        [7, 2],
        [torch.arange(3)],
        lambda _: [8, 2],
        full_count=3,
        eos_token_id=2,
        require_full_match=False,
    )
    assert result.selected is None and result.correct == [False]


def test_balancing_equalizes_present_classes_and_handles_empty_classes():
    scores = torch.zeros(100, requires_grad=True)
    verified.selection_loss(scores, torch.tensor([0]), balanced=True).backward()
    torch.testing.assert_close(scores.grad[0], torch.tensor(-0.25))
    torch.testing.assert_close(scores.grad[1:].sum(), torch.tensor(0.25))
    for selected in (torch.tensor([], dtype=torch.long), torch.arange(100)):
        loss = verified.selection_loss(scores, selected, balanced=True)
        assert torch.isfinite(loss)


def test_discrete_cli_requires_frozen_initialization_and_cache():
    from tokengate.e2e_gate.train.train_e2e_gate import (
        _validate_dynamic_args,
        build_parser,
    )

    parser = build_parser()
    command = [
        "--gate-layer", "3", "--output-dir", "/tmp/qualification",
        "--gate-selection",
        "nonnegative",
        "--attn-backends",
        "flex",
        "--retention-objective",
        "disarm",
        "--retention-cost",
        "1e-5",
    ]
    with pytest.raises(ValueError, match="reference-cache"):
        _validate_dynamic_args(parser.parse_args(command))
    command += [
        "--reference-cache",
        "/tmp/references",
        "--resume-gate",
        "/tmp/gate.pt",
        "--resume-lora",
        "/tmp/lora.pt",
        "--lora-rank",
        "16",
    ]
    _validate_dynamic_args(parser.parse_args(command))


def test_selection_loss_moves_scores_toward_verified_membership():
    scores = torch.zeros(4, 1, requires_grad=True)
    verified.selection_loss(scores, torch.tensor([0, 2])).backward()
    torch.testing.assert_close(
        scores.grad[:, 0], torch.tensor([-0.125, 0.125, -0.125, 0.125])
    )


def test_sequential_objective_matches_direct_autograd():
    model = torch.nn.Linear(2, 1, bias=False)
    gate = torch.nn.Linear(2, 1, bias=False)
    item = {
        "input_ids": [1, 2, 3, 4],
        "ctx_len": 3,
        "n_ans": 1,
        "article_start": 1,
        "article_end": 3,
        "K": 2,
    }
    selected = torch.tensor([1])
    evidence = verified.Verification(
        [4, 0],
        [torch.arange(0), selected, torch.arange(2)],
        [False, True, True],
        selected,
    )

    def loss_fn(model, gate, record, _layer, _lora, scores_out):
        scores = gate.weight.T + 2 * model.weight.T  # selection gradients reach both
        if scores_out is not None:
            scores_out.append(scores)
        return scores.square().mean() + len(record.get("retained_indices", [0, 1])) / 10

    def reference_backward(model, gate, item, evidence, layer, lora, accumulation):
        losses = [
            loss_fn(model, gate, {**item, "retained_indices": idx}, layer, lora, None)
            for idx in evidence.candidates[:-1]
        ]
        mean_loss = sum(losses) / len(losses)
        (mean_loss / accumulation).backward()
        return mean_loss.item()

    with (
        patch.object(verified, "_verify_input", return_value=(evidence, 1)),
        patch.object(verified, "_response_loss", side_effect=loss_fn),
        patch.object(verified, "_backward_reference", side_effect=reference_backward),
    ):
        result = verified.backward_verified_batch(
            model,
            gate,
            None,
            [item, item],
            0,
            rng=random.Random(0),
            max_new_tokens=3,
            selection_loss_weight=2.0,
            grad_accum=3,
        )
    actual = [parameter.grad.clone() for parameter in [model.weight, gate.weight]]
    model.zero_grad()
    gate.zero_grad()
    scores_out = []
    task_loss = loss_fn(model, gate, item, 0, -1, scores_out)
    reference_loss = (
        sum(
            loss_fn(model, gate, {**item, "retained_indices": idx}, 0, -1, None)
            for idx in evidence.candidates[:-1]
        )
        / 2
    )
    expected = (
        task_loss
        + reference_loss
        + 2 * verified.selection_loss(scores_out[0], selected)
    )
    (expected / 3).backward()
    assert result["loss"] == pytest.approx(expected.item())
    for gradient, parameter in zip(actual, [model.weight, gate.weight]):
        torch.testing.assert_close(gradient, parameter.grad)
    assert model.training and gate.training


def test_dynamic_cli_and_invalid_combinations():
    from tokengate import TokenGateConfig, TokenGateTrainer
    from tokengate.e2e_gate.train.train_e2e_gate import (
        _validate_dynamic_args,
        build_parser,
    )

    config = TokenGateConfig(
        base_model="Qwen/Qwen3.5-2B",
        gate_layer=3,
        output_dir="/tmp/dynamic-test",
        learning_rate=1e-4,
        epochs=1,
        k_eval=[],
        lora_rank=0,
        selection_mode="nonnegative",
        phase2_loguniform=False,
        num_gpus=1,
    )
    trainer = TokenGateTrainer(config, train_dataset="niah_kamradt/niah_kamradt")
    args = build_parser().parse_args(trainer._trainer_args())
    _validate_dynamic_args(args)
    assert args.gate_selection == "nonnegative" and args.k_eval is None
    args.sparsity_lambda = 1
    with pytest.raises(ValueError, match="sparsity_lambda"):
        _validate_dynamic_args(args)
