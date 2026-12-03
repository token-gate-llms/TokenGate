"""Selection contracts for DynamicTokenGate, independent of model execution."""

import pytest
import torch

from tokengate.e2e_gate.gate_module.retention import select_indices


def test_nonnegative_and_stable_topk():
    scores = torch.tensor([-1.0, 0.0, 2.0, 2.0], requires_grad=True)
    assert select_indices(scores).tolist() == [1, 2, 3]
    assert select_indices(scores, mode="fixed", count=1).tolist() == [2]
    assert select_indices(scores, mode="full").tolist() == [0, 1, 2, 3]
    assert not select_indices(scores).requires_grad


@pytest.mark.parametrize("scores", [[], [-3.0, -1.0]])
def test_empty_selection_is_allowed(scores):
    selected = select_indices(torch.tensor(scores))
    assert selected.dtype == torch.long and selected.numel() == 0


def test_explicit_indices_override_rule_without_changing_scores():
    scores = torch.tensor([-1.0, -2.0, 1.0])
    assert select_indices(scores, indices=torch.tensor([1, 0])).tolist() == [0, 1]
    assert scores.tolist() == [-1, -2, 1]


@pytest.mark.parametrize(
    "indices",
    [torch.tensor([1, 1]), torch.tensor([-1]), torch.tensor([3]), torch.tensor([1.0])],
)
def test_invalid_indices_fail(indices):
    with pytest.raises(ValueError):
        select_indices(torch.ones(3), indices=indices)


@pytest.mark.parametrize("scores", [torch.tensor([float("nan")]), torch.ones(3, 2)])
def test_invalid_scores_fail(scores):
    with pytest.raises(ValueError):
        select_indices(scores)


def test_nonnegative_checkpoint_round_trip(tmp_path):
    from transformers import Qwen3Config, Qwen3ForCausalLM

    from tokengate.e2e_gate.gate_module.e2e_gate_module import (
        E2EGate,
        load_gate,
        save_gate,
    )
    from tokengate.e2e_gate.gate_module.gate_forward import build_gate_branch

    config = Qwen3Config(
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        vocab_size=32,
    )
    model = Qwen3ForCausalLM(config)
    gate = E2EGate(16, n_heads=2, n_layers_bias=1, selection_mode="nonnegative")
    build_gate_branch(model, gate, 0)
    path = str(tmp_path / "gate.pt")
    save_gate(gate, path, metadata={"gate_layer": 0})
    restored, metadata = load_gate(path)
    assert restored.selection_mode == "nonnegative" and metadata["gate_layer"] == 0
    for name, value in gate.state_dict().items():
        torch.testing.assert_close(restored.state_dict()[name], value)


def test_raw_scores_control_selection_not_normalized_biases():
    from types import SimpleNamespace

    from tokengate.e2e_gate.gate_module.gate_forward import _select_indices

    indices = _select_indices(
        torch.tensor([-100.0, 100.0]),
        1,
        SimpleNamespace(selection_mode="nonnegative"),
        raw_scores=torch.tensor([[1.0], [-1.0]]),
    )
    assert indices.tolist() == [0]
