"""Retention updates must leave the released attention computation unchanged."""

from types import SimpleNamespace

import pytest
import torch
from transformers.models.qwen3.modeling_qwen3 import Qwen3MLP

from tokengate.e2e_gate.gate_module.e2e_gate_module import (
    E2EGate,
    load_gate,
    save_gate,
    to_cast_linears,
)
from tokengate.e2e_gate.gate_module.gate_forward import (
    _select_indices,
    gate_branch_hs,
)
from tokengate.e2e_gate.gate_module.retention_readout import (
    enable_retention_readout,
    retention_scores,
)


def make_gate():
    torch.manual_seed(4)
    gate = E2EGate(8, n_heads=2, n_layers_bias=2)
    gate.gate_branch = Qwen3MLP(
        SimpleNamespace(hidden_size=8, intermediate_size=16, hidden_act="silu")
    )
    gate.gate_branch.down_proj = torch.nn.Linear(16, 1, bias=False)
    to_cast_linears(gate.gate_branch)
    model = SimpleNamespace(
        model=SimpleNamespace(
            layers=[SimpleNamespace(post_attention_layernorm=torch.nn.Identity())]
        )
    )
    return gate, model


def test_readout_updates_change_selection_but_not_attention():
    gate, model = make_gate()
    hidden = torch.randn(1, 20, 8)
    original = gate_branch_hs(gate, model, 0, hidden)
    bias = gate(original[0]).detach().clone()
    enable_retention_readout(gate)
    packed = gate_branch_hs(gate, model, 0, hidden)
    torch.testing.assert_close(packed[..., :1], original, rtol=0, atol=0)
    torch.testing.assert_close(retention_scores(gate, packed), original, rtol=0, atol=0)
    assert not gate(packed[0]).requires_grad
    optimizer = torch.optim.SGD(gate.retention_readout.parameters(), lr=1)
    loss = torch.nn.functional.binary_cross_entropy_with_logits(
        retention_scores(gate, packed), torch.ones_like(original)
    )
    loss.backward()
    assert all(p.grad is None for p in gate.gate_branch.parameters())
    assert all(p.grad is not None for p in gate.retention_readout.parameters())
    optimizer.step()
    after = gate_branch_hs(gate, model, 0, hidden)
    assert not torch.equal(retention_scores(gate, after), original)
    torch.testing.assert_close(gate(after[0]), bias, rtol=0, atol=0)
    with torch.no_grad():
        gate.retention_readout.bias.fill_(-100)
    scores = gate_branch_hs(gate, model, 0, hidden)[0]
    assert (
        _select_indices(
            gate.aggregate(gate(scores)), 20, gate, raw_scores=scores
        ).numel()
        == 0
    )
    assert (
        _select_indices(
            None, 20, gate, raw_scores=scores, selection_mode="full"
        ).numel()
        == 20
    )


def test_checkpoint_round_trip_preserves_both_outputs(tmp_path):
    gate, model = make_gate()
    enable_retention_readout(gate)
    with torch.no_grad():
        gate.retention_readout.bias.fill_(1.2)
    path = tmp_path / "gate.pt"
    save_gate(gate, str(path))
    loaded, _ = load_gate(str(path))
    hidden = torch.randn(1, 9, 8)
    torch.testing.assert_close(
        gate_branch_hs(loaded, model, 0, hidden),
        gate_branch_hs(gate, model, 0, hidden),
        rtol=0,
        atol=0,
    )
    assert loaded.selection_mode == "nonnegative"
    assert all(not p.requires_grad for p in loaded.gate_branch.parameters())
    with pytest.raises(ValueError, match="already initialized"):
        enable_retention_readout(loaded)
    with pytest.raises(ValueError, match="two score columns"):
        loaded(torch.zeros(3, 1))


def test_trainer_cli_preserves_readout_configuration():
    from tokengate.e2e_gate.train.train_e2e_gate import build_parser
    from tokengate.trainer import TokenGateConfig, TokenGateTrainer

    config = TokenGateConfig(
        base_model="Qwen/Qwen3.5-2B",
        gate_layer=3,
        output_dir="unused",
        learning_rate=1e-4,
        epochs=1,
        k_eval=[],
        lora_rank=16,
        lora_alpha=32,
        lora_lr=1e-4,
        lora_targets=["q_proj", "v_proj"],
        num_gpus=1,
        selection_mode="nonnegative",
        phase2_loguniform=False,
        reference_cache="frozen-references",
        retention_objective="disarm",
        separate_retention_readout=True,
        extra_args=["--resume-gate", "released.pt", "--resume-lora", "adapter.pt"],
    )
    trainer = TokenGateTrainer(config, train_dataset="niah_kamradt/niah_kamradt")
    parsed = build_parser().parse_args(trainer._trainer_args())
    assert parsed.separate_retention_readout
    assert parsed.reference_cache == "frozen-references"
    assert parsed.retention_objective == "disarm"


def test_discrete_readout_learns_without_direct_attention_gradients(monkeypatch):
    from tokengate.e2e_gate.train import discrete_selection as discrete
    from tokengate.e2e_gate.train import verified_selection as verified

    model = torch.nn.Linear(1, 1).requires_grad_(False)
    gate, _ = make_gate()
    enable_retention_readout(gate)
    features = torch.randn(3, 16)
    first = torch.tensor([[True], [False], [True]])
    second = ~first
    monkeypatch.setattr(discrete, "sample_pair", lambda *a, **kw: (first, second))

    def response(_model, gate, item, _layer, _lora, output, *, retention_sampler=None):
        scores = gate.retention_readout(features)
        if output is not None:
            output.append(scores)
        indices = item.get("retained_indices", torch.arange(3))
        if retention_sampler is not None:
            indices = retention_sampler(scores.detach(), 0)
        return torch.tensor(float(indices.numel()))

    monkeypatch.setattr(verified, "_response_loss", response)
    discrete.backward_discrete_batch(
        model,
        gate,
        [{}],
        0,
        generator=torch.Generator(),
        retention_cost=0,
    )
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all()
        for p in gate.retention_readout.parameters()
    )
    assert gate.retention_readout.bias.grad.abs().sum() > 0
