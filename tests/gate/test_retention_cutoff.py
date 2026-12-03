"""A cutoff may change retention, but never ranking or the reference path."""

import pytest
import torch

from tests.gate.test_retention_readout import make_gate
from tokengate.e2e_gate.gate_module.e2e_gate_module import load_gate, save_gate
from tokengate.e2e_gate.gate_module.gate_forward import gate_branch_hs, _select_indices
from tokengate.e2e_gate.gate_module.retention_readout import retention_scores
from tokengate.e2e_gate.gate_module.retention_cutoff import (
    RetentionCutoff, enable_retention_cutoff, cutoff_candidates, cutoff_interval_loss,
)


@pytest.mark.parametrize('mode', ['global', 'adaptive'])
def test_cutoff_freezes_reference_and_roundtrips(tmp_path, mode):
    gate, model = make_gate()
    hidden = torch.randn(1, 40, 8)
    before = gate_branch_hs(gate, model, 0, hidden)[0]
    bias = gate(before).detach().clone()
    enable_retention_cutoff(gate, mode)
    raw = gate_branch_hs(gate, model, 0, hidden)[0]
    torch.testing.assert_close(raw, before, rtol=0, atol=0)
    logits = retention_scores(gate, raw)
    selected = cutoff_candidates(logits)[1]
    cutoff_interval_loss(logits, selected).backward()
    trainable = [(name, p) for name, p in gate.named_parameters() if p.requires_grad]
    assert all(name.startswith('retention_cutoff.') for name, _ in trainable)
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for _, p in trainable)
    assert any(p.grad.abs().sum() > 0 for _, p in trainable)
    with torch.no_grad():
        gate.retention_cutoff.bias.fill_(100)
    assert _select_indices(None, 40, gate, raw_scores=raw, selection_mode='nonnegative').numel() == 0
    assert _select_indices(None, 40, gate, raw_scores=raw, selection_mode='full').numel() == 40
    torch.testing.assert_close(gate(raw), bias, rtol=0, atol=0)
    checkpoint = tmp_path / 'gate.pt'
    save_gate(gate, str(checkpoint))
    loaded, _ = load_gate(str(checkpoint))
    torch.testing.assert_close(retention_scores(loaded, raw), retention_scores(gate, raw), rtol=0, atol=0)
    assert loaded.retention_cutoff.mode == mode
    assert all(not p.requires_grad for p in loaded.gate_branch.parameters())


def test_verified_interval_recovers_exact_deployed_mask():
    cutoff = RetentionCutoff('global')
    raw = torch.tensor([[-3.], [-1.], [1.], [2.]])
    selected = torch.tensor([3])
    optimizer = torch.optim.SGD(cutoff.parameters(), lr=.5)
    cutoff_interval_loss(cutoff(raw), selected).backward()
    optimizer.step()
    assert (cutoff(raw).flatten() >= 0).nonzero(as_tuple=True)[0].tolist() == selected.tolist()
    assert cutoff_interval_loss(cutoff(raw), selected).item() < 1e-12


def test_candidate_masks_never_split_score_ties():
    values = torch.tensor([-1.] * 10 + [.2] * 10 + [1.] * 10)
    candidates = cutoff_candidates(values)
    assert candidates[0].numel() == 0 and candidates[-1].numel() == 30
    for indices in candidates:
        mask = torch.zeros(30, dtype=torch.bool)
        mask[indices] = True
        for value in values.unique():
            assert mask[values == value].unique().numel() == 1
    with pytest.raises(ValueError, match='not representable'):
        cutoff_interval_loss(values, torch.tensor([29]))


def test_cutoff_is_permutation_equivariant_and_has_full_fallback():
    cutoff = RetentionCutoff('adaptive')
    with torch.no_grad():
        cutoff.weight.copy_(torch.linspace(-.1, .1, 8))
    raw = torch.randn(60, 1)
    order = torch.randperm(60)
    torch.testing.assert_close(cutoff(raw)[order], cutoff(raw[order]))
    assert torch.equal(raw.flatten().argsort(), cutoff(raw).flatten().argsort())
    with torch.no_grad():
        cutoff.bias.fill_(-100)
    assert (cutoff(raw) >= 0).all()
    assert not cutoff_interval_loss(cutoff(raw), torch.arange(60)).item()


def test_cutoff_configuration_reaches_the_existing_trainer():
    from tokengate.trainer import TokenGateConfig, TokenGateTrainer
    from tokengate.e2e_gate.train.train_e2e_gate import build_parser, _validate_dynamic_args

    cfg = TokenGateConfig(base_model='Qwen/Qwen3.5-2B', gate_layer=3, output_dir='unused',
        learning_rate=.01, epochs=1, k_eval=[], lora_rank=16, lora_alpha=32, lora_lr=.01,
        lora_targets=['q_proj','v_proj'], num_gpus=1, selection_mode='nonnegative',
        phase2_loguniform=False, reference_cache='frozen-references', retention_cutoff='adaptive',
        extra_args=['--resume-gate','released.pt','--resume-lora','adapter.pt'])
    args = build_parser().parse_args(TokenGateTrainer(cfg, train_dataset='niah_kamradt/niah_kamradt')._trainer_args())
    _validate_dynamic_args(args)
    assert args.retention_cutoff == 'adaptive'
    args.retention_objective = 'disarm'
    with pytest.raises(ValueError, match='verified frozen'):
        _validate_dynamic_args(args)
