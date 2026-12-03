"""Exact small-mask checks for stochastic retention gradients."""

import itertools

import pytest
import torch

from tokengate.e2e_gate.train.discrete_selection import (
    disarm_gradient,
    sample_pair,
)


def test_disarm_matches_exact_expectation_with_direct_score_dependence():
    scores = torch.tensor([-1.2, 0.0, 0.7], dtype=torch.float64, requires_grad=True)
    probabilities = scores.sigmoid()

    def loss(mask):
        z = mask.to(scores.dtype)
        return (z.sum() - 1).square() + z.prod() + (scores * z).square().sum()

    expected = sum(
        torch.where(mask, probabilities, 1 - probabilities).prod() * loss(mask)
        for values in itertools.product([False, True], repeat=3)
        for mask in [torch.tensor(values)]
    )
    exact = torch.autograd.grad(expected, scores, retain_graph=True)[0]
    regions = []
    for p in probabilities.detach().tolist():
        boundaries = sorted({0.0, p, 1 - p, 1.0})
        regions.append(
            [
                (right - left, (right + left) / 2)
                for left, right in itertools.pairwise(boundaries)
            ]
        )
    actual = torch.zeros_like(scores)
    for region in itertools.product(*regions):
        mass = torch.tensor([width for width, _ in region]).prod().item()
        uniform = torch.tensor([mid for _, mid in region], dtype=scores.dtype)
        first = uniform < probabilities.detach()
        second = 1 - uniform < probabilities.detach()
        first_loss, second_loss = loss(first), loss(second)
        direct = torch.autograd.grad(
            (first_loss + second_loss) / 2, scores, retain_graph=True
        )[0]
        actual += mass * (
            direct + disarm_gradient(scores, first, second, first_loss, second_loss)
        )
    torch.testing.assert_close(actual, exact, rtol=1e-6, atol=1e-7)


def test_pair_rng_is_restorable_and_extreme_scores_are_finite():
    scores = torch.tensor([-1000.0, 0.0, 1000.0])
    generator = torch.Generator().manual_seed(9)
    state = generator.get_state()
    first, second = sample_pair(scores, generator=generator)
    generator.set_state(state)
    repeated = sample_pair(scores, generator=generator)
    assert torch.equal(first, repeated[0]) and torch.equal(second, repeated[1])
    assert not first[0] and not second[0] and first[2] and second[2]
    gradient = disarm_gradient(
        scores, first, second, torch.tensor(3.0), torch.tensor(1.0)
    )
    assert torch.isfinite(gradient).all() and gradient[0] == gradient[2] == 0


def test_analytic_count_penalty_and_invalid_masks():
    scores = torch.tensor([-1.0, 1.0], requires_grad=True)
    scores.sigmoid().sum().backward()
    torch.testing.assert_close(scores.grad, scores.sigmoid() * (1 - scores.sigmoid()))
    with pytest.raises(ValueError, match="boolean"):
        disarm_gradient(scores, scores, scores, torch.tensor(1.0), torch.tensor(0.0))


def test_sequential_backward_preserves_both_gradient_paths(monkeypatch):
    from tokengate.e2e_gate.train import discrete_selection as discrete
    from tokengate.e2e_gate.train import verified_selection as verified

    model = torch.nn.Linear(1, 1).requires_grad_(False)
    gate = torch.nn.Linear(3, 1, bias=False)
    first, second = (
        torch.tensor([True, False, True]),
        torch.tensor([False, True, False]),
    )
    monkeypatch.setattr(discrete, "sample_pair", lambda *a, **kw: (first, second))

    def response(_model, gate, item, _layer, _lora, output, *, retention_sampler=None):
        scores = gate.weight.reshape(-1)
        if output is not None:
            output.append(scores)
        indices = item.get("retained_indices", torch.arange(3))
        if retention_sampler is not None:
            indices = retention_sampler(scores.detach(), 0)
        mask = torch.zeros(3)
        mask[indices] = 1
        return (scores * mask).square().sum() + mask.sum().square()

    monkeypatch.setattr(verified, "_response_loss", response)
    discrete.backward_discrete_batch(
        model,
        gate,
        [{}, {}],
        0,
        generator=torch.Generator(),
        retention_cost=0.03,
        anchor_weight=0.5,
        grad_accum=3,
    )
    actual = gate.weight.grad.clone()
    gate.zero_grad()
    scores = gate.weight.reshape(-1)
    values = [
        (scores * mask).square().sum() + mask.sum().square() for mask in (first, second)
    ]
    estimate = disarm_gradient(scores, first, second, *values)
    loss = (
        sum(values) / 2
        + (estimate * scores).sum()
        + 0.03 * scores.sigmoid().sum()
        + 0.5 * (scores.square().sum() + 9)
    ) / 3
    loss.backward()
    torch.testing.assert_close(actual, gate.weight.grad)
    assert gate.training and model.training
