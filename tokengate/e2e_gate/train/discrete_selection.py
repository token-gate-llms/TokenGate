"""Antithetic Bernoulli sampling and DisARM selection gradients.

These helpers estimate the distributional gradient of an expected response
loss. Callers must also backpropagate the mean response loss through its direct
dependence on the scores (for example, TokenGate's attention biases).

Reference: Dong et al., DisARM, https://arxiv.org/abs/2006.10680.
"""

import math

import torch


def sample_pair(
    scores: torch.Tensor, *, generator: torch.Generator | None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample two antithetic keep masks, each with sigmoid(scores) marginals."""
    probabilities = scores.detach().float().sigmoid()
    uniform = torch.rand(
        scores.shape, device=scores.device, dtype=torch.float32, generator=generator
    )
    return uniform < probabilities, (1 - uniform) < probabilities


def disarm_gradient(
    scores: torch.Tensor,
    first: torch.Tensor,
    second: torch.Tensor,
    first_loss: torch.Tensor,
    second_loss: torch.Tensor,
) -> torch.Tensor:
    """Return detached per-score gradients from two scalar response losses.

    The masks must be an antithetic pair from ``sample_pair`` evaluated at the
    same parameters. The analytic expected-count penalty is differentiated
    separately, rather than included in these Monte Carlo loss differences.
    """
    if first.shape != scores.shape or second.shape != scores.shape:
        raise ValueError("scores and both masks must have identical shapes")
    if first.dtype != torch.bool or second.dtype != torch.bool:
        raise ValueError("retention masks must be boolean")
    if first_loss.numel() != 1 or second_loss.numel() != 1:
        raise ValueError("each response loss must be scalar")
    with torch.no_grad():
        direction = first.to(scores.dtype) - second.to(scores.dtype)
        return 0.5 * (first_loss - second_loss) * direction * scores.abs().sigmoid()


def backward_discrete_batch(
    model,
    gate,
    batch_data: list[dict],
    gate_layer: int,
    *,
    generator: torch.Generator | None,
    retention_cost: float,
    anchor_weight: float = 1.0,
    grad_accum: int = 1,
) -> dict[str, float]:
    """Backpropagate paired response losses, DisARM, count cost and full anchor.

    Each record contains the prompt followed by a cached, complete response
    from the frozen reference checkpoint. Backbone and adapters must be frozen.
    The first candidate samples both masks from prompt-only scores. Candidate
    graphs are freed sequentially; the second supplies the distributional and
    analytic count gradients. No optimizer step occurs in this function.
    """
    from tokengate.e2e_gate.train.verified_selection import (
        _response_loss,
        deterministic_responses,
    )

    if not batch_data or grad_accum < 1:
        raise ValueError("nonempty batches and positive accumulation required")
    if any(not math.isfinite(x) or x < 0 for x in (retention_cost, anchor_weight)):
        raise ValueError(
            "retention cost and anchor weight must be finite and nonnegative"
        )
    if any(parameter.requires_grad for parameter in model.parameters()):
        raise ValueError("discrete retention requires a frozen backbone and adapters")
    totals = dict.fromkeys(
        (
            "response_loss",
            "anchor_loss",
            "expected_count",
            "predicted_count",
            "sampled_count",
        ),
        0.0,
    )
    scale = 1 / (len(batch_data) * grad_accum)
    with deterministic_responses(model, gate):
        for item in batch_data:
            pair = []

            def sample(scores, _index, pair=pair):
                pair.extend(sample_pair(scores, generator=generator))
                return pair[0].reshape(-1).nonzero(as_tuple=True)[0]

            first_loss = _response_loss(
                model, gate, item, gate_layer, -1, None, retention_sampler=sample
            )
            first_value = first_loss.detach()
            if first_loss.requires_grad:
                (first_loss * (0.5 * scale)).backward()
            del first_loss
            scores_out = []
            second_loss = _response_loss(
                model,
                gate,
                {
                    **item,
                    "retained_indices": pair[1].reshape(-1).nonzero(as_tuple=True)[0],
                },
                gate_layer,
                -1,
                scores_out,
            )
            scores = scores_out[0]
            gradient = disarm_gradient(scores, *pair, first_value, second_loss.detach())
            expected_count = scores.float().sigmoid().sum()
            surrogate = (scores * gradient).sum()
            (
                scale
                * (0.5 * second_loss + surrogate + retention_cost * expected_count)
            ).backward()
            totals["response_loss"] += 0.5 * (
                first_value.item() + second_loss.detach().item()
            )
            totals["expected_count"] += expected_count.detach().item()
            totals["predicted_count"] += (scores.detach() >= 0).sum().item()
            totals["sampled_count"] += sum(mask.sum().item() for mask in pair) / 2
            del second_loss, scores_out, scores, surrogate, expected_count
            if anchor_weight:
                anchor = _response_loss(
                    model,
                    gate,
                    {**item, "selection_mode": "full"},
                    gate_layer,
                    -1,
                    None,
                )
                if anchor.requires_grad:
                    (anchor * (anchor_weight * scale)).backward()
                totals["anchor_loss"] += anchor.detach().item()
                del anchor
    means = {name: value / len(batch_data) for name, value in totals.items()}
    means["loss"] = (
        means["response_loss"]
        + retention_cost * means["expected_count"]
        + anchor_weight * means["anchor_loss"]
    )
    return means
