"""A learned prompt-level cutoff over an unchanged released token ranking."""

import math

import torch
from torch import nn


class RetentionCutoff(nn.Module):
    """Predict one cutoff from article scores, with no answers or requested K.

    Scores are divided by their prompt RMS solely for selection. The released
    attention biases never use this normalization or this module. The adaptive
    comparator is a linear readout of score-distribution and length features;
    the global comparator learns one shared scalar in these normalized units.
    """

    def __init__(self, mode: str):
        super().__init__()
        if mode not in ("global", "adaptive"):
            raise ValueError("cutoff mode must be global or adaptive")
        self.mode = mode
        self.bias = nn.Parameter(torch.zeros(()))
        self.weight = nn.Parameter(torch.zeros(8)) if mode == "adaptive" else None

    def forward(self, scores: torch.Tensor) -> torch.Tensor:
        if scores.ndim != 2 or scores.shape[1] != 1:
            raise ValueError("cutoff requires one article's scalar scores")
        values = scores.detach().float()
        if not values.numel():
            return values - self.bias
        if not torch.isfinite(values).all():
            raise ValueError("nonfinite frozen ranking scores")
        values = values / values.square().mean().sqrt().clamp_min(1e-6)
        cutoff = self.bias
        if self.weight is not None:
            q = torch.quantile(values.flatten(), values.new_tensor([.1, .5, .9, .99]))
            features = torch.cat((q, torch.stack((values.mean(), values.std(unbiased=False),
                values.max(), values.new_tensor(math.log1p(values.numel()) / 10)))))
            cutoff = cutoff + self.weight.dot(features)
        return values - cutoff


def enable_retention_cutoff(gate, mode: str) -> None:
    """Freeze the complete reference path and attach only a cutoff predictor."""
    if getattr(gate, "retention_cutoff", None) is not None:
        raise ValueError("retention cutoff is already initialized")
    if getattr(gate, "retention_readout", None) is not None:
        raise ValueError("cutoff and separate token readout are mutually exclusive")
    if gate.gate_branch is None or gate.gate_branch.down_proj.weight.shape[0] != 1:
        raise ValueError("cutoff requires the released scalar scoring projection")
    gate.requires_grad_(False)
    gate.retention_cutoff = RetentionCutoff(mode).to(gate.gate_branch.down_proj.weight.device)
    gate.selection_mode = "nonnegative"


def cutoff_candidates(scores: torch.Tensor) -> list[torch.Tensor]:
    """Generate independently verified masks, closing every boundary score tie.

    Counts are training search probes, never inference inputs. Include the
    current deployed mask, a finite grid and full retention. A scalar cutoff
    cannot split a tied score group, so labels must not do so either.
    """
    values = scores.detach().float().flatten()
    if not values.numel() or not torch.isfinite(values).all():
        raise ValueError("cutoff supervision requires finite nonempty scores")
    length = values.numel()
    predicted = int((values >= 0).sum())
    counts = {0, 16, 64, 128, 256, 512, 2048, length, predicted}
    ordered = values.sort(descending=True).values
    choices = {}
    for count in sorted(min(length, n) for n in counts):
        selected = ((values >= ordered[count - 1]).nonzero(as_tuple=True)[0]
                    if count else torch.empty(0, dtype=torch.long, device=values.device))
        choices[selected.numel()] = selected
    return [choices[count] for count in sorted(choices)]


def cutoff_interval_loss(scores: torch.Tensor, selected: torch.Tensor) -> torch.Tensor:
    """Move the predicted cutoff into the verified mask's representable interval.

    Each prompt has one target interval, avoiding token-label imbalance. All
    masks are checked independently; preservation need not be monotone in count.
    Full and empty masks use a small positive margin in normalized score units.
    """
    values = scores.flatten().float()
    if not values.numel():
        raise ValueError("cutoff interval requires a nonempty article")
    keep = torch.zeros(values.numel(), dtype=torch.bool, device=values.device)
    keep[selected] = True
    if keep.all():
        return torch.relu(1e-3 - values.min()).square()
    if not keep.any():
        return torch.relu(values.max() + 1e-3).square()
    smallest_kept, largest_removed = values[keep].min(), values[~keep].max()
    if not smallest_kept.detach() > largest_removed.detach():
        raise ValueError("verified mask is not representable by a scalar cutoff")
    return ((smallest_kept + largest_removed) / 2).square()
