"""Choose prunable-token indices from the scoring network's raw outputs.

Indices are relative to the prunable span and returned in input order. These
discrete choices are detached; training supervises the raw scores separately.
Protected prompt tokens are added by the shared forward path.
"""

import torch


def select_indices(
    raw_scores: torch.Tensor,
    *,
    mode: str = "nonnegative",
    count: int | None = None,
    indices: torch.Tensor | None = None,
) -> torch.Tensor:
    """Select tokens without changing the scores or checkpoint configuration.

    Args:
        raw_scores: Finite scalar scores shaped ``[tokens]`` or ``[tokens, 1]``.
        mode: ``nonnegative``, ``fixed`` (top scores), or ``full``.
        count: Nonnegative retained count for ``fixed``, capped at span length.
        indices: Optional explicit, unique span-relative indices overriding mode.

    Returns:
        Detached int64 indices on the scores' device, sorted by input position.

    Raises:
        ValueError: Scores, indices, mode, or count violate the contract.
    """
    scores = raw_scores.detach()
    if scores.ndim == 2 and scores.shape[-1] == 1:
        scores = scores[:, 0]
    if scores.ndim != 1 or not torch.isfinite(scores).all():
        raise ValueError("raw_scores must contain one finite scalar per token")
    if indices is not None:
        selected = torch.as_tensor(indices, device=scores.device)
        if selected.ndim != 1 or selected.dtype != torch.long:
            raise ValueError("retained indices must be a one-dimensional int64 tensor")
        if ((selected < 0) | (selected >= scores.numel())).any():
            raise ValueError("retained indices must lie within the prunable span")
        if selected.unique().numel() != selected.numel():
            raise ValueError("retained indices must be unique")
        return selected.detach().sort().values
    if mode == "full":
        return torch.arange(scores.numel(), device=scores.device)
    if mode == "nonnegative":
        return (scores >= 0).nonzero(as_tuple=True)[0]
    if mode == "fixed":
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ValueError("fixed selection requires a nonnegative integer count")
        # Stable sorting resolves tied scores by their original token position.
        return scores.argsort(descending=True, stable=True)[:count].sort().values
    raise ValueError(f"unknown selection mode {mode!r}")
