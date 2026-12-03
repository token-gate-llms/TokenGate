"""Separate token retention from the released gate's attention biases.

Both outputs share the frozen scoring MLP features. Only the additional scalar
readout is trainable. Packed scores have reference scores in column zero and
retention logits in column one; legacy gates continue to emit one column.
"""

import torch


def enable_retention_readout(gate) -> None:
    """Initialize a retention readout from the released scalar projection."""
    from tokengate.e2e_gate.gate_module.e2e_gate_module import CastLinear

    if getattr(gate, "retention_readout", None) is not None:
        raise ValueError("retention readout is already initialized")
    if getattr(gate, "retention_cutoff", None) is not None:
        raise ValueError("cutoff and separate token readout are mutually exclusive")
    branch = gate.gate_branch
    if branch is None or branch.down_proj.weight.shape[0] != 1:
        raise ValueError("separate retention requires an absorbed scalar readout")
    if getattr(gate, "_compiled_branch_hs", None) is not None:
        raise ValueError("initialize retention before compiling or caching inference")
    gate.requires_grad_(False)
    projection = branch.down_proj
    gate.retention_readout = CastLinear.from_tensors(
        projection.weight.detach(),
        torch.zeros(1, device=projection.weight.device, dtype=torch.float32),
    )
    gate.selection_mode = "nonnegative"


def retention_scores(gate, scores: torch.Tensor) -> torch.Tensor:
    """Return only the logits used to select tokens, preserving autograd."""
    if getattr(gate, "retention_cutoff", None) is not None:
        return gate.retention_cutoff(scores)
    if getattr(gate, "retention_readout", None) is None:
        return scores
    if scores.shape[-1] != 2:
        raise ValueError("separate retention expects reference and retention columns")
    return scores[..., 1:2]


def branch_scores(gate, hidden: torch.Tensor) -> torch.Tensor:
    """Compute frozen bias scores and trainable retention logits once per token."""
    branch = gate.gate_branch
    with torch.no_grad():
        features = branch.act_fn(branch.gate_proj(hidden)) * branch.up_proj(hidden)
        reference = branch.down_proj(features)
    retained = gate.retention_readout(features)
    return torch.cat((reference, retained), dim=-1)
