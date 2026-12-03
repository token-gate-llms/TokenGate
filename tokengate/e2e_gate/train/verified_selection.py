"""Train input-dependent retention from verified greedy responses.

Complete reference responses come from the model or a frozen checkpoint cache.
The smallest tested set reproducing the reference provides binary supervision
for the raw token scores. No verifier runs at inference.
"""

import math
import random
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch._functorch import config as functorch_config

from tokengate.e2e_gate.decode.gate_decode import generate_batch
from tokengate.e2e_gate.gate_module.gate_forward import (
    forward_backward_with_gate_multi_K_detach,
    forward_with_gate_batched,
)
from tokengate.e2e_gate.gate_module.retention import select_indices


@dataclass
class Verification:
    """Detached supervision and measurements for one input.

    ``selected`` is None when the reference did not terminate or no candidate
    matched. Candidate indices are span-relative; ``correct`` follows their
    order and includes full retention.
    """

    reference: list[int]
    candidates: list[torch.Tensor]
    correct: list[bool]
    selected: torch.Tensor | None
    ranking_scores: torch.Tensor | None = None


def propose_candidates(scores: torch.Tensor, rng: random.Random) -> list[torch.Tensor]:
    """Return distinct candidate sets in increasing retained-count order.

    Args:
        scores: Raw token scores shaped [tokens] or [tokens, 1].
        rng: The training run's restorable random generator.

    Returns:
        Detached int64 index tensors. Ties favor earlier positions.
    """
    predicted = select_indices(scores).numel()
    length = scores.numel()
    counts = {
        predicted,
        predicted // 2,
        min(length, max(1, 2 * predicted)),
        length,
        rng.randint(0, length),
    }
    return [
        select_indices(scores, mode="fixed", count=count) for count in sorted(counts)
    ]


def verify_candidates(
    reference: list[int],
    candidates: list[torch.Tensor],
    generate: Callable[[torch.Tensor], list[int]],
    *,
    full_count: int,
    eos_token_id: int,
    require_full_match: bool = True,
) -> Verification:
    """Compare complete responses, without assuming correctness is monotone.

    Args:
        reference: Unpruned greedy token IDs, including EOS when reached.
        candidates: Distinct span-relative index tensors including full retention.
        generate: Execute one retained set with an independent inference cache.
        full_count: Number of prunable tokens before selection.
        eos_token_id: Termination token used by the shared greedy decoder.
        require_full_match: Require the current full model to reproduce its own
            response. Disable when the reference comes from a frozen checkpoint.

    Returns:
        Verification with the smallest successful set, or no label on truncation.

    Raises:
        ValueError: Full retention is absent or fails to reproduce its reference.
    """
    if not any(indices.numel() == full_count for indices in candidates):
        raise ValueError("verification requires a full-retention candidate")
    if eos_token_id is None:
        raise ValueError("complete-response verification requires an EOS token")
    if not reference or reference[-1] != eos_token_id:
        return Verification(reference, candidates, [], None)
    correct = [generate(indices) == reference for indices in candidates]
    if require_full_match and any(
        not ok
        for indices, ok in zip(candidates, correct)
        if indices.numel() == full_count
    ):
        raise ValueError("full retention failed to reproduce its own reference")
    selected = min(
        (indices for indices, ok in zip(candidates, correct) if ok),
        key=lambda indices: indices.numel(),
        default=None,
    )
    return Verification(
        reference,
        candidates,
        correct,
        None if selected is None else selected.detach(),
    )


def selection_loss(
    scores: torch.Tensor, selected: torch.Tensor, *, balanced: bool = False
) -> torch.Tensor:
    """Binary cross-entropy with optional equal weighting of present classes."""
    selected = select_indices(scores, indices=selected)
    if scores.numel() == 0:
        return scores.sum() * 0
    targets = torch.zeros_like(scores.reshape(-1))
    targets[selected] = 1
    losses = F.binary_cross_entropy_with_logits(
        scores.reshape(-1).float(), targets.float(), reduction="none"
    )
    if balanced and 0 < selected.numel() < scores.numel():
        return 0.5 * (losses[targets.bool()].mean() + losses[~targets.bool()].mean())
    return losses.mean()


@contextmanager
def deterministic_responses(model, gate):
    """Disable dropout while preserving gradients and every module's mode."""
    modules = dict.fromkeys([*model.modules(), *gate.modules()])
    states = {module: module.training for module in modules}
    try:
        model.eval()
        gate.eval()
        yield
    finally:
        for module, training in states.items():
            module.training = training


def _response_loss(
    model,
    gate,
    item,
    gate_layer,
    lora_start_layer,
    scores_out,
    *,
    retention_sampler=None,
):
    """Compute mean teacher-forced response loss through the shared forward."""
    logits, mask, _ = forward_with_gate_batched(
        model,
        gate,
        [item],
        gate_layer,
        prune_phase1_kv=False,
        lora_start_layer=lora_start_layer,
        raw_scores_out=scores_out,
        answer_only=True,
        retention_sampler=retention_sampler,
    )
    labels = torch.tensor(
        item["input_ids"][item["ctx_len"] : item["ctx_len"] + item["n_ans"]],
        dtype=torch.long,
        device=logits.device,
    )
    response_logits = logits[0, mask[0]]
    if labels.numel() == 0 or response_logits.shape[0] != labels.numel():
        raise ValueError("response loss requires aligned, nonempty answer tokens")
    return F.cross_entropy(response_logits.float(), labels)


def _verify_input(
    model,
    gate,
    tokenizer,
    item,
    gate_layer,
    max_new_tokens,
    rng,
    *,
    frozen_reference=False,
):
    """Run the unpruned reference and independent autoregressive candidates."""
    prompt = item["input_ids"][: item["ctx_len"]]
    start, end = item["article_start"], item["article_end"]
    if not 0 <= start <= end < len(prompt):
        raise ValueError("verified training requires a protected final prompt token")
    raw_scores = []
    cutoff = getattr(gate, "retention_cutoff", None) is not None
    ranking_scores = [] if cutoff else None
    reference = generate_batch(
        model,
        gate,
        tokenizer,
        [prompt],
        [start],
        [end],
        gate_layer,
        end - start,
        1 if cutoff and frozen_reference else max_new_tokens,
        selection_mode="full",
        raw_scores_out=raw_scores,
        **({"reference_scores_out": ranking_scores} if cutoff else {}),
    ).token_ids[0]
    candidates = propose_candidates(raw_scores[0], rng)
    if cutoff:
        from tokengate.e2e_gate.gate_module.retention_cutoff import cutoff_candidates
        candidates = cutoff_candidates(raw_scores[0])
    if frozen_reference:
        reference = item["input_ids"][item["ctx_len"] : item["ctx_len"] + item["n_ans"]]

    def generate(indices):
        return generate_batch(
            model,
            gate,
            tokenizer,
            [prompt],
            [start],
            [end],
            gate_layer,
            indices.numel(),
            max_new_tokens,
            retained_indices=[indices],
        ).token_ids[0]

    result = verify_candidates(
        reference,
        candidates,
        generate,
        full_count=end - start,
        eos_token_id=tokenizer.eos_token_id,
        require_full_match=cutoff or not frozen_reference,
    )
    if cutoff:
        result.ranking_scores = ranking_scores[0]
    return result, select_indices(raw_scores[0]).numel()


def _backward_reference(
    model, gate, item, verification, gate_layer, lora_start_layer, grad_accum
):
    """Share the reference's early-layer computation across pruned candidates."""
    length = item["article_end"] - item["article_start"]
    choices = {
        indices.numel(): indices
        for indices in verification.candidates
        if indices.numel() < length
    }
    if not choices:
        return 0.0
    reference_item = {
        **item,
        "input_ids": item["input_ids"][: item["ctx_len"]] + verification.reference,
        "n_ans": len(verification.reference),
        "retained_indices_by_count": choices,
    }
    # PyTorch installs patch() dynamically on its configuration module.
    with functorch_config.patch(donated_buffer=False):  # pylint: disable=no-member
        loss_sum, count, _, _ = forward_backward_with_gate_multi_K_detach(
            model,
            gate,
            [reference_item],
            gate_layer,
            K_list=list(choices),
            prune_phase1_kv=False,
            lora_start_layer=lora_start_layer,
            grad_accum=grad_accum,
        )
    return loss_sum.item() / count


def backward_verified_batch(
    model,
    gate,
    tokenizer,
    batch_data: list[dict],
    gate_layer: int,
    *,
    rng: random.Random,
    max_new_tokens: int,
    selection_loss_weight: float,
    lora_start_layer: int = -1,
    grad_accum: int = 1,
    frozen_reference: bool = False,
    balanced: bool = False,
) -> dict[str, float]:
    """Accumulate gradients for the verified objective without an optimizer step.

    Full-retention task loss anchors the response to training targets. Every
    distinct pruned candidate learns the detached reference through response
    cross-entropy. Binary selection loss teaches the smallest verified set.
    Losses are averaged within responses, across pruned candidates, and across
    inputs, then divided by grad_accum. Pruned-reference candidates share early
    activations through the existing sequential backward implementation. Their
    later layers run independently, with no mutable cache shared across sets.

    Args:
        model: Frozen backbone with trainable adapters.
        gate: Scoring network and attention-scaling parameters.
        tokenizer: Tokenizer supplying the EOS ID to greedy decoding.
        batch_data: Shared-forward records with prompt followed by target IDs.
        gate_layer: Gate boundary in the backbone.
        rng: Restorable candidate-sampling generator.
        max_new_tokens: Reference/candidate generation limit.
        selection_loss_weight: Weight of binary selection supervision.
        lora_start_layer: First trainable backbone layer, or -1 without adapters.
        grad_accum: Number of minibatches per optimizer update.
        frozen_reference: Use the supplied response tokens as immutable targets.
        balanced: Give retained and removed classes equal total loss weight.

    Returns:
        Detached mean loss components and counts for logging. Incomplete
        references contribute only the supervised full-retention task loss.
    """
    if (
        not batch_data
        or grad_accum < 1
        or not math.isfinite(selection_loss_weight)
        or selection_loss_weight <= 0
    ):
        raise ValueError(
            "nonempty batches and positive accumulation/loss weight required"
        )
    totals = {
        "task_loss": 0.0,
        "reference_loss": 0.0,
        "selection_loss": 0.0,
        "incomplete": 0.0,
        "predicted_count": 0.0,
        "selected_count": 0.0,
        "no_matching_candidate": 0.0,
    }
    scale = 1 / (len(batch_data) * grad_accum)
    with deterministic_responses(model, gate):
        for item in batch_data:
            length = item["article_end"] - item["article_start"]
            verification, predicted = (None, 0)
            if length:
                verification, predicted = _verify_input(
                    model,
                    gate,
                    tokenizer,
                    item,
                    gate_layer,
                    max_new_tokens,
                    rng,
                    frozen_reference=frozen_reference,
                )
            scores_out = []
            task_loss = _response_loss(
                model,
                gate,
                {**item, "selection_mode": "full"},
                gate_layer,
                lora_start_layer,
                scores_out,
            )
            total_loss = task_loss
            totals["task_loss"] += task_loss.detach().item()
            totals["predicted_count"] += predicted
            complete = verification is not None and verification.selected is not None
            if complete:
                if getattr(gate, "retention_cutoff", None) is not None:
                    from tokengate.e2e_gate.gate_module.retention_cutoff import cutoff_interval_loss
                    # Recompute only the tiny trainable cutoff on the exact
                    # deployed prefill scores. Teacher-forced BF16 kernels can
                    # differ slightly when the cached response changes shape.
                    live_scores = gate.retention_cutoff(verification.ranking_scores)
                    keep_loss = cutoff_interval_loss(live_scores, verification.selected)
                else:
                    keep_loss = selection_loss(
                        scores_out[0], verification.selected, balanced=balanced
                    )
                totals["selection_loss"] += keep_loss.detach().item()
                totals["selected_count"] += verification.selected.numel()
                total_loss = total_loss + selection_loss_weight * keep_loss
            elif length and verification is not None and verification.correct:
                totals["no_matching_candidate"] += 1
            elif length:
                totals["incomplete"] += 1
            if total_loss.requires_grad:
                (total_loss * scale).backward()
            del total_loss, task_loss, scores_out
            if not complete and not (
                frozen_reference and verification is not None and verification.correct
            ):
                continue
            if getattr(gate, "retention_readout", None) is not None or getattr(gate, "retention_cutoff", None) is not None:
                # With frozen attention, hard candidate losses cannot train the
                # readout. Its learning signal is the verified membership loss.
                continue
            totals["reference_loss"] += _backward_reference(
                model,
                gate,
                item,
                verification,
                gate_layer,
                lora_start_layer,
                grad_accum * len(batch_data),
            )
    means = {key: value / len(batch_data) for key, value in totals.items()}
    means["loss"] = (
        means["task_loss"]
        + means["reference_loss"]
        + selection_loss_weight * means["selection_loss"]
    )
    return means
