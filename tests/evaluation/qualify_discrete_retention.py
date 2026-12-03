"""Qualify discrete training on the three longest packed training prompts.

Run with ``python -m tests.evaluation.qualify_discrete_retention --config ...
--output ...`` on an isolated GPU. No checkpoint or optimizer updates are saved.
"""

import argparse
import datetime
import json
import random
from pathlib import Path

import numpy as np
import torch
import yaml
from transformers import AutoTokenizer

from tokengate.datasets import pack
from tokengate.e2e_gate.bench.benchmark_gate_e2e import load_gate_model
from tokengate.e2e_gate.decode.gate_decode import generate_batch
from tokengate.e2e_gate.gate_module.e2e_gate_module import load_gate
from tokengate.e2e_gate.gate_module.gate_forward import forward_with_gate_batched
from tokengate.e2e_gate.gate_module.retention import select_indices
from tokengate.e2e_gate.train.discrete_selection import backward_discrete_batch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--indices",
        type=int,
        nargs="+",
        help="Specific rows for failure diagnosis only",
    )
    parser.add_argument("--separate-retention-readout", action="store_true")
    parser.add_argument("--retention-cutoff", choices=["global", "adaptive"])
    parser.add_argument("--reference-cache")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    config = yaml.safe_load(args.config.read_text())
    base = config["base_model"]
    packed = Path(
        config["data_root"],
        config["dataset"],
        config["task"],
        "tokenized",
        Path(base).name,
        "packed",
    )
    meta = np.load(packed / "train_meta.npy", mmap_mode="r")
    tokens = np.load(packed / "train_tokens.npy", mmap_mode="r")
    indices = np.argsort(meta[:, pack.CTX], kind="stable")[-3:][::-1]
    if args.indices is not None:
        indices = np.asarray(args.indices)
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True)
    model, loaded_gate, _ = load_gate_model(
        base, config["checkpoint"], config["gate_layer"], gate_attn="flex"
    )
    # A fresh load has no inference-only cached casts of trainable weights.
    del loaded_gate
    gate, _ = load_gate(config["checkpoint"])
    gate = gate.cuda().float()
    gate.selection_mode = "nonnegative"
    model.requires_grad_(False)
    gate.requires_grad_(False)
    if args.retention_cutoff:
        if args.separate_retention_readout or not args.reference_cache:
            raise ValueError("cutoff qualification requires cached references and no separate readout")
        from tokengate.e2e_gate.gate_module.retention_cutoff import enable_retention_cutoff
        from tokengate.e2e_gate.train.reference_cache import ReferenceCache, prompt_key
        from tokengate.e2e_gate.gate_module.lora import find_adapter_path
        cache = ReferenceCache(args.reference_cache, gate_path=config['checkpoint'],
            adapter_path=find_adapter_path(config['checkpoint']), base_model=base)
        enable_retention_cutoff(gate, args.retention_cutoff)
    elif args.separate_retention_readout:
        from tokengate.e2e_gate.gate_module.retention_readout import (
            enable_retention_readout,
        )

        enable_retention_readout(gate)
    else:
        gate.gate_branch.requires_grad_(True)
    model.eval()
    gate.eval()
    records = []
    generator = torch.Generator(device="cuda").manual_seed(0)
    state = {
        "state": "running",
        "started_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "indices": indices.tolist(),
    }
    status_path = args.output / "qualification.json"
    status_path.write_text(json.dumps(state, indent=2) + "\n")
    try:
        for index in indices:
            row = meta[index]
            prompt = tokens[
                int(row[pack.OFF]) : int(row[pack.OFF] + row[pack.CTX])
            ].tolist()
            start, end = int(row[pack.AS]), int(row[pack.AE])

            def generate(
                retained=None, scores=None, prompt=prompt, start=start, end=end
            ):
                return generate_batch(
                    model,
                    gate,
                    tokenizer,
                    [prompt],
                    [start],
                    [end],
                    config["gate_layer"],
                    0,
                    config["max_new_tokens"],
                    selection_mode="full",
                    retained_indices=None if retained is None else [retained],
                    raw_scores_out=scores,
                    decode_phase2_form=True,
                ).token_ids[0]

            with torch.no_grad():
                raw = []
                reference = generate(scores=raw)
            if not reference or reference[-1] != tokenizer.eos_token_id:
                raise ValueError(f"training row {index} has an incomplete reference")
            item = {
                "input_ids": prompt + reference,
                "ctx_len": len(prompt),
                "n_ans": len(reference),
                "article_start": start,
                "article_end": end,
                "K": end - start,
            }
            if args.retention_cutoff and reference != cache.responses[prompt_key(item)]:
                raise ValueError("cutoff full retention differs from the frozen reference cache")
            checks = []
            for count in (0, 64, 512, 2048, end - start):
                retained = select_indices(raw[0], mode="fixed", count=count)
                with torch.no_grad():
                    decoded = generate(retained)
                    scores = []
                    logits, mask, _ = forward_with_gate_batched(
                        model,
                        gate,
                        [{**item, "retained_indices": retained}],
                        config["gate_layer"],
                        prune_phase1_kv=False,
                        answer_only=True,
                        raw_scores_out=scores,
                    )
                    teacher_forced = logits[mask].argmax(-1).tolist()
                    scores_match = torch.equal(scores[0], raw[0])
                    teacher_agrees = teacher_forced == reference
                    autoregressive_agrees = decoded == reference
                    # Hold tensor shape fixed when testing causal independence.
                    # Prefill and teacher forcing have different sequence lengths.
                    changed_scores = []
                    changed = {
                        **item,
                        "input_ids": prompt + [1] * len(reference),
                        "retained_indices": retained,
                    }
                    changed_logits, _, _ = forward_with_gate_batched(
                        model,
                        gate,
                        [changed],
                        config["gate_layer"],
                        prune_phase1_kv=False,
                        answer_only=True,
                        raw_scores_out=changed_scores,
                    )
                    check = {
                        "count": count,
                        "agreement": teacher_agrees,
                        "autoregressive_agreement": autoregressive_agrees,
                        "scores_match_prefill": scores_match,
                        "scores_max_difference": (scores[0] - raw[0])
                        .abs()
                        .max()
                        .item(),
                        "scores_unchanged_by_answer": torch.equal(
                            scores[0], changed_scores[0]
                        ),
                        "prefill_nonnegative_disagreements": (
                            (scores[0] >= 0) != (raw[0] >= 0)
                        )
                        .sum()
                        .item(),
                    }
                    del changed_logits, changed_scores
                    if (
                        not check["scores_unchanged_by_answer"]
                        or teacher_agrees != autoregressive_agrees
                        or (args.retention_cutoff and check["prefill_nonnegative_disagreements"])
                    ):
                        state["failure_detail"] = {
                            **check,
                            "training_index": int(index),
                            "reference": reference,
                            "decoded": decoded,
                            "teacher_forced": teacher_forced,
                        }
                        print(json.dumps(state["failure_detail"]), flush=True)
                        raise ValueError(
                            f"answer leakage or verifier mismatch on row {index}, count {count}"
                        )
                    checks.append(check)
                    del logits, scores
            model.zero_grad(set_to_none=True)
            gate.zero_grad(set_to_none=True)
            torch.cuda.reset_peak_memory_stats()
            if args.retention_cutoff:
                from tokengate.e2e_gate.train.verified_selection import backward_verified_batch
                metrics = backward_verified_batch(model, gate, tokenizer, [item], config['gate_layer'],
                    rng=random.Random(0), max_new_tokens=config['max_new_tokens'],
                    selection_loss_weight=1, frozen_reference=True)
                if metrics['incomplete'] or metrics['no_matching_candidate']:
                    raise ValueError("missing cutoff training supervision")
            else:
                metrics = backward_discrete_batch(
                    model, gate, [item], config["gate_layer"], generator=generator,
                    retention_cost=1e-5, anchor_weight=1,
                )
            parameters = [p for p in gate.parameters() if p.requires_grad]
            if not all(
                p.grad is not None and torch.isfinite(p.grad).all() for p in parameters
            ):
                raise ValueError("missing or nonfinite scoring-network gradients")
            if not all(p.grad.abs().sum() > 0 for p in parameters):
                raise ValueError(
                    "a scoring-network parameter received no learning signal"
                )
            record = {
                "training_index": int(index),
                "prompt_tokens": len(prompt),
                "reference_tokens": len(reference),
                "checks": checks,
                "metrics": metrics,
                "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
                "gradient_norms": [p.grad.norm().item() for p in parameters],
            }
            if args.separate_retention_readout or args.retention_cutoff:
                # Perturb the actual selection decision, then verify that full
                # retention still reproduces the identical complete response.
                retention = gate.retention_cutoff if args.retention_cutoff else gate.retention_readout
                saved = {
                    k: v.detach().clone()
                    for k, v in retention.state_dict().items()
                }
                with torch.no_grad():
                    if retention.weight is not None:
                        retention.weight.mul_(0.5)
                    retention.bias.add_(5)
                    changed = generate()
                retention.load_state_dict(saved)
                record["full_response_unchanged_after_retention_update"] = (
                    changed == reference
                )
                if changed != reference:
                    raise ValueError(
                        "retention readout changed a full-retention response"
                    )
            records.append(record)
            print(json.dumps(record), flush=True)
            state["records"] = records
            status_path.write_text(json.dumps(state, indent=2) + "\n")
        state["state"] = "complete"
    except Exception as error:
        state.update(state="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        state["updated_at"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        status_path.write_text(json.dumps(state, indent=2) + "\n")


if __name__ == "__main__":
    main()
