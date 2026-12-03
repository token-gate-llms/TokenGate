"""Check the real trainer's updates on a small, disposable six-GPU run.

Launch with torchrun and ``--config training-config.json``. The configuration
must use a qualification-only reference cache, three steps, and profile mode.
No checkpoint from this check may initialize a training experiment.
"""

import argparse
import datetime
import hashlib
import json
import os
import sys
from pathlib import Path
from unittest import mock

import torch
import torch.distributed as dist

from tokengate.e2e_gate.train import (
    discrete_selection,
    train_e2e_gate,
    verified_selection,
)
from tokengate.e2e_gate.train.muon import CombinedOptimizer
from tokengate.e2e_gate.train.reference_cache import prompt_key
from tokengate.trainer import TokenGateConfig, TokenGateTrainer


def parameter_hash(parameters):
    """Hash names and exact parameter bytes, including frozen BF16 weights."""
    digest = hashlib.sha256()
    for name, parameter in parameters:
        digest.update(name.encode())
        digest.update(
            parameter.detach().contiguous().reshape(-1).view(torch.uint8).cpu().numpy()
        )
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args()
    config = TokenGateConfig(**json.loads(args.config.read_text()))
    if not config.profile or config.max_steps != 3 or config.num_gpus != 6:
        raise ValueError(
            "qualification requires profile mode, three steps and six GPUs"
        )
    if not config.reference_cache or config.optim != "muon":
        raise ValueError(
            "qualification requires frozen references and the Muon optimizer"
        )
    output = Path(config.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    rank = int(os.environ["RANK"])
    path = output / f"qualification-rank-{rank}.json"
    state = {
        "status": "running",
        "rank": rank,
        "recipe": config.retention_objective,
        "started_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "updates": [],
        "prompts": [],
    }
    captured = {}

    def write_state():
        path.write_text(json.dumps(state, indent=2) + "\n")

    def capture(function):
        def backward(model, gate, *positional, **keywords):
            if not captured:
                captured.update(model=model, gate=gate)
                captured["frozen"] = parameter_hash(
                    ("model." + name, p) for name, p in model.named_parameters()
                )
                captured["scales"] = parameter_hash(
                    (name, p)
                    for name, p in gate.named_parameters()
                    if not p.requires_grad
                )
                captured["initial"] = parameter_hash(
                    (
                        (name, p)
                        for name, p in gate.named_parameters()
                        if p.requires_grad
                    )
                )
                state["trainable_parameters"] = [
                    name for name, p in gate.named_parameters() if p.requires_grad
                ]
                assert all(
                    name.startswith(
                        "retention_cutoff." if config.retention_cutoff else "retention_readout."
                        if config.separate_retention_readout
                        else "gate_branch."
                    )
                    for name in state["trainable_parameters"]
                )
                assert not any(p.requires_grad for p in model.parameters())
            batch = positional[0] if function is original_discrete else positional[1]
            state["prompts"].extend(prompt_key(item) for item in batch)
            return function(model, gate, *positional, **keywords)

        return backward

    original_discrete = discrete_selection.backward_discrete_batch
    original_verified = verified_selection.backward_verified_batch
    original_step = CombinedOptimizer.step

    def step(optimizer, closure=None):
        gate, model = captured["gate"], captured["model"]
        params = [p for p in gate.parameters() if p.requires_grad]
        optimized = [p for group in optimizer.param_groups for p in group["params"]]
        assert {id(p) for p in optimized} == {id(p) for p in params}
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in params)
        assert all(p.grad is None for p in model.parameters())
        gradient_norms = [p.grad.norm().item() for p in params]
        assert any(norm > 0 for norm in gradient_norms)
        result = original_step(optimizer, closure)
        digest = parameter_hash(
            ((name, p) for name, p in gate.named_parameters() if p.requires_grad)
        )
        hashes = [None] * dist.get_world_size()
        dist.all_gather_object(hashes, digest, group=train_e2e_gate._OBJ_PG)
        assert len(set(hashes)) == 1, "scoring-network weights diverged across ranks"
        state["updates"].append(
            {
                "step": len(state["updates"]) + 1,
                "branch_sha256": digest,
                "gradient_norms": gradient_norms,
                "ranks_identical": True,
                "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
            }
        )
        write_state()
        return result

    write_state()
    trainer = TokenGateTrainer(config, train_dataset="niah_kamradt/niah_kamradt")
    try:
        with (
            mock.patch.object(
                discrete_selection,
                "backward_discrete_batch",
                capture(original_discrete),
            ),
            mock.patch.object(
                verified_selection,
                "backward_verified_batch",
                capture(original_verified),
            ),
            mock.patch.object(CombinedOptimizer, "step", step),
            mock.patch.object(sys, "argv", [__file__, *trainer._trainer_args()]),
        ):
            train_e2e_gate.main()
        assert len(state["updates"]) == 3 and len(state["prompts"]) == 3
        assert len(set(state["prompts"])) == 3
        assert state["updates"][-1]["branch_sha256"] != captured["initial"]
        assert captured["frozen"] == parameter_hash(
            ("model." + name, p) for name, p in captured["model"].named_parameters()
        ), "backbone or adapter changed"
        assert captured["scales"] == parameter_hash(
            (name, p)
            for name, p in captured["gate"].named_parameters()
            if not p.requires_grad
        ), "frozen gate parameter changed"
        state.update(status="complete", frozen_parameters_unchanged=True)
    except Exception as error:
        state.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        state["updated_at"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        write_state()


if __name__ == "__main__":
    main()
