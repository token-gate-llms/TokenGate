"""Exercise automatic retention, independent caches, and gradients on Qwen3.5.

Run the CUDA check with pytest on one GPU. The model is a small random Qwen3.5
hybrid built locally, so this test needs no downloaded checkpoints or tokenizer.
"""

from types import SimpleNamespace

import pytest
import torch


def test_public_modes_and_retained_counts(monkeypatch):
    from tokengate.e2e_gate.decode import gate_decode
    from tokengate.inference import TokenGateModel

    calls = []

    def generate(*args, **kwargs):
        calls.append(kwargs.get("selection_mode"))
        return SimpleNamespace(
            answers=["a"],
            n_kepts=[2],
            K_clampeds=[0],
            kept_pos=torch.tensor([[0, 3]]),
            prefill_s=0.1,
            decode_s=0.2,
            token_ids=[[2]],
        )

    monkeypatch.setattr(gate_decode, "generate_batch", generate)
    model = TokenGateModel(
        None, SimpleNamespace(selection_mode="nonnegative"), 3, "Qwen"
    )
    ids = [4, -1001, 5, 6, -1002, 7]
    out = model.generate(ids, None)
    assert out.n_retained == [0] and out.n_kept == [2] and out.n_state == [2]
    model.generate(ids, None, selection_mode="full")
    model.generate(ids, None, selection_mode="fixed", max_kept_prefill_tokens=0)
    assert calls == [None, "full", "fixed"]
    with pytest.raises(ValueError, match="override"):
        model.generate(ids, None, max_kept_prefill_tokens=1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA FlexAttention")
def test_qwen35_dynamic_forward_decode_and_backward():
    import random

    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

    from tokengate.e2e_gate.attn.qwen3_flex_attention import (
        patch_model_with_flex_attention,
    )
    from tokengate.e2e_gate.decode.gate_decode import generate_batch
    from tokengate.e2e_gate.gate_module.e2e_gate_module import E2EGate
    from tokengate.e2e_gate.gate_module.gate_forward import (
        build_gate_branch,
        forward_with_gate_batched,
    )
    from tokengate.e2e_gate.gate_module.lora import apply_lora_to_layers
    from tokengate.e2e_gate.train.verified_selection import backward_verified_batch

    torch.manual_seed(12)
    config = Qwen3_5TextConfig(
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=8,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=64,
        linear_num_key_heads=1,
        linear_num_value_heads=2,
        linear_key_head_dim=64,
        linear_value_head_dim=64,
        vocab_size=128,
        layer_types=["linear_attention"] * 3
        + ["full_attention"]
        + ["linear_attention"] * 3
        + ["full_attention"],
    )
    config._attn_implementation = "sdpa"
    model = Qwen3_5ForCausalLM(config).to(device="cuda", dtype=torch.bfloat16).eval()
    model.requires_grad_(False)
    patch_model_with_flex_attention(model)
    apply_lora_to_layers(model, [3, 7], rank=2, alpha=4, targets=["q_proj", "v_proj"])
    gate = E2EGate(128, n_heads=2, n_layers_bias=1, selection_mode="nonnegative").cuda()
    build_gate_branch(model, gate, 3)
    torch.nn.init.normal_(gate.gate_branch.down_proj.weight, std=0.01)
    tokenizer = SimpleNamespace(eos_token_id=127, decode=lambda ids, **_: str(ids))
    prompt = list(range(1, 25))

    def generate(indices=None, mode=None, prompts=None):
        rows = prompts or [prompt]
        return generate_batch(
            model,
            gate,
            tokenizer,
            rows,
            [2] * len(rows),
            [len(row) - 2 for row in rows],
            3,
            6,
            3,
            retained_indices=indices,
            selection_mode=mode,
        )

    full = generate(mode="full")
    explicit = generate(indices=[torch.arange(20, device="cuda")])
    assert full.token_ids == explicit.token_ids
    assert full.K_clampeds == [20]
    empty = generate(indices=[torch.empty(0, device="cuda", dtype=torch.long)])
    assert empty.K_clampeds == [0] and empty.n_kepts == [4]
    no_span = generate_batch(model, gate, tokenizer, [prompt], [2], [2], 3, 0, 3)
    assert no_span.K_clampeds == [0] and no_span.n_kepts == [len(prompt)]
    automatic = generate()
    assert 0 <= automatic.K_clampeds[0] <= 20
    assert generate(mode="full").token_ids == full.token_ids  # independent caches
    batched = generate(mode="full", prompts=[prompt, prompt[:18]])
    assert batched.token_ids[0] == full.token_ids[0]
    assert (
        batched.token_ids[1]
        == generate(mode="full", prompts=[prompt[:18]]).token_ids[0]
    )
    tokenizer.eos_token_id = full.token_ids[0][0]  # guaranteed complete reference
    item = {
        "input_ids": prompt + [tokenizer.eos_token_id],
        "ctx_len": len(prompt),
        "n_ans": 1,
        "article_start": 2,
        "article_end": 22,
        "K": 20,
    }
    records = [
        {**item, "selection_mode": "full"},
        {
            "input_ids": prompt[:18] + [50, tokenizer.eos_token_id],
            "ctx_len": 18,
            "n_ans": 2,
            "article_start": 2,
            "article_end": 16,
            "K": 14,
            "selection_mode": "full",
        },
    ]
    parameters = [
        p for p in [*gate.parameters(), *model.parameters()] if p.requires_grad
    ]
    targets = torch.tensor(
        [tokenizer.eos_token_id, 50, tokenizer.eos_token_id], device="cuda"
    )
    observed = []
    for answer_only in (False, True):
        model.zero_grad(set_to_none=True)
        gate.zero_grad(set_to_none=True)
        logits, mask, padding = forward_with_gate_batched(
            model,
            gate,
            records,
            3,
            prune_phase1_kv=False,
            lora_start_layer=3,
            answer_only=answer_only,
        )
        response_logits = logits[mask]
        loss = torch.nn.functional.cross_entropy(response_logits.float(), targets)
        loss.backward()
        observed.append(
            (
                response_logits.detach().clone(),
                [
                    None if p.grad is None else p.grad.detach().clone()
                    for p in parameters
                ],
            )
        )
        if answer_only:
            assert logits.shape == (2, 2, config.vocab_size)
            assert mask.tolist() == [[True, False], [True, True]]
            assert torch.equal(mask, padding)
        else:
            assert logits.shape[1] == len(item["input_ids"])
        del logits, response_logits, loss
    torch.testing.assert_close(observed[0][0], observed[1][0], rtol=0.01, atol=0.002)
    for full_gradient, answer_gradient in zip(observed[0][1], observed[1][1]):
        if full_gradient is None:
            assert answer_gradient is None
        else:
            torch.testing.assert_close(
                full_gradient, answer_gradient, rtol=0.03, atol=5e-5
            )
    model.zero_grad(set_to_none=True)
    gate.zero_grad(set_to_none=True)
    metrics = backward_verified_batch(
        model,
        gate,
        tokenizer,
        [item],
        3,
        rng=random.Random(0),
        max_new_tokens=3,
        selection_loss_weight=1,
        lora_start_layer=3,
    )
    assert metrics["incomplete"] == 0 and metrics["selection_loss"] > 0
    for parameter in [
        gate.gate_branch.down_proj.weight,
        gate.gate_scale,
        gate.attn_scale,
    ]:
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
        assert parameter.grad.abs().sum() > 0
    adapter_grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert any(g is not None and g.abs().sum() > 0 for g in adapter_grads)
    before = gate.gate_branch.down_proj.weight.detach().clone()
    parameters = [
        p for p in [*gate.parameters(), *model.parameters()] if p.requires_grad
    ]
    torch.optim.SGD(parameters, lr=0.01).step()
    assert not torch.equal(before, gate.gate_branch.down_proj.weight)
    assert all(torch.isfinite(parameter).all() for parameter in parameters)
    print("Qwen3.5 dynamic verification and backward:", metrics)
