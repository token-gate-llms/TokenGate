#!/usr/bin/env python3
"""Benchmark a TokenGate model against standard full-context prefill.

Measures, on the same samples and the same base model:
  * accuracy  — the task's own metric on greedy generations;
  * TTFT      — prefill-to-first-token latency, per sample at batch size 1.

Three arms: `full` (the unmodified base model prefilling every token — the
TTFT reference), `tokengate@full` (the trained TokenGate model with nothing
pruned — the accuracy reference), and `tokengate@K` for each configured K
(the gate keeps K state tokens; the layers above the gate never see — or
cache — the rest).

Dataset, checkpoint and K values come from a YAML config:

    python benchmarks/run_benchmark.py --config benchmarks/configs/niah.yaml
    python benchmarks/run_benchmark.py --config ... --split test   # full held-out set
    python benchmarks/run_benchmark.py --config ... --n 4 --k 500 1000

Config keys: base_model, task, gate_layer, checkpoint (HF repo id or a local
run dir holding the gate + name-paired adapter), k_values, max_new_tokens,
gate_attn (fa2|flash|flex), and one sample source — either samples (jsonl of
{id, article, target} rows) or dataset + eval_split (a prepared tokenized
store + split manifest; --split picks the val partition or the full reserved
test partition).
"""
import argparse
import glob
import hashlib
import platform
import statistics
from pathlib import Path
import json
import os
import sys
import time

import torch
import yaml

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)


def _resolve_checkpoint(spec: str) -> str:
    """A local dir is used as-is; anything else is a HF Hub repo id."""
    if os.path.isfile(spec) or os.path.isdir(spec):
        return spec
    from huggingface_hub import snapshot_download
    print(f"[bench] downloading checkpoint from hf.co/{spec} ...")
    return snapshot_download(spec)


def _gate_path(ckpt_dir: str) -> str:
    if os.path.isfile(ckpt_dir):
        return ckpt_dir
    for pat in ("swa_gate_*.pt", "gate_final.pt", "gate_step*.pt"):
        hits = sorted(glob.glob(os.path.join(ckpt_dir, pat)))
        if hits:
            return hits[-1]
    raise FileNotFoundError(f"no gate checkpoint (gate_*.pt) in {ckpt_dir}")


@torch.no_grad()
def _full_prefill_arm(base_model: str, metas, task, max_new_tokens: int):
    """Standard prefill baseline: unmodified model, every token cached."""
    from transformers import AutoModelForCausalLM
    from transformers.cache_utils import DynamicCache

    model = AutoModelForCausalLM.from_pretrained(
        base_model, dtype=torch.bfloat16, attn_implementation="sdpa",
    ).cuda().eval()

    def _run(meta, timed: bool):
        ids = torch.tensor([meta["prompt_ids"]], device="cuda")
        cache = DynamicCache(config=model.config)
        if timed:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = model(ids, past_key_values=cache, use_cache=True)
        tok = out.logits[:, -1].argmax(-1, keepdim=True)
        if timed:
            torch.cuda.synchronize()
        ttft = time.perf_counter() - t0
        generated = [tok]
        for _ in range(max_new_tokens - 1):
            if generated[-1].item() == _EOS_ID:
                break
            out = model(generated[-1], past_key_values=cache, use_cache=True)
            generated.append(out.logits[:, -1].argmax(-1, keepdim=True))
        if generated and generated[-1].item() == _EOS_ID:
            generated = generated[:-1]
        text = _TOK.decode(torch.cat(generated, dim=1)[0], skip_special_tokens=True)
        return _strip_thinking(text), ttft

    _run(metas[0], timed=False)  # warmup (kernel autotune, allocator)
    rows = []
    for m in metas:
        ans, ttft = _run(m, timed=True)
        rows.append({"id": m["sample"]["id"], "ttft_s": ttft,
                     "acc": task.evaluate(ans, m["sample"]["target"]),
                     "answer": ans})
    del model
    torch.cuda.empty_cache()
    return rows


@torch.no_grad()
def _tokengate_arm(base_model, gate_path, gate_layer, gate_attn, metas, task,
                   k_values, max_new_tokens, *, dynamic=False, repeats=1,
                   warmups=1, record=None, decode_phase2_form=False,
                   measure_memory=False):
    """Measure one checkpoint; explicit full retention supplies its reference."""
    from tokengate.e2e_gate.bench.benchmark_gate_e2e import load_gate_model
    from tokengate.e2e_gate.decode.gate_decode import generate_batch
    model, gate, _ = load_gate_model(
        base_model, gate_path, gate_layer, gate_attn=gate_attn)
    if dynamic and gate.selection_mode != "nonnegative":
        raise ValueError("dynamic_checkpoint must use nonnegative selection")

    def generate(meta, budget):
        mode = ("nonnegative" if budget == "automatic" else "full"
                if budget == "full" else "fixed" if budget == 0 else None)
        return generate_batch(
            model, gate, _TOK, [meta["prompt_ids"]], [meta["article_start"]],
            [meta["article_end"]], gate_layer, budget if isinstance(budget, int) else 0,
            max_new_tokens, selection_mode=mode, decode_phase2_form=decode_phase2_form)

    results = {}
    references = {}
    for budget in ["full"] + (["automatic"] if dynamic else list(k_values)):
        rows = []
        for meta in metas:
            # Warm every prompt/budget shape before timing; compilation is excluded.
            for _ in range(warmups):
                generate(meta, budget)
            if measure_memory:
                torch.cuda.reset_peak_memory_stats()
            measurements = [generate(meta, budget) for _ in range(repeats)]
            first = measurements[0]
            if any(result.token_ids != first.token_ids for result in measurements[1:]):
                raise ValueError("greedy responses changed across timing repetitions")
            sample_id = meta["sample"]["id"]
            if budget == "full":
                references[sample_id] = first.token_ids[0]
            reference = references[sample_id]
            complete = bool(reference) and reference[-1] == _TOK.eos_token_id
            group = meta["sample"]["article"].rsplit("Question:", 1)[-1].strip()
            row = {
                "id": sample_id, "group": group, "budget": budget,
                "method": "dynamic" if dynamic else "fixed",
                "base_revision": getattr(getattr(model, "config", None), "_commit_hash", None),
                "ttft_s": statistics.median(result.prefill_s for result in measurements),
                "ttft_repeats_s": [result.prefill_s for result in measurements],
                "final_repeats_s": [result.prefill_s + result.decode_s for result in measurements],
                "acc": task.evaluate(first.answers[0], meta["sample"]["target"]),
                "agreement": first.token_ids[0] == reference if complete else None,
                "reference_complete": complete,
                "n_kept": first.n_kepts[0], "n_retained": first.K_clampeds[0],
                "n_prunable": meta["article_end"] - meta["article_start"],
                "answer": first.answers[0], "token_ids": first.token_ids[0],
            }
            if measure_memory:
                row["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
            if record is not None:
                record(row)
            rows.append(row)
        results[budget] = rows
    del model, gate
    torch.cuda.empty_cache()
    return results


def _file_hash(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _checkpoint_identity(path: str, gate_layer: int) -> dict:
    """Validate architecture metadata before comparing trained checkpoints."""
    from tokengate.e2e_gate.gate_module.e2e_gate_module import load_gate
    from tokengate.e2e_gate.gate_module.lora import find_adapter_path
    gate, metadata = load_gate(path)
    if metadata.get("gate_layer") != gate_layer:
        raise ValueError(f"{path}: checkpoint gate_layer must match {gate_layer}")
    adapter = find_adapter_path(path)
    if metadata.get("adapter_type") and adapter is None:
        raise FileNotFoundError(f"missing paired adapter for {path}")
    return {"path": str(Path(path).resolve()), "sha256": _file_hash(path),
            "adapter_sha256": _file_hash(adapter) if adapter else None,
            "metadata": metadata, "selection_mode": gate.selection_mode,
            "architecture": [gate.d_model, gate.n_heads, gate.n_layers_bias]}


def _load_split_samples(cfg, split: str):
    """Samples from a prepared store's eval pool, filtered to one partition of
    the eval-split manifest (`val` = in-training eval rows, `test` = the
    reserved held-out partition)."""
    import pickle
    store = os.path.join(_REPO_ROOT, cfg.get("data_root", "datasets"),
                         cfg["dataset"], cfg["task"], "tokenized",
                         os.path.basename(cfg["base_model"]), "val.pkl")
    if not os.path.exists(store):
        raise FileNotFoundError(
            f"{store} not found — prepare the dataset first "
            f"(datasets/{cfg['dataset']}/{cfg['task']}/prepare.py)")
    split_path = cfg["eval_split"] if os.path.isabs(cfg["eval_split"]) else \
        os.path.join(_REPO_ROOT, cfg["eval_split"])
    ids = set(json.load(open(split_path))[cfg["task"]][split])
    rows = [r for r in pickle.load(open(store, "rb")) if r["id"] in ids]
    if len(rows) != len(ids):
        raise ValueError(f"{store}: found {len(rows)} of {len(ids)} "
                         f"'{split}' ids from {split_path}")
    return [{"id": r["id"], "article": r["article"], "target": r["target"]}
            for r in rows]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", required=True, help="benchmark YAML config")
    ap.add_argument("--split", default="val", choices=["val", "test"],
                    help="eval-split partition to run (store-backed configs): "
                         "'val' = the in-training eval rows, 'test' = the full "
                         "reserved held-out partition (default: val)")
    ap.add_argument("--output", help="new directory for measurements and the Pareto figure")
    ap.add_argument("--n", type=int, default=None, help="samples to run (default all)")
    ap.add_argument("--k", type=int, nargs="+", default=None,
                    help="override the config's k_values")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    required = ("base_model", "task", "gate_layer", "checkpoint",
                "k_values", "max_new_tokens", "gate_attn")
    missing = [k for k in required if k not in cfg]
    if missing:
        raise KeyError(f"benchmark config {args.config} is missing keys: {missing}")
    if ("samples" in cfg) == ("eval_split" in cfg):
        raise KeyError(f"benchmark config {args.config}: set exactly one sample "
                       "source — 'samples' (a jsonl of {id, article, target} "
                       "rows) or 'dataset' + 'eval_split' (a prepared store + "
                       "split manifest, run with --split val|test)")
    k_values = args.k or cfg["k_values"]
    cfg["k_values"] = k_values
    if len(k_values) != len(set(k_values)) or any(type(k) is not int or k < 0 for k in k_values):
        raise ValueError("k_values must be distinct nonnegative integers")
    repeats, warmups = cfg.get("repeats", 1), cfg.get("warmups", 1)
    if type(repeats) is not int or type(warmups) is not int or min(repeats, warmups) < 1:
        raise ValueError("repeats and warmups must be positive integers")
    if cfg.get("dynamic_checkpoint") and not args.output:
        raise ValueError("dynamic comparisons require --output to preserve measurements")
    fixed_path = _gate_path(_resolve_checkpoint(cfg["checkpoint"]))
    identities = {"fixed": _checkpoint_identity(fixed_path, cfg["gate_layer"])}
    dynamic_path = None
    if cfg.get("dynamic_checkpoint"):
        dynamic_path = _gate_path(_resolve_checkpoint(cfg["dynamic_checkpoint"]))
        identities = {"fixed": _checkpoint_identity(fixed_path, cfg["gate_layer"]),
                      "dynamic": _checkpoint_identity(dynamic_path, cfg["gate_layer"])}
        if identities["fixed"]["architecture"] != identities["dynamic"]["architecture"]:
            raise ValueError("fixed and dynamic checkpoint architectures differ")
        for key in ("lora_rank", "lora_alpha", "lora_targets", "lora_layer_ids"):
            if identities["fixed"]["metadata"].get(key) != identities["dynamic"]["metadata"].get(key):
                raise ValueError(f"fixed and dynamic checkpoints differ in {key}")
        seed = identities["dynamic"]["metadata"].get("seed")
        if seed is not None and seed != cfg.get("seed", 0):
            raise ValueError("config seed differs from the dynamic checkpoint seed")
        if identities["fixed"]["selection_mode"] != "topk":
            raise ValueError("fixed checkpoint must use topk selection")

    from transformers import AutoTokenizer
    from tokengate.datasets.tasks import get_task
    from tokengate.e2e_gate.bench.benchmark_gate_e2e import build_metas
    from tokengate.generators import _strip_thinking as _st

    global _TOK, _EOS_ID, _strip_thinking
    _TOK = AutoTokenizer.from_pretrained(cfg["base_model"])
    _EOS_ID = _TOK.eos_token_id
    _strip_thinking = _st

    task = get_task(cfg["task"])
    if "samples" in cfg:
        samples_path = cfg["samples"] if os.path.isabs(cfg["samples"]) else \
            os.path.join(_REPO_ROOT, cfg["samples"])
        samples = [json.loads(l) for l in open(samples_path)]
        src = os.path.basename(samples_path)
    else:
        samples = _load_split_samples(cfg, args.split)
        src = f"{args.split} split ({os.path.basename(cfg['eval_split'])})"
    if args.n is not None and args.n < 1:
        raise ValueError("--n must be positive")
    samples = samples[: args.n]
    if not samples or len({sample["id"] for sample in samples}) != len(samples):
        raise ValueError("evaluation requires nonempty, unique sample IDs")
    print(f"[bench] samples: {src}")
    for s in samples:
        s["input"] = task.format_prompt(s["article"])
    metas = build_metas(_TOK, task, samples)
    if len(metas) != len(samples):
        raise ValueError("prompt preparation dropped inputs; fix the data before evaluation")
    n_ctx = [len(m["prompt_ids"]) for m in metas]
    print(f"[bench] {cfg['task']}: {len(metas)} samples, "
          f"{min(n_ctx)}-{max(n_ctx)} prompt tokens, arms: full + "
          f"tokengate@K={k_values}")

    output = Path(args.output) if args.output else None
    manifest = {"status": "running", "config": cfg, "split": args.split,
                "limited": args.n is not None, "ids": [sample["id"] for sample in samples],
                "checkpoints": identities, "torch": torch.__version__,
                "gpu": torch.cuda.get_device_name(), "platform": platform.platform(),
                "input_sha256": hashlib.sha256(json.dumps(samples, sort_keys=True).encode()).hexdigest(),
                "source_sha256": {
                    str(path.relative_to(_REPO_ROOT)): _file_hash(path)
                    for path in sorted(Path(_REPO_ROOT, "tokengate").rglob("*.py"))
                    + [Path(__file__).resolve(), Path(__file__).resolve().with_name("adaptive_results.py")]}}
    if output is not None:
        output.mkdir(parents=True, exist_ok=False)
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    def record(row):
        if output is not None:
            with (output / "measurements.jsonl").open("a") as stream:
                stream.write(json.dumps(row) + "\n")

    try:
        full_rows = (_full_prefill_arm(cfg["base_model"], metas, task, cfg["max_new_tokens"])
                     if cfg.get("include_base", True) else [])
        gate_rows = _tokengate_arm(
            cfg["base_model"], fixed_path,
            cfg["gate_layer"], cfg["gate_attn"], metas, task, k_values,
            cfg["max_new_tokens"], repeats=repeats, warmups=warmups, record=record,
            decode_phase2_form=cfg.get("decode_phase2_form", dynamic_path is not None),
            measure_memory=cfg.get("measure_memory", False))
        dynamic_rows = {}
        if dynamic_path is not None:
            dynamic_rows = _tokengate_arm(cfg["base_model"], dynamic_path, cfg["gate_layer"],
                           cfg["gate_attn"], metas, task, [], cfg["max_new_tokens"],
                           dynamic=True, repeats=repeats, warmups=warmups, record=record,
                           decode_phase2_form=True, measure_memory=cfg.get("measure_memory", False))
    except Exception as error:
        if output is not None:
            manifest.update(status="failed", error=f"{type(error).__name__}: {error}")
            (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        raise
    if output is not None:
        manifest["status"] = "complete"
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        if dynamic_path is not None:
            from benchmarks.adaptive_results import summarize_runs, plot_results
            plot_results(summarize_runs([output]), output)

    def _mean(rows, key):
        return sum(r[key] for r in rows) / max(len(rows), 1)

    full_ttft = _mean(full_rows or gate_rows["full"], "ttft_s")
    tag = task.acc_metric_name
    print(f"\n{'arm':<12} {'K':>6} {'acc(' + tag + ')':>10} "
          f"{'TTFT(ms)':>10} {'speedup':>8}")
    print("-" * 50)
    if full_rows:
        print(f"{'full':<12} {'-':>6} {_mean(full_rows, 'acc'):>10.3f} "
              f"{full_ttft * 1e3:>10.1f} {'1.00x':>8}")
    for k in ["full"] + list(k_values):
        rows = gate_rows[k]
        ttft = _mean(rows, "ttft_s")
        print(f"{'tokengate':<12} {str(k):>6} {_mean(rows, 'acc'):>10.3f} "
              f"{ttft * 1e3:>10.1f} {full_ttft / ttft:>7.2f}x")
    for budget, rows in dynamic_rows.items():
        ttft = _mean(rows, "ttft_s")
        print(f"{'dynamic':<12} {budget:>6} {_mean(rows, 'acc'):>10.3f} "
              f"{ttft * 1e3:>10.1f} {full_ttft / ttft:>7.2f}x")
    print()


if __name__ == "__main__":
    main()
