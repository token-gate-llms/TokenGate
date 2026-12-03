"""Cache complete frozen responses in independent GPU shards, then verify them."""

import argparse
import datetime
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from benchmarks.run_benchmark import _load_split_samples
from tokengate.datasets import pack
from tokengate.datasets.tasks import get_task
from tokengate.e2e_gate.bench.benchmark_gate_e2e import build_metas, load_gate_model
from tokengate.e2e_gate.decode.gate_decode import generate_batch
from tokengate.e2e_gate.gate_module.lora import find_adapter_path
from tokengate.e2e_gate.train.reference_cache import file_hash, prompt_key


def records(config):
    """Read the existing training store and frozen validation partition."""
    directory = Path(
        config["data_root"],
        config["dataset"],
        config["task"],
        "tokenized",
        Path(config["base_model"]).name,
        "packed",
    )
    meta = np.load(directory / "train_meta.npy", mmap_mode="r")
    tokens = np.load(directory / "train_tokens.npy", mmap_mode="r")
    for index, row in enumerate(meta):
        ids = tokens[int(row[pack.OFF]) : int(row[pack.OFF] + row[pack.CTX])].tolist()
        yield {
            "partition": "train",
            "index": index,
            "input_ids": ids,
            "ctx_len": len(ids),
            "article_start": int(row[pack.AS]),
            "article_end": int(row[pack.AE]),
        }
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        config["base_model"], local_files_only=True
    )
    task = get_task(config["task"])
    samples = _load_split_samples(config, "val")
    for sample in samples:
        sample["input"] = task.format_prompt(sample["article"])
    for index, item in enumerate(build_metas(tokenizer, task, samples)):
        yield {
            "partition": "val",
            "index": index,
            "input_ids": item["prompt_ids"],
            "ctx_len": len(item["prompt_ids"]),
            "article_start": item["article_start"],
            "article_end": item["article_end"],
        }


def finalize(config, output, shards):
    """Require every expected prompt and unchanged shard before acceptance."""
    keys = [prompt_key(item) for item in records(config)]
    expected = set(keys)
    if len(keys) != len(expected):
        raise ValueError("the input partitions contain duplicate tokenized prompts")
    seen, identities, sources = set(), [], []
    for rank in range(shards):
        state = json.loads((output / f"shard-{rank}.json").read_text())
        source = output / f"shard-{rank}.jsonl"
        if state["status"] != "complete" or file_hash(source) != state["sha256"]:
            raise ValueError(f"reference shard {rank} is incomplete or changed")
        identities.append(state["identity"])
        count = 0
        for line in source.read_text().splitlines():
            row = json.loads(line)
            if row["key"] in seen or row["key"] not in expected:
                raise ValueError("duplicate or unexpected reference prompt")
            if (
                not row["token_ids"]
                or row["token_ids"][-1] != state["identity"]["eos_token_id"]
            ):
                raise ValueError("reference shard contains an incomplete response")
            seen.add(row["key"])
            count += 1
        if count != state["count"]:
            raise ValueError("reference shard count differs from its manifest")
        sources.append({"file": source.name, "sha256": state["sha256"]})
    if seen != expected or any(identity != identities[0] for identity in identities):
        raise ValueError("reference coverage or checkpoint identities differ")
    manifest = {
        **identities[0],
        "status": "complete",
        "count": len(seen),
        "shards": sources,
        "completed_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    with (output / "manifest.json").open("x") as stream:
        stream.write(json.dumps(manifest, indent=2) + "\n")
    print(f"Verified {len(seen)} frozen references across {shards} shards.")


def main():
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--shards", type=int, default=6)
    parser.add_argument("--rank", type=int)
    parser.add_argument("--finalize", action="store_true")
    args = parser.parse_args()
    if args.shards < 1 or (
        not args.finalize and (args.rank is None or not 0 <= args.rank < args.shards)
    ):
        parser.error("provide --finalize or a rank in the declared shard range")
    config = yaml.safe_load(args.config.read_text())
    if args.finalize:
        finalize(config, args.output, args.shards)
        return
    args.output.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(
        config["base_model"], local_files_only=True
    )
    identity = {
        "base_model": config["base_model"],
        "gate_sha256": file_hash(config["checkpoint"]),
        "adapter_sha256": file_hash(find_adapter_path(config["checkpoint"])),
        "eos_token_id": tokenizer.eos_token_id,
        "gate_layer": config["gate_layer"],
        "max_new_tokens": config["max_new_tokens"],
        "decode_phase2_form": True,
        "split_sha256": file_hash(config["eval_split"]),
    }
    source = args.output / f"shard-{args.rank}.jsonl"
    status_path = args.output / f"shard-{args.rank}.json"
    if source.exists() or status_path.exists():
        raise FileExistsError(
            "reference shard already exists; inspect its state before restarting"
        )
    status = {
        "status": "running",
        "rank": args.rank,
        "count": 0,
        "identity": identity,
        "started_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    status_path.write_text(json.dumps(status, indent=2) + "\n")
    try:
        model, gate, _ = load_gate_model(
            config["base_model"],
            config["checkpoint"],
            config["gate_layer"],
            gate_attn=config["gate_attn"],
        )
        with source.open("x") as stream, torch.no_grad():
            for number, item in enumerate(records(config)):
                if number % args.shards != args.rank:
                    continue
                result = generate_batch(
                    model,
                    gate,
                    tokenizer,
                    [item["input_ids"]],
                    [item["article_start"]],
                    [item["article_end"]],
                    config["gate_layer"],
                    0,
                    config["max_new_tokens"],
                    selection_mode="full",
                    decode_phase2_form=True,
                ).token_ids[0]
                record = {
                    "key": prompt_key(item),
                    "partition": item["partition"],
                    "index": item["index"],
                    "token_ids": result,
                }
                stream.write(json.dumps(record) + "\n")
                stream.flush()
                if not result or result[-1] != tokenizer.eos_token_id:
                    raise ValueError(
                        f"incomplete reference at {item['partition']} row {item['index']}"
                    )
                status["count"] += 1
                if status["count"] % 100 == 0:
                    print(
                        f"rank {args.rank}: {status['count']} complete responses",
                        flush=True,
                    )
                    status_path.write_text(json.dumps(status, indent=2) + "\n")
        status.update(status="complete", sha256=file_hash(source))
    except Exception as error:
        status.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        status["updated_at"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        status_path.write_text(json.dumps(status, indent=2) + "\n")


if __name__ == "__main__":
    main()
