"""Hash-verified frozen responses shared by retention training recipes."""

import hashlib
import json
from pathlib import Path

import numpy as np


def file_hash(path: str | Path) -> str:
    """Hash a file without loading large checkpoints or stores into memory."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def prompt_key(item: dict) -> str:
    """Identify tokenized prompt and prunable boundaries, excluding the answer."""
    prompt = item["input_ids"][: item["ctx_len"]]
    boundaries = [item["article_start"], item["article_end"]]
    digest = hashlib.sha256(np.asarray(boundaries, dtype="<i8").tobytes())
    digest.update(np.asarray(prompt, dtype="<i4").tobytes())
    return digest.hexdigest()


class ReferenceCache:
    """Load a completed response cache and verify its checkpoint and records."""

    def __init__(
        self, path: str, *, gate_path: str, adapter_path: str, base_model: str
    ):
        root = Path(path)
        self.manifest_sha256 = file_hash(root / "manifest.json")
        manifest = json.loads((root / "manifest.json").read_text())
        if manifest["status"] != "complete":
            raise ValueError("reference cache is incomplete")
        if manifest["base_model"] != base_model:
            raise ValueError("reference cache base model does not match training")
        for name, checkpoint in (
            ("gate_sha256", gate_path),
            ("adapter_sha256", adapter_path),
        ):
            if manifest[name] != file_hash(checkpoint):
                raise ValueError(
                    f"reference cache {name} does not match initialization"
                )
        self.responses = {}
        for shard in manifest["shards"]:
            source = root / shard["file"]
            if (
                source.resolve().parent != root.resolve()
                or file_hash(source) != shard["sha256"]
            ):
                raise ValueError("reference shard path or hash is invalid")
            for line in source.read_text().splitlines():
                row = json.loads(line)
                reference = row["token_ids"]
                if not reference or reference[-1] != manifest["eos_token_id"]:
                    raise ValueError("reference cache contains an incomplete response")
                if row["key"] in self.responses:
                    raise ValueError("reference cache contains duplicate prompts")
                self.responses[row["key"]] = reference
        if len(self.responses) != manifest["count"]:
            raise ValueError("reference cache count does not match its manifest")

    def replace_answer(self, item: dict) -> dict:
        """Return a training record anchored to its immutable reference answer."""
        key = prompt_key(item)
        if key not in self.responses:
            raise ValueError(f"prompt {key} is missing from the frozen reference cache")
        answer = self.responses[key]
        return {
            **item,
            "input_ids": item["input_ids"][: item["ctx_len"]] + answer,
            "n_ans": len(answer),
        }
