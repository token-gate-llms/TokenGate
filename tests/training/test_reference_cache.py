"""Reference identity, answer replacement and corruption checks."""

import json

import pytest

from tokengate.e2e_gate.train.reference_cache import (
    ReferenceCache,
    file_hash,
    prompt_key,
)


def test_reference_identity_and_corruption(tmp_path):
    item = {
        "input_ids": [1, 3, 4, 5, 9],
        "ctx_len": 4,
        "article_start": 1,
        "article_end": 3,
        "n_ans": 1,
    }
    gate, adapter = tmp_path / "gate.pt", tmp_path / "lora.pt"
    gate.write_bytes(b"gate")
    adapter.write_bytes(b"adapter")
    shard = tmp_path / "responses.jsonl"
    shard.write_text(json.dumps({"key": prompt_key(item), "token_ids": [6, 2]}) + "\n")
    manifest = {
        "status": "complete",
        "base_model": "pinned-model",
        "count": 1,
        "eos_token_id": 2,
        "gate_sha256": file_hash(gate),
        "adapter_sha256": file_hash(adapter),
        "shards": [{"file": shard.name, "sha256": file_hash(shard)}],
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))

    def load():
        return ReferenceCache(
            str(tmp_path),
            gate_path=str(gate),
            adapter_path=str(adapter),
            base_model="pinned-model",
        )

    cache = load()
    result = cache.replace_answer(item)
    assert result["input_ids"] == [1, 3, 4, 5, 6, 2] and result["n_ans"] == 2
    assert item["input_ids"][-1] == 9  # caller's training record stays unchanged
    assert prompt_key(result) == prompt_key(item)
    with pytest.raises(ValueError, match="missing"):
        cache.replace_answer({**item, "article_start": 0})
    shard.write_text(shard.read_text() + "\n")
    with pytest.raises(ValueError, match="hash"):
        load()
    gate.write_bytes(b"other gate")
    with pytest.raises(ValueError, match="initialization"):
        load()
