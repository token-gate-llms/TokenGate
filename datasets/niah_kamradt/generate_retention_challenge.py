"""Freeze paired NIAH challenges across context lengths and requested facts."""

import argparse
import hashlib
import json
import random
from pathlib import Path

from niah_common import EssayPool, insert_at_depth, is_test_key
from transformers import AutoTokenizer


def generate_partition(pool, tokenizer, partition, seed):
    """Generate ten counterfactual pairs in each of nine length/fact strata."""
    rng = random.Random(seed)
    for length in (8192, 16384, 32768):
        for facts in (1, 4, 8):
            for pair_id in range(10):
                group = f"{partition}-{length}-{facts}-{pair_id}"
                keys = [
                    hashlib.sha256(f"{group}-{i}".encode()).hexdigest()[:12]
                    for i in range(facts)
                ]
                question = (
                    "What are the special magic numbers for these keys, in this order: "
                    + ", ".join(keys)
                    + "? Return only the numbers, separated by commas."
                )
                values = rng.sample(range(10_000_000, 100_000_000), 2 * facts)
                variants = [values[:facts], values[facts:]]
                needles = [
                    [
                        f"The special magic number for key {key} is {value}."
                        for key, value in zip(keys, variant)
                    ]
                    for variant in variants
                ]
                sizes = [
                    [
                        len(tokenizer.encode(" " + needle, add_special_tokens=False))
                        for needle in row
                    ]
                    for row in needles
                ]
                sentences, counts = pool.assemble(rng, length - max(map(sum, sizes)))
                depths = [(i + rng.uniform(0.2, 0.8)) / facts for i in range(facts)]
                for variant, (row, row_sizes) in enumerate(zip(needles, sizes)):
                    body, body_counts = list(sentences), list(counts)
                    for needle, size, depth in zip(row, row_sizes, depths):
                        body, body_counts, _ = insert_at_depth(
                            body, body_counts, needle, size, depth
                        )
                    text = " ".join(body)
                    actual = len(tokenizer.encode(text, add_special_tokens=False))
                    if not 0.97 * length <= actual <= 1.03 * length:
                        raise ValueError(
                            f"challenge length outside tolerance: {actual} vs {length}"
                        )
                    yield {
                        "id": f"{group}-{variant}",
                        "group": group,
                        "article": text + "\n\nQuestion: " + question,
                        "target": ", ".join(map(str, variants[variant])),
                        "context_tokens": actual,
                        "target_tokens": length,
                        "requested_facts": facts,
                        "variant": variant,
                    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--corpus", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    essays = [json.loads(line) for line in args.corpus.read_text().splitlines()]
    held_out = [essay for essay in essays if is_test_key(essay["title"])]
    manifest = {
        "task": "niah_multifact",
        "tokenizer": args.tokenizer,
        "corpus_sha256": hashlib.sha256(args.corpus.read_bytes()).hexdigest(),
        "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "partitions": {},
    }
    all_keys, all_values, all_articles = set(), set(), set()
    for partition, seed in (("development", 202611150), ("test", 202611151)):
        pool = EssayPool(
            [
                essay
                for essay in held_out
                if (
                    int(hashlib.sha256(essay["title"].encode()).hexdigest(), 16) % 2
                    == 0
                )
                == (partition == "development")
            ],
            tokenizer,
        )
        rows = list(generate_partition(pool, tokenizer, partition, seed))
        assert len(rows) == 180 and len({row["id"] for row in rows}) == 180
        questions = {row["article"].rsplit("Question:", 1)[-1] for row in rows}
        values = {value for row in rows for value in row["target"].split(", ")}
        articles = {hashlib.sha256(row["article"].encode()).hexdigest() for row in rows}
        assert not all_keys.intersection(questions)
        assert not all_values.intersection(values)
        assert not all_articles.intersection(articles)
        all_keys.update(questions)
        all_values.update(values)
        all_articles.update(articles)
        output = args.output / f"{partition}.jsonl"
        output.write_text("".join(json.dumps(row) + "\n" for row in rows))
        manifest["partitions"][partition] = {
            "seed": seed,
            "count": len(rows),
            "ids": [row["id"] for row in rows],
            "sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
        }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("Frozen 180 development and 180 test inputs; no model responses generated.")


if __name__ == "__main__":
    main()
