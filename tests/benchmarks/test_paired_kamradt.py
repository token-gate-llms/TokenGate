"""Protect counterfactual pairing and split isolation before model evaluation."""
import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'datasets/niah_kamradt'))
spec = importlib.util.spec_from_file_location('paired_generator', ROOT / 'datasets/niah_kamradt/generate_paired_kamradt.py')
generator = importlib.util.module_from_spec(spec)
spec.loader.exec_module(generator)


class Tokenizer:
    def encode(self, text, add_special_tokens=False):
        return text.split()


class Pool:
    def assemble(self, rng, target):
        return [' '.join(['filler'] * 32)] * (target // 32), [32] * (target // 32)


@pytest.fixture(scope='module')
def partitions():
    a, b, c, d = generator.choose_materials(set(), set())
    return {'development': list(generator.generate_partition(Pool(), Tokenizer(), 'development', a, c, 1)),
            'test': list(generator.generate_partition(Pool(), Tokenizer(), 'test', b, d, 2))}


def test_complete_disjoint_pairs(partitions):
    generator.validate_partitions(partitions, set(), set())
    for rows in partitions.values():
        for first, second in zip(rows[::2], rows[1::2]):
            assert first['article'].replace(first['needle'], '') == second['article'].replace(second['needle'], '')
            assert first['target'] != second['target']


def test_leakage_rejected(partitions):
    city = partitions['development'][0]['city']
    with pytest.raises(ValueError, match='leakage'):
        generator.validate_partitions(partitions, {city}, set())


def test_missing_pair_rejected(partitions):
    with pytest.raises(ValueError, match='180'):
        generator.validate_partitions({**partitions, 'test': partitions['test'][:-1]}, set(), set())


def test_materials_never_use_reserved_activity():
    a, b, c, d = generator.choose_materials(set(), set())
    a2, b2, c2, d2 = generator.choose_materials(set(a), set(c))
    assert not set(a2 + b2) & set(a)
    assert not set(c2 + d2) & set(c)
