"""Freeze fresh activity pairs before any development response is evaluated."""

import argparse
import hashlib
import itertools
import json
import pickle
import random
import re
from pathlib import Path

from niah_common import (
    ACT_CONDS, ACT_CORES, ACT_VENUES, CITIES, EssayPool, insert_at_depth,
    is_test_key,
)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def reserved_examples(paths):
    """Exclude all original training/evaluation keys and activities, not outputs."""
    cities, activities = set(), set()
    for path in paths:
        if path.suffix == '.pkl':
            rows = pickle.loads(path.read_bytes())
        else:
            rows = [json.loads(line) for line in path.read_text().splitlines()]
        for row in rows:
            text = row.get('article', row.get('body', ''))
            cities.update(re.findall(r'The best thing to do in (.*?) is ', text))
            activities.add(row.get('target', row.get('answer', '')))
    return cities, activities


def choose_materials(excluded_cities, excluded_activities):
    cities = sorted(c for c in CITIES if is_test_key(c) and c not in excluded_cities)
    if len(cities) < 20:
        raise ValueError(f'Need 20 unused held-out city keys; found {len(cities)}')
    rng = random.Random(2026111601)
    rng.shuffle(cities)
    activities = sorted(
        f'{core} {venue} {condition}'
        for core, venue, condition in itertools.product(ACT_CORES, ACT_VENUES, ACT_CONDS)
        if f'{core} {venue} {condition}' not in excluded_activities
    )
    if len(activities) < 360:
        raise ValueError('Insufficient fresh activity strings')
    rng.shuffle(activities)
    return cities[:10], cities[10:20], activities[:180], activities[180:360]


def generate_partition(pool, tokenizer, partition, cities, activities, seed):
    rng = random.Random(seed)
    activity_index = 0
    for length in (8192, 16384, 32768):
        for depth_bin in range(3):
            for pair, city in enumerate(cities):
                group = f'paired-kamradt-{partition}-{length}-{depth_bin}-{pair}'
                targets = activities[activity_index:activity_index + 2]
                activity_index += 2
                needles = [f'The best thing to do in {city} is {a}.' for a in targets]
                sizes = [len(tokenizer.encode(' ' + n, add_special_tokens=False)) for n in needles]
                sentences, counts = pool.assemble(rng, length - max(sizes))
                depth = (depth_bin + rng.uniform(0.05, 0.95)) / 3
                filler_sha = hashlib.sha256(' '.join(sentences).encode()).hexdigest()
                for variant, (needle, size, target) in enumerate(zip(needles, sizes, targets)):
                    body, _, actual_depth = insert_at_depth(sentences, counts, needle, size, depth)
                    text = ' '.join(body)
                    actual = len(tokenizer.encode(text, add_special_tokens=False))
                    if not .97 * length <= actual <= 1.03 * length:
                        raise ValueError(f'Length tolerance failed: {actual} vs {length}')
                    if text.count(needle) != 1 or targets[1 - variant] in text:
                        raise ValueError('Counterfactual contamination in filler')
                    yield {
                        'id': f'{group}-{variant}', 'group': group,
                        'article': text + f'\n\nQuestion: What is the best thing to do in {city}?',
                        'target': target, 'city': city, 'variant': variant,
                        'target_tokens': length, 'context_tokens': actual,
                        'depth_bin': depth_bin, 'depth_requested': depth,
                        'depth_actual': actual_depth, 'requested_facts': 1,
                        'filler_sha256': filler_sha, 'needle': needle,
                    }


def validate_partitions(partitions, excluded_cities, excluded_activities):
    seen_ids, seen_cities, seen_targets, seen_articles = set(), set(), set(), set()
    for name, rows in partitions.items():
        if len(rows) != 180:
            raise ValueError(f'{name}: expected all 180 inputs')
        cities = {r['city'] for r in rows}
        targets = {r['target'] for r in rows}
        ids = {r['id'] for r in rows}
        articles = {hashlib.sha256(r['article'].encode()).hexdigest() for r in rows}
        if len(ids) != 180 or len(targets) != 180 or len(articles) != 180:
            raise ValueError('Repeated input, activity or ID')
        if cities & (seen_cities | excluded_cities) or targets & (seen_targets | excluded_activities):
            raise ValueError('Key or answer leakage between partitions')
        if ids & seen_ids or articles & seen_articles:
            raise ValueError('Input leakage between partitions')
        for length in (8192, 16384, 32768):
            for depth in range(3):
                if sum(r['target_tokens'] == length and r['depth_bin'] == depth for r in rows) != 20:
                    raise ValueError('Unbalanced length/depth coverage')
        pairs = {}
        for row in rows:
            pairs.setdefault(row['group'], []).append(row)
        for pair in pairs.values():
            if len(pair) != 2 or {r['variant'] for r in pair} != {0, 1}:
                raise ValueError('Incomplete counterfactual pair')
            if pair[0]['filler_sha256'] != pair[1]['filler_sha256']:
                raise ValueError('Paired haystacks differ')
        seen_ids |= ids
        seen_cities |= cities
        seen_targets |= targets
        seen_articles |= articles


def main():
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tokenizer', required=True)
    parser.add_argument('--corpus', required=True, type=Path)
    parser.add_argument('--exclude', required=True, nargs='+', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    excluded_cities, excluded_activities = reserved_examples(args.exclude)
    dev_cities, test_cities, dev_activities, test_activities = choose_materials(excluded_cities, excluded_activities)
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    essays = [json.loads(line) for line in args.corpus.read_text().splitlines()]
    partitions, pools = {}, {}
    for name, cities, activities, seed, parity in [
        ('development', dev_cities, dev_activities, 2026111602, 0),
        ('test', test_cities, test_activities, 2026111603, 1),
    ]:
        selected = [e for e in essays if is_test_key(e['title']) and
                    int(hashlib.sha256(e['title'].encode()).hexdigest(), 16) % 2 == parity]
        pools[name] = [e['title'] for e in selected]
        partitions[name] = list(generate_partition(EssayPool(selected, tokenizer), tokenizer,
                                                   name, cities, activities, seed))
    validate_partitions(partitions, excluded_cities, excluded_activities)
    if set(pools['development']) & set(pools['test']):
        raise ValueError('Haystack pools overlap')
    manifest = {'task': 'niah_kamradt', 'status': 'frozen', 'model_responses_generated': False,
                'tokenizer': args.tokenizer, 'corpus_sha256': digest(args.corpus),
                'generator_sha256': digest(Path(__file__)),
                'exclusion_files': {str(p): digest(p) for p in args.exclude},
                'excluded_cities': sorted(excluded_cities),
                'excluded_activity_count': len(excluded_activities), 'partitions': {}}
    for name, rows in partitions.items():
        output = args.output / f'{name}.jsonl'
        output.write_text(''.join(json.dumps(row) + '\n' for row in rows))
        manifest['partitions'][name] = {'count': 180, 'pairs': 90,
            'ids': [r['id'] for r in rows], 'sha256': digest(output),
            'cities': sorted({r['city'] for r in rows}), 'essay_titles': pools[name]}
    (args.output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print('Frozen 180 development and 180 test inputs, with disjoint keys, activities and filler pools.', flush=True)


if __name__ == '__main__':
    main()
