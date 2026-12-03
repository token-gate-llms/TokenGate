"""Compare deployed masks, frozen rankings and stochastic masks without training."""

import argparse
import datetime
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import yaml
from transformers import AutoTokenizer

from benchmarks.run_benchmark import _load_split_samples
from tokengate.datasets import pack
from tokengate.datasets.tasks import get_task
from tokengate.e2e_gate.bench.benchmark_gate_e2e import build_metas, load_gate_model
from tokengate.e2e_gate.decode.gate_decode import generate_batch
from tokengate.e2e_gate.gate_module.e2e_gate_module import load_gate, freeze_cast_linears
from tokengate.e2e_gate.gate_module.retention import select_indices
from tokengate.e2e_gate.train.discrete_selection import sample_pair
from tokengate.e2e_gate.train.reference_cache import ReferenceCache, file_hash, prompt_key
from tokengate.e2e_gate.gate_module.lora import find_adapter_path


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def first_divergence(reference, response):
    for i, (a, b) in enumerate(zip(reference, response)):
        if a != b:
            return i
    return None if len(reference) == len(response) else min(len(reference), len(response))


def evidence_positions(tokenizer, prompt, start, end, target):
    """Locate ground-truth phrases for reporting only; never used by selection."""
    text = tokenizer.decode(prompt, skip_special_tokens=False)
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    if encoded['input_ids'] != prompt:
        raise ValueError('Cannot align diagnostic fact spans to exact prompt token IDs')
    spans = []
    for phrase in target.split(', '):
        position = text.find(phrase)
        if position < 0:
            raise ValueError('Ground-truth phrase absent from diagnostic prompt')
        hits = [i - start for i, (a, b) in enumerate(encoded['offset_mapping'])
                if start <= i < end and b > position and a < position + len(phrase)]
        if not hits:
            raise ValueError('Ground-truth phrase is outside prunable article')
        spans.append(hits)
    return spans


def make_inputs(cfg, tokenizer):
    cache = ReferenceCache(cfg['reference_cache'], gate_path=cfg['checkpoint'],
        adapter_path=find_adapter_path(cfg['checkpoint']), base_model=cfg['base_model'])
    if cache.manifest_sha256 != 'dc708b117d132bbd78f83db480a8d2d58ddac3660c2154f467cd5edf97593e86':
        raise ValueError('Frozen training references changed')
    directory = Path(cfg['data_root'], cfg['dataset'], 'niah_kamradt', 'tokenized',
                     Path(cfg['base_model']).name, 'packed')
    metadata = np.load(directory / 'train_meta.npy', mmap_mode='r')
    tokens = np.load(directory / 'train_tokens.npy', mmap_mode='r')
    # Cover the length range of the same first 2,400 original training rows.
    order = np.argsort(metadata[:2400, pack.CTX], kind='stable')
    indices = order[np.linspace(0, 2399, 36).round().astype(int)]
    items = []
    for index in indices:
        row = metadata[index]
        prompt = tokens[int(row[pack.OFF]):int(row[pack.OFF] + row[pack.CTX])].tolist()
        item = {'input_ids': prompt, 'ctx_len': len(prompt),
                'article_start': int(row[pack.AS]), 'article_end': int(row[pack.AE])}
        answer = tokens[int(row[pack.OFF] + row[pack.CTX]):
                        int(row[pack.OFF] + row[pack.CTX] + row[pack.NANS])].tolist()
        items.append({**item, 'id': f'train-{int(index)}', 'partition': 'train',
                      'target': tokenizer.decode(answer, skip_special_tokens=True).strip(),
                      'reference': cache.responses[prompt_key(item)], 'max_new_tokens': 64,
                      'context_tokens': len(prompt), 'requested_facts': 1})
    task = get_task('niah_kamradt')
    samples = sorted(_load_split_samples(cfg, 'val'), key=lambda r: r['id'])[:12]
    for sample in samples:
        sample['input'] = task.format_prompt(sample['article'])
    for meta in build_metas(tokenizer, task, samples):
        item = {'input_ids': meta['prompt_ids'], 'ctx_len': len(meta['prompt_ids']),
                'article_start': meta['article_start'], 'article_end': meta['article_end']}
        items.append({**item, 'id': meta['sample']['id'], 'partition': 'validation',
                      'target': meta['sample']['target'],
                      'reference': cache.responses[prompt_key(item)], 'max_new_tokens': 64,
                      'context_tokens': len(meta['prompt_ids']), 'requested_facts': 1})
    references = {r['id']: r['token_ids'] for r in map(json.loads,
        Path(cfg['development_measurements']).read_text().splitlines())
        if r['method'] == 'fixed' and r['budget'] == 'full'}
    samples = [json.loads(line) for line in Path(cfg['development_inputs']).read_text().splitlines()]
    # The first two counterfactual pairs from each of nine declared strata.
    samples = [r for r in samples if int(r['group'].rsplit('-', 1)[-1]) < 2]
    if len(samples) != 36:
        raise ValueError('Expected 36 stress inputs from the predeclared strata')
    task = get_task('niah_multifact')
    for sample in samples:
        sample['input'] = task.format_prompt(sample['article'])
    for meta in build_metas(tokenizer, task, samples):
        sample = meta['sample']
        items.append({'input_ids': meta['prompt_ids'], 'ctx_len': len(meta['prompt_ids']),
            'article_start': meta['article_start'], 'article_end': meta['article_end'],
            'id': sample['id'], 'partition': 'stress', 'target': sample['target'],
            'reference': references[sample['id']], 'max_new_tokens': 128,
            'context_tokens': sample['target_tokens'], 'requested_facts': sample['requested_facts']})
    if len(items) != 84 or len({(r['partition'], r['id']) for r in items}) != 84:
        raise ValueError('Diagnostic coverage is incomplete')
    return items


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    args.output.mkdir(parents=True, exist_ok=False)
    state = {'status': 'running', 'started_at': now(), 'config': cfg, 'rows': 0,
             'timing_interpretation': 'Diagnostic runs, not matched latency measurements'}
    def record():
        state['updated_at'] = now()
        (args.output / 'execution.json').write_text(json.dumps(state, indent=2) + '\n')
    record()
    try:
        tokenizer = AutoTokenizer.from_pretrained(cfg['base_model'], local_files_only=True)
        items = make_inputs(cfg, tokenizer)
        for item in items:
            item['fact_positions'] = evidence_positions(tokenizer, item['input_ids'],
                item['article_start'], item['article_end'], item['target'])
        state['inputs'] = [{'id': r['id'], 'partition': r['partition'], 'prompt_key': prompt_key(r)} for r in items]
        state['checkpoint_sha256'] = {k: file_hash(cfg[k]) for k in ('checkpoint', 'dynamic_checkpoint')}
        model, learned, _ = load_gate_model(cfg['base_model'], cfg['dynamic_checkpoint'], cfg['gate_layer'], gate_attn='flex')
        frozen, _ = load_gate(cfg['checkpoint'])
        frozen = frozen.cuda().float().eval()
        freeze_cast_linears(frozen.gate_branch, torch.bfloat16)
        if any(not torch.equal(value, learned.state_dict()[key]) for key, value in frozen.state_dict().items()):
            raise ValueError('Released reference parameters changed in learned checkpoint')
        record()
        generator = torch.Generator(device='cuda').manual_seed(2026111604)
        for item in items:
            prompt, start, end = item['input_ids'], item['article_start'], item['article_end']
            def generate(gate, indices=None, scores=None, limit=None, mode='full'):
                return generate_batch(model, gate, tokenizer, [prompt], [start], [end],
                    cfg['gate_layer'], 0, limit or item['max_new_tokens'], selection_mode=mode,
                    retained_indices=None if indices is None else [indices],
                    raw_scores_out=scores, decode_phase2_form=True)
            # A one-token prefill extracts prompt-only scores; cached full responses
            # remain the reference. No complete reference cache is regenerated.
            fixed_scores, learned_scores = [], []
            generate(frozen, scores=fixed_scores, limit=1)
            automatic = generate(learned, scores=learned_scores, mode='nonnegative')
            r, s = fixed_scores[0].flatten(), learned_scores[0].flatten()
            automatic_mask = select_indices(s)
            if automatic.K_clampeds[0] != automatic_mask.numel():
                raise ValueError('Deployed automatic mask differs from extracted scores')
            choices = [('automatic', automatic_mask, automatic, learned),
                       ('frozen_rank_matched_count', select_indices(r, mode='fixed', count=automatic_mask.numel()), None, frozen),
                       ('learned_rank_512', select_indices(s, mode='fixed', count=512), None, learned),
                       ('frozen_rank_512', select_indices(r, mode='fixed', count=512), None, frozen)]
            for pair in range(2):
                for side, mask in enumerate(sample_pair(s, generator=generator)):
                    choices.append((f'sampled_{pair}_{side}', mask.nonzero(as_tuple=True)[0], None, learned))
            task = get_task('niah_multifact' if item['partition'] == 'stress' else 'niah_kamradt')
            reference = item['reference']
            if reference[-1] != tokenizer.eos_token_id:
                raise ValueError('Cached reference is incomplete')
            fact_positions = item['fact_positions']
            probability = s.float().sigmoid()
            base = {'id': item['id'], 'partition': item['partition'],
                    'context_tokens': item['context_tokens'], 'requested_facts': item['requested_facts'],
                    'prompt_key': prompt_key(item), 'reference': reference,
                    'reference_accuracy': task.evaluate(tokenizer.decode(reference, skip_special_tokens=True), item['target']),
                    'n_prunable': len(s), 'expected_count': probability.sum().item(),
                    'uncertain_probability_fraction': ((probability > .1) & (probability < .9)).float().mean().item(),
                    'score_quantiles': torch.quantile(s.float(), torch.tensor([0., .1, .5, .9, 1.], device='cuda')).tolist()}
            for name, selected, result, gate in choices:
                result = result or generate(gate, selected)
                kept = set(selected.cpu().tolist())
                row = {**base, 'arm': name, 'retained_count': len(kept),
                       'agreement': result.token_ids[0] == reference,
                       'accuracy': task.evaluate(result.answers[0], item['target']),
                       'token_ids': result.token_ids[0],
                       'response_complete': bool(result.token_ids[0]) and result.token_ids[0][-1] == tokenizer.eos_token_id,
                       'first_divergence': first_divergence(reference, result.token_ids[0]),
                       'fact_token_recall': [len(kept.intersection(positions)) / len(positions) for positions in fact_positions],
                       'facts_fully_kept': sum(set(positions) <= kept for positions in fact_positions)}
                with (args.output / 'measurements.jsonl').open('a') as stream:
                    stream.write(json.dumps(row) + '\n')
                state['rows'] += 1
            record()
            print(json.dumps({'id': item['id'], 'partition': item['partition'], 'rows': state['rows']}), flush=True)
        if state['rows'] != 84 * 8:
            raise ValueError('Incomplete diagnostic arms')
        state.update(status='complete',measurements_sha256=file_hash(args.output / 'measurements.jsonl'))
    except Exception as error:
        state.update(status='failed', error=f'{type(error).__name__}: {error}')
        raise
    finally:
        record()


if __name__ == '__main__':
    main()
