"""Validate all real serving configurations and replay matched proposal budgets."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random
import statistics

import torch

from block_search import HORIZON, SEEDS, load, neighbors, train


def store(path):
    return json.loads(path.read_bytes())


def jsonlines(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def summarize(run, recipe, digest, inputs, only_timed=False, confirmation=False):
    record = store(run/'run-record.json')
    profile = record['profile']
    assert record['recipe_sha256'] == digest
    assert record['source_models'] == recipe['source_models']
    layer_ids = set(recipe['calibration'])
    prefill, decode, layers = [jsonlines(run / f'{stage}-events.jsonl') for stage in ('prefill', 'decode', 'layer')]
    for logs in (prefill, decode, layers):
        assert {r['layer'] for r in logs} == layer_ids and len(logs) == len(layer_ids), (profile, len(logs))
    lpq, gsp, ssra, kd = (b == '1' for b in profile)
    width = recipe['width'] if gsp else 128
    assert all(r['value_width'] == width and r['key_width'] == 128 and r['artifact_sha256'] == digest for r in layers)
    assert all(r['state_shape'] == [32, width, 128] and r['packed'] == ssra and r['kd'] == kd
               and r['decode_backend'] == 'triton' and not r['packed_fast_path'] for r in decode), profile
    assert all(r['state_shape'] == [32, width, 128] and (4096 + 32 * width in r['conv_shape'])
               for r in prefill), profile
    protected = set(str(i) for i in recipe['bf16_layers_when_lpq_active'])
    assert all(r['precision'] == ('torch.int8' if lpq and r['layer'] not in protected else 'torch.bfloat16')
               for r in layers), profile
    assert all(r['gain_bytes'] == (32 * width * 2 if kd else 0) for r in decode)
    state_bytes = sum(r['payload_bytes'] for r in decode)
    if ssra:
        assert all(r['payload_bytes'] == 1824 * width * 2 + 2272 * (width + 4 * width // recipe['group_size']) for r in decode)
    else:
        assert state_bytes == 30 * 32 * width * 128 * 4
    summaries = {}
    rows_by_split = {}
    split_names = ('timed',) if only_timed else ('confirm', 'timed') if confirmation else ('development', 'test', 'timed')
    for split in split_names:
        rs = store(run/f'{split}.json')
        assert rs['run_record'] == record and rs['split'] == split
        raw = (inputs/f'mmlu-{split if split != "timed" else "development"}.jsonl').read_bytes()
        ref = [json.loads(line) for line in raw.splitlines()]
        if split == 'timed':
            ref = ref[:16]
        assert rs['input_sha256'] == hashlib.sha256(raw).hexdigest()
        rows = rs['requests']
        assert [r['id'] for r in rows] == [r['id'] for r in ref], (profile, split)
        times = sorted(r['latency_ms'] for r in rows)
        assert min(times) > 0 and all(r['first_visible_ms'] > 0 for r in rows)
        summary = {'n': len(rows), 'mean_ms': statistics.mean(times),
                   'p95_ms': times[(95*len(rows)+99)//100-1],
                   'mean_first_visible_ms': statistics.mean(r['first_visible_ms'] for r in rows),
                   'mean_visible_ms_per_token': statistics.mean(r['visible_ms_per_output_token'] for r in rows),
                   'sampled_board_vram_mib': max(map(int, (run/f'{split}-vram-mib.txt').read_text().split()))}
        if split != 'timed':
            assert all(r['answer'] == a['answer'] and r['prediction'] in a['options']
                       and r['correct'] == (a['answer'] == r['prediction']) and r['output_tokens'] >= 3
                       for r, a in zip(rows, ref, strict=True))
            summary['correct'] = sum(r['correct'] for r in rows)
            rows_by_split[split] = rows
        else:
            assert all(r['output_tokens'] == 32 for r in rows)
        summaries[split] = summary
    if record.get('direct_packed'):
        events = jsonlines(run/'direct-events.jsonl')
        assert len(events) == 30 and {e['layer'] for e in events} == layer_ids
        assert all(e['width']==width and e['kernel']=='grouped-triton' and
                   e['payload_bytes']==state_bytes//30 for e in events)
    return dict(record=record, state_payload_mib=state_bytes/2**20,
                gdn_arena_mib=sum(r['arena_bytes'] for r in decode)/2**20,
                precision_layer_count=dict(Counter(r['precision'] for r in layers)),
                width=width, prefill_backends=sorted({str(r['backend']) for r in prefill}),
                splits=summaries, responses=rows_by_split)


def switch_times(root, digest, qids):
    stats = {}
    for run in sorted(root.glob('switch-????')):
        record = store(run/'run-record.json')
        assert record['recipe_sha256'] == digest and record['runtime_switch']
        assert len(jsonlines(run/'direct-events.jsonl')) == 30
        rounds = [('initial', ('standard', 'direct', 'direct', 'standard'), 1)]
        if (run/'block-8-direct.json').is_file():
            rounds.append(('warmed', ('direct', 'standard', 'standard', 'direct'), 5))
        summaries = {}
        for label, order, first in rounds:
            block_means = {'standard': [], 'direct': []}
            for number, mode in enumerate(order, first):
                row = store(run/f'block-{number}-{mode}.json')
                assert row['run_record'] == record and row['runtime_mode'] == mode
                req = row['requests']
                assert [r['id'] for r in req] == qids and all(r['output_tokens']==32 for r in req)
                block_means[mode].append(statistics.mean(r['latency_ms'] for r in req))
            summaries[label] = {**{k: statistics.mean(v) for k,v in block_means.items()}, 'blocks': block_means}
        stats[record['profile']] = summaries
    return stats


def features(grid, code, split):
    b, r = grid['0000'], grid[f'{code:04b}']
    quality = r['splits'][split]['correct'] / b['splits'][split]['correct']
    size = 1 - r['state_payload_mib']/b['state_payload_mib']
    latency = max(0, 1 - r['splits']['timed']['mean_ms']/b['splits']['timed']['mean_ms'])
    return quality, size, latency


def reward(grid, code, split='development'):
    return sum(x*w for x,w in zip(features(grid, code, split), (.5,.3,.2)))


@torch.no_grad()
def infer(policy, grid):
    active = 0
    path = [active]
    for _ in range(HORIZON):
        options = neighbors(active)
        mask = torch.tensor([p not in path for p in options])
        if not mask.any():
            break
        state = torch.tensor([*(float(bit) for bit in f'{active:04b}'),
                 *features(grid, active, 'development'), len(path)/(HORIZON+1),
                 *(float(code not in path) for code in range(16))])
        pred, _ = policy(state, mask)
        active = options[int(pred.logits.argmax())]
        path.append(active)
    return path


def evaluate(grid, path):
    best = max(path, key=lambda code: (reward(grid, code), -code))
    return {'path': [f'{i:04b}' for i in path], 'winner': f'{best:04b}',
            'development_reward': reward(grid, best), 'test_reward': reward(grid, best, 'test'),
            'test_correct': grid[f'{best:04b}']['splits']['test']['correct']}


def compare(best, other):
    differences = [100*(a['correct']-b['correct']) for a,b in zip(best, other, strict=True)]
    gains = differences.count(100)
    losses = differences.count(-100)
    size = gains + losses
    exact = min(1.0, 2*sum(math.comb(size, i) for i in range(min(gains, losses)+1))/2**size)
    rng = random.Random(38711)
    draws = sorted(statistics.mean(rng.choices(differences, k=len(differences))) for _ in range(5000))
    return {'delta_pp': statistics.mean(differences), 'ci95_pp': [draws[124], draws[4874]],
            'gains': gains, 'losses': losses, 'exact_mcnemar': exact}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('inputs', type=Path)
    p.add_argument('block_grid', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    raw = (args.inputs/'recipe.json').read_bytes()
    recipe = json.loads(raw)
    digest = hashlib.sha256(raw).hexdigest()
    grids = {path.name.removeprefix('r-'): summarize(path, recipe, digest, args.inputs)
             for path in sorted((args.inputs/'runs').glob('r-????'))}
    assert set(grids) == {f'{i:04b}' for i in range(16)}
    assert len({g['record']['image_digest'] for g in grids.values()}) == 1
    torch.set_num_threads(1)
    block, _ = load(args.block_grid)
    training = [i['recipes'] for i in block if i['ordinal'] % 5 != 4]
    samples = []
    for seed in SEEDS:
        policy, _ = train(training, seed)
        rng = random.Random(seed)
        shuffled = rng.sample(list(range(1, 16)), HORIZON)
        graph = [0]
        while len(graph) <= HORIZON:
            moves = [code for code in neighbors(graph[-1]) if code not in graph]
            if not moves:
                break
            graph.append(rng.choice(moves))
        order = sorted(range(1, 16), key=lambda code: (code.bit_count(), -code))
        methods = {'transferred_ppo': infer(policy, grids), 'random_grid': [0,*shuffled], 'random_local': graph,
                   'systematic': [0,*order[:HORIZON]], 'fixed_path': [0,8,12,14,15], 'full_grid': list(range(16))}
        samples.append(dict(seed=seed, **{name: evaluate(grids, trajectory) for name,trajectory in methods.items()}))
    summary = {name: {key: statistics.mean(result[name][key] for result in samples)
                      for key in ('development_reward', 'test_reward', 'test_correct')} for name in methods}
    full = grids['1111']['responses']['test']
    comparisons = {code: compare(full, grid['responses']['test']) for code,grid in grids.items() if code != '1111'}
    for run in grids.values():
        del run['responses']
    repeats = {path.name.removeprefix('repeat-'): summarize(path, recipe, digest, args.inputs, only_timed=True)
               for path in sorted((args.inputs/'runs').glob('repeat-????')) if (path/'timed.json').is_file()}
    for run in repeats.values():
        del run['responses']
    fused = {path.name.removeprefix('direct-'): summarize(path, recipe, digest, args.inputs)
             for path in sorted((args.inputs/'runs').glob('direct-????')) if (path/'timed.json').is_file() and (path/'test.json').is_file()}
    for config, run in fused.items():
        stock = json.loads((args.inputs/'runs'/f'r-{config}'/'test.json').read_text())['requests']
        run['paired_against_standard_runtime'] = compare(run['responses']['test'], stock)
        del run['responses']
    confirm = {}
    conditions = {'native': ('repeat-0000', recipe, digest), 'width96': ('repeat-1111', recipe, digest),
                  'selected_direct': ('direct-0011', recipe, digest)}
    if (args.inputs/'recipe-mild.json').is_file():
        mild_raw = (args.inputs/'recipe-mild.json').read_bytes()
        conditions['width112'] = ('mild-1111', json.loads(mild_raw), hashlib.sha256(mild_raw).hexdigest())
    for label, (key, plan, sha) in conditions.items():
        run = args.inputs/'runs'/key
        if (run/'confirm.json').is_file() and (run/'timed.json').is_file():
            confirm[label] = summarize(run, plan, sha, args.inputs, confirmation=True)
    if 'native' in confirm:
        reference = confirm['native']['responses']['confirm']
        for label in confirm:
            confirm[label]['paired_vs_native'] = compare(confirm[label]['responses']['confirm'], reference)
    for row in confirm.values():
        del row['responses']
    timing_repeats = {}
    if set(repeats) == {'0000', '1111'}:
        for label, original, swapped in [('A', '1111', '0000'), ('B', '0000', '1111')]:
            assert grids[original]['record']['bus'] == repeats[swapped]['record']['bus']
            timing_repeats[label] = {original: grids[original]['splits']['timed']['mean_ms'],
                                      swapped: repeats[swapped]['splits']['timed']['mean_ms']}
    if 'selected_direct' in confirm:
        direct_selected = confirm['selected_direct']
        assert grids['0011']['record']['bus'] == direct_selected['record']['bus']
        timing_repeats['selected_direct'] = {'standard': grids['0011']['splits']['timed']['mean_ms'],
                                             'direct': direct_selected['splits']['timed']['mean_ms']}
    effects = {}
    for index, axis in enumerate(('LPQ', 'GSP', 'SSRA', 'KD')):
        off, on = ([row for key,row in grids.items() if int(key[index]) == side] for side in (0,1))
        effects[axis] = {'mean_test_correct_delta': statistics.mean(r['splits']['test']['correct'] for r in on)
                          - statistics.mean(r['splits']['test']['correct'] for r in off),
                          'mean_payload_delta_mib': statistics.mean(r['state_payload_mib'] for r in on)
                          - statistics.mean(r['state_payload_mib'] for r in off)}
    timed_ids = [r['id'] for r in jsonlines(args.inputs/'mmlu-development.jsonl')[:16]]
    controlled_runtime = switch_times(args.inputs/'runs', digest, timed_ids)
    result = dict(grids=grids, repeats=repeats, fused=fused, paired_full_minus_other=comparisons, policy=samples, summary=summary, confirmation=confirm,
                  factorial_effects=effects, timing_repeats=timing_repeats, controlled_runtime=controlled_runtime)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
