"""Recompute paired quality deltas and warmed same-worker timing contrasts."""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
import statistics


def object_file(path):
    return json.loads(path.read_bytes())


def source_data(root, split):
    path = root / f'mmlu-{split}.jsonl'
    raw = path.read_bytes()
    rows = [json.loads(line) for line in raw.splitlines()]
    assert len(rows) == len({row['id'] for row in rows})
    return rows, hashlib.sha256(raw).hexdigest()


def replies(root, profile, split, original, digest):
    result = object_file(root / 'runs' / profile / f'{split}.json')
    rows = result['requests']
    assert result['input_sha256'] == digest
    assert len(rows) == len(original)
    for row, reference in zip(rows, original, strict=True):
        assert row['id'] == reference['id']
        assert row['answer'] == reference['answer']
        assert row['prediction'] in reference['options']
        assert row['correct'] == (row['prediction'] == reference['answer'])
    return [int(row['correct']) for row in rows]


def bootstrap(deltas, strata, seed):
    grouped = defaultdict(list)
    for delta, stratum in zip(deltas, strata, strict=True):
        grouped[stratum].append(delta)
    rng = random.Random(seed)
    samples = sorted(sum(sum(rng.choices(values, k=len(values))) for values in grouped.values()) / len(deltas)
                     for _ in range(10000))
    return [samples[249], samples[9749]]


def paired(reference, variant, subjects):
    deltas = [b-a for a,b in zip(reference, variant, strict=True)]
    improved = deltas.count(1)
    regressed = deltas.count(-1)
    discordant = improved + regressed
    exact = min(1, 2 * sum(math.comb(discordant,i) for i in range(min(improved,regressed)+1)) / 2**discordant)
    return {'n': len(deltas), 'reference_correct': sum(reference), 'variant_correct': sum(variant),
            'discordant_plus_minus': [improved, regressed], 'delta_pp': 100*statistics.mean(deltas),
            'stratified_bootstrap_95_pp': bootstrap([100*d for d in deltas], subjects, 220036),
            'mcnemar_exact_p': exact}


def runtime(root, profile, expected, digest):
    directory = root / 'runs' / f'switch-{profile}'
    values = defaultdict(list)
    first_visible = defaultdict(list)
    decode_interval = defaultdict(list)
    record = object_file(directory/'run-record.json')
    assert record['profile'] == profile and record['runtime_switch'] is True
    for index, mode in ((5,'direct'),(6,'standard'),(7,'standard'),(8,'direct')):
        item = object_file(directory/f'block-{index}-{mode}.json')
        assert item['input_sha256'] == digest and item['runtime_mode'] == mode and item['run_record'] == record
        assert [r['id'] for r in item['requests']] == [r['id'] for r in expected]
        assert all(r['output_tokens']==32 for r in item['requests'])
        values[mode].append([r['latency_ms'] for r in item['requests']])
        first_visible[mode].extend(r['first_visible_ms'] for r in item['requests'])
        decode_interval[mode].extend(r['visible_ms_per_output_token'] for r in item['requests'])
    means = {key:[statistics.mean(pair) for pair in zip(*rows, strict=True)] for key,rows in values.items()}
    savings = [base-direct for base,direct in zip(means['standard'],means['direct'],strict=True)]
    rng = random.Random(93516)
    tuples = list(zip(means['standard'], means['direct'], strict=True))
    resamples = []
    for _ in range(10000):
        draws = rng.choices(tuples, k=len(tuples))
        baseline, alternative = map(statistics.mean, zip(*draws,strict=True))
        resamples.append(100*(1-alternative/baseline))
    resamples.sort()
    baseline, alternative = (statistics.mean(means[key]) for key in ('standard','direct'))
    return {'n_prompts': len(savings), 'block_order': ['direct', 'standard', 'standard', 'direct'],
            'standard_mean_ms': baseline, 'direct_mean_ms': alternative, 'mean_change_percent': 100*(1-alternative/baseline),
            'prompt_bootstrap_95_percent': [resamples[249], resamples[9749]],
            'direct_minus_standard_ttft_ms': statistics.mean(first_visible['direct'])-statistics.mean(first_visible['standard']),
            'direct_minus_standard_visible_decode_ms_per_token':
                statistics.mean(decode_interval['direct'])-statistics.mean(decode_interval['standard']),
            'per_prompt_faster': sum(x>0 for x in savings)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data', type=Path, help='Extracted acl18_service/data directory.')
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    data = args.data
    inputs, digest = source_data(data, 'test')
    strata = [item['category'] for item in inputs]
    grid = {f'{code:04b}': replies(data, f'r-{code:04b}', 'test', inputs, digest) for code in range(16)}
    confirm, cdigest = source_data(data, 'confirm')
    base = replies(data, 'repeat-0000', 'confirm', confirm, cdigest)
    guide = replies(data, 'direct-0011', 'confirm', confirm, cdigest)
    assert not ({r['id'] for r in inputs} & {r['id'] for r in confirm})
    factorial = {}
    for index, name in enumerate(('LPQ', 'GSP', 'SSRA', 'KD')):
        pairs = [(key, key[:index]+'0'+key[index+1:]) for key in grid if key[index]=='1']
        effects = [100 * statistics.mean(grid[high][q]-grid[low][q] for high,low in pairs)
                   for q in range(len(inputs))]
        factorial[name] = {'paired_recipes': len(pairs), 'delta_pp': statistics.mean(effects),
                           'stratified_bootstrap_95_pp': bootstrap(effects,strata,180739),
                           'context_deltas_pp': {high: 100 * (sum(grid[high])-sum(grid[low]))/len(inputs)
                                                 for high, low in pairs}}
    prompts, pdigest = source_data(data,'development')
    results = {'primary_selected_vs_reference': paired(grid['0000'],grid['0011'],strata),
               'confirm_selected_direct_vs_reference': paired(base,guide,[r['category'] for r in confirm]),
               'paired_factorial_acc_pp': factorial,
               'warmed_runtime_conditional_on_resident_runs': {k: runtime(data,k,prompts[:16],pdigest)
                      for k in ('0011','1111')}}
    args.output.write_text(json.dumps(results, indent=2)+'\n')
    print(json.dumps(results,indent=2))


if __name__ == '__main__':
    main()
