"""Recompute policy contrasts and validate run-level evidence for the serving grid."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
from statistics import mean


def read_json(path):
    return json.loads(path.read_bytes())


def read_jsonl(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def policy_contrasts(root):
    records = read_json(root / 'acl17_experiments/data/ppo-full.json')['outcomes']
    by_pair = {(row['seed'], row['layer']): row for row in records}
    seeds = sorted({row['seed'] for row in records})
    blocks = sorted({row['layer'] for row in records})
    assert len(by_pair) == len(seeds) * len(blocks) == 30
    rng = random.Random(11419)
    draws = [(rng.choices(seeds, k=len(seeds)), rng.choices(blocks, k=len(blocks))) for _ in range(10000)]
    result = {}
    for baseline in ('random_edits', 'random_grid', 'enumeration_prefix'):
        result[baseline] = {}
        for query_index, budget in enumerate((2, 4, 6)):
            delta = {key: row['ppo']['test_reward_by_budget'][query_index] -
                     row[baseline]['test_reward_by_budget'][query_index] for key, row in by_pair.items()}
            sampling = sorted(mean(delta[(seed, block)] for seed in seed_sample for block in block_sample)
                              for seed_sample, block_sample in draws)
            result[baseline][str(budget)] = {
                'mean_difference': mean(delta.values()),
                'crossed_bootstrap_95': [sampling[249], sampling[9749]],
            }
    return {'seeds': len(seeds), 'blocks': len(blocks), 'draws': len(draws), 'ppo_minus_baseline': result}


def serving_records(root):
    data = root / 'acl18_service/data'
    raw_plan = (data / 'recipe.json').read_bytes()
    plan = json.loads(raw_plan)
    plan_hash = hashlib.sha256(raw_plan).hexdigest()
    layers = set(plan['calibration'])
    summary = read_json(data / 'summary.json')
    grid = summary['grids']
    assert set(grid) == {f'{code:04b}' for code in range(16)}
    cohorts = {}
    for split in ('development', 'test', 'confirm'):
        path = data / f'mmlu-{split}.jsonl'
        rows = read_jsonl(path)
        identifiers = {row['id'] for row in rows}
        assert len(identifiers) == len(rows)
        assert identifiers.isdisjoint({r['id'] for _, earlier in cohorts.values() for r in earlier})
        cohorts[split] = (hashlib.sha256(path.read_bytes()).hexdigest(), rows)

    protected = {str(i) for i in plan['bf16_layers_when_lpq_active']}
    totals = Counter()
    for code, table_entry in grid.items():
        lpq, gsp, ssra, kd = (bit == '1' for bit in code)
        width = plan['width'] if gsp else 128
        run = data / 'runs' / f'r-{code}'
        record = read_json(run / 'run-record.json')
        assert record['profile'] == code and record['recipe_sha256'] == plan_hash
        assert record == table_entry['record']
        for stage in ('prefill', 'decode', 'layer'):
            logs = read_jsonl(run / f'{stage}-events.jsonl')
            assert len(layers) == len(logs) == 30 and {item['layer'] for item in logs} == layers
            if stage == 'layer':
                assert all(item['value_width'] == width and item['artifact_sha256'] == plan_hash
                           and item['precision'] == ('torch.int8' if lpq and item['layer'] not in protected
                                                     else 'torch.bfloat16') for item in logs)
            else:
                assert all(item['state_shape'] == [32, width, 128] for item in logs)
            if stage == 'decode':
                assert all(item['packed'] == ssra and item['kd'] == kd and item['decode_backend'] == 'triton'
                           and item['gain_bytes'] == (32 * width * 2 if kd else 0) for item in logs)
                assert sum(item['payload_bytes'] for item in logs) / 2**20 == table_entry['state_payload_mib']
            totals[stage] += len(logs)

        for split in ('development', 'test', 'timed'):
            packet = read_json(run / f'{split}.json')
            digest, expected = cohorts['development' if split == 'timed' else split]
            if split == 'timed':
                expected = expected[:16]
            requests = packet['requests']
            assert packet['input_sha256'] == digest and packet['run_record'] == record
            assert [r['id'] for r in requests] == [r['id'] for r in expected]
            assert abs(mean(r['latency_ms'] for r in requests) - table_entry['splits'][split]['mean_ms']) < 1e-9
            if split != 'timed':
                for response, question in zip(requests, expected):
                    assert response['answer'] == question['answer']
                    assert response['prediction'] in question['options']
                    assert response['correct'] == (response['prediction'] == question['answer'])
                assert sum(r['correct'] for r in requests) == table_entry['splits'][split]['correct']
            else:
                assert all(r['output_tokens'] == 32 for r in requests)
            totals[split] += len(requests)

    return {'recipes': len(grid), 'verified_records': dict(totals),
            'disjoint_cohorts': {name: len(records) for name, (_, records) in cohorts.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    result = {'serving_archive': serving_records(args.root), 'policy': policy_contrasts(args.root)}
    args.output.write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
