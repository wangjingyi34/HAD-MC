"""Audit cached search trajectories, selected matched contrasts, and the kernel unit check."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
from statistics import mean


def load(path):
    return json.loads(path.read_bytes())


def path_summary(paths):
    order = {8: 'LPQ', 4: 'GSP', 2: 'SSRA', 1: 'KD'}
    axes = Counter()
    tuples = set()
    all_axes = 0
    for p in paths:
        assert len(p) == len(set(p)) == 7
        used = {order[int(a, 2) ^ int(b, 2)] for a, b in zip(p, p[1:])}
        axes.update(sorted(used))
        tuples.add(tuple(p))
        all_axes += len(used) == 4
    return {'rollouts': len(paths), 'distinct_paths': len(tuples),
            'rollouts_by_edit_type': {key: axes[key] for key in order.values()},
            'rollouts_with_all_four': all_axes}


def pair(folder, left, right, split):
    a, b = [load(folder / 'runs' / run / f'{split}.json') for run in (left, right)]
    assert a['input_sha256'] == b['input_sha256']
    a, b = a['requests'], b['requests']
    assert len(a) == len(b)
    assert all(x['id'] == y['id'] and x['answer'] == y['answer'] for x, y in zip(a, b))
    plus = sum(y['correct'] and not x['correct'] for x, y in zip(a, b))
    minus = sum(x['correct'] and not y['correct'] for x, y in zip(a, b))
    n = plus + minus
    p = min(1, 2 * sum(math.comb(n, i) for i in range(min(plus, minus) + 1)) / 2**n)
    return {'n': len(a), 'left_correct': sum(x['correct'] for x in a), 'right_correct': sum(y['correct'] for y in b),
            'plus': plus, 'minus': minus, 'exact_mcnemar_p': p}


def audit(root):
    block = load(root / 'acl17_experiments/data/ppo-full.json')['outcomes']
    serve = root / 'acl18_service/data'
    policy = load(serve / 'summary.json')['policy']
    per_seed = {}
    for row in block:
        per_seed.setdefault(row['seed'], set()).add(tuple(row['ppo']['codes']))
    assert len(per_seed) == 5 and all(len(paths) == 1 for paths in per_seed.values())
    delta = {(row['seed'], row['layer']): row['ppo']['test_reward_by_budget'][1] -
             row['random_edits']['test_reward_by_budget'][1] for row in block}
    ranges = {}
    for i, label in enumerate(('seed', 'block')):
        values = [mean(v for key, v in delta.items() if key[i] != omitted)
                  for omitted in sorted({key[i] for key in delta})]
        ranges[label] = [min(values), max(values)]
    unit = load(serve / 'packed-unit.json')
    kernel_error = {str(item['width']): {
        'tokens': len(item['token_errors']),
        'max_relative_l2': max(row['relative_l2'] for row in item['token_errors']),
    } for item in unit}
    return {
        'block_policy_paths': path_summary([r['ppo']['codes'] for r in block]),
        'block_path_consistent_within_seed': True,
        'serving_policy_paths': path_summary([r['transferred_ppo']['path'] for r in policy]),
        'four_query_difference_leave_one_out_range': ranges,
        'full_width_kd_off_vs_on': pair(serve, 'r-0010', 'r-0011', 'test'),
        'width_96_vs_112_joint_grouping': pair(serve, 'repeat-1111', 'mild-1111', 'confirm'),
        'all_enabled_bridge_vs_direct': pair(serve, 'r-1111', 'direct-1111', 'test'),
        'packed_unit_error': kernel_error,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(audit(args.root), indent=2) + '\n')


if __name__ == '__main__':
    main()
