"""Recover the physical metrics of block recipes selected at the four-edit budget."""
import argparse
import json
from pathlib import Path
from statistics import mean


def reward_terms(row, reference, split):
    def payload(recipe):
        return sum(recipe[key] for key in ('weight_bytes', 'state_payload_bytes', 'adapter_bytes'))

    quality = (1 + reference[f'{split}_nmse']) / (1 + row[f'{split}_nmse'])
    footprint_ratio = payload(row) / payload(reference)
    speed_credit = max(0, 1 - row['ms'] / reference['ms'])
    return quality, footprint_ratio, speed_credit


def score(row, reference, split):
    q, footprint_ratio, speed_credit = reward_terms(row, reference, split)
    return sum(value * weight for value, weight in zip((q, 1 - footprint_ratio, speed_credit), (.5, .3, .2)))


def audit(root):
    folder = root / 'acl17_experiments/data'
    grids = {}
    for path in sorted(folder.glob('grid-*.jsonl')):
        records = path.read_text().splitlines()[1:]
        for line in records:
            row = json.loads(line)
            grids[row['ordinal']] = row['recipes']
    outcomes = json.loads((folder / 'ppo-full.json').read_text())['outcomes']
    methods = ('ppo', 'random_edits', 'random_grid', 'enumeration_prefix')
    results = {method: [] for method in methods}
    for trace in outcomes:
        grid = grids[trace['layer']]
        reference = grid['0000']
        for method in methods:
            history = trace[method]
            proposals = history['codes'][:5]
            assert proposals[0] == '0000' and len(proposals) == 5
            selected = max(proposals, key=lambda code: (score(grid[code], reference, 'development'), -int(code, 2)))
            row = grid[selected]
            reward = score(row, reference, 'test')
            assert abs(reward - history['test_reward_by_budget'][1]) < 1e-12
            _, footprint_ratio, _ = reward_terms(row, reference, 'test')
            results[method].append({
                'seed': trace['seed'], 'layer': trace['layer'],
                'profile': selected, 'test_nmse': row['test_nmse'],
                'block_footprint_ratio': footprint_ratio, 'block_latency_ms': row['ms'],
                'test_reward': reward,
            })
    summary = {method: {field: mean(item[field] for item in entries)
                        for field in ('test_nmse', 'block_footprint_ratio', 'block_latency_ms', 'test_reward')}
               for method, entries in results.items()}
    return {'new_queries': 4, 'evaluation_units': len(outcomes), 'summary': summary, 'selected_profiles': results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive_root', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    result = audit(args.archive_root)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result['summary'], indent=2))


if __name__ == '__main__':
    main()
