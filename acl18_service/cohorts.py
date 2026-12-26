"""Freeze disjoint subject-stratified Qwen4 serving cohorts."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re


def read_items(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('exclude', nargs='+', type=Path)
    args = parser.parse_args()
    excluded = {row['id'] for path in args.exclude for row in read_items(path)}
    categories = defaultdict(list)
    for row in read_items(args.source):
        if row['id'] not in excluded:
            options = ''.join(dict.fromkeys(re.findall(r'^([A-J])\. ', row['prompt'], re.M)))
            trial = dict(row, options=options)
            if options == 'ABCDEFGHIJ'[:len(options)] and row['answer'] in options and len(options) >= 4:
                categories[row['category']].append(trial)
    assert len(categories) == 14
    seeds = {'development': (0, 6), 'test': (6, 26), 'confirm': (26, 38)}
    splits = {}
    args.output.mkdir(parents=True, exist_ok=True)
    for split, (low, high) in seeds.items():
        subset = []
        for group, rows in sorted(categories.items()):
            ordered = sorted(rows, key=lambda row: hashlib.sha256(f'hadmc18/{group}/{row["id"]}'.encode()).digest())
            assert len(ordered) >= high
            subset.extend(ordered[low:high])
        out = args.output / f'mmlu-{split}.jsonl'
        out.write_text(''.join(json.dumps(item) + '\n' for item in subset))
        splits[split] = {'ids': [row['id'] for row in subset], 'sha256': hashlib.sha256(out.read_bytes()).hexdigest()}
    union = {item for split in splits.values() for item in split['ids']}
    assert len(union) == sum(len(split['ids']) for split in splits.values())
    (args.output/'cohorts.json').write_text(json.dumps(dict(splits,
         source_sha256=hashlib.sha256(args.source.read_bytes()).hexdigest(), excluded=len(excluded)), indent=2) + '\n')


if __name__ == '__main__':
    main()
