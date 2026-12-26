"""Reproduce the two disjoint, 14-subject serving cohorts from pinned input."""
import argparse
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from random import Random
import json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('full_test', type=Path, help='the prepared full-test.jsonl')
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    source = args.full_test.read_bytes()
    source_hash = sha256(source).hexdigest()
    if source_hash != 'c769bcaef4b555d7617ee6679e5d8208f973be0c7c678ce3e269e6e2fa11ff37':
        raise ValueError('Expected the pinned prepared MMLU-Pro test source')
    rows = defaultdict(list)
    for line in source.decode().splitlines():
        rows[json.loads(line)['category']].append(line)
    rng = Random(20261216)
    manifest = {'seed': 20261216, 'source_sha256': source_hash}
    for category in sorted(rows):
        rng.shuffle(rows[category])
    args.output.mkdir(parents=True, exist_ok=True)
    for split, start, end in (('dev', 0, 6), ('test', 6, 16)):
        subset = [line for category in sorted(rows) for line in rows[category][start:end]]
        rng.shuffle(subset)
        data = ('\n'.join(subset) + '\n').encode()
        (args.output / f'ssra-{split}.jsonl').write_bytes(data)
        manifest[split] = {'count': len(subset), 'sha256': sha256(data).hexdigest()}
    (args.output / 'cohort.json').write_text(json.dumps(manifest, indent=2) + '\n')


if __name__ == '__main__':
    main()
