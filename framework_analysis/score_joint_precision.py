"""Recompute a paired 2x2 correctness contrast from the archived full text evaluations."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from random import Random

ROOT = Path(__file__).resolve().parent
FOLDERS = ('bf16-triton', 'bf16-int8-state-triton', 'w8-triton', 'w8-int8-state-triton')


def paired_interval(values, seed=20261217, iterations=10000):
    # The finite per-question contrast only takes five integer values.
    count = Counter(values)
    unique, frequency = zip(*sorted(count.items()))
    source = [frequency[unique.index(value)] if value in unique else 0
              for value in range(-2, 3)]
    rng = Random(seed)
    n = len(values)
    draws = []
    for _ in range(iterations):
        remaining = n
        pool = n
        total = 0
        for value, observed in zip(range(-2, 2), source[:-1]):
            if observed and pool:
                selected = rng.binomialvariate(remaining, observed / pool)
                total += value * selected
                remaining -= selected
            pool -= observed
        total += 2 * remaining
        draws.append(100 * total / n)
    draws.sort()
    return draws[249], draws[9749]


def main():
    source = ROOT.parent / 'hadmc3' / 'results' / 'serving-full'
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=source)
    parser.add_argument('--out', type=Path, default=ROOT / 'joint-precision.json')
    args = parser.parse_args()
    cohort, results, hashes = [], [], {}
    for folder in FOLDERS:
        payload = (args.source / folder / 'result.json').read_bytes()
        hashes[folder] = sha256(payload).hexdigest()
        raw = json.loads(payload)
        rows = raw['requests']
        assert len(rows) == len({row['id'] for row in rows}) == 12032
        ids = [row['id'] for row in rows]
        if cohort:
            assert ids == cohort
        cohort = ids
        values = [int(row['correct']) for row in rows]
        results.append(values)
    a,b,c,d = results
    assert tuple(map(sum,results)) == (3284, 3245, 3470, 3483)
    contrast = [(di-ci)-(bi-ai) for ai,bi,ci,di in zip(a,b,c,d)]
    out = {
        'paired_items': len(contrast),
        'conditions': dict(zip(FOLDERS, map(sum, results))),
        'state_int8_change_bf16_pp': 100 * (sum(b)-sum(a)) / len(contrast),
        'state_int8_change_w8a8_pp': 100 * (sum(d)-sum(c)) / len(contrast),
        'contrast_percentage_points': 100 * sum(contrast) / len(contrast),
        'percentile_95_interval_pp': paired_interval(contrast),
        'bootstrap': {'resamples': 10000, 'seed': 20261217, 'unit': 'paired question'},
        'source_sha256': hashes,
    }
    args.out.write_text(json.dumps(out, indent=2)+'\n')


if __name__ == '__main__':
    main()
