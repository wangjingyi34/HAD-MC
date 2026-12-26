"""Independently validate the Qwen4 SSRA+KD runtime records and paired scores."""
import argparse
from hashlib import sha256
import json
from math import comb
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
PATHS = {name: ROOT / 'records-kd/study' / f'ssra-kd-{name}-triton' for name in ('off', 'on')}


def read_json(path):
    return json.loads(path.read_bytes())


def read_lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--language-root', default=ROOT.parent / 'ssra_joint_study', type=Path)
    args = cli.parse_args()
    off, on = (read_json(path / 'run-record.json') for path in PATHS.values())
    assert (off['readout_kd'], on['readout_kd']) == (False, True)
    for field in ('model_revision', 'checkpoint', 'image_digest', 'device', 'bridge_mode'):
        assert off[field] == on[field]
    flags = on['serve_argv'].copy()
    pos = flags.index('--port') + 1
    flags[pos] = off['serve_argv'][pos]
    assert flags == off['serve_argv'] and '--language-model-only' in flags
    assert off['physical_bus'] != on['physical_bus']

    row_plan = args.language_root / 'study/readout-rows.json'
    gain_file = args.language_root / 'study/ssra-kd-fit/readout-kd-gains.json'
    gains = read_json(gain_file)
    assert gains['row_plan_sha256'] == sha(row_plan)
    assert gains['model_revision'] == on['model_revision']
    for path in PATHS.values():
        rows = read_lines(path / 'codec-events.jsonl')
        assert len(rows) == len({row['layer'] for row in rows}) == 30
        assert sum(row['packed_payload_bytes'] for row in rows) == 23823360
        assert all(row['native_arena_retained'] for row in rows)
    enabled = read_lines(PATHS['on'] / 'kd-events.jsonl')
    assert not (PATHS['off'] / 'kd-events.jsonl').exists()
    assert len(enabled) == len({row['layer'] for row in enabled}) == 30
    assert all(row['shape'] == [32, 128] and row['gain_dtype'] == 'torch.bfloat16'
               and row['row_plan_sha256'] == sha(row_plan) for row in enabled)
    report = {'gain_bytes': sum(row['gain_bytes'] for row in enabled)}
    assert report['gain_bytes'] == 245760
    cohorts = read_json(args.language_root / 'cohort.json')
    for phase in ('dev', 'test'):
        questions = args.language_root / f'ssra-{phase}.jsonl'
        tests = read_lines(questions)
        assert sha(questions) == cohorts[phase]['sha256']
        stats, results = {}, {}
        for name, path in PATHS.items():
            outcome = read_json(path / f'{phase}.json')
            assert outcome['heldout_sha256'] == sha(questions)
            assert (outcome['structured_prefix'], outcome['max_tokens'], outcome['concurrency']) == (True, 12, 1)
            rows = outcome['requests']
            assert len(rows) == len(tests) == cohorts[phase]['count']
            for row, case in zip(rows, tests):
                assert row['id'] == case['id']
                assert row['correct'] == (row['prediction'] == case['answer'])
            stats[name] = {'correct': sum(row['correct'] for row in rows),
                           'parsed': sum(row['prediction'] is not None for row in rows),
                           'mean_ms': mean(row['latency_ms'] for row in rows),
                           'p95_ms': outcome['p95_latency_ms_nearest_rank']}
            assert abs(stats[name]['mean_ms'] - outcome['mean_latency_ms']) < 1e-9
            results[name] = rows
        paired = list(zip(results['off'], results['on']))
        off_only = sum(a['correct'] and not b['correct'] for a,b in paired)
        on_only = sum(b['correct'] and not a['correct'] for a,b in paired)
        ndiff = off_only + on_only
        pvalue = min(1, 2 * sum(comb(ndiff,i) for i in range(min(off_only,on_only)+1)) / (2 ** ndiff))
        report[phase] = dict(stats, off_only=off_only, on_only=on_only, mcnemar_p=pvalue,
                             predictions_identical=sum(a['prediction']==b['prediction'] for a,b in paired))
    (ROOT / 'kd-serving-analysis.json').write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    main()
