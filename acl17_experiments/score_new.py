"""Check recorded experiment identities and rebuild new submission metrics."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import statistics

MODES = ('native', 'int8', 'decay', 'transport', 'ssra')


def read(path):
    return json.loads(path.read_bytes())


def interval(values, seed=9143):
    rng = random.Random(seed)
    averages = sorted(statistics.mean(rng.choices(values, k=len(values))) for _ in range(5000))
    return averages[124], averages[4874]


def arc(path):
    prompt_file = path / 'arc.jsonl'
    inputs = [json.loads(line) for line in prompt_file.read_bytes().splitlines()]
    expected_ids = [item['id'] for item in inputs]
    digest = hashlib.sha256(prompt_file.read_bytes()).hexdigest()
    assert len(set(expected_ids)) == len(expected_ids) == 320
    source = read(path / 'arc.source.json')
    assert source['input_sha256'] == digest
    outcomes, summary = {}, {}
    models, images, devices, args = set(), set(), set(), set()
    for method in MODES:
        outcomes[method] = []
        per_placement = []
        for p in ('a', 'b'):
            run = path / 'arc' / p / method
            result = read(run / 'result.json')
            record = result['provenance']
            models.add(record['model_revision'])
            images.add(record['image_digest'])
            devices.add(record['device'])
            static = iter(record['serve_argv'])
            args.add(tuple(value for value in static if not (
                value in ('--port', '--worker-extension-cls') and next(static, None) is not None)))
            assert result['input_sha256'] == digest
            rows = result['requests']
            assert [item['id'] for item in rows] == expected_ids
            for measured, original in zip(rows, inputs, strict=True):
                assert measured['answer'] == original['answer']
                assert measured['prediction'] in original['options']
                assert measured['correct'] == (measured['prediction'] == original['answer'])
                assert measured['output_tokens'] >= 3 and measured['latency_ms'] > 0
            if method != 'native':
                codec = [json.loads(line) for line in (run / 'codec.jsonl').read_bytes().splitlines()]
                assert len({event['layer'] for event in codec}) == len(codec) == 30
                assert all(event['native_arena_retained'] for event in codec)
                native = sum(event['native_active_row_bytes'] for event in codec)
                assert native == 60 * 2**20
                payload = sum(event['packed_payload_bytes'] for event in codec)
            else:
                payload = 60 * 2**20
            sample = [int(line) for line in (run / 'vram-mib.txt').read_text().split()]
            assert len(sample) >= 2 and min(sample) > 1000
            times = sorted(float(item['latency_ms']) for item in rows)
            per_placement.append({'physical_bus': record['physical_bus'],
                'correct': sum(row['correct'] for row in rows), 'state_mib': payload / 2**20,
                'mean_ms': statistics.mean(times), 'median_ms': statistics.median(times),
                'p95_ms': times[(95 * len(times) + 99) // 100 - 1],
                'median_completion_tokens': statistics.median(row['output_tokens'] for row in rows),
                'observed_device_vram_gib': max(sample) / 1024, 'vram_samples': len(sample)})
            outcomes[method].append([item['correct'] for item in rows])
        assert per_placement[0]['state_mib'] == per_placement[1]['state_mib']
        summary[method] = {'by_placement': per_placement, 'state_mib': per_placement[0]['state_mib'],
                           'mean_ms': statistics.mean(r['mean_ms'] for r in per_placement)}
    assert len(models) == len(images) == len(devices) == len(args) == 1
    assert len({summary[key]['state_mib'] for key in ('ssra', 'decay', 'transport')}) == 1
    paired = {}
    for other in ('native', 'int8', 'decay', 'transport'):
        differences = [50 * sum(outcomes['ssra'][r][i] - outcomes[other][r][i] for r in (0, 1))
                       for i in range(len(inputs))]
        paired[other] = {'ssra_minus_other_pp': statistics.mean(differences),
                         'question_clustered_ci95_pp': interval(differences)}
    return {'summary': summary, 'paired': paired, 'model_revision': next(iter(models)),
            'image': next(iter(images)), 'device': next(iter(devices)), 'questions': len(inputs)}


def rankings(path):
    lookup = {}
    for name, filename in [('decay', 'decay-new-rows.json'), ('transport', 'transport-frozen-rows.json'),
                           ('ssra', 'readout-rows.json')]:
        data = (path / filename).read_bytes()
        lookup[name] = (hashlib.sha256(data).hexdigest(), json.loads(data))
    for key in ('value_scales', 'value_order'):
        for ordinal, layout in lookup['ssra'][1]['layers'].items():
            assert all(layout[key] == plan['layers'][ordinal][key] for _, plan in lookup.values())
    assert lookup['transport'][1]['frozen_codec_sha256'] == lookup['ssra'][0]
    rows = []
    for shard in range(4):
        metadata, *records = [json.loads(line) for line in (path / f'rank-{shard}.jsonl').read_bytes().splitlines()]
        assert metadata['shard'] == shard
        assert metadata['plan_sha256'] == {k: v[0] for k, v in lookup.items()}
        rows.extend(records)
    assert len(rows) == len({r['layer'] for r in rows}) == 30
    result = {}
    for n in (384, 768):
        details = {mode: [statistics.mean(d['nmse'][mode] for d in row['metrics'] if d['length'] == n)
                         for row in rows] for mode in lookup}
        assert all(math.isfinite(x) for values in details.values() for x in values)
        result[str(n)] = {'nmse_times_thousand': {k: 1000 * statistics.mean(x) for k, x in details.items()},
             'ssra_wins_out_of_30': {k: sum(a < b for a, b in zip(details['ssra'], x))
                                     for k, x in details.items() if k != 'ssra'}}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    data = {'arc': arc(args.directory), 'ranking_replay': rankings(args.directory),
            'joint': read(args.directory / 'ppo-full.json')['summary']}
    args.output.write_text(json.dumps(data, indent=2) + '\n')
    print(json.dumps(data, indent=2))


if __name__ == '__main__':
    main()
