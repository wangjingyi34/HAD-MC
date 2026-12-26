"""Verify paired Qwen4 video-serving records, payloads, and control results."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
from statistics import mean, median

ROOT = Path(__file__).resolve().parent
CONDITIONS = ('native', 'int8', 'ssra', 'no-video')
NATIVE_BYTES = 30 * 2097152


def fingerprint(path):
    return sha256(path.read_bytes()).hexdigest()


def main():
    source = ROOT / 'fixtures' / 'video_cases.json'
    cases = json.loads(source.read_bytes())['cases']
    assert len(cases) == len({case['id'] for case in cases}) == 48
    assert set(Counter(case['category'] for case in cases).values()) == {12}
    for case in cases:
        assert fingerprint(source.parent / case['video']) == case['sha256']
    results, requests = {}, {}
    endpoints = {}
    for name in CONDITIONS:
        result = json.loads((ROOT / 'records/evidence-video' / f'{name}.json').read_text())
        assert result['manifest_sha256'] == fingerprint(source)
        assert result['video'] == (name != 'no-video')
        rows = result['requests']
        assert [row['id'] for row in rows] == [case['id'] for case in cases]
        for row, case in zip(rows, cases):
            assert row['video_sha256'] == case['sha256']
            assert row['category'] == case['category']
            parsed = re.fullmatch(r'\s*The correct option is\s+\(?([A-D])\)?[.。]?\s*', row['text'])
            assert row['prediction'] == (parsed[1] if parsed else None)
            assert row['correct'] == (row['prediction'] == case['answer'])
        summary = {'correct': sum(row['correct'] for row in rows),
                   'parsed': sum(row['prediction'] is not None for row in rows),
                   'mean_ms': mean(row['latency_ms'] for row in rows),
                   'median_ms': median(row['latency_ms'] for row in rows),
                   'prompt_token_range': [min(row['usage']['prompt_tokens'] for row in rows),
                                          max(row['usage']['prompt_tokens'] for row in rows)]}
        for key in ('correct', 'parsed', 'mean_ms', 'median_ms'):
            assert summary[key] == result[key]
        if name != 'no-video':
            subdir = ROOT / 'records/study' / f'evidence-video-{name}-triton'
            endpoints[name] = json.loads((subdir / 'run-record.json').read_text())
            flags = endpoints[name]['serve_argv']
            assert '--language-model-only' not in flags
            if name != 'native':
                events = [json.loads(line) for line in (subdir / 'codec-events.jsonl').read_text().splitlines()]
                assert len({row['layer'] for row in events}) == len(events) == 30
                assert sum(row['native_active_row_bytes'] for row in events) == NATIVE_BYTES
                assert all(row['native_arena_retained'] for row in events)
                payload = sum(row['packed_payload_bytes'] for row in events)
                assert payload == (16220160 if name == 'int8' else 23823360)
            else:
                payload = NATIVE_BYTES
            summary['active_payload_bytes'] = payload
        results[name], requests[name] = summary, rows
    for attr in ('model_revision', 'image_digest', 'device', 'checkpoint'):
        assert len({record[attr] for record in endpoints.values()}) == 1
    assert len({record['physical_bus'] for record in endpoints.values()}) == 3
    reference_flags = endpoints['native']['serve_argv'].copy()
    for name, record in endpoints.items():
        flags = record['serve_argv'].copy()
        for key in ('--port', '--worker-extension-cls'):
            flags[flags.index(key)+1] = reference_flags[reference_flags.index(key)+1]
        assert flags == reference_flags
        assert results[name]['prompt_token_range'] == results['native']['prompt_token_range']
    assert results['no-video']['prompt_token_range'][1] < results['native']['prompt_token_range'][0]
    for name, rows in requests.items():
        results[name]['same_prediction_as_native_video'] = sum(
            row['prediction'] == base['prediction'] for row, base in zip(rows, requests['native']))
        results[name]['correct_by_task'] = {
            category: sum(row['correct'] for row in rows if row['category'] == category)
            for category in sorted({case['category'] for case in cases})}
    analysis = {'questions': len(cases), 'distinct_video_files': len({case['sha256'] for case in cases}),
                'dataset_manifest_sha256': fingerprint(source), 'results': results}
    (ROOT / 'video-analysis.json').write_text(json.dumps(analysis, indent=2) + '\n')


if __name__ == '__main__':
    main()
