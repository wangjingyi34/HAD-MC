"""Evaluate shared multi-token constrained answers through the recurrent codec."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import time
from urllib.request import Request, urlopen


def completion(port, row):
    prefix = 'The correct option is '
    options = row['options']
    pattern = f'{prefix}[{options}]\\.'
    body = {
        'model': 'qwen4-study',
        'messages': [{'role': 'user', 'content': row['prompt'] +
                      '\nReply in exactly this form, replacing X with the option letter: The correct option is X.'}],
        'temperature': 0, 'max_tokens': 16, 'chat_template_kwargs': {'enable_thinking': False},
        'structured_outputs': {'regex': pattern},
    }
    req = Request(f'http://127.0.0.1:{port}/v1/chat/completions', json.dumps(body).encode(),
                  {'Content-Type': 'application/json'})
    start = time.perf_counter()
    with urlopen(req, timeout=300) as stream:
        result = json.load(stream)
    elapsed_ms = (time.perf_counter() - start) * 1000
    text = result['choices'][0]['message']['content']
    usage = result['usage']
    if not re.fullmatch(pattern, text) or usage['completion_tokens'] < 3:
        raise ValueError(f"Unexpected constrained output on {row['id']}: {text!r}")
    prediction = text[-2]
    return {'id': row['id'], 'prediction': prediction, 'answer': row['answer'],
            'correct': prediction == row['answer'], 'input_tokens': usage['prompt_tokens'],
            'output_tokens': usage['completion_tokens'], 'latency_ms': elapsed_ms}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('port', type=int)
    parser.add_argument('inputs', type=Path)
    parser.add_argument('record', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    raw = args.inputs.read_bytes()
    records = [json.loads(line) for line in raw.splitlines()]
    identity = {'input_sha256': hashlib.sha256(raw).hexdigest(),
                'provenance': json.loads(args.record.read_bytes()), 'protocol': 'arc-multi-token-v1'}
    partial = args.out.with_suffix('.progress.jsonl')
    rows = []
    if partial.exists():
        with partial.open() as stream:
            assert identity == json.loads(stream.readline())
            rows = [json.loads(line) for line in stream]
        assert [r['id'] for r in rows] == [r['id'] for r in records[:len(rows)]]
    else:
        partial.write_text(json.dumps(identity) + '\n')
    for example in records[:3]:
        completion(args.port, example)
    with partial.open('a', buffering=1) as stream:
        for row in records[len(rows):]:
            report = completion(args.port, row)
            rows.append(report)
            print(json.dumps(report), file=stream)
    args.out.write_text(json.dumps({**identity, 'requests': rows}, indent=2) + '\n')


if __name__ == '__main__':
    main()
