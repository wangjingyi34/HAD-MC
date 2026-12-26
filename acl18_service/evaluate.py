"""Evaluate hard multiple-choice accuracy and streaming decode through a local endpoint."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import time
from urllib.request import Request, urlopen


def run_completion(port, content, tokens, pattern=None):
    body = {'model': 'qwen4-study', 'messages': [{'role': 'user', 'content': content}],
            'temperature': 0, 'max_tokens': tokens, 'chat_template_kwargs': {'enable_thinking': False},
            'stream': True, 'stream_options': {'include_usage': True}}
    if pattern:
        body['structured_outputs'] = {'regex': pattern}
    else:
        body['ignore_eos'] = True
    command = Request(f'http://127.0.0.1:{port}/v1/chat/completions', json.dumps(body).encode(),
                      {'Content-Type': 'application/json'})
    fragments = []
    usage = None
    t0 = time.perf_counter()
    with urlopen(command, timeout=300) as stream:
        for line in stream:
            if not line.startswith(b'data: '):
                continue
            payload = line[6:].strip()
            if payload == b'[DONE]':
                break
            packet = json.loads(payload)
            if packet.get('usage'):
                usage = packet['usage']
            for choice in packet.get('choices', ()):
                fragment = choice.get('delta', {}).get('content')
                if fragment:
                    now = time.perf_counter()
                    if not fragments:
                        first = now
                    last = now
                    fragments.append(fragment)
    if not fragments or usage is None:
        raise RuntimeError('Incomplete streaming response.')
    return ''.join(fragments), {'prompt_tokens': usage['prompt_tokens'], 'output_tokens': usage['completion_tokens'],
          'latency_ms': 1000 * (time.perf_counter() - t0), 'first_visible_ms': 1000 * (first-t0),
          'visible_ms_per_output_token': 1000 * (last-first) / max(1,usage['completion_tokens']-1)}


def timed(port, row):
    fixed = 32
    prompt = row['prompt'] + '\nExplain your reasoning in a complete paragraph before selecting the best option.'
    _, measured = run_completion(port, prompt, fixed)
    if measured['output_tokens'] != fixed:
        raise RuntimeError(f'Expected exactly {fixed} generated tokens.')
    return dict(measured, id=row['id'])


def score(port, row):
    prompt = row['prompt'] + '\nReply in exactly this form, replacing X with the option letter: The correct option is X.'
    pattern = f'The correct option is [{row["options"]}]\\.'
    text, measured = run_completion(port, prompt, 16, pattern)
    if not re.fullmatch(pattern, text) or measured['output_tokens'] < 3:
        raise RuntimeError(f'Invalid constrained response for {row["id"]}: {text!r}')
    return dict(measured, id=row['id'], prediction=text[-2], answer=row['answer'], correct=text[-2] == row['answer'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('port', type=int)
    parser.add_argument('source', type=Path)
    parser.add_argument('run', type=Path)
    parser.add_argument('split', choices=('development', 'test', 'confirm', 'timed', 'pilot'))
    parser.add_argument('--trial')
    args = parser.parse_args()
    input_file = args.source / f'mmlu-{args.split if args.split in ("development", "test", "confirm") else "development"}.jsonl'
    raw = input_file.read_bytes()
    items = [json.loads(line) for line in raw.splitlines()]
    action = timed if args.split == 'timed' else score
    if args.split == 'timed':
        items = items[:16]
    if args.split == 'pilot':
        items = items[:2]
    record = json.loads((args.run/'run-record.json').read_text())
    identity = dict(run_record=record, input_sha256=hashlib.sha256(raw).hexdigest(), split=args.split)
    label = args.split if args.trial is None else args.trial
    if args.trial is not None:
        identity['trial'] = label
        identity['runtime_mode'] = (args.run/'runtime-mode.txt').read_text().strip()
    partial = args.run / f'{label}.progress.jsonl'
    output = args.run / f'{label}.json'
    if output.exists():
        return
    completed = []
    if partial.exists():
        with partial.open() as stream:
            assert json.loads(stream.readline()) == identity
            completed = [json.loads(line) for line in stream]
        assert [r['id'] for r in completed] == [r['id'] for r in items[:len(completed)]]
    else:
        partial.write_text(json.dumps(identity) + '\n')
    for row in items[:2]:
        action(args.port, row)
    with partial.open('a', buffering=1) as stream:
        for row in items[len(completed):]:
            result = action(args.port, row)
            completed.append(result)
            print(json.dumps(result), file=stream)
    output.write_text(json.dumps(dict(identity, requests=completed), indent=2) + '\n')


if __name__ == '__main__':
    main()
