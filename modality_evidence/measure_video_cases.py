"""Evaluate local multimodal serving endpoints with pinned clips and greedy decoding."""
import argparse
import base64
from hashlib import sha256
import json
from pathlib import Path
import re
from statistics import mean, median
from time import perf_counter
from urllib.error import HTTPError
from urllib.request import Request, urlopen


def ask(port, case, encoded):
    prompt = case['prompt'] + '\nReply in exactly this form: The correct option is X.'
    content = [{'type': 'text', 'text': prompt}]
    if encoded:
        content.insert(0, {'type': 'video_url', 'video_url': {'url': 'data:video/mp4;base64,' + encoded}})
    body = {'model': 'qwen4-study', 'messages': [{'role': 'user', 'content': content}],
            'temperature': 0.0, 'top_p': 1.0, 'max_tokens': 16, 'stream': True,
            'stream_options': {'include_usage': True}, 'chat_template_kwargs': {'enable_thinking': False}}
    start = perf_counter()
    raw = Request(f'http://127.0.0.1:{port}/v1/chat/completions',
                  data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
    parts, usage, first = [], None, None
    try:
        reply = urlopen(raw, timeout=120)
    except HTTPError as error:
        raise RuntimeError(error.read().decode()) from error
    with reply:
        for line in reply:
            if not line.startswith(b'data:'):
                continue
            data = line[5:].strip()
            if data == b'[DONE]':
                break
            obj = json.loads(data)
            if obj.get('error'):
                raise RuntimeError(obj['error'])
            if obj.get('usage'):
                usage = obj['usage']
            if obj.get('choices'):
                token = obj['choices'][0].get('delta', {}).get('content')
                if token:
                    if first is None:
                        first = (perf_counter() - start) * 1000
                    parts.append(token)
    text = ''.join(parts)
    found = re.fullmatch(r'\s*The correct option is\s+\(?([A-D])\)?[.。]?\s*', text)
    prediction = found[1] if found else None
    return {'id': case['id'], 'category': case['category'], 'video_sha256': case['sha256'],
            'text': text, 'prediction': prediction, 'correct': prediction == case['answer'],
            'first_text_ms': first, 'latency_ms': (perf_counter() - start) * 1000, 'usage': usage}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('port', type=int)
    parser.add_argument('fixtures', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--omit-video', action='store_true')
    args = parser.parse_args()
    file = args.fixtures / 'video_cases.json'
    clipset = json.loads(file.read_bytes())
    outputs = []
    for case in clipset['cases']:
        clip = (args.fixtures / case['video']).read_bytes()
        assert sha256(clip).hexdigest() == case['sha256']
        encoded = None if args.omit_video else base64.b64encode(clip).decode()
        result = ask(args.port, case, encoded)
        outputs.append(result)
        print(json.dumps(result), flush=True)
    args.output.write_text(json.dumps({
        'manifest_sha256': sha256(file.read_bytes()).hexdigest(), 'video': not args.omit_video,
        'correct': sum(row['correct'] for row in outputs),
        'parsed': sum(row['prediction'] is not None for row in outputs),
        'mean_ms': mean(row['latency_ms'] for row in outputs),
        'median_ms': median(row['latency_ms'] for row in outputs),
        'requests': outputs,
    }, indent=2) + '\n')


if __name__ == '__main__':
    main()
