"""Freeze ARC-Challenge test items by a model-independent hash ordering."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    with ZipFile(args.source) as source:
        member, = [name for name in source.namelist() if name.endswith('/ARC-Challenge-Test.jsonl')]
        raw = source.read(member)
        rows = [json.loads(line) for line in raw.splitlines()]
    assert len(rows) == len({row['id'] for row in rows}) == 1172
    tag = 'hadmc-arc-fixed-20261217'
    ordered = sorted(rows, key=lambda row: hashlib.sha256(f'{tag}:{row["id"]}'.encode()).digest())
    records = []
    for item in ordered[:320]:
        choices = item['question']['choices']
        letters = 'ABCDE'[:len(choices)]
        option_map = dict(zip((choice['label'] for choice in choices), letters, strict=True))
        lines = [item['question']['stem'], *[f'{letter}. {choice["text"]}'
                 for letter, choice in zip(letters, choices, strict=True)]]
        records.append({'id': item['id'], 'prompt': '\n'.join(lines),
                        'answer': option_map[item['answerKey']], 'options': letters})
    args.output.write_text(''.join(json.dumps(record) + '\n' for record in records))
    args.output.with_suffix('.source.json').write_text(json.dumps({
        'member_sha256': hashlib.sha256(raw).hexdigest(), 'archive_member': member,
        'input_sha256': hashlib.sha256(args.output.read_bytes()).hexdigest(),
        'source': 'https://s3-us-west-2.amazonaws.com/ai2-website/data/ARC-V1-Feb2018.zip',
        'order_tag': tag, 'sample': 320, 'split': 'ARC-Challenge test',
    }, indent=2) + '\n')


if __name__ == '__main__':
    main()
