"""Create config views over the same W8A8 source shards."""
import argparse
import fcntl
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('destination', type=Path)
    parser.add_argument('width', type=int)
    args = parser.parse_args()
    args.destination.mkdir(parents=True, exist_ok=True)
    with (args.destination / ".config.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for path in args.source.iterdir():
            target = args.destination / path.name
            if path.name == 'config.json':
                config = json.loads(path.read_text())
                config['text_config']['linear_value_head_dim'] = args.width
                target.write_text(json.dumps(config, indent=2) + '\n')
            elif not target.exists():
                target.symlink_to(path.resolve())


if __name__ == '__main__':
    main()
