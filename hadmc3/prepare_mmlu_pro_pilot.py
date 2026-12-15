"""Freeze a stratified MMLU-Pro test pilot separately from calibration inputs."""
import argparse
import collections
import hashlib
import json
from pathlib import Path
from string import ascii_uppercase

DATASET = "TIGER-Lab/MMLU-Pro"
REVISION = "b189ec765aa7ed75c8acfea42df31fdae71f97be"
SEED = "hadmc3-20261215-pilot-v1"


def main():
    from datasets import load_dataset

    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--per-subject", type=int, default=3)
    args = parser.parse_args()
    if args.per_subject < 1:
        raise ValueError("Per-subject quota must be positive.")
    grouped = collections.defaultdict(list)
    for row in load_dataset(DATASET, split="test", revision=REVISION):
        grouped[row["category"]].append(row)
    rows = []
    for category, group in sorted(grouped.items()):
        ordered = sorted(group, key=lambda row: hashlib.sha256(
            f"{SEED}:{row['question_id']}".encode()).digest())
        for row in ordered[:args.per_subject]:
            options = row["options"]
            if len(options) > len(ascii_uppercase):
                raise ValueError("Unsupported choice count")
            choice_text = "\n".join(f"{letter}. {option}" for letter, option in zip(ascii_uppercase, options))
            label = row["answer"].strip()
            if label not in ascii_uppercase[:len(options)]:
                raise ValueError("Invalid answer label")
            rows.append({"id": str(row["question_id"]), "category": category,
                         "prompt": row["question"].strip() + "\n\n" + choice_text, "answer": label})
    payload = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode()
    args.out.write_bytes(payload)
    args.out.with_suffix(".manifest.json").write_text(json.dumps({
        "dataset": DATASET, "revision": REVISION, "split": "test",
        "selection_seed": SEED, "per_subject": args.per_subject,
        "count": len(rows), "sha256": hashlib.sha256(payload).hexdigest(),
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
