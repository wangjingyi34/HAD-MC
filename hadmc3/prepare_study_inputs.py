"""Materialize independent calibration prompts and the complete pinned test split."""
import argparse
import hashlib
import json
from pathlib import Path
from string import ascii_uppercase

from datasets import load_dataset

DATASET = "TIGER-Lab/MMLU-Pro"
REVISION = "b189ec765aa7ed75c8acfea42df31fdae71f97be"


def render(row, include_answer):
    options = "\n".join(f"{letter}. {option}" for letter, option in zip(ascii_uppercase, row["options"]))
    record = {
        "id": str(row["question_id"]), "category": row["category"],
        "prompt": row["question"].strip() + "\n\n" + options,
    }
    if include_answer:
        record["answer"] = row["answer"].strip()
    return record


def write(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    return {"count": len(rows), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    args.directory.mkdir(exist_ok=True, parents=True)
    dataset = load_dataset(DATASET, revision=REVISION)
    calibration = {}
    for row in dataset["validation"]:
        calibration.setdefault(row["category"], render(row, False))
    test = [render(row, True) for row in dataset["test"]]
    if len({row["id"] for row in test}) != len(test):
        raise ValueError("Test IDs are not unique.")
    manifest = {
        "source": DATASET, "revision": REVISION,
        "calibration": write(args.directory / "calibration.jsonl", list(calibration.values())),
        "full_test": write(args.directory / "full-test.jsonl", test),
    }
    (args.directory / "study-inputs.json").write_text(json.dumps(manifest, indent=2) + "\n")

if __name__ == "__main__":
    main()
