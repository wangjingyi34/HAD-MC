"""Compare the readout layout with the same questions in the singleton study."""
import argparse
import json
from math import sqrt
from pathlib import Path

COMPARATORS = (
    "bf16-triton", "w8-triton", "w8-int8-state-triton", "w8-fixed-triton", "w8-adaptive-triton",
)


def serving_settings(record):
    argv = record["serve_argv"]
    return argv[argv.index("--tokenizer-mode"):argv.index("--moe-backend") + 2]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("readout", type=Path)
    parser.add_argument("comparators", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    candidate = json.loads(args.readout.read_text())
    rows = candidate["requests"]
    ids = [row["id"] for row in rows]
    if len(set(ids)) != len(ids) or len(ids) != 12032:
        raise ValueError("The readout configuration must cover the full test split.")
    differences = {}
    for name in COMPARATORS:
        baseline = json.loads((args.comparators / name / "result.json").read_text())
        reference = baseline["requests"]
        if candidate["heldout_sha256"] != baseline["heldout_sha256"] or ids != [x["id"] for x in reference]:
            raise ValueError(f"{name}: test IDs or file hash differ")
        runtime = baseline["provenance"]
        if any(serving_settings(x["provenance"]) != serving_settings(runtime) for x in candidate["shards"]):
            raise ValueError(f"{name}: serving arguments differ")
        differences_by_id = [
            int(left["correct"]) - int(right["correct"])
            for left, right in zip(rows, reference, strict=True)
        ]
        n = len(rows)
        delta = sum(differences_by_id) / n
        stderr = sqrt(sum((x - delta) ** 2 for x in differences_by_id) / (n * (n - 1)))
        differences[name] = {
            "accuracy_delta": delta,
            "paired_normal_95_interval": [delta - 1.96 * stderr, delta + 1.96 * stderr],
            "readout_only_correct": differences_by_id.count(1),
            "comparator_only_correct": differences_by_id.count(-1),
        }
    args.out.write_text(json.dumps({
        "count": len(rows),
        "correct": sum(row["correct"] for row in rows),
        "parsed": sum(row["prediction"] is not None for row in rows),
        "mean_request_latency_ms": candidate["mean_latency_ms"],
        "p95_request_latency_ms_nearest_rank": candidate["p95_latency_ms_nearest_rank"],
        "active_state_payload_bytes": candidate["active_state_payload_bytes"],
        "comparisons": differences,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
