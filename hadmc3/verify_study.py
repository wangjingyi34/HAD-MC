"""Check paired Qwen4 evidence and report results only for complete cohorts."""
import argparse
import json
from math import sqrt
from pathlib import Path

WEIGHT_STATE = {
    "bf16-triton": ("BF16", "FP32"),
    "w8-triton": ("W8A8", "FP32"),
    "bf16-int8-state-triton": ("BF16", "INT8"),
    "w8-int8-state-triton": ("W8A8", "INT8"),
    "w8-fixed-triton": ("W8A8", "Fixed FP16/INT8"),
    "w8-adaptive-triton": ("W8A8", "Adaptive FP16/INT8"),
}

WEIGHT_REVISIONS = {
    "BF16": "be841953a262e728c8cee0ce171d052a070ad512",
    "W8A8": "1bc336de1ec1367dd1a706290a74c7b0948d6585",
}
STATE_MODES = {
    "FP32": "off",
    "INT8": "int8",
    "Fixed FP16/INT8": "fixed",
    "Adaptive FP16/INT8": "adaptive",
}
DATASET_HASHES = {
    "pilot": "01e69b5a92b113ef8e0e2d813fd4373aab796bd0b6efa333efad0442c7359aa3",
    "result": "c769bcaef4b555d7617ee6679e5d8208f973be0c7c678ce3e269e6e2fa11ff37",
}
IMAGE_DIGEST = "sha256:e4028da0b18fdd16f07724eb8146699029f47ef5799433d178fada08e3151ad0"


def read_json_file(path):
    return json.loads(path.read_text())


def read_json_lines(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("study", type=Path)
    parser.add_argument("--cohort", choices=("pilot", "result"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    expected_count = 42 if args.cohort == "pilot" else 12032
    results = {}
    aligned_ids = None
    reference_args = None
    expected_hash = DATASET_HASHES[args.cohort]
    for phase, (weight, state) in WEIGHT_STATE.items():
        folder = args.study / phase
        record = read_json_file(folder / f"{args.cohort}.json")
        rows = record["requests"]
        ids = [row["id"] for row in rows]
        if len(rows) != expected_count or len(set(ids)) != expected_count:
            raise ValueError(f"{phase}: incomplete or duplicate rows")
        if not record["structured_prefix"] or record["concurrency"] != 1 or record["max_tokens"] != 12:
            raise ValueError(f"{phase}: request protocol mismatch")
        if aligned_ids is None:
            aligned_ids = ids
        if ids != aligned_ids or expected_hash != record["heldout_sha256"]:
            raise ValueError(f"{phase}: held-out items do not align")
        provenance = record["provenance"]
        if provenance["image_digest"] != IMAGE_DIGEST or provenance["model_revision"] != WEIGHT_REVISIONS[weight]:
            raise ValueError(f"{phase}: unexpected image or checkpoint revision")
        mode = STATE_MODES[state]
        if provenance["bridge_mode"] != mode:
            raise ValueError(f"{phase}: incorrect serving bridge mode")
        argv = provenance["serve_argv"]
        invariant_args = argv[argv.index("--tokenizer-mode"):argv.index("--moe-backend") + 2]
        if invariant_args[-1] != "triton" or argv[argv.index("--max-num-seqs") + 1] != "1":
            raise ValueError(f"{phase}: incorrect backend or sequence budget")
        if reference_args is None:
            reference_args = invariant_args
        if invariant_args != reference_args:
            raise ValueError(f"{phase}: inconsistent runtime configuration")
        native = state == "FP32"
        if native:
            storage = 60 * 2**20
        else:
            codec = read_json_lines(folder / "codec-events.jsonl")
            if len({x["layer"] for x in codec}) != 30 or len(codec) != 30:
                raise ValueError(f"{phase}: expected exactly 30 codec records")
            if any(x["policy"] != mode or not x["native_arena_retained"] for x in codec):
                raise ValueError(f"{phase}: unexpected codec evidence")
            if any(x["active_state_shape"] != [32, 128, 128] or x["native_active_row_bytes"] != 2 * 2**20
                   for x in codec):
                raise ValueError(f"{phase}: incompatible recurrent-state row")
            storage = sum(x["packed_payload_bytes"] for x in codec)
            if not 0 < storage < 60 * 2**20:
                raise ValueError(f"{phase}: invalid compressed active-state size")
        results[phase] = {
            "weights": weight, "state": state, "n": expected_count,
            "correct": sum(row["correct"] for row in rows),
            "parsed": sum(row["prediction"] is not None for row in rows),
            "mean_request_latency_ms": record["mean_latency_ms"],
            "p95_request_latency_ms": record["p95_latency_ms_nearest_rank"],
            "median_first_visible_text_ms": record["median_first_visible_text_ms"],
            "output_tokens_per_request_second": record["output_tokens_per_request_second"],
            "active_state_payload_bytes": storage,
        }
    fixed = read_json_file(args.study / "w8-fixed-triton" / f"{args.cohort}.json")
    adaptive = read_json_file(args.study / "w8-adaptive-triton" / f"{args.cohort}.json")
    if results["w8-fixed-triton"]["active_state_payload_bytes"] != results["w8-adaptive-triton"]["active_state_payload_bytes"]:
        raise ValueError("Adaptive and fixed allocations do not share a payload budget.")
    differences = [int(a["correct"]) - int(b["correct"])
                   for a, b in zip(adaptive["requests"], fixed["requests"], strict=True)]
    delta = sum(differences) / expected_count
    stderr = sqrt(sum((x - delta)**2 for x in differences) / (expected_count * (expected_count - 1)))
    args.out.write_text(json.dumps({
        "scope": args.cohort, "n": expected_count, "heldout_sha256": expected_hash,
        "image_digest": IMAGE_DIGEST, "configurations": results,
        "adaptive_minus_fixed_paired_accuracy_fraction": delta,
        "paired_normal_95_interval": [delta - 1.96 * stderr, delta + 1.96 * stderr],
        "notes": "Unparsed answers are incorrect; serving arenas retained. Latency under concurrent other-card runs is descriptive.",
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
