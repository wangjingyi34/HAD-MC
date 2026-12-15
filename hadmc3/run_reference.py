"""Independent calibration and evaluation on synthetic gated-delta streams."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from loop_compression import calibrate, pack_state, run_head, trajectory_error


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    heads, width, features = 4, 24, 24
    seed = 19231
    rng = np.random.default_rng(seed)
    weights = rng.normal(0, 0.2, (heads, features, width * 3)).astype(np.float32)
    calibration = [rng.normal(size=(n, features)).astype(np.float32) for n in (96, 192)]
    test = [rng.normal(size=(n, features)).astype(np.float32) for n in (128, 256, 512)]
    budget = 4100
    total_budget = 11500
    joint = calibrate(calibration, weights, budget, total_budget)
    configurations = {
        "reference": ("fp32", ("fp32",) * heads),
        "weight_only": ("int8", ("fp32",) * heads),
        "state_only": ("fp32", ("int8",) * heads),
        "fixed_combination": ("int8", ("int8",) * heads),
        "fixed_mixed_same_budget": ("int8", ("fp16", "fp16", "int8", "int8")),
        "joint_quality_first": (joint["weight_precision"], joint["state_precision_by_head"]),
    }
    reference = [[run_head(stream, head, "fp32", "fp32")[0] for head in weights] for stream in test]
    metrics = {}
    for name, (weight_precision, state_plan) in configurations.items():
        by_horizon = {}
        state_bytes = 0
        for stream, targets in zip(test, reference, strict=True):
            results = [
                run_head(stream, head, precision, weight_precision)
                for head, precision in zip(weights, state_plan, strict=True)
            ]
            state_bytes = sum(state.nbytes for _, state in results)
            by_horizon[str(len(stream))] = max(
                trajectory_error(output, target) for (output, _), target in zip(results, targets, strict=True)
            )
        metrics[name] = {
            "weight_precision": weight_precision,
            "state_precision_by_head": state_plan,
            "weight_bytes": sum(pack_state(head, weight_precision).nbytes for head in weights),
            "state_bytes": state_bytes,
            "heldout_worst_quarter_nmse": by_horizon,
        }
    assert all(x == 0 for x in metrics["reference"]["heldout_worst_quarter_nmse"].values())
    assert metrics["joint_quality_first"]["state_bytes"] <= budget
    zero_pack = pack_state(np.zeros((4, 4), dtype=np.float32), "int8")
    assert np.isfinite(zero_pack.unpack()).all() and not np.any(zero_pack.unpack())
    arrays = {}
    for index, head in enumerate(weights):
        packed = pack_state(head, joint["weight_precision"])
        arrays[f"head_{index}_weight"] = packed.values
        if packed.scales is not None:
            arrays[f"head_{index}_scale"] = packed.scales
    checkpoint = args.out.with_name("synthetic-packed-weights.npz")
    np.savez(checkpoint, **arrays)
    with np.load(checkpoint, allow_pickle=False) as saved:
        for name, data in arrays.items():
            np.testing.assert_array_equal(saved[name], data)
    manifest = {
        "evidence": "synthetic gated-delta recurrence; no Qwen checkpoint or language quality measurement",
        "seed": seed,
        "weights_sha256": hashlib.sha256(weights.tobytes()).hexdigest(),
        "calibration_sha256": [hashlib.sha256(stream.tobytes()).hexdigest() for stream in calibration],
        "heldout_sha256": [hashlib.sha256(stream.tobytes()).hexdigest() for stream in test],
        "state_budget": budget,
        "total_payload_budget": total_budget,
        "synthetic_checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "numpy_version": np.__version__,
        "joint_calibration": joint,
        "variants": metrics,
    }
    args.out.write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
