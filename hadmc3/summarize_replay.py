"""Validate the all-layer result and produce analysis-ready aggregate JSON."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("replay", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    source = json.loads(args.replay.read_text())
    layers = source["layers"]
    if len(layers) != source["expected_layers"] or len({row["layer"] for row in layers}) != len(layers):
        raise ValueError("The checkpoint replay is incomplete.")
    aggregate = {}
    for horizon in map(str, source["heldout_tokens"]):
        runs = [row["holdout"][horizon] for row in layers]
        result = {}
        for config in runs[0]:
            measurements = [row[config] for row in runs]
            average = mean(x["mean_head_worst_quarter_nmse"] for x in measurements)
            worst = max(x["max_head_worst_quarter_nmse"] for x in measurements)
            total = sum(x["state_payload_bytes"] for x in measurements)
            if not math.isfinite(average) or not math.isfinite(worst) or total <= 0:
                raise ValueError(f"Invalid trial measurements: {config}.")
            result[config] = {"mean_nmse": average, "worst_nmse": worst, "state_payload_bytes": total}
        if result["original"]["mean_nmse"] != 0:
            raise ValueError("The replay did not produce an exact reference self-comparison.")
        if result["fixed_mixed"]["state_payload_bytes"] != result["adaptive_mixed"]["state_payload_bytes"]:
            raise ValueError("The fixed and adaptive mixes are not byte-matched.")
        adaptive = result["adaptive_mixed"]
        fixed = result["fixed_mixed"]
        aggregate[horizon] = {
            "variants": result,
            "adaptive_vs_fixed_mean_nmse_reduction_fraction": 1 - adaptive["mean_nmse"] / fixed["mean_nmse"],
            "adaptive_vs_fixed_worst_nmse_reduction_fraction": 1 - adaptive["worst_nmse"] / fixed["worst_nmse"],
            "adaptive_vs_original_state_payload_reduction_fraction":
                1 - adaptive["state_payload_bytes"] / result["original"]["state_payload_bytes"],
        }
    args.output.write_text(json.dumps({
        "scope": source["scope"], "device": source["device"], "layer_count": len(layers),
        "input_sha256": source["input_sha256"], "aggregate": aggregate,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
