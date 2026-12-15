"""Compare a complete decay-weighted replay with the other trained-block ablations."""
import argparse
import json
from pathlib import Path
from statistics import mean


def aggregate(items):
    return {
        "mean_nmse": mean(x["mean_head_worst_quarter_nmse"] for x in items),
        "worst_nmse": max(x["max_head_worst_quarter_nmse"] for x in items),
        "state_payload_bytes": sum(x["state_payload_bytes"] for x in items),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline", type=Path)
    parser.add_argument("replay", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--readout-ablation", action="store_true")
    args = parser.parse_args()
    baseline = json.loads(args.baseline.read_text())
    replay = json.loads(args.replay.read_text())
    for key in ("checkpoints", "input_sha256"):
        if baseline[key] != replay[key]:
            raise ValueError(f"Inconsistent {key}.")
    layers = baseline["layers"]
    if len(layers) != 30 or [x["layer"] for x in layers] != [x["layer"] for x in replay["layers"]]:
        raise ValueError("The replays must cover the same 30 trained recurrent blocks.")
    if args.readout_ablation:
        lengths = ("384", "768")
        modes = ("decay_grouped", "layer_decay", "layer_readout", "adaptive_head")
        result = {
            length: {
                mode: aggregate([item["holdout"][length][mode] for item in layers])
                for mode in modes
            }
            for length in lengths
        }
        for models in result.values():
            if len({models[mode]["state_payload_bytes"] for mode in modes[:3]}) != 1:
                raise ValueError("The grouped row policies require identical payload sizes.")
        args.out.write_text(json.dumps(result, indent=2) + "\n")
        return
    summary = {}
    for length in replay["heldout_tokens"]:
        items = [x["holdout"][str(length)] for x in layers]
        adaptive = [x["holdout"][str(length)]["adaptive_mixed"] for x in replay["layers"]]
        summary[str(length)] = {
            "decay_grouped": aggregate(items),
            "adaptive_head": aggregate(adaptive),
        }
    args.out.write_text(json.dumps({
        "scope": baseline["scope"], "layer_count": len(layers), "sequence_lengths": summary,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
