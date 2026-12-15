"""Select high-error heads using calibration-only native decode states."""
import argparse
import json
import math
from pathlib import Path

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("audit", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    audit = json.loads(args.audit.read_text())
    if len(audit) != 30 or any(len(score) != 32 for score in audit.values()):
        raise ValueError("Incomplete Qwen4 audit: expected 30 layers × 32 value heads.")
    plan = {}
    for layer, scores in audit.items():
        if any(not math.isfinite(score) or score < 0 for score in scores):
            raise ValueError(f"Invalid error for {layer}")
        plan[layer] = sorted(sorted(range(len(scores)), key=lambda i: (-scores[i], i))[:len(scores) // 2])
    args.out.write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n")

if __name__ == "__main__":
    main()
