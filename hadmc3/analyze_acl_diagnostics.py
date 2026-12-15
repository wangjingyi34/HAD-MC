"""Recompute the ACL 2027 diagnostic statistics from released result files.

Inputs (all already present under ``hadmc3/results``):
  * qwen4-gdn-replay.json            -- 30-block replay at 96 / 192 tokens
  * qwen4-readout-replay.json        -- 30-block row-allocation replay at 384 / 768 tokens
  * serving-full/*/result.json       -- six full MMLU-Pro configurations
  * serving-readout-full/readout-full.json

The optional ``--full-test`` file is the JSONL produced by
``prepare_study_inputs.py``; it supplies the MMLU-Pro subject of each question
id for the per-subject sign counts. Without it the script still reports every
other statistic and leaves the subject block empty.
"""
import argparse
import hashlib
import json
import statistics
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SERVING = {
    "bf16": "serving-full/bf16-triton/result.json",
    "w8": "serving-full/w8-triton/result.json",
    "bf16-int8": "serving-full/bf16-int8-state-triton/result.json",
    "w8-int8": "serving-full/w8-int8-state-triton/result.json",
    "w8-fixed": "serving-full/w8-fixed-triton/result.json",
    "w8-adaptive": "serving-full/w8-adaptive-triton/result.json",
    "w8-readout": "serving-readout-full/readout-full.json",
}


def load(path):
    return json.loads(Path(path).read_text())


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def percentile(values, q):
    ordered = sorted(values)
    pos = (len(ordered) - 1) * q / 100.0
    low = int(pos)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (pos - low)


def pearson(xs, ys):
    mx, my = statistics.fmean(xs), statistics.fmean(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = (sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys)) ** 0.5
    return num / den if den else 0.0


def replay_blocks(result_dir):
    """Per-layer adaptive-versus-fixed reductions on the 96/192 replay."""
    data = load(result_dir / "qwen4-gdn-replay.json")
    out = {}
    for length in (96, 192):
        reductions = []
        for layer in data["layers"]:
            cell = layer["holdout"][str(length)]
            fixed = cell["fixed_mixed"]["mean_head_worst_quarter_nmse"]
            adaptive = cell["adaptive_mixed"]["mean_head_worst_quarter_nmse"]
            reductions.append((fixed - adaptive) / fixed * 100.0)
        out[str(length)] = {
            "layers_total": len(reductions),
            "layers_improved": sum(1 for value in reductions if value > 0),
            "median_layer_reduction_pct": round(statistics.median(reductions), 1),
            "min_layer_reduction_pct": round(min(reductions), 1),
            "max_layer_reduction_pct": round(max(reductions), 1),
            "depth_correlation": round(
                pearson(list(range(len(reductions))), reductions), 2
            ),
        }
    return out


def readout_blocks(result_dir):
    """Layer-wide allocation ablation at 384/768 tokens (CPU replay)."""
    data = load(result_dir / "qwen4-readout-replay.json")
    variants = ("adaptive_head", "decay_grouped", "layer_decay", "layer_readout")
    out = {}
    for length in (384, 768):
        means = {
            name: statistics.fmean(
                layer["holdout"][str(length)][name]["mean_head_worst_quarter_nmse"]
                for layer in data["layers"]
            )
            for name in variants
        }
        per_layer = []
        for layer in data["layers"]:
            cell = layer["holdout"][str(length)]
            base = cell["adaptive_head"]["mean_head_worst_quarter_nmse"]
            final = cell["layer_readout"]["mean_head_worst_quarter_nmse"]
            per_layer.append((base - final) / base * 100.0)
        out[str(length)] = {
            "mean_nmse_1e3": {k: round(v * 1e3, 3) for k, v in means.items()},
            "layer_readout_vs_fixed_per_head_pct": round(
                (means["decay_grouped"] - means["layer_readout"]) / means["decay_grouped"] * 100.0, 1
            ),
            "layer_readout_vs_whole_heads_pct": round(
                (means["adaptive_head"] - means["layer_readout"]) / means["adaptive_head"] * 100.0, 1
            ),
            "layers_improved_vs_whole_heads": sum(1 for value in per_layer if value > 0),
        }
    return out


def mcnemar_exact(rows_a, rows_b):
    only_a = sum(1 for a, b in zip(rows_a, rows_b) if a["correct"] and not b["correct"])
    only_b = sum(1 for a, b in zip(rows_a, rows_b) if not a["correct"] and b["correct"])
    n = only_a + only_b
    if n == 0:
        return only_a, only_b, 1.0
    tail = sum(comb(n, k) for k in range(min(only_a, only_b) + 1)) / 2 ** n
    return only_a, only_b, min(1.0, 2.0 * tail)


def serving_diagnostics(result_dir, full_test=None):
    configs = {key: {row["id"]: row for row in load(result_dir / path)["requests"]}
               for key, path in SERVING.items()}
    ids = sorted(configs["w8"])
    assert all(sorted(rows) == ids for rows in configs.values()), "ID mismatch"
    summary = {"n": len(ids), "configs": {}}
    for key, rows in configs.items():
        ordered = [rows[i] for i in ids]
        correct = sum(1 for r in ordered if r["correct"])
        parsed = sum(1 for r in ordered if r["prediction"] is not None)
        latencies = [r["latency_ms"] for r in ordered]
        ttfts = [r["ttft_first_visible_text_ms"] for r in ordered]
        summary["configs"][key] = {
            "correct": correct,
            "parsed": parsed,
            "parse_coverage_pct": round(parsed / len(ids) * 100.0, 2),
            "conditional_accuracy_pct": round(correct / parsed * 100.0, 2),
            "mean_latency_ms": round(statistics.fmean(latencies), 1),
            "median_latency_ms": round(statistics.median(latencies), 1),
            "p95_latency_ms": round(percentile(latencies, 95), 1),
            "median_ttft_ms": round(statistics.median(ttfts), 1),
            "p95_ttft_ms": round(percentile(ttfts, 95), 1),
        }
    summary["mcnemar_readout_vs_w8"] = mcnemar_exact(
        [configs["w8-readout"][i] for i in ids], [configs["w8"][i] for i in ids]
    )
    summary["mcnemar_adaptive_vs_fixed"] = mcnemar_exact(
        [configs["w8-adaptive"][i] for i in ids], [configs["w8-fixed"][i] for i in ids]
    )
    readout = [configs["w8-readout"][i]["latency_ms"] for i in ids]
    base = [configs["w8"][i]["latency_ms"] for i in ids]
    diffs = [a - b for a, b in zip(readout, base)]
    summary["readout_minus_w8_latency"] = {
        "median_ms": round(statistics.median(diffs), 1),
        "fraction_slower": round(sum(1 for d in diffs if d > 0) / len(diffs), 3),
    }
    summary["subjects"] = {}
    if full_test:
        subject = {row["id"]: row["category"] for row in map(json.loads, Path(full_test).open())}
        names = sorted(set(subject.values()))
        assert len(names) == 14 and set(subject) == set(ids)
        exact = {}
        for name in names:
            members = [i for i in ids if subject[i] == name]
            cell = {"n": len(members)}
            exact[name] = {}
            for key in ("w8", "w8-readout", "w8-fixed", "w8-adaptive"):
                exact[name][key] = (
                    sum(1 for i in members if configs[key][i]["correct"]) / len(members) * 100.0
                )
                cell[key] = round(exact[name][key], 1)
            summary["subjects"][name] = cell
        for tag, a, b in (("readout_vs_w8", "w8-readout", "w8"),
                          ("adaptive_vs_fixed", "w8-adaptive", "w8-fixed")):
            deltas = [exact[name][a] - exact[name][b] for name in names]
            summary[f"subject_sign_{tag}"] = {
                "improved": sum(1 for d in deltas if d > 0),
                "worsened": sum(1 for d in deltas if d < 0),
                "tied": sum(1 for d in deltas if d == 0),
                "min_pp": round(min(deltas), 1),
                "max_pp": round(max(deltas), 1),
            }
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--full-test", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "acl2027-diagnostics.json")
    args = parser.parse_args()
    sources = [args.results / "qwen4-gdn-replay.json", args.results / "qwen4-readout-replay.json",
               *[args.results / p for p in SERVING.values()]]
    report = {
        "scope": "ACL 2027 manuscript diagnostics; derived only from released result files",
        "source_sha256": {str(p.relative_to(args.results)): sha256(p) for p in sources},
        "replay_96_192": replay_blocks(args.results),
        "row_allocation_384_768": readout_blocks(args.results),
        "serving": serving_diagnostics(args.results, args.full_test),
    }
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report["replay_96_192"], indent=2))
    print(json.dumps(report["row_allocation_384_768"], indent=2))
    print(json.dumps({k: v for k, v in report["serving"].items() if k != "configs"}, indent=2))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
