"""Verify archived ACL 2027 diagnostics and the manuscript values in Tables A19/A20 and Appendix M."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DIAG = json.loads((ROOT / "results" / "acl2027-diagnostics.json").read_text())


def close(actual, expected, tol=0.051):
    assert abs(actual - expected) <= tol, (actual, expected)


def main():
    short = DIAG["replay_96_192"]
    # Archived 96/192-token per-layer reduction summary statistics in acl2027-diagnostics.json
    # (supplementary diagnostic detail; Table A18 in Appendix L reports mean head NMSE).
    for length, median, low, high, corr in (
        ("96", 13.2, 1.9, 33.9, -0.10),
        ("192", 19.0, 4.6, 43.3, -0.11),
    ):
        cell = short[length]
        assert cell["layers_improved"] == cell["layers_total"] == 30
        close(cell["median_layer_reduction_pct"], median)
        close(cell["min_layer_reduction_pct"], low)
        close(cell["max_layer_reduction_pct"], high)
        close(cell["depth_correlation"], corr, 0.051)

    long = DIAG["row_allocation_384_768"]
    for length, vs_fixed, vs_heads in (("384", 15.8, 17.0), ("768", 20.8, 20.7)):
        cell = long[length]
        assert cell["layers_improved_vs_whole_heads"] == 30
        close(cell["layer_readout_vs_fixed_per_head_pct"], vs_fixed)
        close(cell["layer_readout_vs_whole_heads_pct"], vs_heads)
    # Table A19 (Appendix M: 384/768-token row allocation, mean NMSE printed x10^3).
    for length, values in (
        ("384", {"adaptive_head": 2.333, "decay_grouped": 2.300, "layer_decay": 1.964,
                 "layer_readout": 1.937}),
        ("768", {"adaptive_head": 2.400, "decay_grouped": 2.405, "layer_decay": 1.934,
                 "layer_readout": 1.905}),
    ):
        for key, value in values.items():
            close(long[length]["mean_nmse_1e3"][key], value, 0.0006)

    serving = DIAG["serving"]
    assert serving["n"] == 12032
    configs = serving["configs"]
    # Table A20 (correct / parsed on 12,032 MMLU-Pro items) and Appendix M text ranges.
    expected_counts = {
        "bf16": (3284, 4619), "w8": (3470, 4909), "bf16-int8": (3245, 4590),
        "w8-int8": (3483, 4927), "w8-fixed": (3447, 4896), "w8-adaptive": (3494, 4922),
        "w8-readout": (3466, 4903),
    }
    for key, (correct, parsed) in expected_counts.items():
        assert (configs[key]["correct"], configs[key]["parsed"]) == (correct, parsed), key
    coverage = [c["parse_coverage_pct"] for c in configs.values()]
    cond = [c["conditional_accuracy_pct"] for c in configs.values()]
    close(min(coverage), 38.15, 0.006)
    close(max(coverage), 40.95, 0.006)
    close(min(cond), 70.4, 0.006)
    close(max(cond), 71.1, 0.006)
    # Text: tail-sensitive latency diagnostics.
    close(configs["w8-readout"]["median_latency_ms"], 956.1)
    close(configs["w8"]["median_latency_ms"], 816.4)
    close(configs["w8-readout"]["median_ttft_ms"], 201.5)
    close(configs["w8"]["median_ttft_ms"], 188.5)
    close(configs["w8-readout"]["p95_latency_ms"], 2012.4)
    close(configs["w8"]["p95_latency_ms"], 856.6)
    assert configs["w8-readout"]["p95_ttft_ms"] > 4 * configs["w8"]["p95_ttft_ms"]
    close(serving["mcnemar_readout_vs_w8"][2], 0.91, 0.006)
    close(serving["mcnemar_adaptive_vs_fixed"][2], 0.13, 0.006)
    sign = serving["subject_sign_readout_vs_w8"]
    assert (sign["improved"], sign["worsened"], sign["tied"]) == (6, 7, 1)
    close(sign["min_pp"], -2.1)
    close(sign["max_pp"], 0.9)
    sign = serving["subject_sign_adaptive_vs_fixed"]
    assert (sign["improved"], sign["worsened"], sign["tied"]) == (9, 4, 1)
    print("ACL 2027 diagnostics verified against manuscript claims.")


if __name__ == "__main__":
    main()
