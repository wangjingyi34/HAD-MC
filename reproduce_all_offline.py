#!/usr/bin/env python3
"""One-command offline CPU verification for the HAD-MC ACL 2027 supplementary archives.

Usage (after extracting BOTH the anonymous software ZIP and the anonymous data ZIP
into the same directory so that HAD-MC_Anonymous_Supplementary/ is merged):

    cd HAD-MC_Anonymous_Supplementary
    python3 reproduce_all_offline.py

Requirements: Python 3.12+ standard library ONLY (tested on Python 3.13.12;
three scoring scripts use random.Random.binomialvariate, added in Python 3.12.
No torch, numpy, vLLM, GPU, or network access is needed).

Guarantees:
- Never writes to or modifies ANY file in the extracted supplementary directory.
  Every script runs inside a fresh temporary copy (deleted on exit) with bytecode
  generation disabled.
- Re-runs 12 offline audit/scoring scripts from archived raw measurements and
  compares their recomputed JSON against the shipped reference JSON (integers,
  booleans, strings, and structure must match exactly; floating-point values use
  tolerance 1e-12 to absorb last-bit platform rounding such as 1e-16).
- Runs hadmc3/verify_acl_claims.py and requires exit status 0.
- Checks cohort file SHA-256 bindings and MMLU-Pro split sizes/disjointness
  (22 assertions).
- Asserts 64 manuscript claim checks against the recomputed values (Tables 1, 2,
  4, 5, 8, A30, A31, A32, plus abstract percentages, runtime deltas and paired
  counts).

Exit status: 0 if and only if every check passes; non-zero otherwise.
"""

import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def diff_json(a, b, path="$", diffs=None, tol=1e-12):
    if diffs is None:
        diffs = []
    if isinstance(a, bool) or isinstance(b, bool) or a is None or b is None:
        if a is not b:
            diffs.append(f"{path}: {a!r} != {b!r}")
    elif isinstance(a, int) and isinstance(b, int):
        if a != b:
            diffs.append(f"{path}: {a} != {b}")
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if (math.isnan(a) != math.isnan(b)) or (
            not math.isnan(a) and abs(a - b) > tol * max(1.0, abs(a), abs(b))
        ):
            diffs.append(f"{path}: {a!r} vs {b!r}")
    elif isinstance(a, str) and isinstance(b, str):
        if a != b:
            diffs.append(f"{path}: {a!r} != {b!r}")
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            diffs.append(f"{path}.len: {len(a)} != {len(b)}")
        else:
            for i, (x, y) in enumerate(zip(a, b)):
                diff_json(x, y, f"{path}[{i}]", diffs, tol)
    elif isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            diffs.append(
                f"{path} keys: missing={sorted(set(b)-set(a))[:5]} extra={sorted(set(a)-set(b))[:5]}"
            )
        else:
            for k in sorted(a):
                diff_json(a[k], b[k], f"{path}.{k}", diffs, tol)
    elif type(a) is not type(b):
        diffs.append(f"{path}: type {type(a).__name__} != {type(b).__name__}")
    return diffs


# name -> (script relative path, argv builder, produced JSON path or None, reference JSON path or None)
# Placeholders in argv strings: {W} = temporary working copy root, {O} = temp output dir.
SCRIPT_TASKS = [
    (
        "recipe_audit (Tables 4, 5, 8 and reward audits)",
        "acl22_controller/recipe_audit.py",
        ["{W}", "{O}/recipe-audit.json"],
        "{O}/recipe-audit.json",
        "acl22_controller/recipe-audit.json",
    ),
    (
        "experiment_audit (16-recipe archive and policy contrasts)",
        "acl23_experiment/experiment_audit.py",
        ["{W}", "{O}/experiment-audit.json"],
        "{O}/experiment-audit.json",
        "acl23_experiment/experiment-audit.json",
    ),
    (
        "final_audit (policy paths and matched quality contrasts)",
        "acl24_final/final_audit.py",
        ["{W}", "{O}/final-audit.json"],
        "{O}/final-audit.json",
        "acl24_final/final-audit.json",
    ),
    (
        "ppo_operating_points (per-trace PPO operating points)",
        "acl27_ppo/ppo_operating_points.py",
        ["{W}", "{O}/ppo-operating-points.json"],
        "{O}/ppo-operating-points.json",
        "acl27_ppo/ppo-operating-points.json",
    ),
    (
        "paired_review (MMLU-Pro paired accuracy and warmed runtime)",
        "acl19_review/paired_review.py",
        ["{W}/acl18_service/data", "{O}/paired-review.json"],
        "{O}/paired-review.json",
        "acl19_review/paired-review.json",
    ),
    (
        "score_new (ARC-Challenge, ranking NMSE, joint replay summary)",
        "acl17_experiments/score_new.py",
        ["{W}/acl17_experiments/data", "{O}/summary.json"],
        "{O}/summary.json",
        "acl17_experiments/data/summary.json",
    ),
    (
        "verify_acl_claims (12,032-item diagnostics self-check)",
        "hadmc3/verify_acl_claims.py",
        [],
        None,
        None,
    ),
    (
        "analyze_acl_diagnostics (recomputes diagnostics from result files)",
        "hadmc3/analyze_acl_diagnostics.py",
        [
            "--full-test",
            "{W}/hadmc3/study-inputs/full-test.jsonl",
            "--out",
            "{O}/acl2027-diagnostics.json",
        ],
        "{O}/acl2027-diagnostics.json",
        "hadmc3/results/acl2027-diagnostics.json",
    ),
    (
        "score_joint_precision (paired weight-by-state analysis)",
        "framework_analysis/score_joint_precision.py",
        ["--out", "{O}/joint-precision.json"],
        "{O}/joint-precision.json",
        "framework_analysis/joint-precision.json",
    ),
    (
        "score_study (84/140 SSRA study and policy selection)",
        "ssra_joint_study/score_study.py",
        [],
        "{W}/ssra_joint_study/analysis.json",
        "ssra_joint_study/analysis.json",
    ),
    (
        "score_kd_ablation (per-block readout KD ablation)",
        "ssra_joint_study/score_kd_ablation.py",
        [],
        "{W}/ssra_joint_study/kd-analysis.json",
        "ssra_joint_study/kd-analysis.json",
    ),
    (
        "score_video (48-case synthetic video probe)",
        "modality_evidence/score_video.py",
        [],
        "{W}/modality_evidence/video-analysis.json",
        "modality_evidence/video-analysis.json",
    ),
    (
        "score_kd_serving (KD-on/KD-off live serving probe)",
        "modality_evidence/score_kd_serving.py",
        [],
        "{W}/modality_evidence/kd-serving-analysis.json",
        "modality_evidence/kd-serving-analysis.json",
    ),
]


STORE_KEYS = {
    "acl22_controller/recipe_audit.py": "recipe_audit",
    "acl19_review/paired_review.py": "paired_review",
    "acl17_experiments/score_new.py": "score_new",
}

def assert_close(actual, expected, tol, label):
    if abs(actual - expected) > tol:
        raise AssertionError(f"{label}: got {actual}, expected {expected} (tol={tol})")


def assert_round(actual, digits, expected, label):
    got = round(actual, digits)
    if got != expected:
        raise AssertionError(f"{label}: rounded got {got}, expected {expected} (raw={actual})")


def run_manuscript_claim_checks(recomputed):
    """Assert paper-stated rounded numbers against recomputed statistics."""
    checks = 0

    def chk(cond, label):
        nonlocal checks
        if not cond:
            raise AssertionError(f"Claim check failed: {label}")
        checks += 1

    # Tables 4, 5, 8 (from recipe_audit recomputed output)
    r = recomputed["recipe_audit"]
    chk(r["full_grid_development_winner"] == "0011", "full_grid_development_winner == 0011")
    t4_expect = {
        "ppo": ([0.611, 0.645, 0.646], 0.597),
        "random_edits": ([0.561, 0.611, 0.628], 0.659),
        "random_grid": ([0.608, 0.641, 0.647], 0.679),
        "enumeration_prefix": ([0.641, 0.641, 0.650], 0.673),
    }
    for key, (blocks3, serv3) in t4_expect.items():
        got_b = [round(x, 3) for x in r["held_out_rewards"][key]["blocks_at_2_4_6"]]
        chk(got_b == blocks3, f"Table 4 {key} block rewards {got_b} == {blocks3}")
        got_s = round(r["held_out_rewards"][key]["serving_at_6"], 3)
        chk(got_s == serv3, f"Table 4 {key} serving reward {got_s} == {serv3}")

    t5_expect = {
        "0000": (0.5000, 0.0000, 0.0000, 0.5000),
        "0011": (0.5204, 0.1864, 0.0000, 0.7068),
        "1000": (0.5000, 0.0000, 0.0014, 0.5014),
        "1111": (0.3265, 0.2148, 0.0000, 0.5413),
    }
    for code, exp4 in t5_expect.items():
        row = r["development_reward_terms"][code]
        got4 = tuple(
            round(row[k], 4) for k in ("quality", "footprint", "latency", "total")
        )
        chk(got4 == exp4, f"Table 5 recipe {code} terms {got4} == {exp4}")

    tr = {t["seed"]: t for t in r["example_serving_traces"]}
    chk(
        tr[124]["path"]
        == ["0000", "1000", "1100", "0100", "0110", "1110", "1010"],
        "Table 8 Seed 124 recipe path",
    )
    chk(
        tr[860]["path"]
        == ["0000", "0100", "1100", "1000", "1001", "1101", "0101"],
        "Table 8 Seed 860 recipe path",
    )
    chk(
        [round(x, 4) for x in tr[124]["development_rewards"]]
        == [0.5, 0.5014, 0.3913, 0.41, 0.5107, 0.5413, 0.6864],
        "Table 8 Seed 124 rewards",
    )
    chk(
        [round(x, 4) for x in tr[860]["development_rewards"]]
        == [0.5, 0.41, 0.3913, 0.5014, 0.4933, 0.4015, 0.411],
        "Table 8 Seed 860 rewards",
    )

    # Tables 1 and 2 headline numbers (from paired_review recomputed output)
    pr = recomputed["paired_review"]
    p_sel = pr["primary_selected_vs_reference"]
    chk(p_sel["n"] == 280 and p_sel["reference_correct"] == 184 and p_sel["variant_correct"] == 185,
        "Abstract/Table 2: 185 vs 184 of 280")
    assert_close(p_sel["delta_pp"], 0.36, 0.006, "Sec 4.3 primary delta_pp +0.36")
    checks += 1
    p_conf = pr["confirm_selected_direct_vs_reference"]
    chk(p_conf["n"] == 168 and p_conf["reference_correct"] == 113 and p_conf["variant_correct"] == 112,
        "Table 2 confirmation: 112 vs 113 of 168")
    assert_close(p_conf["delta_pp"], -0.60, 0.006, "Sec 4.3 confirmation delta_pp -0.60")
    checks += 1

    w = pr["warmed_runtime_conditional_on_resident_runs"]
    for recipe, b_s, d_s, pct, dec_ms in [
        ("0011", 2.62, 2.17, 17.0, 14.37),
        ("1111", 2.75, 2.31, 16.0, 14.21),
    ]:
        wr = w[recipe]
        chk(round(wr["standard_mean_ms"] / 1000.0, 2) == b_s, f"Table 1 {recipe} bridge s == {b_s}")
        chk(round(wr["direct_mean_ms"] / 1000.0, 2) == d_s, f"Table 1 {recipe} direct s == {d_s}")
        assert_close(wr["mean_change_percent"], pct, 0.05, f"{recipe} mean_change_percent ~ {pct}%")
        checks += 1
        assert_close(
            abs(wr["direct_minus_standard_visible_decode_ms_per_token"]),
            dec_ms,
            0.006,
            f"{recipe} visible decode reduction ~ {dec_ms} ms/token",
        )
        checks += 1
        chk(wr["per_prompt_faster"] == 16 and wr["n_prompts"] == 16, f"{recipe} 16/16 prompts faster")
        chk(abs(wr["direct_minus_standard_ttft_ms"]) < 0.5, f"{recipe} first-visible (TTFT) time change < 0.5 ms")

    # Tables A30, A31, A32 and 33.7%/39.3% (from score_new recomputed output)
    s = recomputed["score_new"]
    rr = s["ranking_replay"]
    t384 = rr["384"]["nmse_times_thousand"]
    t768 = rr["768"]["nmse_times_thousand"]
    assert_round(t384["decay"], 3, 0.120, "A30 decay 384")
    assert_round(t768["decay"], 3, 0.127, "A30 decay 768")
    assert_round(t384["transport"], 3, 0.137, "A30 transport 384")
    assert_round(t768["transport"], 3, 0.158, "A30 transport 768")
    assert_round(t384["ssra"], 3, 0.091, "A30 ssra 384")
    assert_round(t768["ssra"], 3, 0.096, "A30 ssra 768")
    checks += 6
    red384 = (1.0 - t384["ssra"] / t384["transport"]) * 100.0
    red768 = (1.0 - t768["ssra"] / t768["transport"]) * 100.0
    assert_round(red384, 1, 33.7, "SSRA vs transport NMSE reduction 384")
    assert_round(red768, 1, 39.3, "SSRA vs transport NMSE reduction 768")
    checks += 2
    chk(rr["384"]["ssra_wins_out_of_30"] == {"decay": 30, "transport": 29},
        "SSRA wins out of 30 at 384 tokens")
    chk(rr["768"]["ssra_wins_out_of_30"] == {"decay": 30, "transport": 30},
        "SSRA wins out of 30 at 768 tokens")

    arc = s["arc"]["summary"]
    arc_expect = [
        ("native", [676, 663], 60.0, 669, [312, 312]),
        ("int8", [714, 720], 15.47, 717, [312, 312]),
        ("decay", [748, 738], 22.72, 743, [312, 312]),
        ("transport", [743, 748], 22.72, 746, [312, 312]),
        ("ssra", [736, 766], 22.72, 751, [313, 313]),
    ]
    for name, mean_ab, mib, pooled_ms, corr_ab in arc_expect:
        a = arc[name]
        got_mean_ab = [round(p["mean_ms"]) for p in a["by_placement"]]
        got_corr_ab = [p["correct"] for p in a["by_placement"]]
        chk(got_mean_ab == mean_ab, f"Table A31 {name} Mean A/B {got_mean_ab} == {mean_ab}")
        chk(round(a["state_mib"], 2) == mib, f"Table A32 {name} MiB")
        chk(round(a["mean_ms"]) == pooled_ms, f"Table A32 {name} pooled ms")
        chk(got_corr_ab == corr_ab, f"Table A32 {name} Correct A/B {got_corr_ab} == {corr_ab}")

    # Additional payload checks (Table A32 MiB and Sec 4.5 uniform INT8 comparison)
    chk(round(arc["ssra"]["state_mib"], 2) == 22.72 and round(arc["int8"]["state_mib"], 2) == 15.47,
        "Uniform INT8 15.47 MiB vs SSRA 22.72 MiB")

    return checks


def check_cohorts_and_splits():
    import hashlib

    co = load_json(ROOT / "ssra_joint_study/cohort.json")
    dev_bytes = (ROOT / "ssra_joint_study/ssra-dev.jsonl").read_bytes()
    test_bytes = (ROOT / "ssra_joint_study/ssra-test.jsonl").read_bytes()
    assert hashlib.sha256(dev_bytes).hexdigest() == co["dev"]["sha256"], "cohort dev sha256 mismatch"
    assert hashlib.sha256(test_bytes).hexdigest() == co["test"]["sha256"], "cohort test sha256 mismatch"

    def ids(rel):
        return [
            json.loads(line)["id"]
            for line in (ROOT / rel).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    files = {
        "full_test_12032": "hadmc3/study-inputs/full-test.jsonl",
        "mmlu_dev_84": "acl18_service/data/mmlu-development.jsonl",
        "mmlu_test_280": "acl18_service/data/mmlu-test.jsonl",
        "mmlu_confirm_168": "acl18_service/data/mmlu-confirm.jsonl",
        "ssra_dev_84": "ssra_joint_study/ssra-dev.jsonl",
        "ssra_test_140": "ssra_joint_study/ssra-test.jsonl",
    }
    sets = {}
    expected_counts = {
        "full_test_12032": 12032,
        "mmlu_dev_84": 84,
        "mmlu_test_280": 280,
        "mmlu_confirm_168": 168,
        "ssra_dev_84": 84,
        "ssra_test_140": 140,
    }
    for name, rel in files.items():
        lst = ids(rel)
        assert len(lst) == expected_counts[name] and len(set(lst)) == len(lst), f"{name} count/uniqueness"
        sets[name] = set(lst)
    for small in list(expected_counts)[1:]:
        assert sets[small] <= sets["full_test_12032"], f"{small} not subset of full-test"
    names = list(expected_counts)[1:]
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            assert not (sets[a] & sets[b]), f"Split overlap between {a} and {b}"
    assert co["dev"]["count"] == 84 and co["test"]["count"] == 140
    return len(files) + 1 + len(names) + (len(names) * (len(names) - 1) // 2)


def main():
    if sys.version_info < (3, 12):
        sys.exit(
            "ERROR: Python 3.12+ is required because three scoring scripts use "
            "random.Random.binomialvariate (added in Python 3.12). You are running "
            f"Python {sys.version.split()[0]}; please re-run with python3.12 or newer."
        )
    t_start = time.time()
    missing = [
        str(ROOT / rel)
        for rel in [
            "hadmc3/verify_acl_claims.py",
            "acl18_service/data/mmlu-test.jsonl",
            "acl17_experiments/data/arc.jsonl",
            "ssra_joint_study/ssra-test.jsonl",
        ]
        if not (ROOT / rel).exists()
    ]
    if missing:
        print("ERROR: missing expected files. Extract BOTH software and data ZIPs into the same directory:")
        for m in missing:
            print("  -", m)
        sys.exit(2)

    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"

    results = {}
    failures = []
    passed_scripts = 0

    print("=== Part 1: Re-running offline CPU scripts in isolated temporary copies ===")
    for name, script, argv_tpl, prod_tpl, ref_rel in SCRIPT_TASKS:
        t0 = time.time()
        try:
            with tempfile.TemporaryDirectory(prefix="hadmc_repro_") as td:
                td = Path(td)
                w = td / "HAD-MC_Anonymous_Supplementary"
                shutil.copytree(ROOT, w, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
                outdir = td / "out"
                outdir.mkdir()
                fmt = lambda s: s.format(W=str(w), O=str(outdir))
                argv = [sys.executable, str(w / script)] + [fmt(a) for a in argv_tpl]
                proc = subprocess.run(
                    argv, cwd=str(w), env=env, capture_output=True, text=True, timeout=600
                )
                if proc.returncode != 0:
                    failures.append(name)
                    print(f"[FAIL] {name}: exit code {proc.returncode}")
                    print(proc.stderr[-1500:])
                    continue
                if prod_tpl is None:
                    print(f"[PASS] {name} ({time.time()-t0:.2f}s; exit 0)")
                    passed_scripts += 1
                else:
                    prod_path = Path(fmt(prod_tpl))
                    if not prod_path.is_file():
                        failures.append(name)
                        print(f"[FAIL] {name}: expected output not produced: {prod_path}")
                        continue
                    recomputed_data = load_json(prod_path)
                    ref_data = load_json(ROOT / ref_rel)
                    diffs = diff_json(recomputed_data, ref_data)
                    if diffs:
                        failures.append(name)
                        print(f"[FAIL] {name}: {len(diffs)} differences vs reference; first: {diffs[:3]}")
                    else:
                        print(f"[PASS] {name} ({time.time()-t0:.2f}s; matches reference)")
                        passed_scripts += 1
                        if script in STORE_KEYS:
                            results[STORE_KEYS[script]] = recomputed_data
        except Exception as exc:
            failures.append(name)
            print(f"[FAIL] {name}: exception {type(exc).__name__}: {exc}")

    print("\n=== Part 2: Cohort SHA-256 bindings and split disjointness checks ===")
    try:
        n_cohort_checks = check_cohorts_and_splits()
        print(f"[PASS] Cohort hashes and MMLU-Pro split checks ({n_cohort_checks} assertions)")
    except Exception as exc:
        failures.append("cohort/split checks")
        print(f"[FAIL] Cohort/split checks: {exc}")

    print("\n=== Part 3: Manuscript headline number assertions (recomputed values vs paper) ===")
    n_claims = 0
    if all(k in results and isinstance(results[k], dict) for k in ("recipe_audit", "paired_review", "score_new")):
        try:
            n_claims = run_manuscript_claim_checks(results)
            print(f"[PASS] Manuscript claim checks ({n_claims} assertions on recomputed values)")
        except Exception as exc:
            failures.append("manuscript claim checks")
            print(f"[FAIL] Manuscript claim checks: {exc}")
    else:
        failures.append("missing recomputed inputs for claim checks")
        print("[FAIL] Skipped manuscript claim checks because prerequisite recomputation failed.")

    dt = time.time() - t_start
    total_tasks = len(SCRIPT_TASKS)
    n_passed_scripts = passed_scripts
    print("\n============================================================")
    if failures:
        print(f"RESULT: FAIL in {dt:.1f}s - {len(failures)} failing group(s): {failures}")
        sys.exit(1)
    print(
        f"RESULT: ALL CHECKS PASSED in {dt:.1f}s "
        f"({n_passed_scripts}/{total_tasks} script tasks PASS, 0 reference JSON diffs, "
        f"{n_cohort_checks} cohort/split assertions, {n_claims} manuscript claim assertions)."
    )
    sys.exit(0)


if __name__ == "__main__":
    main()
