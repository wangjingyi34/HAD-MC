# HAD-MC ACL 2027 - anonymous supplementary software

This archive accompanies the anonymous ACL 2027 submission:
**HAD-MC: Joint Hardware-Aware Model Compression with Recurrent-State Allocation**.

It is anonymized for double-blind review and contains **code and documentation only**
(no model weights, no `.jsonl` datasets, no reference result datasets). It must be
used together with the anonymous **data archive** (`HAD-MC_ACL2027_Anonymous_Data.zip`).

---

## 1. Step 0 (required): merge both ZIP archives into one root

Both ZIPs extract into a top-level folder named `HAD-MC_Anonymous_Supplementary/`,
and their relative file paths are **completely disjoint** (zero overlap).

Why merging matters: scripts such as `acl17_experiments/score_new.py` and
`hadmc3/verify_acl_claims.py` live in this **software archive**, while their input
`.jsonl` files and reference output `.json` files (such as
`acl17_experiments/data/summary.json` and `hadmc3/results/acl2027-diagnostics.json`)
live in the **data archive**. Running scripts without merging both archives fails
with missing input/reference file errors.

```sh
mkdir hadmc_supp_review
cd hadmc_supp_review
unzip /path/to/HAD-MC_ACL2027_Anonymous_Software.zip
unzip /path/to/HAD-MC_ACL2027_Anonymous_Data.zip
cd HAD-MC_Anonymous_Supplementary
```

All commands below are run from that merged `HAD-MC_Anonymous_Supplementary/` root.

---

## 2. Quick start: three commands for reviewers

### (a) Verify file integrity (SHA-256)

macOS:
```sh
shasum -a 256 -c SOFTWARE_SHA256SUMS.txt
shasum -a 256 -c DATA_SHA256SUMS.txt
```
Linux:
```sh
sha256sum -c SOFTWARE_SHA256SUMS.txt
sha256sum -c DATA_SHA256SUMS.txt
```
(Or run the cross-platform Python verifier snippet in `DATA_README.md`.)

### (b) One-command offline CPU verification (about 8 seconds, no GPU needed)

```sh
python3 reproduce_all_offline.py
```

- **Python requirement**: **Python 3.12 or newer** (tested on Python 3.13.12).
  Three bootstrap/scoring scripts call `random.Random.binomialvariate`, which was
  added in Python 3.12; `reproduce_all_offline.py` checks `sys.version_info` up
  front and exits with a clear message if run on Python <= 3.11. Standard library
  only: **no** PyTorch, NumPy, vLLM, Triton, GPU, accelerator, or network access is
  needed.
- **Expected final output line** (exit status `0`):
  ```text
  RESULT: ALL CHECKS PASSED in <seconds>s (13/13 script tasks PASS, 0 reference JSON diffs, 22 cohort/split assertions, 64 manuscript claim assertions).
  ```
- **Non-destructive guarantee**: the verifier never writes into or modifies the
  extracted directory. Each scoring script runs inside a fresh temporary copy
  (`tempfile.TemporaryDirectory`, auto-deleted) with `PYTHONDONTWRITEBYTECODE=1`
  and a 600-second per-script timeout. You can re-run both `SHA256SUMS` checks after
  `reproduce_all_offline.py` and they will still pass 100%.

### (c) Read the results

`reproduce_all_offline.py` prints `[PASS]` for each of the 13 script tasks, Part 2
(cohort/split checks), and Part 3 (manuscript claim checks), and exits non-zero with
detailed diagnostics if anything fails.

---

## 3. What the one-command verifier checks

### Part 1: 13 isolated script tasks (12 exact JSON recomputations + 1 assertion script)

Comparison rule (`diff_json`): dictionaries and lists must have identical
structure/length/order (lists) and key sets; integers (never conflated with booleans),
booleans, strings, and nulls must match **exactly**; floating-point values use
tolerance `1e-12 * max(1, abs(a), abs(b))` to absorb last-bit platform floating-point
differences such as `1e-16`. Any extra/missing key or value difference fails the run.

All **reference JSON files in column 4 below are in the data archive**.

| # | Script (software archive) | Output compared | Reference JSON (data archive) | Verified manuscript location(s) |
| --- | --- | --- | --- | --- |
| 1 | `acl22_controller/recipe_audit.py` | `recipe-audit.json` (recomputed to temp) | `acl22_controller/recipe-audit.json` | Table 4 (p. 7: held-out reward by proposal budget, `held_out_rewards`); Table 5 (p. 8: weighted development reward terms, `development_reward_terms`); Table 8 (p. 8: seed 124 and seed 860 PPO traces, `example_serving_traces`); per-axis edit counts (`ppo_block_edit_counts`, `ppo_serving_edit_counts`) in Sec. 4.4/4.6. |
| 2 | `acl23_experiment/experiment_audit.py` | `experiment-audit.json` | `acl23_experiment/experiment-audit.json` | Verifies 16 recipe records, cohort hashes and disjointness (`serving_archive` -> Sec. 4.3 / Table 2-3 archive integrity) and computes paired block reward contrasts (`policy.ppo_minus_baseline`, crossed seed-and-block bootstrap -> Sec. 4.4 / 4.6 reward contrasts). |
| 3 | `acl24_final/final_audit.py` | `final-audit.json` | `acl24_final/final-audit.json` | Audits cached policy paths (`block_policy_paths`), leave-one-out four-query difference range, width/KD and bridge-vs-direct matched contrasts, and kernel unit error maxima (`packed_unit_error`) supporting Sec. 4.2/4.3/4.6 and Appendix R narrative claims. |
| 4 | `acl27_ppo/ppo_operating_points.py` | `ppo-operating-points.json` | `acl27_ppo/ppo-operating-points.json` | Physical metrics of four-proposal selected block recipes (`selected_profiles`, `summary`) corresponding to Table A28 (`Selected block recipes at four proposals`, Appendix R, p. 30) and budget context in Table A27 (p. 30). |
| 5 | `acl19_review/paired_review.py` (arg `acl18_service/data`) | `paired-review.json` | `acl19_review/paired-review.json` | Table 1 (p. 6: warmed bridge vs direct runtime on `0011` and `1111`, 17.0% / 16.0% reductions and 14.37 / 14.21 ms visible decode reductions in abstract and Sec. 4.2) and Table 2 (p. 7: 185 vs 184 of 280 on `mmlu-test`, 112 vs 113 of 168 on `mmlu-confirm`, +0.36 and -0.60 pp deltas in Sec. 4.3). |
| 6 | `acl17_experiments/score_new.py` (arg `acl17_experiments/data`) | `summary.json` | `acl17_experiments/data/summary.json` | Table A30 (NMSE x 10^-3, Appendix S p. 31) and 33.7% / 39.3% NMSE reductions (Sec. 4.5 p. 8 and Appendix S p. 31); Table A31 Mean A/B and Table A32 pooled ms / MiB / Correct A/B (Appendix S p. 31, also Sec. 4.5 p. 8). |
| 7 | `hadmc3/analyze_acl_diagnostics.py` (arg `--full-test hadmc3/study-inputs/full-test.jsonl`) | `acl2027-diagnostics.json` | `hadmc3/results/acl2027-diagnostics.json` | Table A19 (`row_allocation_384_768`, App. M p. 25) and Table A20 / App. M `Evaluation diagnostics` prose (`serving`, Table A20 on p. 25 and prose on p. 26: correct/parsed counts, McNemar p-values, subject sign counts, median / p95 latency and TTFT). Also consolidates `replay_96_192` (App. L block replay context). |
| 8 | `framework_analysis/score_joint_precision.py` (arg `--out`) | `joint-precision.json` | `framework_analysis/joint-precision.json` | App. M paragraph `Weight and state precision contrast.` (p. 26: `-0.32` pp BF16 and `+0.11` pp W8A8 state-INT8 changes, `+0.43` pp difference of differences, 95% percentile interval `[-0.06, 0.91]` over 12,032 paired questions and 10,000 bootstrap draws). |
| 9 | `ssra_joint_study/score_study.py` (in-place on temp copy) | `analysis.json` (temp copy) | `ssra_joint_study/analysis.json` | Table A22 (`Matched text serving and precision selection`, App. N p. 27: Native / Decay-only / SSRA columns `dev`, `test`, `paired_test`) and three-plan precision selector (`selector`, App. N prose on seeds 11/23/47/89/97). Note: JSON plan key `readout` is the SSRA readout-row plan label (see legacy-naming note in `ssra_joint_study/README_EXPERIMENTS.md`). |
| 10 | `ssra_joint_study/score_kd_ablation.py` (in-place on temp copy) | `kd-analysis.json` (temp copy) | `ssra_joint_study/kd-analysis.json` | Four recurrent-composition rows `ssra`, `ssra_kd`, `ssra_gsp_proxy`, `ssra_gsp_proxy_kd` -> Table A23 (`SSRA, channel selection, and KD ablation`, App. N p. 27). |
| 11 | `modality_evidence/score_video.py` (in-place on temp copy) | `video-analysis.json` (temp copy) | `modality_evidence/video-analysis.json` | Table A25 (`Video-conditioned state-stage ablation (48 prompts)`, App. P p. 29: `questions` = 48, `distinct_video_files` = 29, `results` by condition). |
| 12 | `modality_evidence/score_kd_serving.py` (in-place on temp copy) | `kd-serving-analysis.json` (temp copy) | `modality_evidence/kd-serving-analysis.json` | Table A26 (`KD ablation with the HAD-MC state plan fixed`, App. Q p. 30: `gain_bytes` and `dev`/`test` scores with paired exact test). |
| 13 | `hadmc3/verify_acl_claims.py` | exit status 0 (no output file) | reads `hadmc3/results/acl2027-diagnostics.json` from temp copy | Asserts Table A19 mean NMSE values (`2.333/2.300/1.964/1.937` at 384 tokens; `2.400/2.405/1.934/1.905` at 768), Table A20 correct/parsed counts on 12,032 items (7 configurations), and App. M text ranges on p. 26 (`70.4-71.1%` conditional accuracy, `38.1%-41.0%` parse coverage, McNemar `p=0.91` / `0.13`, subject improve/worsen/tie counts `6/7/1` and `9/4/1`, median `956.1 vs 816.4 ms`, first-text `201.5 vs 188.5 ms`, p95 `2012.4 vs 856.6 ms`). It also checks the archived `replay_96_192` summary distribution in `acl2027-diagnostics.json` (supplementary diagnostic detail beyond Table A18; clarified in code comments). |

You can also run the original standalone audit commands shown in each sub-study's
own `README.md` (for example `cd hadmc3 && python3 verify_acl_claims.py` from the
merged root). If you run those directly, write outputs to a temporary path outside
the archive (for example `../out-audit.json`) so your extracted folder stays clean.
For scripts that overwrite their `*-analysis.json` in place (`score_study.py`,
`score_kd_ablation.py`, `score_video.py`, `score_kd_serving.py`), use
`reproduce_all_offline.py` (which isolates them in temp copies) rather than running
them directly inside your extracted review folder.

### Part 2: cohort and split integrity (22 assertions)

- `ssra_joint_study/cohort.json` `dev.sha256` and `test.sha256` equal the SHA-256 of
  `ssra-dev.jsonl` and `ssra-test.jsonl` bytes.
- Exact sizes (12,032 full test; 84 development; 280 evaluation; 168 confirmation;
  84 SSRA dev; 140 SSRA test), unique IDs within each file, each of the 5 small
  subsets being a subset of the 12,032 full test IDs, and **all 10 pairwise
  intersections equal to zero** among the 5 small subsets.

### Part 3: manuscript claim checks (64 assertions on recomputed values)

Checks run against the freshly recomputed JSON (not the cached reference JSON):
Table 4 rewards (16 cells to 3 decimals), Table 5 reward terms (16 values to 4
decimals), Table 8 seed paths and reward sequences, Table 1 runtime / decode / TTFT
checks, Table 2 and abstract accuracy counts and deltas (185 vs 184 of 280, 112 vs
113 of 168, +0.36 / -0.60 pp), Table A30 NMSE and 33.7% / 39.3% reductions and win
counts, Table A31 Mean A/B latencies, and Table A32 pooled ms / MiB / Correct A/B.

---

## 4. Directory guide and manuscript cross-reference (final PDF numbering)

All section, table, figure, and appendix letters below match the merged submission
PDF (`submission.pdf`: main text 8 pages, Limitations/Ethical considerations/
Acknowledgments/References on pp. 9-11, Appendices A-U starting on p. 12).

| Directory (both archives merged) | Software archive contents | Data archive contents | Manuscript location |
| --- | --- | --- | --- |
| `hadmc3/` | GDN recurrence/codec reference (`torch_gdn.py`, `loop_compression.py`), block replay, serving wrappers, `analyze_acl_diagnostics.py`, `verify_acl_claims.py`, `EXPERIMENT_PROTOCOL.txt` | `results/` replay and full MMLU-Pro serving `result.json` records, `study-inputs/full-test.jsonl` (12,032 items), `calibration.jsonl` (14) | Sec. 4.1-4.3, Sec. 4.5 (uniform INT8 comparison, p. 8), Appendix L (Table A18, p. 24), Appendix M (Tables A19-A21, pp. 25-26), Appendix A runtime settings (p. 12) |
| `acl17_experiments/` | 16-recipe grid (`joint_grid.py`, `search_joint.py`, `score_new.py`), `arc_inputs.py`, bridge extension, launch scripts, `README.md` | `data/grid-0..3.jsonl`, `rank-0..3.jsonl`, `ppo-full.json`, `arc.jsonl`, `arc.source.json`, `data/arc/<a\|b>/<cond>/` runs, `data/summary.json` | Sec. 4.4-4.5 (Tables 4, 5 on pp. 7-8; p. 8 text), Appendix R (Tables A27-A28 p. 30, Table A29 p. 31), Appendix S (Tables A30-A32, p. 31) |
| `acl18_service/` | Full-model 16-configuration launch/serve bridge and runtime collection scripts, `README.md` | `data/recipe.json`, `placements.json`, `mmlu-development.jsonl` (84), `mmlu-test.jsonl` (280), `mmlu-confirm.jsonl` (168), `data/runs/<run>/result.json` and per-layer event JSONL | Sec. 4.2 (Table 1, p. 6), Sec. 4.3 (Tables 2-3, p. 7), Appendix A (p. 12), Appendix T (Table A33 p. 32, Tables A34-A36 p. 33) |
| `acl19_review/` | `paired_review.py`, `README.md` | `paired-review.json` (reference) | Table 1 (p. 6), Table 2 (p. 7), Sec. 4.2-4.3 |
| `acl22_controller/` | `recipe_audit.py`, `README.md` | `recipe-audit.json` (reference) | Table 4 (p. 7), Table 5 (p. 8), Table 8 (p. 8) |
| `acl23_experiment/` | `experiment_audit.py`, `README.md` | `experiment-audit.json` (reference) | Sec. 4.3 / 4.4 / 4.6 audit contrasts |
| `acl24_final/` | `final_audit.py`, `README.md` | `final-audit.json` (reference) | Sec. 4.6 (`Auditing recorded PPO decisions`, p. 8) and Appendix R |
| `acl27_ppo/` | `ppo_operating_points.py`, `README.md` | `ppo-operating-points.json` (reference) | Appendix R, Table A28 (p. 30) |
| `ssra_joint_study/` | Cohort/input selection, `score_study.py`, `fit_readout_kd.py`, `score_kd_ablation.py`, bridge wrapper tests, `README_EXPERIMENTS.md` | `cohort.json`, `ssra-dev.jsonl` (84), `ssra-test.jsonl` (140), `records/`, `study/` row plans and fitted gains, `analysis.json`, `kd-analysis.json` | Sec. 4.5 (p. 8 matched 140-item comparison), Appendix N (Table A22 and Table A23, p. 27) |
| `modality_evidence/` | Video case generator (`make_video_cases.py`), collectors, `score_video.py`, `score_kd_serving.py`, `README_MODALITY.md` | `fixtures/` (48 `.mp4`, `video_cases.json`), `records/`, `records-kd/`, `video-analysis.json`, `kd-serving-analysis.json` | Appendix P (Table A25, p. 29) and Appendix Q (Table A26, p. 30) |
| `framework_analysis/` | `score_joint_precision.py` | `joint-precision.json` (reference) | Appendix M `Weight and state precision contrast.` (p. 26) |

Notes on manuscript structure:
- The merged manuscript PDF (`submission.pdf`) already includes main text, Limitations,
  Ethical considerations, Acknowledgments, References, and Appendices A-U. The separate
  `supplement.pdf` (for convenience only; NOT uploaded in place of the main PDF)
  compiles Appendices A-U standalone and resolves all internal cross-references.
- Algorithm numbering in the final PDF: Algorithm 1 = LPQ (`alg:lpq`), Algorithm 2 =
  GSP, Algorithm 3 = KD, Algorithm 4 = SSRA, Algorithm 5 = PPO proposer (Sec. 3),
  Algorithm 6 = operator fusion (Appendix J, float on p. 20; Appendix G on p. 16 is
  the pseudocode reproduction-notes box, not Algorithm 6). These supersede any numbering in
  historical notes.

---

## 5. Running offline scripts individually (optional)

All offline scripts use only the Python standard library and require Python 3.12+ (tested on Python 3.13.12; `random.Random.binomialvariate` is called by three scoring scripts). Each can be run directly into a
temporary output path, for example from the merged root:

```sh
python3 acl22_controller/recipe_audit.py . /tmp/hadmc-recipe-audit.json
python3 acl23_experiment/experiment_audit.py . /tmp/hadmc-experiment-audit.json
python3 acl24_final/final_audit.py . /tmp/hadmc-final-audit.json
python3 acl27_ppo/ppo_operating_points.py . /tmp/hadmc-ppo-op.json
python3 acl19_review/paired_review.py acl18_service/data /tmp/hadmc-paired-review.json
python3 acl17_experiments/score_new.py acl17_experiments/data /tmp/hadmc-summary.json
python3 hadmc3/analyze_acl_diagnostics.py   --full-test hadmc3/study-inputs/full-test.jsonl   --out /tmp/hadmc-acl2027-diagnostics.json
python3 framework_analysis/score_joint_precision.py --out /tmp/hadmc-joint-precision.json
cd hadmc3 && python3 verify_acl_claims.py && cd ..
```

Exact CLI flags match each script's `argparse` definition and its sub-README.
Writing to `/tmp/...` keeps the extracted review tree byte-identical to its ZIPs.

---

## 6. What requires hardware / checkpoints (end-to-end re-runs NOT covered by offline CPU checks)

The 13 tasks above recompute all reported offline statistics from recorded per-item
responses, timings, NMSE grids, and telemetry; they do not pretend to re-measure
accelerator latency. Re-running live model inference or training requires:

1. **Model weights (not bundled)**: BF16 `Qwen/Qwen4-35B-A3B` (ModelScope revision
   `be841953a262e728c8cee0ce171d052a070ad512`) and vendor SlimQuant W8A8
   `hygon/Qwen4-35B-A3B-channel-w8a8-slimquant` (ModelScope revision
   `1bc336de1ec1367dd1a706290a74c7b0948d6585`), verified by SHA-256 manifests as
   described in `hadmc3/EXPERIMENT_PROTOCOL.txt`.
2. **Hardware**: Hygon **BW1101** accelerators (`gfx938`, HCU driver) for the Qwen4
   experiments; historical vision studies used MLU370-X4, Ascend 310, Hygon 7280
   CPU, NVIDIA A100, DCU, and V100 (Table A1 on p. 12). Historical vision raw images
   (FS-DS private corpus; NEU-DET and CIFAR-10 raw image files) are not included in
   these archives.
3. **Runtime environment**: the recorded container image (digest
   `sha256:e4028da0b18fdd16f07724eb8146699029f47ef5799433d178fada08e3151ad0`),
   vLLM/Triton and PyTorch inside that image, `containerd` namespace setup, and the
   launch scripts in `acl18_service/` / `ssra_joint_study/` / `hadmc3/`. Launch
   parameters are also embedded in the `provenance.serve_argv` arrays of the 75
   archived `provenance` records (all sharing the same launch flags, summarized in
   Appendix A, p. 12; exact file locations in `DATA_README.md` Section 5).
4. **PyTorch for PPO training / block search**: training the recorded PPO search
   (`search_joint.py`) requires PyTorch and block replay tensors/weights, whereas
   scoring the recorded search (`score_new.py`, `recipe_audit.py`,
   `ppo_operating_points.py`) needs only Python stdlib.

---

## 7. Evidence boundaries and limitations (read before interpreting tables)

These boundaries are stated in the paper (Limitations p. 9, Ethical considerations
p. 9, and the sections below) and are reflected directly in the shipped data:

1. **Proposal / PPO scope**: block-policy training uses synthetic hidden states, a
   binary recipe catalog, and emulated quantization on projections. The transferred
   policy queries the measured 16-recipe grid offline under a changed quality and
   size objective. PPO at four block proposals scores 0.645 mean held-out reward vs
   0.611 local random edits and 0.641 for both random grid search and systematic
   enumeration, and **descriptive intervals for the latter two contrasts include
   zero** (Abstract; Table 4 p. 7). In six-query serving replay, transferred PPO
   scores **0.597 vs 0.679** for random grid search (Table 4; Limitations).
2. **Single checkpoint family / hardware / short requests**: full-model experiments
   use Qwen4-35B-A3B (paired BF16 source + vendor W8A8 checkpoint) on BW1101 at
   concurrency 1, warmed **32-token** requests for the Table 1 runtime comparison.
   Both packed runtimes retain the native prefill arena (`native_arena_retained`
   in `decode-events.jsonl` / `codec.jsonl`). Active recurrent-state payload
   (22.72 MiB vs 60.00 MiB) is **not** total board memory: vLLM preallocation makes
   sampled board memory roughly 115.8-119.9 GiB (Appendix A p. 12, Table A33 p. 32).
   Sustained decoding and concurrent throughput are not claimed.
3. **Payload vs accuracy trade-off (negative results disclosed)**: uniform INT8
   uses a smaller active state payload (**15.47 MiB vs 22.72 MiB**) with similar
   measured correctness on these runs (Sec. 4.5 p. 8: 3,483 vs 3,466 correct by
   strict format; Table A20 and Table A32). On MMLU-Pro 280-item held-out cohort,
   `0011` answers 185 vs 184 correct (+0.36 pp); on the disjoint 168-item confirmation
   cohort it answers 112 vs 113 (-0.60 pp) (Table 2 p. 7). Width reduction (GSP) to
   96 channels hurts accuracy (Sec. 4.3 / Appendix T Table A36; Table 3).
4. **MMLU-Pro cohort overlap in source**: dev/test/confirm and SSRA dev/test are
   ID-disjoint from each other, but all come from the same public MMLU-Pro test
   split (Limitations p. 9). Early 12,032-item serving used strict format scoring
   with sharding/workload varying by condition (parse coverage 38.1%-41.0%, Table A20
   and App. M p. 26), so correct counts in Table A20 and Table 2 are scored under
   their respective recorded protocols.
5. **ARC-Challenge scope**: 320 of 1,172 test items (fixed SHA-256 subset), two
   placements A/B on two hosts at concurrency 1. SSRA changes accuracy by +0.31
   points vs transported-query rows (paired 95% interval `[0.00, 0.94]`) - **one
   question per placement** (313/313 vs 312/312, Table A32). Timing is descriptive
   over short constrained-prefix generations.
6. **Vision evidence provenance**: FS-DS results (Table 6, Tables A4/A13/A38) are
   **archived historical aggregate evidence** on a private corpus; the archived
   FS-DS policy used its evaluation split for reward and its deployment decomposition
   includes simulated weight quantization (Limitations p. 9). NEU-DET (Table 7(a),
   Table A7/A8) and CIFAR-10 (Table 7(b), Table A9/A10) use public datasets whose raw
   images are not bundled. Five-seed CIFAR synthetic-metric runs (`1.458 +/- 0.017`,
   `1.540 +/- 0.029`, Appendix H) are explicitly distinguished from the 15-epoch
   training/recovery rows in Table 7 (Sec. 4.5 and Table 7 caption).
7. **Video probe scope**: 48 prompts over 29 distinct 4-second synthetic clips with
   a shared vision encoder; codec affects GDN decode after prefill; timing is
   descriptive with fixed device assignments (Appendix P, Table A25).
8. **Compute accounting**: reported per-request latencies are measured wall/token
   timings from the records above; the historical cost illustration in App. J
   (p. 20, left column: 14.1 C_b ~ 2.8 hours for a 50-epoch, 10-hour baseline) is a
   **modeled incremental cost** (analytical estimate), not a measured total
   accelerator-hour budget across all experiments.

---

## 8. Software licensing and third-party notices

- Original analysis scripts and documentation in this archive: **MIT License**
  (`LICENSE` in this directory).
- Third-party dataset attribution, licenses (MMLU-Pro MIT, ARC-Challenge CC BY-SA 4.0),
  and data license terms: `NOTICE.md` (software archive), `DATA_LICENSE.md` and
  `DATA_README.md` (data archive), and `hadmc3/study-inputs/NOTICE.md`.
