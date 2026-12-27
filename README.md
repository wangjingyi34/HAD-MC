# HAD-MC: Joint Hardware-Aware Model Compression with Recurrent-State Allocation

This repository is the public companion artifact for the ACL 2027 submission
**"HAD-MC: Joint Hardware-Aware Model Compression with Recurrent-State Allocation"**.
It contains the complete **framework code, data records, experiment logs, and analysis
scripts** behind the manuscript's tables and appendices, merged from the two anonymous
supplementary archives (`Software` + `Data`) into a single root tree.

Everything needed to verify the reported offline numbers runs on CPU with the Python
standard library only (Python **3.12+**, no PyTorch / GPU / network required).

---

## Quick start

```sh
# 1) Verify file integrity (592 files covered by the two manifests)
shasum -a 256 -c SOFTWARE_SHA256SUMS.txt
shasum -a 256 -c DATA_SHA256SUMS.txt

# 2) One-command offline verification (about 8 seconds on CPU)
python3 reproduce_all_offline.py
```

Expected final line (exit status `0`):

```text
RESULT: ALL CHECKS PASSED in <seconds>s (13/13 script tasks PASS, 0 reference JSON diffs, 22 cohort/split assertions, 64 manuscript claim assertions).
```

`reproduce_all_offline.py` recomputes 12 reference JSON outputs from the recorded
experiment data, runs the claim assertion script, and checks cohort/split integrity and
manuscript numbers. It never writes into this directory (each task runs in a temporary
copy). See [`README_REVIEW.md`](README_REVIEW.md) for the full description of the 13
tasks, the comparison rule, and the manuscript cross-reference of every directory.

---

## Repository map

| Path | Contents | Manuscript location |
| --- | --- | --- |
| `hadmc3/` | Recurrent-state (GDN) reference harness, state-plan builder, serving bridge, Triton readout kernels, `analyze_acl_diagnostics.py`, `verify_acl_claims.py`, `EXPERIMENT_PROTOCOL.txt`, `study-inputs/` (12,032 evaluation items) | Sec. 4.1–4.3, 4.5; Appendices A, L, M |
| `acl17_experiments/` | Four-operator factorial grid (`joint_grid.py`), joint proposal search (`search_joint.py`), ARC-Challenge transport runs, scoring (`score_new.py`) | Sec. 4.4–4.5; Appendices R, S |
| `acl18_service/` | Full-model Qwen4‑35B‑A3B serving runs: recipe calibration and fitting, per-profile serving bridge (`full_bridge.py`), packed-state Triton kernel (`packed_core.py`), block search, scoring | Sec. 4.2–4.3; Appendices A, T |
| `ssra_joint_study/` | State-sensitivity row-allocation (SSRA) study: cohort selection, proposal plans, readout KD ablation, scoring (`score_study.py`, `score_kd_ablation.py`) | Sec. 4.5; Appendix N |
| `modality_evidence/` | Video-conditioned state-stage ablation: 48 synthetic probes over 29 synthetic clips (`.mp4`), scoring (`score_video.py`, `score_kd_serving.py`) | Appendices P, Q |
| `framework_analysis/` | Joint weight/state precision contrast (`score_joint_precision.py`) | Appendix M |
| `acl19_review/`, `acl22_controller/`, `acl23_experiment/`, `acl24_final/`, `acl27_ppo/` | Scoring scripts plus reference JSON for paired review, controller reward audit, experiment audit, final audit, and PPO operating points | Sec. 4.2–4.6; Appendix R |
| `docs/ALGORITHMS.md` | **Authoritative algorithm ↔ code map** (Algorithms 1–6 of the final paper) | Sec. 3, Appendix J |
| `README_REVIEW.md` | Reviewer guide: 13 offline tasks, cohort/split assertions, evidence boundaries, directory cross-reference | — |
| `DATA_README.md`, `DATA_LICENSE.md`, `DATA_SHA256SUMS.txt` | Data inventory, provenance, license terms, data checksums | — |
| `NOTICE.md`, `LICENSE`, `SOFTWARE_SHA256SUMS.txt` | Third-party attribution, MIT license, software checksums | — |

A per-file table (file → what it records → which manuscript table it backs) is in
[`DATA_README.md`](DATA_README.md).

---

## Algorithms in the final manuscript (1–6)

The paper's numbering is **the only numbering used here**; historical notes that use a
different order are superseded (see [`docs/ALGORITHMS.md`](docs/ALGORITHMS.md)):

| Algorithm | Name | Where implemented |
| --- | --- | --- |
| **1** | Layer-wise precision allocation (LPQ) | `acl18_service/calibrate.py`, `acl18_service/full_bridge.py` (`lpq`), `acl18_service/joint_grid.py`, `acl18_service/score_full.py` |
| **2** | Dependency-aware gradient-guided pruning (GSP) | `acl18_service/calibrate.py` (channel slicing / `--retain`), `acl18_service/joint_grid.py` (`slice_projection`), `acl18_service/full_bridge.py` (`gsp`) |
| **3** | Feature-aligned knowledge distillation (KD) | `acl18_service/fit_readout_kd.py`, `acl17_experiments/fit_readout_kd.py`, `ssra_joint_study/fit_readout_kd.py`, `ssra_joint_study/vllm_readout_kd_bridge.py` |
| **4** | State-sensitivity row allocation (SSRA) | `acl18_service/export_decay_plan.py`, `acl18_service/readout_state.py`, `hadmc3/build_state_plan.py`, `hadmc3/readout_state.py`, `hadmc3/loop_compression.py`, `acl18_service/packed_core.py` |
| **5** | Device-conditioned PPO search over Algorithms 1–4 | `acl17_experiments/search_joint.py`, `acl18_service/block_search.py`, `acl22_controller/recipe_audit.py`, `acl27_ppo/ppo_operating_points.py` |
| **6** | Device-specific operator fusion (original deployment algorithm) | `acl18_service/packed_core.py` (fused Triton GDN step), `acl18_service/full_bridge.py` (direct packed path), `acl18_service/check_packed_core.py` |

**SSRA scoring rule (paper §3.7, the version with the per-head mapping `h(u)`):**

```text
Delta e[t,u] = ||S^q[t,u] - S[t,u]||^2 - ||S^f[t,u] - S[t,u]||^2

s[l,u] = E_t [ Delta e[t,u] * sum_{j=0}^{J} q[t+j,u]^2 * prod_{r=1}^{j} lambda[t+r, h(u)]^2 ]
```

where row `u` belongs to head `h(u)`, `S^q`/`S^f` are INT8-quantized / FP16 reference
states, `q` and `lambda` are the readout and decay factors, and `J = 256`. Each layer
`l` keeps its `B_l` highest-scoring rows in FP16 and stores the remaining rows in INT8.
(`h(u)` is the head of row `u`; the earlier `lambda[t+r]` notation without `h(u)` is
obsolete.)

---

## Four-stage design and PPO-coordinated joint gains

HAD-MC compresses a frozen model in four hardware-constrained stages that share one
objective and feasibility mask: **LPQ** (Algorithm 1) assigns layer-wise precision,
**GSP** (Algorithm 2) prunes dependency-aware, gradient-sensitive channel groups,
**KD** (Algorithm 3) recovers the dropped features, and **SSRA** (Algorithm 4)
allocates recurrent-state rows between FP16 and INT8 under the `h(u)` scoring rule
above. A **PPO proposer** (Algorithm 5) coordinates the four stages per device
profile within a hardware abstraction layer, and the device-specific operator fusion
of Algorithm 6 is the deployment path those settings feed.

Joint gains recomputed offline in this repository:

| Setting | Code path | Result |
| --- | --- | --- |
| Qwen4-35B-A3B, selected SSRA+KD recipe | `acl18_service/`, `acl24_final/final_audit.py` | per-sequence recurrent-state payload 60.00 to 22.72 MiB (62.1% lower), held-out MMLU-Pro difference +0.36 points (185 vs 184 of 280) |
| Direct packed state updates at fixed recipes | `acl18_service/full_bridge.py`, `acl18_service/packed_core.py` | warmed 32-token requests 16.0-17.0% shorter than the unpack/repack bridge |
| PPO at four block proposals | `acl27_ppo/ppo_operating_points.py` | mean held-out reward 0.645, versus 0.611 for local random edits and 0.641 for random grid search and enumeration (paired 95% intervals for the latter two include zero) |

`python3 acl27_ppo/ppo_operating_points.py . /tmp/hadmc-ppo-op.json` reproduces the PPO
row from the recorded proposals in `acl17_experiments/data/ppo-full.json`; the other
two rows are asserted by `reproduce_all_offline.py`.

---

## Scope, provenance and evidence boundaries

Read these before interpreting any number (full list in
[`README_REVIEW.md` §7](README_REVIEW.md) and in the paper's Limitations / Ethical
considerations):

- **FS-DS** is a **private financial-security corpus**; its results are archived
  historical aggregate evidence. Raw images are **not** redistributed here.
- **NEU-DET** (public hot-rolled steel strip surface defects) and **CIFAR-10** (public
  natural-object benchmark) are the public vision datasets; this repository contains
  **no raw images** of either — only aggregated metrics and clearly labelled synthetic
  inputs.
- **No model weights** (BF16 `Qwen4-35B-A3B` or the vendor W8A8 checkpoint) are
  distributed; see `hadmc3/EXPERIMENT_PROTOCOL.txt` and `README_REVIEW.md` §6 for the
  pinned revisions and digests. No `.pt` / `.pth` weight files exist in this repository.
- The 13 offline checks recompute reported statistics from recorded per-item responses,
  timings, NMSE grids, and telemetry. They do **not** re-measure accelerator latency;
  live re-runs need the hardware and checkpoints listed in `README_REVIEW.md` §6.
- All synthetic inputs (video probes, replay streams) are labelled `synthetic` in the
  data and in the paper; FS-DS is never described as NEU-DET.

---

## Running individual scripts

All offline scoring scripts use only the Python standard library (Python 3.12+); write
outputs to `/tmp/...` so the repository stays byte-identical to the checksum manifests:

```sh
python3 acl22_controller/recipe_audit.py . /tmp/hadmc-recipe-audit.json
python3 acl23_experiment/experiment_audit.py . /tmp/hadmc-experiment-audit.json
python3 acl24_final/final_audit.py . /tmp/hadmc-final-audit.json
python3 acl27_ppo/ppo_operating_points.py . /tmp/hadmc-ppo-op.json
python3 acl19_review/paired_review.py acl18_service/data /tmp/hadmc-paired-review.json
python3 acl17_experiments/score_new.py acl17_experiments/data /tmp/hadmc-summary.json
python3 hadmc3/analyze_acl_diagnostics.py --full-test hadmc3/study-inputs/full-test.jsonl --out /tmp/hadmc-acl2027-diagnostics.json
python3 framework_analysis/score_joint_precision.py --out /tmp/hadmc-joint-precision.json
(cd hadmc3 && python3 verify_acl_claims.py)
```

Scripts that overwrite their `*-analysis.json` in place (`score_study.py`,
`score_kd_ablation.py`, `score_video.py`, `score_kd_serving.py`) should be run via
`reproduce_all_offline.py`, which isolates them in temporary copies.

---

## License and third-party notices

- Original analysis code and documentation in this repository: **MIT** (`LICENSE`).
- Third-party dataset attribution and data license terms: `NOTICE.md`,
  `DATA_LICENSE.md`, `DATA_README.md`, `hadmc3/study-inputs/NOTICE.md`.
