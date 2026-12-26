# Algorithms 1–6 of the final manuscript and their code

This file is the **single authoritative code map** for the algorithms in
**HAD-MC: Joint Hardware-Aware Model Compression with Recurrent-State Allocation**.
The numbering below is exactly the numbering of the final manuscript. Earlier notes
that used a different order (for example `SSRA = Algorithm 5`, or
`Algorithm 4 = Operator Fusion`, `Algorithm 5 = Hash-based Incremental Update`) are
**obsolete** and must not be used.

## 1. Numbering table

| # | Manuscript name | Section | Main code (in this repository) | Function / symbol pointers |
| --- | --- | --- | --- | --- |
| **1** | Layer-wise precision allocation (LPQ) | Sec. 3 | `acl18_service/calibrate.py`, `acl18_service/joint_grid.py`, `acl18_service/full_bridge.py`, `acl18_service/score_full.py`, `acl17_experiments/joint_grid.py` | profile bit 0 (`lpq`); protected-layer set `bf16_layers_when_lpq_active` in `acl18_service/data/recipe.json`; dense/projected recurrence in `joint_grid.py` (`dense_recurrence`, `projected`) |
| **2** | Dependency-aware gradient-guided pruning (GSP) | Sec. 3 | `acl18_service/calibrate.py`, `acl18_service/joint_grid.py`, `acl18_service/full_bridge.py`, `acl18_service/score_full.py` | profile bit 1 (`gsp`); kept value channels (`--retain`, width 96), `slice_projection`, `trim`, `projected(..., kept_width)` |
| **3** | Feature-aligned knowledge distillation (KD) | Sec. 3 | `acl18_service/fit_readout_kd.py`, `acl17_experiments/fit_readout_kd.py`, `ssra_joint_study/fit_readout_kd.py`, `ssra_joint_study/vllm_readout_kd_bridge.py`, `acl18_service/full_bridge.py` | `pick_value_channels`, `gain`, `project_values`, `scatter_values`, `layout`; fitted gains loaded as `gain_bytes` / `_acl18_gain` in the serving bridge |
| **4** | State-sensitivity row allocation (SSRA) | Sec. 3.7 | `acl18_service/export_decay_plan.py`, `acl18_service/readout_state.py`, `hadmc3/build_state_plan.py`, `hadmc3/readout_state.py`, `hadmc3/loop_compression.py`, `acl18_service/packed_core.py` | `calibrate_fit`, `replay_rows`, `update`, `PackedRows`, `ReadoutLayout`, `packed_core.update`; high/low row maps consumed by `_step` |
| **5** | Device-conditioned PPO search over Algorithms 1–4 | Sec. 3 (PPO proposer), Sec. 4.4 / Appendix R | `acl17_experiments/search_joint.py`, `acl18_service/block_search.py`, `acl22_controller/recipe_audit.py`, `acl27_ppo/ppo_operating_points.py` | `Policy`, `rollout`, `train`, `neighbors`, `reward`, `feature`, `state`, `evaluate`; seeds `(124, 376, 552, 860, 914)`; reward terms recomputed in `recipe_audit.py` (`OPERATORS = ("LPQ", "GSP", "SSRA", "KD")`, weights `0.5/0.3/0.2`) |
| **6** | Device-specific operator fusion (original deployment algorithm) | Appendix J (`On-device inference engine`, `app:engine`) | `acl18_service/packed_core.py`, `hadmc3/readout_triton.py`, `acl18_service/full_bridge.py`, `acl18_service/check_packed_core.py` | fused Triton kernels `packed_core._step` (state persists in packed grouped INT8/FP16 rows, row maps applied in-kernel) and `hadmc3/readout_triton.update_kernel` / `update`; direct packed serving path guarded by `ACL18_DIRECT_PACKED=1` in `full_bridge.py`; correctness oracle in `check_packed_core.py` |

Notes:

- A recipe/profile name is a 4-bit string over `(LPQ, GSP, SSRA, KD)` — e.g. `0011`
  enables SSRA + KD, `1111` enables all four. `acl18_service/score_full.py` asserts the
  bit semantics against the recorded per-run metadata.
- **Algorithm 4 is SSRA.** The matrix-state (vision) stage of the manuscript uses the
  operator list `(LPQ, GSP, KD)` plus SSRA for recurrent state; it does not renumber
  the algorithms.
- **Algorithm 6** is the on-device inference engine of Appendix J (`app:engine`),
  i.e. the fused packed-state recurrent step; Appendix G is only the pseudocode
  reproduction-notes box and contains no algorithm float.

## 2. SSRA scoring rule (final form, with `h(u)`)

For layer `l` and state row `u = (head, key)`:

```text
Delta e[t,u] = ||S^q[t,u] - S[t,u]||^2 - ||S^f[t,u] - S[t,u]||^2

s[l,u] = E_t [ Delta e[t,u] * sum_{j=0}^{J} q[t+j,u]^2 * prod_{r=1}^{j} lambda[t+r, h(u)]^2 ]
```

- `S` is the full-precision state, `S^q` / `S^f` are its INT8-quantized and FP16
  representations; `q` is the readout factor and `lambda` the decay factor;
  `h(u)` is the **head of row `u`** (so the decay product is indexed by that head);
  `J = 256`; `B_l` highest-scoring rows of layer `l` are kept in FP16 and the rest are
  stored in INT8.
- The older formula written without `h(u)` (`lambda[t+r]` only) is obsolete and does
  not reproduce the paper.
- Code path: `acl18_service/export_decay_plan.py` (`calibrate_fit`, `replay_rows`)
  builds and replays the frozen per-layer row allocation;
  `acl18_service/readout_state.py` / `hadmc3/readout_state.py` (`ReadoutLayout`,
  `PackedRows`) store it as high/low maps; `acl18_service/packed_core.py` consumes the
  maps inside the fused kernel.

## 3. Where the recorded numbers come from

| Evidence | Script | Reference output |
| --- | --- | --- |
| LPQ/GSP/SSRA/KD factorial grid and PPO vs baselines | `acl17_experiments/score_new.py`, `acl22_controller/recipe_audit.py` | `acl17_experiments/data/summary.json`, `acl22_controller/recipe-audit.json` |
| Full-model serving (Tables 1–3, Appendix T) | `acl18_service/score_full.py`, `acl19_review/paired_review.py` | `acl18_service/data/`, `acl19_review/paired-review.json` |
| Reward/audit terms (Tables 4, 5, 8) | `acl22_controller/recipe_audit.py`, `acl23_experiment/experiment_audit.py`, `acl24_final/final_audit.py` | `recipe-audit.json`, `experiment-audit.json`, `final-audit.json` |
| PPO operating points (Table A28) | `acl27_ppo/ppo_operating_points.py` | `acl27_ppo/ppo-operating-points.json` |
| SSRA study and KD ablation (Tables A22, A23) | `ssra_joint_study/score_study.py`, `ssra_joint_study/score_kd_ablation.py` | `ssra_joint_study/analysis.json`, `kd-analysis.json` |
| Joint weight/state precision contrast (Appendix M) | `framework_analysis/score_joint_precision.py` | `framework_analysis/joint-precision.json` |
| Video-conditioned ablation (Tables A25, A26) | `modality_evidence/score_video.py`, `modality_evidence/score_kd_serving.py` | `modality_evidence/video-analysis.json`, `kd-serving-analysis.json` |
| Recurrent-state diagnostics (Tables A19–A21) | `hadmc3/analyze_acl_diagnostics.py`, `hadmc3/verify_acl_claims.py` | `hadmc3/results/acl2027-diagnostics.json` |

All of the above are recomputed end-to-end by `python3 reproduce_all_offline.py`
(Python 3.12+, CPU only, no third-party packages). See `README_REVIEW.md` for the
comparison rule and per-table locations.
