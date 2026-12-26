# HAD-MC recurrent precision and recovery

The archive supports two experiments with a pinned Qwen4-35B-A3B W8A8 checkpoint on Hygon BW1101. The checkpoint revision and runtime image digest are in the serving run records. Record paths under `study/` are relative to each experiment's root.

## Measured language serving

`records/study/` stores the question-level responses, latency, run configuration and codec audits for native FP32 state, decay-only rows and readout rows. The original decay-only run and the live endpoint confirmation are retained separately. The legacy bridge exposes its general row-mode string as `readout` for both row plans. Identify the decay-only condition by `vllm_decay_bridge.py`, the loaded `decay-new-rows.json` file and the recorded physical device. The plan's historical `scope` string is a legacy exporter label. The only code difference between the decay and readout bridge is the loaded plan path.

Run `python3 score_study.py` to verify model and container identities, card assignments, paired question IDs, matched calibration provenance, row masks, all 30 codec events, correctness, held-out statistics, the PPO policy and its live endpoint repeat. This command uses Python standard-library dependencies. The exact split and prompt construction are pinned by `cohort.json`, `select_cohort.py`, `prepare_study_inputs.py` and the formatted inputs `ssra-dev.jsonl` and `ssra-test.jsonl`. The input records are derived from the [MMLU-Pro dataset](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro) at revision `b189ec765aa7ed75c8acfea42df31fdae71f97be`. The dataset card declares the MIT license.

`measure_phase.sh` uses the local streaming evaluator. The launch scripts assume a prepared research containerd namespace, frozen checkpoint, runtime image, ROCm-compatible HCU driver and one idle physical accelerator per condition. Place the scripts, input files, and `study/` under the same experiment root. For decay-only recalibration on the pinned runtime, run:

```bash
python3 export_decay_plan.py bf16/checkpoint checkpoint qwen4-gdn-replay.json /tmp/unused \
  --readout-plan study/decay-new-rows.json
```

The legacy option name `--readout-plan` exports the decay-only row mask in this derivative script. The original readout mask is included separately. Resolve the compatible pinned image and model using the runtime documentation and records rather than substituting a different checkpoint.

## SSRA with teacher-guided recovery

`fit_readout_kd.py` loads the same W8A8 weights and row plan. It creates the native-state teacher, fits the readout adapter and evaluates four held-out replay conditions. The `study/ssra-kd-fit/` directory stores the per-layer results, calibrated BF16 gains and source hashes.

```bash
python3 fit_readout_kd.py checkpoint study/readout-rows.json study/ssra-kd-fit
python3 score_kd_ablation.py
OMP_NUM_THREADS=2 python3 check_readout_kd_bridge.py
```

The score script checks provenance and aggregates the paper table. The wrapper test uses a stub kernel and the actual 30-layer masks and gain tensors to check placement, output mutation and payload. The KD-on and KD-off vLLM launch scripts are included for reproducibility. The subsequent full-model KD measurements are in ../modality_evidence/records-kd/. Both the reduced-width GSP proxy and crossed KD experiment report block-level reconstruction. The five-action historical vision policy, the language precision-only PPO selector, and the proposed profile-based joint policy differ in action space and evaluation scope.
