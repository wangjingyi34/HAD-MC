HAD-MC 3.0 | Qwen4-35B-A3B recurrent-state compression prototype

Qwen4 uses Gated DeltaNet (GDN) recurrent state and a separate sparse-attention
KV cache. The codec acts on GDN active rows. The BF16 original and Hygon
SlimQuant W8A8 are independently SHA-256-verified checkpoints.

Evidence under results/
- qwen4-gdn-replay.json and its summary: all 30 trained GDN blocks replayed
  with independent synthetic calibration and held-out hidden trajectories.
- serving-pilot/: all six serving configurations on the same 42 test items,
  their request records, measured per-layer codec payloads, calibration
  audit, selected heads, and aggregate statistics.
- study-inputs.json and heldout-pilot.manifest.json pin the source datasets
  and generated request files. Model source manifests sit beside this README.

Reference implementation
- loop_compression.py implements recurrent updates, packed state/weights and
  the budgeted reference allocation. run_reference.py regenerates its
  synthetic trajectories and verifies the reloadable weight artifact.
- torch_gdn.py and check_torch_gdn.py cover the PyTorch recurrence.
- qwen4_gdn_replay.py and summarize_replay.py replay trained checkpoint
  projections and evaluate state error. Projection rounding in the replay is
  simulated in floating-point GEMM.

Serving prototype
- vllm_state_bridge.py wraps an actual vLLM singleton decode path. It packs
  each active row and restores it for the next native GDN kernel. Native
  state arena capacity remains allocated. Report payload and measured
  latency independently.
- launch_study.sh, serve_study.sh and measure_phase.sh start a service on an
  idle HCU and record model, image, and request identities. Set the phase
  name suffix to -triton for the tested MoE backend.
- Validation-only calibration uses run_gdn_calibration.py and
  build_state_plan.py. Set the serving policy to off, int8, fixed, or adaptive.
- prepare_study_inputs.py produces the frozen full test set and independent
  calibration prompts. prepare_mmlu_pro_pilot.py reproduces the pilot.
- merge_study_shards.py verifies complementary canonical half-test results
  before joining. verify_study.py requires matched IDs and backend parameters.
  See EXPERIMENT_PROTOCOL.txt for the configurations and commands.

Use Python 3.10 or newer for the study tools. Use the pinned Hygon container
for end-to-end HCU evaluation. PyTorch and NumPy are required for the replay.

Related work
DAMP and LeapQuant also study mixed precision or periodic quantization for
linear-attention recurrent states. The present study evaluates an equal
head-budget adaptive policy conditional on fixed vendor-quantized weights.
The deployed policy ranks calibration reconstruction error and does not
optimize latency costs.
https://arxiv.org/abs/2608.27513
https://arxiv.org/abs/2609.38166

Full test evidence
- results/serving-full/ contains all six original singleton ablations.
  Each configuration has 12,032 matched MMLU-Pro test questions.
- results/serving-readout-pilot/ and results/serving-readout-full/ contain
  the grouped readout layout. The full evaluation uses the same 12,032
  paired questions and runtime settings. It confirms active packed
  payload and retains the measured latency and parser coverage.
- results/qwen4-readout-fused-kernel.json compares the experimental
  packed Triton operator with the native FP32 operator in a separate
  synthetic microbenchmark. The serving bridge uses the native kernel
  with a retained workspace.

ACL 2027 diagnostics
- analyze_acl_diagnostics.py recomputes every new statistic added to the
  ACL 2027 manuscript from the released result files: per-layer adaptive
  versus fixed wins on the 96/192 replay, the 384/768 row-allocation
  ablation, per-configuration conditional accuracy, exact paired McNemar
  tests, per-subject sign counts, and median/percentile latency and TTFT.
  Pass --full-test study-inputs/full-test.jsonl (produced by
  prepare_study_inputs.py) for the per-subject block.
  python3 analyze_acl_diagnostics.py --full-test study-inputs/full-test.jsonl \
      --out results/acl2027-diagnostics.json
- verify_acl_claims.py asserts every rounded value quoted in the ACL 2027
  main text and tables against results/acl2027-diagnostics.json.
- results/acl2027-diagnostics.json records the source file SHA-256 values
  of the replay and serving result files used for the derivation.
