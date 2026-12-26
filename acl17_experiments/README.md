# Qwen4 factorial search and equal-payload state ranking

The data archive supplies the 30 measured block grids, equal-payload replays, frozen codec plans, per-question ARC-Challenge responses and card-memory samples. Extract the anonymous software and data archives into one directory. Run the following from `acl17_experiments/`, with Python 3.10 or newer. Training the recorded PPO search requires PyTorch.

```sh
python score_new.py data /tmp/hadmc-acl17-summary.json
python search_joint.py data /tmp/hadmc-acl17-policy.json
```

`grid-*.jsonl` contains the measured four-operator configuration grid. The bit order is LPQ, GSP, SSRA, KD. The four shard files cover all 30 layers. `ppo-full.json` records the train/test block partition, every evaluated proposal, and the final selection per held-out block and seed. Time columns represent synchronized PyTorch block passes. The QKV W8A8 profile uses emulated arithmetic. The experiment measures trained blocks with synthetic hidden-state streams. Full-model ARC serving varies the recurrent state layout while holding the W8A8 model fixed.

`transport-frozen-rows.json` uses an adaptation of the one-step transported-query score in STEPQuant. Its `frozen_codec_sha256` binds it to the archived SSRA scales and value-group ordering. All three row plans have exactly 1,824 FP16 rows per layer. The rollout ranking script tests those same plans at 384 and 768 tokens with two independently seeded streams at each length. The ARC run forces a multi-token shared prefix and restricts the answer to the valid option labels. `data/arc/` contains two placements per condition. Each placement stores the vLLM launch configuration and per-question outputs, plus per-layer packed byte counts where applicable and board VRAM observations in MiB. The serving worker retains the native arena as workspace. Peak board samples therefore include weights, workspace and reserved caches.

The live launchers expect the frozen checkpoint and a compatible `containerd` namespace/image. See the neighboring `ssra_joint_study/` launch scripts for the FP32, uniform INT8, decay-only and SSRA endpoints. `launch_acl17_transport.sh` uses the new same-codec worker extension and `study/acl17-transport-frozen-rows.json`. `run_arc.sh` records replies and memory samples. `arc_inputs.py` rebuilds the fixed 320-question subset from the original ARC ZIP. Keep this data and its attribution together.

## Data attribution

The ARC-Challenge examples are derived from the AI2 Reasoning Challenge release by Peter Clark, Isaac Cowhey, Oren Etzioni, Tushar Khot, Ashish Sabharwal, Carissa Schoenick, and Oyvind Tafjord. Prompts were formatted and option labels remapped in original option order. The source member hash, order rule and source URL are recorded in `data/arc.source.json`. See the [paper](https://arxiv.org/abs/1803.05457), the [dataset card](https://huggingface.co/datasets/allenai/ai2_arc), and the [CC BY-SA 4.0 terms](https://creativecommons.org/licenses/by-sa/4.0/).
