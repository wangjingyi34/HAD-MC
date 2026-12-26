# NOTICE and third-party attributions (anonymous review release)

## 1. Software archive license

Analysis scripts, launch wrappers, reference kernels, and accompanying text
documents in this anonymous software archive are released under the MIT License;
see `LICENSE` in this directory. Copyright holder is listed in anonymous form for
double-blind review.

The original `hadmc3/study-inputs/NOTICE.md` file is retained unchanged. Additional
data-archives notices and licenses are in `DATA_LICENSE.md` inside the companion
data archive.

## 2. Companion data archive (must be merged for verification)

The anonymous data archive (`HAD-MC_ACL2027_Anonymous_Data.zip`) contains the raw
measurement records, reference audit JSON files, prompt files, and video fixtures.
Its relative file paths are disjoint from this software archive. Extract both
archives into the same parent directory so that both merge into
`HAD-MC_Anonymous_Supplementary/`. Then see `DATA_LICENSE.md` and `DATA_README.md`
in that merged directory.

## 3. Benchmark datasets redistributed in the data archive

- **MMLU-Pro** (`TIGER-Lab/MMLU-Pro`, pinned revision
  `b189ec765aa7ed75c8acfea42df31fdae71f97be`): the upstream dataset card at this
  revision declares `license: mit` and language English. Shipped in the data
  archive as the 12,032-question test prompts
  (`hadmc3/study-inputs/full-test.jsonl`) and five pairwise ID-disjoint subsets
  (`acl18_service/data/mmlu-development.jsonl`, `mmlu-test.jsonl`,
  `mmlu-confirm.jsonl`; `ssra_joint_study/ssra-dev.jsonl`, `ssra-test.jsonl`), plus
  14 unlabeled calibration prompts (`hadmc3/study-inputs/calibration.jsonl`).
  Attribution: Yubo Wang, Xueguang Ma, Ge Zhang, Yuansheng Ni, Abhranil Chandra,
  Shiguang Guo, Weiming Ren, Aaran Arulraj, Xuan He, Ziyan Jiang, Tianle Li, Max
  Ku, Kai Wang, Alex Zhuang, Rongqi Fan, Xiang Yue, and Wenhu Chen (2024),
  *MMLU-Pro: A More Robust and Challenging Multi-Task Language Understanding
  Benchmark* (arXiv:2406.01574; Hugging Face dataset DOI `10.57967/hf/2439`).
  Full MIT terms and attribution are reproduced in `DATA_LICENSE.md`.
- **AI2 ARC / ARC-Challenge** (Clark et al., 2018): **Creative Commons Attribution-ShareAlike
  4.0 International (CC BY-SA 4.0)**. Shipped in the data archive as
  `acl17_experiments/data/arc.jsonl` (320 of 1,172 test items, reformatted and with
  option labels remapped in original option order) and derived item identifiers /
  ground-truth labels inside `acl17_experiments/data/arc/*/result.json`.
  Source release: `ARC-V1-Feb2018.zip` (`ARC-Challenge-Test.jsonl`), source URL and
  archive/input SHA-256 recorded in `acl17_experiments/data/arc.source.json`.
  Attribution, modification notice, license URL, and ShareAlike terms are in
  `DATA_LICENSE.md`.

New measurement records, timing logs, and telemetry produced by the authors in
the data archive (not derived text of upstream benchmarks) are made available for
research under **CC BY 4.0** (see `DATA_LICENSE.md`).

## 4. External software and model weights NOT distributed in these archives

- Model weights: `Qwen/Qwen4-35B-A3B` (ModelScope revision
  `be841953a262e728c8cee0ce171d052a070ad512`) and
  `hygon/Qwen4-35B-A3B-channel-w8a8-slimquant` (ModelScope revision
  `1bc336de1ec1367dd1a706290a74c7b0948d6585`). No model weights are included;
  consult their respective model cards for weight licenses and usage terms.
- Runtime frameworks and libraries: PyTorch, vLLM, Triton, container runtime
  (`containerd`) images, and the vendor vLLM container image
  (`sha256:e4028da0b18fdd16f07724eb8146699029f47ef5799433d178fada08e3151ad0`).
  They must be obtained from their own distributions and follow their own licenses.
- Optional fixture regeneration tools: Pillow and FFmpeg with `libx264` are only
  needed if you choose to regenerate video `.mp4` bytes with
  `modality_evidence/make_video_cases.py`. They are NOT needed for any offline
  verification script; use the shipped `.mp4` files when checking recorded hashes.

## 5. Benchmarks referenced in the paper whose images are NOT in these archives

- **FS-DS**: private industrial financial defect corpus. Only archived aggregate
  metrics and reported tables are in the paper; no FS-DS images are redistributed.
- **NEU-DET** (Song and Yan, 2013) and **CIFAR-10** (Krizhevsky, 2009): public
  benchmarks cited in the paper. Raw image files are not bundled in these two
  archives. Historical tables explicitly labeled as using synthetic
  NEU-DET-style inputs (Tables A14, A15, A16, A24) are synthetic diagnostics, not
  copies of NEU-DET images.
