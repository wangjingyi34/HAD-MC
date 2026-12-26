# DATA LICENSE and provenance (anonymous review release)

This file governs the contents of the anonymous data archive and applies to the
merged `HAD-MC_Anonymous_Supplementary/` directory when used with the companion
software archive (which is licensed under MIT; see its `LICENSE` and `NOTICE.md`).

## 1. Summary of licenses by content category

| Content category | Main paths in this data archive | License / terms |
| --- | --- | --- |
| New measurement, timing, and telemetry records produced by the authors (excluding embedded benchmark text/answer keys) | `acl18_service/data/runs/**`, `acl18_service/data/summary*.json` and measurement JSON, `acl17_experiments/data/arc/**` timing/memory telemetry, `acl17_experiments/data/grid-*.jsonl` measured metrics, `hadmc3/results/**` measured JSON, `ssra_joint_study/records/**`, `ssra_joint_study/study/**` measured fits and metrics, `modality_evidence/records*/**`, `modality_evidence/video-analysis.json`, `framework_analysis/joint-precision.json` and other aggregate audit JSON | **CC BY 4.0** (Creative Commons Attribution 4.0 International, https://creativecommons.org/licenses/by/4.0/) |
| Synthetic video fixtures generated for the video probe (no third-party footage, no people) | `modality_evidence/fixtures/*.mp4` (48 files, 29 distinct byte streams) and `modality_evidence/fixtures/video_cases.json` prompt strings | **CC BY 4.0** (for these synthetic clips and prompt strings) |
| MMLU-Pro prompts, option text, and answer keys (formatted / subsetted) | `hadmc3/study-inputs/full-test.jsonl`, `hadmc3/study-inputs/calibration.jsonl`, `acl18_service/data/mmlu-development.jsonl`, `acl18_service/data/mmlu-test.jsonl`, `acl18_service/data/mmlu-confirm.jsonl`, `ssra_joint_study/ssra-dev.jsonl`, `ssra_joint_study/ssra-test.jsonl` | **Upstream MIT License** (dataset card `license: mit`); copyright retained by TIGER-Lab MMLU-Pro authors and contributors (see Section 2) |
| AI2 ARC-Challenge item text (reformatted), option labels, and derived item IDs / answer labels | `acl17_experiments/data/arc.jsonl`, and `id` / `answer` fields inside `acl17_experiments/data/arc/**/result.json` | **CC BY-SA 4.0** (attribution + ShareAlike; see Section 3). Non-text timing/memory measurements recorded alongside them remain under CC BY 4.0 as stated above. |

Intended use: research evaluation and reproducibility auditing of the accompanying
manuscript. These benchmark subsets and archived measurements are released as
research artifacts, not as deployed commercial decision systems. Upstream access
conditions for MMLU-Pro (MIT) and ARC-Challenge (CC BY-SA 4.0) permit research use,
redistribution, and adaptation with the notices and conditions stated below.

## 2. MMLU-Pro (MIT License)

- Upstream dataset: `TIGER-Lab/MMLU-Pro` on Hugging Face
  (https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro).
- Pinned commit / revision: `b189ec765aa7ed75c8acfea42df31fdae71f97be`.
- License declaration: the `README.md` dataset card YAML frontmatter at this exact
  commit declares `license: mit` and `language: en`. The upstream repository at
  this commit provides license metadata on the dataset card rather than a separate
  root `LICENSE` file; accordingly, the standard MIT permission text is reproduced
  below in full so the license terms travel with every redistributed copy.
- Attribution / creators: Yubo Wang, Xueguang Ma, Ge Zhang, Yuansheng Ni,
  Abhranil Chandra, Shiguang Guo, Weiming Ren, Aaran Arulraj, Xuan He, Ziyan Jiang,
  Tianle Li, Max Ku, Kai Wang, Alex Zhuang, Rongqi Fan, Xiang Yue, Wenhu Chen, and
  TIGER-Lab contributors. Paper: *MMLU-Pro: A More Robust and Challenging Multi-Task
  Language Understanding Benchmark*, arXiv:2406.01574 (2024); dataset DOI
  `10.57967/hf/2439`. Copyright (c) 2024 TIGER-Lab MMLU-Pro authors and contributors.
- Upstream composition note (from the pinned dataset card): MMLU-Pro consolidates
  items from original MMLU, STEM websites, TheoremQA, and SciBench, with option
  augmentation and expert review; upstream notes manual-review reductions in option
  counts and specific item corrections already included at the pinned commit.
- Modifications made in this archive: filtering to the 12,032-item English test
  split, materializing the request prompt (`prompt`) without the shared evaluation
  suffix, preserving question `id`, `category`, and `answer` letter, selecting
  pairwise ID-disjoint subsets (84, 280, 168, 84, 140 items; subset file hashes for
  `ssra-dev` / `ssra-test` pinned in `ssra_joint_study/cohort.json`), and selecting
  14 calibration items (`category`, `id`, `prompt`, no answer key).

Standard MIT permission notice for MMLU-Pro:

```text
MIT License

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## 3. AI2 ARC / ARC-Challenge (CC BY-SA 4.0)

- Original work: *Think you have Solved Question Answering? Try ARC, the AI2
  Reasoning Challenge*, by Peter Clark, Isaac Cowhey, Oren Etzioni, Tushar Khot,
  Ashish Sabharwal, Carissa Schoenick, and Oyvind Tafjord (2018).
  Paper: https://arxiv.org/abs/1803.05457
- Original dataset distribution: Allen Institute for AI (AI2),
  https://allenai.org/data/arc and Hugging Face mirror
  https://huggingface.co/datasets/allenai/ai2_arc
- Upstream license: **Creative Commons Attribution-ShareAlike 4.0 International
  (CC BY-SA 4.0)**. License deed and legal code:
  https://creativecommons.org/licenses/by-sa/4.0/ and
  https://creativecommons.org/licenses/by-sa/4.0/legalcode
- Exact source archive used to build `arc.jsonl` (recorded in `arc.source.json`):
  - `source`: `https://s3-us-west-2.amazonaws.com/ai2-website/data/ARC-V1-Feb2018.zip`
  - `archive_member`: `ARC-V1-Feb2018-2/ARC-Challenge/ARC-Challenge-Test.jsonl` (`ARC-Challenge` `test` split, 1,172 items total)
  - `member_sha256`: `9fa8ffb3e3a1f88cb302d53dd95aae81e39209ad9bcf974376b319d8fd35717c`
- Exact derivation and modifications (reproducible with `arc_inputs.py` in the
  companion software archive):
  1. Sort the 1,172 `ARC-Challenge-Test.jsonl` records by SHA-256 digest of the
     UTF-8 string `<order_tag>:<id>` with public constant order tag
     `hadmc-arc-fixed-20261217`.
  2. Take the first 320 items (320) and record `input_sha256` of the output JSONL:
     `a1a1f71a7c191cc42d346282a08949ba5e0e0f37b0796405840207fdae9f2a08` (verified identical to shipped `arc.jsonl`).
  3. Format `prompt` as the question stem followed by newline-separated lines
     `A. <choice text>` (labels remapped in original choice order to `A`, `B`, ...).
  4. Map `answerKey` to the remapped single-letter `answer` and store the option
     label alphabet string in `options` (e.g. `"ABCD"`).
- Derived answer labels / item IDs: `arc/**/result.json` files store per-question
  `id`, ground-truth `answer` label, model `prediction`, and measured token/latency
  fields. To the extent any `id`/`answer` fields constitute adaptations of the
  licensed dataset, they are shared under the same **CC BY-SA 4.0** license.
- ShareAlike notice: any adaptation or redistribution of `arc.jsonl` (and any
  dataset-text derivatives) must give appropriate credit to Clark et al. (2018) and
  AI2, indicate that changes were made (as above), provide a link to CC BY-SA 4.0,
  and distribute contributions based on that material under CC BY-SA 4.0.
