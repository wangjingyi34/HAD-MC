# DATA README (anonymous review data archive)

Companion to the anonymous ACL 2027 submission:
*HAD-MC: Joint Hardware-Aware Model Compression with Recurrent-State Allocation*.

This archive is anonymized for double-blind review (no author names, affiliations,
personal filesystem paths, or emails in file names or contents). It contains no
model weights, no FS-DS private financial images, and no `torch` / `.pt` weight files.

## 1. How to unpack and merge with the software archive

Both the anonymous software ZIP and this anonymous data ZIP use the same top-level
directory `HAD-MC_Anonymous_Supplementary/` and have **zero overlapping relative
file paths**. Always extract both into the same parent directory:

```sh
mkdir hadmc_supp_review
cd hadmc_supp_review
unzip /path/to/HAD-MC_ACL2027_Anonymous_Software.zip
unzip /path/to/HAD-MC_ACL2027_Anonymous_Data.zip
cd HAD-MC_Anonymous_Supplementary
```

Important: reference result JSON files (such as `acl22_controller/recipe-audit.json`,
`acl19_review/paired-review.json`, and `acl17_experiments/data/summary.json`) and
prompt `.jsonl` files are in **this data archive**, while the `.py` scripts that
recompute them are in the **software archive**. Do not run scoring scripts against
the data archive alone without merging both.

## 2. Inventory and integrity verification

- Files listed in `DATA_SHA256SUMS.txt`: **460** (all files in
  this archive except the manifest file itself).
- Total files in this ZIP (including `DATA_SHA256SUMS.txt`): **461**.
- Zero relative path overlap with `HAD-MC_ACL2027_Anonymous_Software.zip`.

After merging both ZIPs, run from `HAD-MC_Anonymous_Supplementary/`:

macOS / BSD:
```sh
shasum -a 256 -c SOFTWARE_SHA256SUMS.txt
shasum -a 256 -c DATA_SHA256SUMS.txt
```

Linux (GNU coreutils):
```sh
sha256sum -c SOFTWARE_SHA256SUMS.txt
sha256sum -c DATA_SHA256SUMS.txt
```

Cross-platform pure Python check (also asserts no unlisted extra files exist):
```python
import hashlib, pathlib
root = pathlib.Path('.')
listed = set()
for m in ('SOFTWARE_SHA256SUMS.txt', 'DATA_SHA256SUMS.txt'):
    for line in (root / m).read_text().splitlines():
        if not line: continue
        h, rel = line.split('  ', 1)
        listed.add(rel)
        assert hashlib.sha256((root / rel).read_bytes()).hexdigest() == h, rel
actual = {p.as_posix() for p in root.rglob('*') if p.is_file()} - {
    'SOFTWARE_SHA256SUMS.txt', 'DATA_SHA256SUMS.txt'}
assert actual == listed, (sorted(actual - listed), sorted(listed - actual))
print('All SHA-256 hashes verified; no missing or extra files:', len(listed))
```

### Non-circular payload statistics

Counts and uncompressed byte totals below cover all data files in this archive
except `DATA_README.md` itself and `DATA_SHA256SUMS.txt` (this avoids self-referential
byte counts; `.md` rows count `DATA_LICENSE.md` plus any other bundled notices only):

By extension:
| Extension | Files | Uncompressed bytes |
| --- | ---: | ---: |
| `.json` | 204 | 69,335,434 |
| `.jsonl` | 137 | 10,638,722 |
| `.md` | 1 | 8,261 |
| `.mp4` | 48 | 169,626 |
| `.txt` | 69 | 33,390 |

By top-level directory (or root documentation file):
| Top-level entry | Files | Uncompressed bytes |
| --- | ---: | ---: |
| `(root files: DATA_LICENSE.md)` | 1 | 8,261 |
| `acl17_experiments` | 43 | 9,267,754 |
| `acl18_service` | 262 | 32,133,584 |
| `acl19_review` | 1 | 3,826 |
| `acl22_controller` | 1 | 4,327 |
| `acl23_experiment` | 1 | 2,237 |
| `acl24_final` | 1 | 1,386 |
| `acl27_ppo` | 1 | 33,610 |
| `framework_analysis` | 1 | 900 |
| `hadmc3` | 55 | 31,557,687 |
| `modality_evidence` | 69 | 423,879 |
| `ssra_joint_study` | 23 | 6,747,982 |

Video fixtures: `modality_evidence/fixtures/` holds **48 `.mp4` files** totaling
**169,626 uncompressed bytes** corresponding to **29 distinct SHA-256 byte streams**
(48 ordered prompt cases built from 29 distinct 4-second synthetic source clips; see
`modality_evidence/README_MODALITY.md` and `fixtures/video_cases.json`). Use these
shipped `.mp4` bytes for hash checks because re-encoding with a different FFmpeg or
`libx264` version changes container bytes.

## 3. Dataset versions, splits, sizes, and disjointness

### MMLU-Pro (English; MIT license; 14 subject categories)

- Source: `TIGER-Lab/MMLU-Pro`, pinned revision
  `b189ec765aa7ed75c8acfea42df31fdae71f97be` (see `DATA_LICENSE.md`).
- Full test pool used in the paper: `hadmc3/study-inputs/full-test.jsonl`,
  **12,032** items with **12,032 unique `id`s**, across **14 subject categories**:
  math (1,351), physics (1,299), chemistry (1,132), law (1,101), engineering (969),
  other (924), economics (844), health (818), psychology (798), business (789),
  biology (717), philosophy (499), computer science (410), history (381).
- Five **pairwise ID-disjoint** subsets of the 12,032-item pool (verified by
  `reproduce_all_offline.py` Part 2 and by `acl18_service` / `ssra_joint_study` scripts):

| Subset file | Items | Role in paper |
| --- | ---: | --- |
| `acl18_service/data/mmlu-development.jsonl` | 84 | Development selection cohort (`Sec. 4.3`, Table 2) |
| `acl18_service/data/mmlu-test.jsonl` | 280 | Held-out evaluation cohort (`Sec. 4.3`, Table 2: 185 vs 184 correct) |
| `acl18_service/data/mmlu-confirm.jsonl` | 168 | Disjoint confirmation cohort (`Table 2` / App. T Table A36: 112 vs 113 correct) |
| `ssra_joint_study/ssra-dev.jsonl` | 84 | SSRA three-plan development cohort (`App. N`, Table A22: 21 / 28 / 27 correct) |
| `ssra_joint_study/ssra-test.jsonl` | 140 | SSRA three-plan test cohort (`App. N`, Table A22: 39 / 37 / 34 correct; `Sec. 4.5`) |
| `hadmc3/study-inputs/calibration.jsonl` | 14 | Unlabeled calibration prompts (1 per category; not part of accuracy counts) |

- `ssra_joint_study/cohort.json` records `"seed": 20261216`, the source pool
  `source_sha256`, and `dev.sha256` / `test.sha256` which equal the exact byte-level
  SHA-256 of `ssra-dev.jsonl` and `ssra-test.jsonl`.
- Coverage limitation (stated in the manuscript Limitations on p. 9): all five
  subsets come from the same public MMLU-Pro test split; they are not independent
  corpora. The 12,032-item full-split runs in Appendix M use strict format scoring
  (`Correct` vs `Parsed` reported separately in Table A20).

### AI2 ARC-Challenge (CC BY-SA 4.0; 320 of 1,172 test items)

- `acl17_experiments/data/arc.jsonl`: 320 items from `ARC-V1-Feb2018` test (1,172
  items total), fixed by SHA-256 ordering with public tag
  `hadmc-arc-fixed-20261217` via `arc_inputs.py` (software archive).
- Provenance, source URL, member SHA-256, and input SHA-256 are in
  `acl17_experiments/data/arc.source.json`.
- `acl17_experiments/data/arc/<placement>/<condition>/` holds placement `a` and
  `b` (two hosts / card assignments, single-card concurrency 1) across five
  conditions: `native`, `int8`, `decay`, `transport`, `ssra`. Each directory has:
  - `result.json`: top-level keys `input_sha256`, `protocol`, `provenance`,
    `requests`. Each of the 320 entries in `requests` has keys `id`, `answer`,
    `prediction`, `correct` (boolean), `input_tokens`, `output_tokens`, `latency_ms`.
  - `codec.jsonl` (where applicable): 30 per-layer state codec records.
  - `vram-mib.txt`: sampled board VRAM in MiB (2-second sampling; includes vLLM
    preallocation).
- Manuscript locations: Section 4.5 (p. 8) and Appendix S (Tables A31 and A32, p. 31).
  Table A32 `Correct A/B` is `correct` count per placement (`312/312` controls,
  `313/313` SSRA rows); pooled ms uses unrounded values whereas Table A31 `Mean A/B`
  rounds per placement (`676/663` etc.).

### Synthetic block streams and archived vision evidence

- Block-level Qwen4 replay and PPO traces use **synthetic hidden-state streams**
  (seeded streams pinned in `grid-*.jsonl` headers and `stream_sha256` fields), not
  natural-language hidden states, and apply emulated quantization on block
  projections (Limitations, p. 9).
- Archived vision tables on FS-DS, NEU-DET, and CIFAR-10 report aggregate metrics
  from historical runs (Tables 6 and 7 on p. 8; Appendices F, I, K, O, U). No FS-DS,
  NEU-DET, or CIFAR-10 image files are included. Tables A14, A15, A16, and A24 use
  **synthetic NEU-DET-style inputs**, as stated in their captions.

## 4. Complete JSONL schema catalog (all 137 `.jsonl` files)

All 137 `.jsonl` files in this archive fall into exactly
**13 distinct key-union schema groups** listed below. No other JSONL
key schemas exist in the archive.

#### Schema group (24 files, 720 JSON lines total)

- **Keys**: `active_state_shape`, `layer`, `native_active_row_bytes`, `native_arena_retained`, `packed_payload_bytes`, `policy` (every line carries all listed keys).
- **Meaning / format**: Per-layer codec telemetry (`codec.jsonl`, 30 rows per file = 30 GDN blocks): state shapes, native row bytes, packed payload bytes in bytes, policy tag, and `native_arena_retained` flag.
- **Examples**: `acl17_experiments/data/arc/a/decay/codec.jsonl (30 lines)`; `acl17_experiments/data/arc/a/int8/codec.jsonl (30 lines)`; `acl17_experiments/data/arc/a/ssra/codec.jsonl (30 lines)`

#### Schema group (23 files, 690 JSON lines total)

- **Keys**: `arena_bytes`, `decode_backend`, `gain_bytes`, `kd`, `layer`, `native_arena_retained`, `packed`, `packed_fast_path`, `payload_bytes`, `state_shape` (every line carries all listed keys).
- **Meaning / format**: Per-layer decode telemetry (`decode-events.jsonl`, 30 rows per file): arena and packed payload byte counts, decode backend, KD adapter gain bytes and flag, packed fast-path flag.
- **Examples**: `acl18_service/data/runs/direct-0011/decode-events.jsonl (30 lines)`; `acl18_service/data/runs/direct-1111/decode-events.jsonl (30 lines)`; `acl18_service/data/runs/mild-1111/decode-events.jsonl (30 lines)`

#### Schema group (23 files, 690 JSON lines total)

- **Keys**: `artifact_sha256`, `epsilon`, `key_width`, `layer`, `precision`, `projection_method`, `projection_shape`, `value_width` (every line carries all listed keys).
- **Meaning / format**: Per-layer weight-projection / quantization event log (`layer-events.jsonl`, 30 rows per file): precision tier, projection method and shape, key/value widths, artifact hash, epsilon.
- **Examples**: `acl18_service/data/runs/direct-0011/layer-events.jsonl (30 lines)`; `acl18_service/data/runs/direct-1111/layer-events.jsonl (30 lines)`; `acl18_service/data/runs/mild-1111/layer-events.jsonl (30 lines)`

#### Schema group (23 files, 690 JSON lines total)

- **Keys**: `backend`, `conv_shape`, `layer`, `state_shape` (every line carries all listed keys).
- **Meaning / format**: Per-layer prefill backend event log (`prefill-events.jsonl`, 30 rows per file): backend name (e.g. Triton), convolution and state shapes.
- **Examples**: `acl18_service/data/runs/direct-0011/prefill-events.jsonl (30 lines)`; `acl18_service/data/runs/direct-1111/prefill-events.jsonl (30 lines)`; `acl18_service/data/runs/mild-1111/prefill-events.jsonl (30 lines)`

#### Schema group (23 files, 2,620 JSON lines total)

- **Keys**: `dtype`, `key`, `layer`, `loaded_original_bf16`, `original_shape`, `shape` (every line carries all listed keys).
- **Meaning / format**: Loaded tensor audit (`tensor-events.jsonl`, variable row counts 60 or 190 depending on recipe): tensor key, dtype, original vs deployed shape, and whether original BF16 weights were loaded.
- **Examples**: `acl18_service/data/runs/direct-0011/tensor-events.jsonl (60 lines)`; `acl18_service/data/runs/direct-1111/tensor-events.jsonl (190 lines)`; `acl18_service/data/runs/mild-1111/tensor-events.jsonl (190 lines)`

#### Schema group (4 files, 34 JSON lines total)

- **Keys**: `checkpoints`, `device`, `layer`, `lengths`, `ordinal`, `recipes`, `shard`, `stream_seeds`, `stream_sha256`, `torch` (line 1 is a shard header with a different key set from per-layer lines (union shown)).
- **Meaning / format**: Measured 16-recipe block grid shards (`grid-0.jsonl` .. `grid-3.jsonl`, covering all 30 layers as 9+9+8+8 records). Line 1 of each file is a shard header record (checkpoint revisions and file counts/sizes, device, shard index, stream seeds/hashes, torch version), and remaining lines are per-layer records (`layer`, `ordinal`, `recipes` mapping 4-bit LPQ/GSP/SSRA/KD codes to `ms`, `weight_bytes`, `state_payload_bytes`, `adapter_bytes`, `development_nmse`, `test_nmse`).
- **Examples**: `acl17_experiments/data/grid-0.jsonl (9 lines)`; `acl17_experiments/data/grid-1.jsonl (9 lines)`; `acl17_experiments/data/grid-2.jsonl (8 lines)`

#### Schema group (4 files, 34 JSON lines total)

- **Keys**: `device`, `layer`, `metrics`, `model_revision`, `plan_sha256`, `shard`, `streams` (line 1 is a shard header with a different key set from per-layer lines (union shown)).
- **Meaning / format**: Equal-payload row-allocation ranking shards (`rank-0.jsonl` .. `rank-3.jsonl`, 34 records total plus 4 shard headers; 9+9+8+8 lines). Line 1 of each file is a shard header (`plan_sha256` for decay/ssra/transport, `streams` seed+length SHA-256 map, device, shard); remaining lines give per-layer `metrics` (NMSE at 384 and 768 tokens for seeds/plans).
- **Examples**: `acl17_experiments/data/rank-0.jsonl (9 lines)`; `acl17_experiments/data/rank-1.jsonl (9 lines)`; `acl17_experiments/data/rank-2.jsonl (8 lines)`

#### Schema group (4 files, 120 JSON lines total)

- **Keys**: `kernel`, `layer`, `payload_bytes`, `width` (every line carries all listed keys).
- **Meaning / format**: Direct packed-update kernel event log (`direct-events.jsonl`, 30 rows per file): kernel name, active width and packed payload bytes.
- **Examples**: `acl18_service/data/runs/direct-0011/direct-events.jsonl (30 lines)`; `acl18_service/data/runs/direct-1111/direct-events.jsonl (30 lines)`; `acl18_service/data/runs/switch-0011/direct-events.jsonl (30 lines)`

#### Schema group (3 files, 12,256 JSON lines total)

- **Keys**: `answer`, `category`, `id`, `prompt` (every line carries all listed keys).
- **Meaning / format**: MMLU-Pro items with materialized request prompt. `id` (string question ID), `category` (one of 14 English subject categories), `answer` (uppercase option letter A-J), `prompt` (question stem plus newline-separated lettered options `A. ...` up to at most `J. ...`; no shared evaluation suffix; option count varies by item from 4 to 10).
- **Examples**: `hadmc3/study-inputs/full-test.jsonl (12032 lines)`; `ssra_joint_study/ssra-dev.jsonl (84 lines)`; `ssra_joint_study/ssra-test.jsonl (140 lines)`

#### Schema group (3 files, 532 JSON lines total)

- **Keys**: `answer`, `category`, `id`, `options`, `prompt` (every line carries all listed keys).
- **Meaning / format**: MMLU-Pro items for the 84/280/168 serving cohorts. `options` is a string of valid option labels (e.g. `"ABCDEFGHIJ"`, length 4-10; across these 532 items 436 have 10 options). `prompt`, `answer`, `category`, `id` as above.
- **Examples**: `acl18_service/data/mmlu-confirm.jsonl (168 lines)`; `acl18_service/data/mmlu-development.jsonl (84 lines)`; `acl18_service/data/mmlu-test.jsonl (280 lines)`

#### Schema group (1 files, 14 JSON lines total)

- **Keys**: `category`, `id`, `prompt` (every line carries all listed keys).
- **Meaning / format**: 14 unlabeled MMLU-Pro calibration prompts (`calibration.jsonl`, one per subject category); no `answer` key because these prompts are for calibration streams, not scored accuracy.
- **Examples**: `hadmc3/study-inputs/calibration.jsonl (14 lines)`

#### Schema group (1 files, 320 JSON lines total)

- **Keys**: `answer`, `id`, `options`, `prompt` (every line carries all listed keys).
- **Meaning / format**: Reformatted ARC-Challenge items (CC BY-SA 4.0; see DATA_LICENSE.md). `options` is a label alphabet string such as `"ABCD"`; `answer` is the remapped letter (A-D).
- **Examples**: `acl17_experiments/data/arc.jsonl (320 lines)`

#### Schema group (1 files, 30 JSON lines total)

- **Keys**: `gain_bytes`, `gain_dtype`, `layer`, `row_plan_sha256`, `shape` (every line carries all listed keys).
- **Meaning / format**: KD adapter gain events (`kd-events.jsonl`, 30 rows in KD-on run): gain tensor shape, dtype, byte size (8,192 bytes per layer = 240 KiB total) and bound row-plan SHA-256.
- **Examples**: `modality_evidence/records-kd/study/ssra-kd-on-triton/kd-events.jsonl (30 lines)`


## 5. Non-JSONL data formats and per-file `provenance` schema

- `result.json` files in full-model serving runs (for example under
  `hadmc3/results/serving-full/<config>/` and `acl18_service/data/runs/`) store
  aggregate metrics (`accuracy` or `scored_rows`, latency percentiles, throughput),
  `requests` (per-item `id`, `correct`, `prediction`, token counts, `latency_ms`,
  and where measured `ttft_first_visible_text_ms`), and a `provenance` object.
- `provenance` uses **7 keys**:
  - `model_revision` (exact checkpoint revision, e.g. `1bc336de1ec1367dd1a706290a74c7b0948d6585`)
  - `checkpoint` (e.g. `hygon/Qwen4-35B-A3B-channel-w8a8-slimquant`)
  - `image_digest` (container image digest, e.g. `sha256:e4028da0...`)
  - `device` (accelerator type, e.g. `BW1101`)
  - `physical_bus` (physical PCI bus address of the card)
  - `bridge_mode` (bridge mode tag, e.g. `fixed`, `readout`)
  - `serve_argv` (complete `vllm serve` argument array; matches the App. A runtime settings on p. 12)
- Exact coverage: there are **75** `provenance` objects with all 7 keys above, stored
  across **42** JSON files in this archive (16 of the 17 files named `result.json`,
  plus 26 other JSON files such as `conditioned-pilot.json`). The only `result.json`
  without a `provenance` object is `hadmc3/exploratory_batch/result.json` (a batch
  wall-time summary with top-level keys `concurrency`, `request_wall_seconds`,
  `requests`). All 75 `serve_argv` arrays share the same launch flags summarized in
  Appendix A (p. 12).
- Reference audit JSON files (12 files paired 1-to-1 with scripts in Part 1 of
  `reproduce_all_offline.py`): recomputed from archived raw records by running the
  companion scripts. See the software `README_REVIEW.md` for the exact script-to-JSON
  and script-to-table mapping.
- `.txt` files: 70 `.txt` data files (such as `vram-mib.txt` board-memory samples,
  numeric text logs, or run manifests; `SOFTWARE_SHA256SUMS.txt` and
  `DATA_SHA256SUMS.txt` are manifests). Other `.md` files in data subdirectories
  document upstream dataset context.

## 6. Privacy, personal information, and offensive-content checks (Checklist B4)

- Language and domain coverage: all redistributed text prompts are **English**
  academic questions (MMLU-Pro across 14 general academic categories; ARC-Challenge
  grade-school science). There is no crowdworker annotation and no new human-subject
  data collection. Model outputs (`prediction` fields) are short answers or option
  letters produced by the evaluated model on these benchmark prompts, not human data.
- The authors script-scanned all redistributed prompt, metadata, event, and log
  files for personal identifiers and local user paths and found none (zero email
  addresses and zero personal filesystem paths in the shipped files). Benchmark
  items are published academic exam/science questions, not records about identifiable
  individuals. Video fixtures are short synthetic clips with no real people.

## 7. Offline recomputation from this data

After merging both archives and checking SHA-256 sums, run from
`HAD-MC_Anonymous_Supplementary/` with **Python 3.12+**:

```sh
python3 reproduce_all_offline.py
```

Expected final line (exit code 0, runtime about 7-10 seconds on a CPU laptop):

```text
RESULT: ALL CHECKS PASSED in <seconds>s (13/13 script tasks PASS, 0 reference JSON diffs, 22 cohort/split assertions, 64 manuscript claim assertions).
```

This script never writes into the extracted archive; each of the 12 scoring scripts
runs in an isolated temporary directory and its JSON output is compared against the
reference JSON shipped in this data archive (floats compared with tolerance 1e-12).
