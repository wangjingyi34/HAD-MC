Concurrent prototype smoke test

Copy the batch scripts into the experiment root alongside the singleton
scripts. Launch with HADMC_MAX_SEQS=8 using the same W8A8 checkpoint and
validation-only head plan. evaluate_batch_pilot.py takes arguments PORT,
CONCURRENCY, INPUT_JSONL, and OUTPUT_JSON.

A single BW1101 served all 42 pilot requests with up to eight concurrent
requests. The run completed in 35.60 s, including shape-dependent warmup
during early requests. Codec trace coverage was 30/30 layers. Exact-format
accuracy was 15/42, with 18 parseable responses. The singleton adaptive
variant also scored 15/42, with 20 parseable responses. Predictions differed
on 8/42 prompts. Concurrent search was exploratory and the results are
excluded from the singleton ablations.
