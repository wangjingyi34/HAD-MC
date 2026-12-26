# HAD-MC experiment audit

Extract the anonymous software and data archives into one directory.
Run the standard-library audit from that directory:

    python3 acl23_experiment/experiment_audit.py . /tmp/experiment-audit.json
    cmp /tmp/experiment-audit.json acl23_experiment/experiment-audit.json

The script verifies cohort hashes and IDs, the 16 recipe records, the
per-layer prefill/decode/plan events, response correctness, and the
fixed-output timing summaries. It also computes paired block reward
contrasts with a crossed seed-and-block bootstrap. The cached endpoint
records are inputs to the audit. The audit does not launch new hardware
measurements.
