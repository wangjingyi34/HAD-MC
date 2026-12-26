# Final review reproducibility check

Extract the anonymous software and data archives into the same directory
and run:

    python3 acl24_final/final_audit.py . /tmp/final-audit.json
    cmp /tmp/final-audit.json acl24_final/final-audit.json

This standard-library script uses recorded block and serving policy
paths, paired per-question responses and existing kernel unit output
records. It recomputes rollout coverage, leave-one-seed/block
differences, matched quality contrasts and kernel error maxima.
