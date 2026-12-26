# HAD-MC controller evidence audit

Extract the anonymous code and data archives to a shared root. This
standard-library audit recomputes the main-text proposal-budget reward
table, weighted development reward terms and per-axis edit counts.
It uses the archived block traces and full-model serving grid.

    python3 acl22_controller/recipe_audit.py . /tmp/recipe-audit.json
    cmp /tmp/recipe-audit.json acl22_controller/recipe-audit.json

The binary order is LPQ, GSP, SSRA, then KD. Reward breakdowns use
the original grid's matched evaluation convention. The same-worker
direct runtime measurements are kept in the separate paired-runtime
analysis.
