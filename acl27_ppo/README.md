# PPO operating-point audit

Unpack both anonymous reviewer archives into the same parent directory and
run from their shared root:

    python3 acl27_ppo/ppo_operating_points.py . /tmp/ppo-operating-points.json
    cmp /tmp/ppo-operating-points.json acl27_ppo/ppo-operating-points.json

For every saved seed/block trace, the audit ranks the baseline plus four
queries by the original development reward. It verifies that the selected
profile reproduces the archived held-out reward. The report also gives
mean combined bytes (relative to the unmodified block), held-out readout
NMSE, and synchronized 48-token block timing from the cached records.
