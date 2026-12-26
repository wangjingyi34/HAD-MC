#!/bin/bash
set -euo pipefail
root=$1 tag=$2 port=$3
run="$root/acl18/runs/$tag"
while ! curl -fsS --max-time 2 "http://127.0.0.1:$port/health" >/dev/null 2>&1; do
    kill -0 "$(cat "$run/serve.pid")" || exit 2
    sleep 4
done
round=0
modes=(standard direct direct standard)
if [[ ${4:-initial} = reversed ]]; then
    test -s "$run/block-4-standard.json"
    round=4
    modes=(direct standard standard direct)
fi
for mode in "${modes[@]}"; do
    round=$((round+1))
    printf '%s\n' "$mode" >"$run/runtime-mode.next"
    mv "$run/runtime-mode.next" "$run/runtime-mode.txt"
    python3 "$root/acl18/evaluate.py" "$port" "$root/acl18" "$run" timed --trial "block-$round-$mode"
done
