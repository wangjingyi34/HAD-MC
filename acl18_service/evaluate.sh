#!/bin/bash
set -euo pipefail
root=$1 tag=$2 port=$3 gpu=$4
shift 4
run="$root/acl18/runs/$tag"
while ! curl -fsS --max-time 2 "http://127.0.0.1:$port/health" >/dev/null 2>&1; do
    kill -0 "$(cat "$run/serve.pid")" || exit 2
    sleep 4
done
for split in "$@"; do
    python3 "$root/acl18/evaluate.py" "$port" "$root/acl18" "$run" "$split" &
    child=$!
    trap 'kill "$child" 2>/dev/null || true' EXIT
    while kill -0 "$child" 2>/dev/null; do
        hy-smi --showmeminfo vram | awk -v g="HCU[$gpu]" '$1==g && /Total Used Memory/ {print $NF}'
        sleep 2
    done >"$run/$split-vram-mib.txt"
    wait "$child"
    trap - EXIT
done
