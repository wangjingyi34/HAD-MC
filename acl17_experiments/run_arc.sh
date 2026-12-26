#!/bin/bash
set -euo pipefail
root=$1 phase=$2 port=$3 gpu=$4
run=$root/study/$phase
until curl -fsS --max-time 2 "http://127.0.0.1:$port/health" >/dev/null 2>&1; do
    kill -0 "$(cat "$run/serve-client.pid")" || exit 2
    sleep 4
done
python3 "$root/acl17/run_arc.py" "$port" "$root/acl17/arc.jsonl" "$run/run-record.json" "$run/arc-result.json" &
pid=$!
trap 'kill "$pid" 2>/dev/null || true' EXIT
while kill -0 "$pid" 2>/dev/null; do
    hy-smi --showmeminfo vram | awk -v gpu="HCU[$gpu]" '$1 == gpu && /Total Used Memory/ {print $NF}'
    sleep 2
done >"$run/arc-vram-bytes.txt"
wait "$pid"
