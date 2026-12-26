#!/bin/bash
# Run only once the corresponding serving phase has been started.
set -euo pipefail
root=$1 phase=$2 port=$3 data=$4 name=$5
cd "$root"
out="$root/study/$phase/$name.json"
test -s "$data"
if [ -s "$out" ]; then exit 0; fi
for ((minute=0; minute<120; minute++)); do
    if curl -fsS --max-time 3 "http://127.0.0.1:$port/health" >/dev/null 2>&1; then break; fi
    if ! kill -0 "$(cat "$root/study/$phase/serve-client.pid")" 2>/dev/null; then
        echo "Service $phase failed to start." >&2
        exit 2
    fi
    sleep 10
done
curl -fsS --max-time 3 "http://127.0.0.1:$port/health" >/dev/null
python3 "$root/evaluate_local_endpoint.py" --port "$port" --model qwen4-study \
    --run-record "$root/study/$phase/run-record.json" --heldout "$data" \
    --out "$out" --max-tokens 12 --structured-prefix
