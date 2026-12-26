#!/bin/bash
set -euo pipefail
root=$1 run=$2 port=$3 gpu=$4
for attempt in {1..360}; do
    [ -s "$root/acl18/runs/$run/timed.json" ] && break
    sleep 5
done
test -s "$root/acl18/runs/$run/timed.json"
bash "$root/acl18/evaluate.sh" "$root" "$run" "$port" "$gpu" confirm
