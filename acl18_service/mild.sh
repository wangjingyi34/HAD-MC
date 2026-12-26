#!/bin/bash
set -euo pipefail
root=$1 gpu=$2 port=$3
plan="$root/acl18/recipe-mild.json"
for attempt in {1..180}; do
    if [ -s "$plan" ] && python3 -c 'import json,sys; assert json.load(open(sys.argv[1]))["width"] == 112' "$plan" 2>/dev/null; then break; fi
    sleep 5
done
test -s "$plan"
bash "$root/acl18/launch.sh" "$root" "$gpu" "$port" 1111 mild-1111
bash "$root/acl18/evaluate.sh" "$root" mild-1111 "$port" "$gpu" pilot confirm timed
