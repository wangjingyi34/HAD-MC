#!/bin/bash
set -euo pipefail
root=$1 old=$2 old_profile=$3 new=$4 profile=$5 gpu=$6 port=$7
shift 7
run="$root/acl18/runs/$old"
while [[ ! -s "$run/timed.json" ]]; do
    kill -0 "$(cat "$run/serve.pid")" || exit 2
    sleep 10
done
runtime=(ctr --address "$root/containerd.sock" --namespace hadmc3)
[[ "$old" == "r-$old_profile" ]]
"${runtime[@]}" tasks kill --signal TERM "acl18-$old"
for attempt in {1..300}; do
    used=$(hy-smi --showmeminfo vram | awk -v g="HCU[$gpu]" '$1==g && /Total Used Memory/ {print $NF}')
    [[ -n "$used" && "$used" -le 1024 ]] && break
    sleep 2
done
bash "$root/acl18/launch.sh" "$root" "$gpu" "$port" "$profile" "$new"
bash "$root/acl18/evaluate.sh" "$root" "$new" "$port" "$gpu" "$@"
