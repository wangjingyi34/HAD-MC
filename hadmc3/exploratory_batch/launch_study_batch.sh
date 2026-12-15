#!/bin/bash
# On the host. Use an idle physical HCU selected by index; no restart of existing jobs.
set -euo pipefail
root=$1 phase=$2 gpu=$3 port=$4 weights=$5 mode=$6
case "$phase" in ''|*[!a-zA-Z0-9_-]*) exit 2;; esac
case "$gpu" in ''|*[!0-9]*) exit 2;; esac
case "$port" in ''|*[!0-9]*) exit 2;; esac
cd "$root"
case "$weights" in w8a8) test -s checkpoint.ready.json ;; bf16) test -s bf16/checkpoint.ready.json ;; *) exit 2 ;; esac
image=$(cat image.ready)
digest=${image##*@}
table=$(hy-smi --showmeminfo vram)
used=$(printf '%s\n' "$table" | awk -v gpu="HCU[$gpu]" '$1 == gpu && /Total Used Memory/ {print $NF}')
if [ -z "$used" ] || [ "$used" -gt 1024 ]; then echo 'Requested device is occupied.' >&2; exit 3; fi
bus=$(hy-smi --showbus | awk -v gpu="HCU[$gpu]" '$1==gpu {for(i=1;i<=NF;i++) if($i=="Bus:"){print $(i+1)}}')
render=
for device in /sys/class/drm/renderD*; do
    if [ "$(basename "$(readlink -f "$device/device")")" = "$bus" ]; then
        render=/dev/dri/${device##*/}
        break
    fi
done
[ -n "$render" ] && [ -c "$render" ]
runtime=(ctr --address "$root/containerd.sock" --namespace hadmc3)
name="study-$phase"
if "${runtime[@]}" tasks ls -q | grep -Fxq "$name"; then echo "Task exists: $name" >&2; exit 4; fi
mkdir -p "study/$phase"
nohup "${runtime[@]}" run --net-host --device /dev/kfd --device /dev/mkfd --device /dev/dri \
    --mount "type=bind,src=/opt/hyhal,dst=/opt/hyhal,options=rbind:ro" \
    --env HADMC_MAX_SEQS="${HADMC_MAX_SEQS:-1}" --env HIP_VISIBLE_DEVICES="$gpu" --env HADMC_IMAGE_DIGEST="$digest" --env HADMC_PCI_BUS="$bus" \
    --mount "type=bind,src=$root,dst=/experiment,options=rbind:rw" \
    "$image" "$name" /bin/sh /experiment/serve_study_batch.sh /experiment "$phase" "$port" "$weights" "$mode" \
    >>"study/$phase/serve.log" 2>&1 </dev/null &
echo "$!" > "study/$phase/serve-client.pid"
