#!/bin/bash
# Launch only against the private staged runtime and an idle, isolated HCU.
set -euo pipefail
run_root=${1:?Usage: launch_on_idle_hcu.sh EXPERIMENT_DIRECTORY [PORT]}
port=${2:-18084}
cd "$run_root"
[ -s checkpoint.ready.json ] && [ -s image.ready ] || { echo "Model/image not staged"; exit 3; }
image=$(cat image.ready)
digest=${image##*@}
if curl -fsS --max-time 2 "http://127.0.0.1:$port/health" >/dev/null 2>&1; then
    echo "Port already has a healthy service; no duplicate launch."
    exit 4
fi
runtime=(ctr --address "$run_root/containerd.sock" --namespace hadmc3)
name=hadmc3-qwen4-baseline
if "${runtime[@]}" tasks ls -q | grep -Fxq "$name"; then
    echo "Baseline task already exists; inspect serve.log."
    exit 4
fi
device_info=$(hy-smi --showmeminfo vram)
index=$(printf '%s\n' "$device_info" | awk '
  /Total Memory \(MiB\)/ { t[$1]=$NF }
  /Total Used Memory \(MiB\)/ { u[$1]=$NF }
  END { for(i=0;i<64;i++){k="HCU["i"]"; if((k in t)&&(k in u)&&t[k]>=98304&&u[k]<=1024){print i; exit}} }
')
[ -n "$index" ] || { echo "No dedicated idle HCU"; exit 5; }
bus=$(hy-smi --showbus | awk -v gpu="HCU[$index]" '$1==gpu {for(i=1;i<=NF;i++) if($i=="Bus:"){print $(i+1);exit}}')
[ -n "$bus" ] || { echo "Cannot map HCU PCI bus"; exit 6; }
render=
for candidate in /sys/class/drm/renderD*; do
    if [ "$(basename "$(readlink -f "$candidate/device")")" = "$bus" ]; then
        render=/dev/dri/${candidate##*/}
        break
    fi
done
[ -c "$render" ] || { echo "No render device mapped to HCU PCI bus"; exit 6; }
printf 'HCU index %s, render device %s, loopback port %s\n' "$index" "$render" "$port" > host-device.txt
nohup "${runtime[@]}" run --net-host --device /dev/kfd --device "$render" \
    --env HIP_VISIBLE_DEVICES=0 --env HADMC_IMAGE_DIGEST="$digest" \
    --mount "type=bind,src=$run_root,dst=/experiment,options=rbind:rw" \
    "$image" "$name" /bin/sh /experiment/serve_hygon_baseline.sh /experiment "$port" \
    >> serve.log 2>&1 </dev/null &
echo "$!" > serve-client.pid
