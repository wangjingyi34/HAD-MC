#!/bin/bash
set -euo pipefail
root=$1 gpu=$2 shard=$3
cd "$root"
used=$(hy-smi --showmeminfo vram | awk -v g="HCU[$gpu]" '$1==g && /Total Used Memory/ {print $NF}')
test -n "$used" && test "$used" -le 1024
image=$(cat image.ready)
ctr --address "$root/containerd.sock" --namespace hadmc3 run --rm \
    --device /dev/kfd --device /dev/mkfd --device /dev/dri \
    --mount type=bind,src=/opt/hyhal,dst=/opt/hyhal,options=rbind:ro \
    --mount "type=bind,src=$root,dst=/experiment,options=rbind:rw" \
    --env "HIP_VISIBLE_DEVICES=$gpu" --env "ACL17_SHARD=$shard" \
    "$image" "acl17-grid-$shard" /bin/bash -c 'cd /experiment/acl17; export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 LD_LIBRARY_PATH=/opt/hyhal/lib:/opt/dtk/.hyhal/lib:/opt/dtk/.hyhal/hydm/lib:/opt/dtk/.hyhal/rocm_smi/lib:${LD_LIBRARY_PATH:-}; exec python joint_grid.py /experiment/bf16/checkpoint /experiment/checkpoint "grid-$ACL17_SHARD.jsonl" --shard "$ACL17_SHARD"'
