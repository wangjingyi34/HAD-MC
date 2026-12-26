#!/bin/bash
set -euo pipefail
root=$1
trial=$root/acl17
cd "$root"
image=$(cat image.ready)
ctr --address "$root/containerd.sock" --namespace hadmc3 run --rm \
    --device /dev/kfd --device /dev/mkfd --device /dev/dri \
    --mount type=bind,src=/opt/hyhal,dst=/opt/hyhal,options=rbind:ro \
    --mount "type=bind,src=$root,dst=/experiment,options=rbind:rw" \
    --env "HIP_VISIBLE_DEVICES=$2" \
    "$image" acl17-plan /bin/bash -c 'cd /experiment/acl17; export LD_LIBRARY_PATH=/opt/hyhal/lib:/opt/dtk/.hyhal/lib:/opt/dtk/.hyhal/hydm/lib:/opt/dtk/.hyhal/rocm_smi/lib:${LD_LIBRARY_PATH:-}; exec python export_decay_plan.py /experiment/bf16/checkpoint /experiment/checkpoint /experiment/qwen4-gdn-replay.json unused.json --device cuda --row-rule layer_transport --freeze-codec /experiment/study/readout-rows.json --readout-plan transport-frozen-rows.json'
