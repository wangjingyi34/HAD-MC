#!/bin/bash
set -euo pipefail
root=$1 gpu=$2
retain=${3:-96} group=${4:-32} output=${5:-recipe.json}
ctr --address "$root/containerd.sock" --namespace hadmc3 run --rm \
    --device /dev/kfd --device /dev/mkfd --device /dev/dri \
    --mount type=bind,src=/opt/hyhal,dst=/opt/hyhal,options=rbind:ro \
    --mount "type=bind,src=$root,dst=/experiment,options=rbind:rw" \
    --env "HIP_VISIBLE_DEVICES=$gpu" --env "ACL18_WIDTH=$retain" --env "ACL18_GROUP=$group" --env "ACL18_PLAN_OUT=$output" "$(cat "$root/image.ready")" acl18-fit /bin/bash -c \
    'cd /experiment/acl18; export OMP_NUM_THREADS=2 LD_LIBRARY_PATH=/opt/hyhal/lib:/opt/dtk/.hyhal/lib:/opt/dtk/.hyhal/hydm/lib:/opt/dtk/.hyhal/rocm_smi/lib:${LD_LIBRARY_PATH:-}; exec python calibrate.py /experiment/checkpoint /experiment/bf16/checkpoint "$ACL18_PLAN_OUT" --retain "$ACL18_WIDTH" --group "$ACL18_GROUP"'
