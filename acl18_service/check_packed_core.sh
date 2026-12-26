#!/bin/bash
set -euo pipefail
root=$1 gpu=$2
recipe=${3:-recipe.json}
ctr --address "$root/containerd.sock" --namespace hadmc3 run --rm \
    --device /dev/kfd --device /dev/mkfd --device /dev/dri \
    --mount type=bind,src=/opt/hyhal,dst=/opt/hyhal,options=rbind:ro \
    --mount "type=bind,src=$root,dst=/experiment,options=rbind:rw" \
    --env "HIP_VISIBLE_DEVICES=$gpu" --env "ACL18_UNIT_RECIPE=$recipe" "$(cat "$root/image.ready")" acl18-unit /bin/bash -c \
    'cd /experiment/acl18; export LD_LIBRARY_PATH=/opt/hyhal/lib:/opt/dtk/.hyhal/lib:/opt/dtk/.hyhal/hydm/lib:/opt/dtk/.hyhal/rocm_smi/lib:${LD_LIBRARY_PATH:-}; exec python check_packed_core.py "$ACL18_UNIT_RECIPE" "unit-$ACL18_UNIT_RECIPE"'
