#!/bin/bash
set -euo pipefail
root=$1 gpu=$2 port=$3 profile=$4 tag=$5
[[ "$profile" =~ ^[01]{4}$ && "$tag" =~ ^[A-Za-z0-9-]+$ ]]
run="$root/acl18/runs/$tag"
[[ ! -e "$run" && -s "$root/acl18/recipe.json" ]]
used=$(hy-smi --showmeminfo vram | awk -v g="HCU[$gpu]" '$1==g && /Total Used Memory/ {print $NF}')
[[ -n "$used" && "$used" -le 1024 ]]
bus=$(hy-smi --showbus | awk -v g="HCU[$gpu]" '$1==g {for(i=1;i<=NF;i++) if($i=="Bus:"){print $(i+1)}}')
[[ -n "$bus" ]]
image=$(cat "$root/image.ready")
mkdir -p "$run"
nohup ctr --address "$root/containerd.sock" --namespace hadmc3 run --net-host \
    --device /dev/kfd --device /dev/mkfd --device /dev/dri \
    --mount type=bind,src=/opt/hyhal,dst=/opt/hyhal,options=rbind:ro \
    --mount "type=bind,src=$root,dst=/experiment,options=rbind:rw" \
    --env "HIP_VISIBLE_DEVICES=$gpu" --env "ACL18_BUS=$bus" --env "ACL18_IMAGE_DIGEST=${image##*@}" \
    "$image" "acl18-$tag" /bin/bash /experiment/acl18/serve.sh "$port" "$profile" "$tag" \
    >"$run/serve.log" 2>&1 </dev/null &
echo "$!" >"$run/serve.pid"
