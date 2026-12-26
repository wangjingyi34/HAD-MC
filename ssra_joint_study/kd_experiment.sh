#!/bin/bash
set -euo pipefail
d=$1 gpu=$2 port=$3
cd "$d"
runtime=(ctr --address "$d/containerd.sock" --namespace hadmc3)
"${runtime[@]}" run --rm --mount "type=bind,src=$d,dst=/experiment,options=rbind:rw" \
  --mount "type=bind,src=/opt/hyhal,dst=/opt/hyhal,options=rbind:ro" "$(cat image.ready)" ssra-kd-fit /bin/sh -c '
  cd /experiment
  export LD_LIBRARY_PATH=/opt/hyhal/lib:/opt/dtk/.hyhal/lib:/opt/dtk/.hyhal/hydm/lib:/opt/dtk/.hyhal/rocm_smi/lib:$LD_LIBRARY_PATH
  export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
  python3 fit_readout_kd.py checkpoint study/readout-rows.json study/ssra-kd-fit
' >ssra-kd-replay.log 2>&1
bash launch_study_kd.sh "$d" ssra-kd-on-triton "$gpu" "$port" w8a8 readout
bash ssra-measure-new.sh ssra-kd-on-triton "$port"
