#!/bin/sh
set -eu
workdir=/data/nvme/hadmc3-qwen4-20261215
cd "$workdir"
[ ! -f checkpoint.ready.json ] || exit 0
if [ -s download.pid ] && kill -0 "$(cat download.pid)" 2>/dev/null; then
  exit 0
fi
nohup python3 stage_vendor_checkpoint.py >> download.log 2>&1 </dev/null &
echo "$!" > download.pid
