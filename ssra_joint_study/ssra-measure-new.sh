#!/bin/bash
set -euo pipefail
root=$(cd "$(dirname "$0")" && pwd)
phase=$1
port=$2
for split in dev test; do
  bash "$root/measure_phase.sh" "$root" "$phase" "$port" "$root/ssra-$split.jsonl" "$split"
done
