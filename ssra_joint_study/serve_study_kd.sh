#!/bin/sh
# Inside the pinned vLLM container, for a singleton research run.
set -eu
root=$1
phase=$2
case "$phase" in
  *-triton) moe_backend=triton; export VLLM_ROCM_USE_AITER=0 VLLM_ROCM_USE_AITER_MOE=0 ;;
  *) moe_backend=aiter ;;
esac
case "$phase" in
    ssra-kd-on-triton) export HADMC_ENABLE_READOUT_KD=1 ;;
    ssra-kd-off-triton) export HADMC_ENABLE_READOUT_KD=0 ;;
    *) exit 2 ;;
esac
port=$3
weights=$4
mode=$5
export LD_LIBRARY_PATH="/opt/hyhal/lib:/opt/dtk/.hyhal/lib:/opt/dtk/.hyhal/hydm/lib:/opt/dtk/.hyhal/rocm_smi/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$root:${PYTHONPATH:-}"
export HADMC_GDN_MODE="$mode" HADMC_PHASE_DIR="$root/study/$phase"
case "$weights" in
    w8a8) checkpoint="$root"; export HADMC_W8A8=1 ;;
    bf16) checkpoint="$root/bf16"; export HADMC_W8A8=0 ;;
    *) exit 2 ;;
esac
mkdir -p "$HADMC_PHASE_DIR"
case "$mode:${HADMC_W8A8}" in
    off:0) set -- ;;
    off:1) set -- --worker-extension-cls hcu_vllm_das.qwen4.worker_quant_audit.QuantizationAuditWorker ;;
    *) set -- --worker-extension-cls vllm_readout_kd_bridge.StateWorkerExtension ;;
esac
set -- vllm serve "$checkpoint/checkpoint" --tokenizer "$checkpoint/checkpoint" \
    --served-model-name qwen4-study --host 127.0.0.1 --port "$port" \
    --tokenizer-mode qwen4 --trust-remote-code --language-model-only \
    --tensor-parallel-size 1 --gpu-memory-utilization 0.80 --mamba-ssm-cache-dtype float32 \
    --max-model-len 4096 --max-num-batched-tokens 4096 --max-num-seqs 1 \
    --no-enable-prefix-caching --compilation-config '{"cudagraph_mode":"NONE"}' --safetensors-load-strategy eager \
    --kv-cache-dtype fp8_e4m3 --attention-config.indexer_kv_dtype fp8 \
    --attention-backend FLASH_ATTN --moe-backend "$moe_backend" "$@"
python3 - "$checkpoint" "$@" <<'PY'
import json
import os
from pathlib import Path
import sys
import torch
assert torch.cuda.device_count() == 1
free_bytes, total = torch.cuda.mem_get_info()
assert free_bytes / total > .9, "Expected an otherwise idle physical HCU."
checkpoint = Path(sys.argv[1])
info = json.loads((checkpoint / "checkpoint.ready.json").read_text())
out = Path(os.environ["HADMC_PHASE_DIR"]) / "run-record.json"
out.write_text(json.dumps({
    "model_revision": info["revision"], "checkpoint": info["model"],
    "image_digest": os.environ["HADMC_IMAGE_DIGEST"], "device": torch.cuda.get_device_name(0),
    "physical_bus": os.environ["HADMC_PCI_BUS"], "serve_argv": sys.argv[2:],
    "bridge_mode": os.environ["HADMC_GDN_MODE"],
    "readout_kd": bool(int(os.environ["HADMC_ENABLE_READOUT_KD"])),
}, indent=2) + "\n")
PY
exec "$@"
