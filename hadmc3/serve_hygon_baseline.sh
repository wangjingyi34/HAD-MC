#!/bin/sh
# Run inside a Qwen4/SlimQuant-compatible HCU environment.
set -eu
export LD_LIBRARY_PATH="/opt/dtk/.hyhal/lib:/opt/dtk/.hyhal/rocm_smi/lib:${LD_LIBRARY_PATH:-}"
root=${1:?Usage: serve_hygon_baseline.sh STAGED_SNAPSHOT_DIRECTORY [PORT]}
port=${2:-18084}
case "$port" in ''|*[!0-9]*) exit 2;; esac
: "${HIP_VISIBLE_DEVICES:?Assign an idle HCU before launching.}"
: "${HADMC_IMAGE_DIGEST:?Provide the actual immutable runtime image digest.}"
case "$HADMC_IMAGE_DIGEST" in sha256:*) ;; *) exit 2 ;; esac
python3 - "$root" "$port" <<'PY'
import importlib
import json
import os
from pathlib import Path
import socket
import sys
import torch

root = Path(sys.argv[1]).resolve()
manifest = json.loads((root / "checkpoint.ready.json").read_text())
assert manifest["model"] == "hygon/Qwen4-35B-A3B-channel-w8a8-slimquant"
importlib.import_module("hcu_vllm_das.qwen4.worker_quant_audit")
if torch.cuda.device_count() != 1:
    raise SystemExit("Expose exactly one dedicated HCU for this TP1 recipe.")
free, total = torch.cuda.mem_get_info()
if free / total < 0.85 or free < 80 * (1024 ** 3):
    raise SystemExit("Insufficient free VRAM for the pinned baseline recipe.")
with socket.socket() as probe:
    probe.bind(("127.0.0.1", int(sys.argv[2])))
PY
state_dtype=${HADMC_STATE_DTYPE:-float32}
case "$state_dtype" in float32|bfloat16) ;; *) exit 2 ;; esac
if python3 "$root/check_torch_gdn.py" --device cuda > "$root/gdn-hcu-test.log" 2>&1; then
    printf 'pass\n' > "$root/gdn-hcu-test.status"
else
    printf 'failed\n' > "$root/gdn-hcu-test.status"
fi
set -- vllm serve "$root/checkpoint" --tokenizer "$root/checkpoint" \
  --served-model-name qwen4-hygon-w8a8 --host 127.0.0.1 --port "$port" \
  --tokenizer-mode qwen4 --trust-remote-code \
  --worker-extension-cls hcu_vllm_das.qwen4.worker_quant_audit.QuantizationAuditWorker \
  --tensor-parallel-size 1 --gpu-memory-utilization 0.80 --mamba-ssm-cache-dtype "$state_dtype" \
  --language-model-only --max-model-len 4096 --max-num-batched-tokens 4096 \
  --max-num-seqs 4 --no-enable-prefix-caching --safetensors-load-strategy eager \
  --kv-cache-dtype fp8_e4m3 --attention-config.indexer_kv_dtype fp8 \
  --attention-backend FLASH_ATTN --moe-backend aiter
python3 - "$root" "$@" <<'PY'
import json
import os
from pathlib import Path
import sys
import torch

root = Path(sys.argv[1])
manifest = json.loads((root / "checkpoint.ready.json").read_text())
with (root / "vendor-run-record.json").open("w") as out:
    json.dump({
        "model_revision": manifest["revision"], "checkpoint": manifest["model"],
        "image_digest": os.environ["HADMC_IMAGE_DIGEST"], "device": torch.cuda.get_device_name(0),
        "serve_argv": sys.argv[2:], "kind": "vendor W8A8 serving baseline",
    }, out, indent=2)
PY
exec "$@"
