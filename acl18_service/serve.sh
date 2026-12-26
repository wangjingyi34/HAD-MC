#!/bin/bash
set -euo pipefail
port=$1 profile=$2 tag=$3
root=/experiment
export PYTHONPATH="$root/acl18:${PYTHONPATH:-}"
export ACL18_PROFILE="$profile" ACL18_RECIPE="$root/acl18/recipe.json" ACL18_ORIGINAL="$root/bf16/checkpoint" ACL18_RUN="$root/acl18/runs/$tag"
if [[ "$tag" = mild-* ]]; then ACL18_RECIPE="$root/acl18/recipe-mild.json"; fi
export VLLM_ROCM_USE_AITER=0 VLLM_ROCM_USE_AITER_MOE=0 VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE=0 VLLM_GDN_DECODE_KERNEL=triton
export HCU_QWEN4_QKV_CONV_FUSION=0 HCU_QWEN4_GDN_FUSED_MULTI_REQUEST=0
export LD_LIBRARY_PATH="/opt/hyhal/lib:/opt/dtk/.hyhal/lib:/opt/dtk/.hyhal/hydm/lib:/opt/dtk/.hyhal/rocm_smi/lib:${LD_LIBRARY_PATH:-}"
export ACL18_DIRECT_PACKED=0 ACL18_RUNTIME_SWITCH=0
if [[ "$tag" = switch-* ]]; then
    export ACL18_RUNTIME_SWITCH=1
    printf 'standard\n' >"$ACL18_RUN/runtime-mode.txt"
fi
if [[ "$tag" = direct-* || "$tag" = mild-direct-* ]]; then export ACL18_DIRECT_PACKED=1; fi
width=128
if [[ "${profile:1:1}" = 1 ]]; then width=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["width"])' "$ACL18_RECIPE"); fi
model="$root/acl18/width-$width"
python3 "$root/acl18/variant.py" "$root/checkpoint" "$model" "$width"
set -- vllm serve "$model" --tokenizer "$model" --served-model-name qwen4-study --host 127.0.0.1 --port "$port" \
    --tokenizer-mode qwen4 --trust-remote-code --language-model-only --tensor-parallel-size 1 \
    --gpu-memory-utilization 0.80 --mamba-ssm-cache-dtype float32 --max-model-len 4096 --max-num-batched-tokens 4096 \
    --max-num-seqs 1 --no-enable-prefix-caching --safetensors-load-strategy eager --compilation-config '{"cudagraph_mode":"NONE"}' \
    --kv-cache-dtype fp8_e4m3 --attention-config.indexer_kv_dtype fp8 --attention-backend FLASH_ATTN \
    --moe-backend triton --worker-extension-cls full_bridge.FullRecipeWorker
python3 - "$@" <<'PY'
import hashlib, json, os, sys
from pathlib import Path
recipe = Path(os.environ['ACL18_RECIPE']).read_bytes()
Path(os.environ['ACL18_RUN'], 'run-record.json').write_text(json.dumps({
    'profile': os.environ['ACL18_PROFILE'], 'bridge_sha256': hashlib.sha256(Path('/experiment/acl18/full_bridge.py').read_bytes()).hexdigest(), 'direct_packed': os.environ['ACL18_DIRECT_PACKED'] == '1', 'runtime_switch': os.environ['ACL18_RUNTIME_SWITCH']=='1', 'recipe_sha256': hashlib.sha256(recipe).hexdigest(),
    'source_models': json.loads(recipe)['source_models'], 'image_digest': os.environ['ACL18_IMAGE_DIGEST'],
    'bus': os.environ['ACL18_BUS'], 'serve_argv': sys.argv[1:],
}, indent=2) + '\n')
PY
exec "$@"
