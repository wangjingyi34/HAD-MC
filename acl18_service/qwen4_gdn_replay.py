"""Replay all trained Qwen4 GDN blocks on fixed synthetic hidden-state streams.

This isolates the recurrent operation. It does not evaluate the full Qwen4
language model, downstream tasks, or serving throughput.
"""
import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path

from safetensors import safe_open
import torch
import torch.nn.functional as F

from torch_gdn import RecurrentStateCache


def load_block(directory, weight_map, prefix, keys, device):
    with ExitStack() as stack:
        files = {}
        tensors = {}
        for key in keys:
            name = prefix + "." + key
            shard = weight_map[name]
            if shard not in files:
                files[shard] = stack.enter_context(safe_open(directory / shard, framework="pt"))
            tensors[key] = files[shard].get_tensor(name).to(device)
    return tensors


def projections(x, tensors, quantized, key_heads, value_heads, width):
    qkv_weight = tensors["in_proj_qkv.weight"].float()
    if quantized:
        # Reproduce the stored per-channel weight scaling and per-token
        # activation quantization. GEMM itself runs in FP32 in this replay.
        scales = x.abs().amax(dim=-1, keepdim=True) / 127
        scales = torch.where(scales > 0, scales, 1.0)
        x_int8_dequant = (x / scales).round().clamp(-127, 127) * scales
        qkv = F.linear(x_int8_dequant, qkv_weight * tensors["in_proj_qkv.weight_scale"])
    else:
        qkv = F.linear(x, qkv_weight)
    conv = tensors["conv1d.weight"].float()[:, 0]
    span = conv.shape[-1]
    padded = F.pad(qkv, (0, 0, span - 1, 0))
    mixed = torch.zeros_like(qkv)
    for offset in range(span):
        mixed.add_(padded[:, offset:offset + x.shape[1], :] * conv[:, offset])
    qkv = F.silu(mixed)
    q, k, v = qkv.split((key_heads * width, key_heads * width, value_heads * width), dim=-1)
    query_key = [F.normalize(z.reshape(x.shape[:2] + (key_heads, width)), dim=-1)
                 .repeat_interleave(value_heads // key_heads, dim=-2) for z in (q, k)]
    q, k = query_key
    q = q * width ** -0.5
    v = v.reshape(x.shape[:2] + (value_heads, width))
    a = F.linear(x, tensors["in_proj_a.weight"].float())
    b = F.linear(x, tensors["in_proj_b.weight"].float())
    decay = torch.exp(-torch.exp(tensors["A_log"].float()) *
                      F.softplus(a + tensors["dt_bias"].float()))
    return q, k, v, decay, b.sigmoid()


def replay(projected, layout):
    q, k, v, decay, beta = projected
    cache = RecurrentStateCache(batch=q.shape[0], key_width=q.shape[-1],
                                value_width=v.shape[-1], precisions=layout, device=q.device)
    values = [cache.step(q[:, t], k[:, t], v[:, t], decay[:, t], beta[:, t])
              for t in range(q.shape[1])]
    return torch.stack(values, dim=1), cache.storage_bytes


def errors(prediction, reference):
    segments = []
    for observed, target in zip(prediction.chunk(4, dim=1), reference.chunk(4, dim=1), strict=True):
        numerator = (observed - target).square().sum(dim=(0, 1, 3))
        denominator = target.square().sum(dim=(0, 1, 3)).clamp_min(1e-12)
        segments.append(numerator / denominator)
    return torch.stack(segments).amax(dim=0)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("original", type=Path)
    parser.add_argument("w8a8", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    device = torch.device(args.device)
    torch.backends.cuda.matmul.allow_tf32 = False

    dirs = (args.original, args.w8a8)
    indices = [json.loads((root / "model.safetensors.index.json").read_text()) for root in dirs]
    metadata = [json.loads((root.parent / "checkpoint.ready.json").read_text()) for root in dirs]
    maps = [index["weight_map"] for index in indices]
    prefix_group = sorted({n.rsplit(".linear_attn.", 1)[0] + ".linear_attn"
                           for n in maps[0] if n.endswith(".linear_attn.in_proj_qkv.weight")},
                          key=lambda key: int(key.split(".")[-2]))
    if len(prefix_group) != 30:
        raise ValueError("Expected all 30 trained recurrent blocks.")
    text = json.loads((args.original / "config.json").read_text())["text_config"]
    kh, vh = text["linear_num_key_heads"], text["linear_num_value_heads"]
    width = text["linear_key_head_dim"]
    if text["linear_value_head_dim"] != width or vh % kh:
        raise ValueError("Unsupported head layout.")
    generator = torch.Generator(device="cpu").manual_seed(2634)
    inputs = [torch.randn(1, length, text["hidden_size"], generator=generator)
              for length in (48, 96, 192)]
    inputs = [x.to(device) for x in inputs]
    full, compressed = ("fp32",) * vh, ("int8",) * vh
    fixed = ("fp16",) * (vh // 2) + ("int8",) * (vh // 2)
    keys = ("in_proj_qkv.weight", "in_proj_a.weight", "in_proj_b.weight",
            "conv1d.weight", "A_log", "dt_bias")
    output = []
    for prefix in prefix_group:
        native = load_block(dirs[0], maps[0], prefix, keys, device)
        int8 = load_block(dirs[1], maps[1], prefix, keys + ("in_proj_qkv.weight_scale",), device)
        original_cal = projections(inputs[0], native, False, kh, vh, width)
        quantized_cal = projections(inputs[0], int8, True, kh, vh, width)
        teacher, _ = replay(original_cal, full)
        candidate, _ = replay(quantized_cal, compressed)
        head_cost = errors(candidate, teacher)
        preserved = set(torch.argsort(head_cost, descending=True, stable=True)[:vh // 2].tolist())
        adaptive = tuple("fp16" if h in preserved else "int8" for h in range(vh))
        variants = {
            "original": (0, full), "weights_only": (1, full), "state_only": (0, compressed),
            "both_int8": (1, compressed), "fixed_mixed": (1, fixed), "adaptive_mixed": (1, adaptive),
        }
        block = {"layer": prefix, "adaptive_fp16_heads": sorted(preserved), "holdout": {}}
        for x in inputs[1:]:
            projected = (projections(x, native, False, kh, vh, width),
                         projections(x, int8, True, kh, vh, width))
            reference, _ = replay(projected[0], full)
            window = {}
            for name, (weight, layout) in variants.items():
                value, storage = replay(projected[weight], layout)
                score = errors(value, reference)
                if not score.isfinite().all().item():
                    raise ValueError(f"Nonfinite recurrence in {prefix} / {name}")
                window[name] = {"mean_head_worst_quarter_nmse": score.mean().item(),
                                "max_head_worst_quarter_nmse": score.max().item(),
                                "state_payload_bytes": storage}
            block["holdout"][str(x.shape[1])] = window
        output.append(block)
        print(f"verified {prefix} ({len(output)}/{len(prefix_group)})", flush=True)
        args.out.write_text(json.dumps({
            "scope": "trained GDN block replay, synthetic hidden states; no language accuracy or serving claim",
            "device": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
            "torch": str(torch.__version__), "seed": 2634, "checkpoints": metadata,
            "input_sha256": [hashlib.sha256(x.cpu().numpy().tobytes()).hexdigest() for x in inputs],
            "calibration_tokens": 48, "heldout_tokens": [96, 192],
            "expected_layers": len(prefix_group), "layers": output,
        }, indent=2) + "\n")


if __name__ == "__main__":
    main()
