"""Verify the fused codec against the unfused PyTorch state update."""
import argparse
import json
from pathlib import Path
from statistics import median

import torch
import torch.nn.functional as F
import triton

from readout_state import ReadoutLayout
from readout_triton import update


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("plan", type=Path)
    parser.add_argument("result", type=Path)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    device = torch.device("cuda")
    n_heads, n_keys, n_values, group_size = 32, 128, 128, plan["group_size"]
    gpu_generator = torch.Generator(device=device).manual_seed(381474)
    random = lambda *shape: torch.randn(shape, generator=gpu_generator, device=device)
    fp32 = 0.05 * random(n_heads, n_values, n_keys)
    layout = ReadoutLayout(plan["layers"]["0"], fp32, group_size)
    packed = layout.encode(fp32)
    high_map = torch.full((n_heads * n_keys,), -1, device=device, dtype=torch.int32)
    low_map = torch.full_like(high_map, -1)
    high_map[layout.high_rows] = torch.arange(len(layout.high_rows), device=device, dtype=torch.int32)
    low_map[layout.low_rows] = torch.arange(len(layout.low_rows), device=device, dtype=torch.int32)
    order = layout.order[:, 0, :].contiguous().int()
    scales = layout.scales[:, 0, :].contiguous()
    state = torch.empty_like(fp32)
    result = torch.empty((n_heads, n_values), device=device)
    eager_cache = layout.encode(fp32)
    steps = []
    timing_args = None
    for _ in range(32):
        query = F.normalize(random(n_heads, n_keys), dim=-1) * n_keys**-0.5
        key = F.normalize(random(n_heads, n_keys), dim=-1)
        value = random(n_heads, n_values)
        decay = 0.85 + 0.15 * random(n_heads).sigmoid()
        beta = random(n_heads).sigmoid()
        layout.restore(eager_cache, state)
        tensor_state = state.transpose(-1, -2) * decay[:, None, None]
        innovation = (value - torch.einsum("hk,hkv->hv", key, tensor_state)) * beta[:, None]
        tensor_state = tensor_state + key[..., None] * innovation[:, None, :]
        expected = torch.einsum("hk,hkv->hv", query, tensor_state)
        eager_cache = layout.encode(tensor_state.transpose(-1, -2))
        timing_args = (query, key, value, decay, beta, packed, high_map, low_map, order, scales, result)
        update(*timing_args)
        nmse = (result - expected).square().sum() / expected.square().sum().clamp_min(1e-12)
        steps.append(nmse.item())
    if max(steps) > 1e-4 or steps[0] > 1e-8:
        raise ValueError(f"Fused and unfused recurrences disagree: first {steps[0]:.6g}, max {max(steps):.6g}")
    from vllm.third_party.flash_linear_attention.ops import fused_recurrent_gated_delta_rule_packed_decode

    mixed_qkv = torch.cat((query.flatten(), key.flatten(), value.flatten())).view(1, -1)
    native_state = torch.stack((torch.zeros_like(fp32), fp32))
    a = torch.expm1(-decay.log()).log()[None, :]
    b = beta.logit()[None, :]
    a_log = torch.zeros_like(decay)
    dt_bias = torch.zeros_like(decay)
    native_output = torch.empty((1, 1, n_heads, n_values), device=device)
    indices = torch.ones(1, dtype=torch.long, device=device)

    def run_native():
        fused_recurrent_gated_delta_rule_packed_decode(
            mixed_qkv=mixed_qkv, a=a, b=b, A_log=a_log, dt_bias=dt_bias,
            scale=1.0, initial_state=native_state, out=native_output,
            ssm_state_indices=indices, use_qk_l2norm_in_kernel=False,
        )

    native_before = fp32.transpose(-1, -2) * decay[:, None, None]
    native_delta = (value - torch.einsum("hk,hkv->hv", key, native_before)) * beta[:, None]
    native_reference = torch.einsum("hk,hkv->hv", query, native_before + key[..., None] * native_delta[:, None, :])
    run_native()
    native_nmse = (
        (native_output[0, 0] - native_reference).square().sum()
        / native_reference.square().sum().clamp_min(1e-12)
    ).item()
    if native_nmse > 1e-8:
        raise ValueError(f"Native kernel does not match the reference update: NMSE {native_nmse:.6g}")
    methods = {
        "2": lambda: update(*timing_args, warps=2),
        "4": lambda: update(*timing_args, warps=4),
        "8": lambda: update(*timing_args, warps=8),
        "native": run_native,
    }
    for method in methods.values():
        method()
    repetitions = {name: [] for name in methods}
    schedule = list(methods)
    for repetition in range(8):
        order = schedule[repetition % len(schedule):] + schedule[:repetition % len(schedule)]
        for name in order:
            repetitions[name].append(triton.testing.do_bench(methods[name], warmup=15, rep=40))
    timings = {name: median(samples) for name, samples in repetitions.items()}
    native_ms = timings.pop("native")
    args.result.write_text(json.dumps({
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "triton": triton.__version__,
        "scope": "fused packed recurrent kernel, singleton synthetic inputs",
        "steps": len(steps),
        "seed": 381474,
        "max_output_nmse": max(steps),
        "first_output_nmse": steps[0],
        "payload_bytes": packed.nbytes(),
        "fused_latency_ms": timings["4"],
        "fused_latency_by_warp_count_ms": timings,
        "native_fp32_latency_ms": native_ms,
        "latency_repetitions_ms": repetitions,
        "native_reference_nmse": native_nmse,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
