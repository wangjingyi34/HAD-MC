"""Evaluate decay-weighted row allocation on the trained Qwen4 block replay.

This follows DAMP's grouped INT8 row risk in arXiv:2608.27513, equations
14-16. The synthetic trajectory, scaling candidate grid, and byte budget
belong to this replay, while all updates use the same PyTorch recurrence.
"""
import argparse
import hashlib
import json
from pathlib import Path

import torch

from qwen4_gdn_replay import errors, load_block, projections, replay

ANCHORS = (255, 511, 767)
HORIZON = 256
SCALE_EXPONENTS = (0.0, 0.5, 1.0)
GROUP = 32


def round_int8(value):
    grouped = value.reshape(*value.shape[:-1], value.shape[-1] // GROUP, GROUP)
    scale = grouped.abs().amax(dim=-1, keepdim=True) / 127
    scale = torch.where(scale > 0, scale, 1.0)
    return ((grouped / scale).round().clamp(-127, 127) * scale).reshape(value.shape)


def update(state, key, value, decay, beta):
    state = state * decay[..., None, None]
    innovation = (value - torch.einsum("bhk,bhkv->bhv", key, state)) * beta[..., None]
    return state + key[..., None] * innovation[..., None, :]


def anchor_states(projected):
    q, k, v, decay, beta = projected
    state = v.new_zeros((v.shape[0], v.shape[2], k.shape[-1], v.shape[-1]))
    states = []
    retention = []
    readout_weight = []
    transported_weight = []
    for i in range(v.shape[1]):
        state = update(state, k[:, i], v[:, i], decay[:, i], beta[:, i])
        if i in ANCHORS:
            states.append(state)
            squared = decay[:, i + 1:i + 1 + HORIZON].square()
            future = squared.cumprod(dim=1)
            retention.append(1 + future.sum(dim=1))
            readout_weight.append(
                q[:, i].square() + (q[:, i + 1:i + 1 + HORIZON].square() * future[..., None]).sum(dim=1)
            )
            next_q, next_k = q[:, i + 1], k[:, i + 1]
            readout = next_q - beta[:, i + 1, :, None] * next_k * (next_k * next_q).sum(-1, keepdim=True)
            transported_weight.append((readout * decay[:, i + 1, :, None]).square())
    return (torch.stack(states), torch.stack(retention)[..., None], torch.stack(readout_weight),
            torch.stack(transported_weight))


def recover_int8(state, scales, order, inverse):
    sorted_scaled = (state / scales[:, None, :]).gather(-1, order.expand_as(state))
    return round_int8(sorted_scaled).gather(-1, inverse.expand_as(state)) * scales[:, None, :]


def calibrate_fit(fit, tune, kept_rows, frozen=None):
    fit_states, fit_retention, readout_weight, transported_weight = anchor_states(fit)
    tune_states, tune_retention, _, _ = anchor_states(tune)
    rms = fit_states.square().mean(dim=(0, 1, 3)).sqrt().clamp_min(1e-8)
    rms /= rms.mean(dim=-1, keepdim=True)
    heads, width = fit_states.shape[-3:-1]
    candidate_errors = []
    candidates = []
    for exponent in SCALE_EXPONENTS:
        scales = rms.pow(exponent)
        order = (rms / scales).argsort(dim=-1, stable=True)[:, None, :]
        inverse = order.argsort(dim=-1)
        fit_int8 = recover_int8(fit_states, scales, order, inverse)
        fit_risk = ((fit_int8 - fit_states).square().sum(dim=-1) * fit_retention).mean(dim=(0, 1))
        selected = fit_risk.argsort(dim=-1, descending=True, stable=True)[:, :kept_rows]
        mask = torch.zeros(heads, width, dtype=torch.bool, device=fit_states.device)
        mask.scatter_(1, selected, True)
        tune_int8 = recover_int8(tune_states, scales, order, inverse)
        tune_fp16 = (tune_states / scales[:, None, :]).half().float() * scales[:, None, :]
        tune_mixed = torch.where(mask[..., None], tune_fp16, tune_int8)
        risk = ((tune_mixed - tune_states).square().sum(dim=-1) * tune_retention).mean(dim=(0, 1)).sum(dim=-1)
        candidates.append((scales, order, inverse, mask))
        candidate_errors.append(risk)
    head_idx = torch.arange(heads, device=fit_states.device)
    best = torch.stack(candidate_errors).argmin(dim=0)
    per_head = tuple(torch.stack(tensors)[best, head_idx] for tensors in zip(*candidates, strict=True))
    scales, order, inverse, _ = per_head
    if frozen is not None:
        scales = torch.tensor(frozen['value_scales'], device=fit_states.device, dtype=fit_states.dtype)
        order = torch.tensor(frozen['value_order'], device=fit_states.device)[:, None, :]
        inverse = order.argsort(dim=-1)
    int8_state = recover_int8(fit_states, scales, order, inverse)
    fp16_state = (fit_states / scales[:, None, :]).half().float() * scales[:, None, :]
    error_reduction = (
        (int8_state - fit_states).square() - (fp16_state - fit_states).square()
    ).sum(dim=-1)
    decay_score = (error_reduction * fit_retention).mean(dim=(0, 1))
    readout_score = (error_reduction * readout_weight).mean(dim=(0, 1))
    transported_score = (error_reduction * transported_weight).mean(dim=(0, 1))
    allocations = {"decay_grouped": per_head}
    for mode, score in (("layer_decay", decay_score), ("layer_readout", readout_score),
                        ("layer_transport", transported_score)):
        selected = score.flatten().argsort(descending=True, stable=True)[:kept_rows * heads]
        mask = torch.zeros(heads * width, dtype=torch.bool, device=fit_states.device)
        mask[selected] = True
        allocations[mode] = scales, order, inverse, mask.reshape(heads, width)
    return allocations


def replay_rows(projected, precision):
    scales, order, inverse, mask = precision
    q, k, v, decay, beta = projected
    state = v.new_zeros((v.shape[0], v.shape[2], k.shape[-1], v.shape[-1]))
    values = []
    for i in range(v.shape[1]):
        state = update(state, k[:, i], v[:, i], decay[:, i], beta[:, i])
        values.append(torch.einsum("bhk,bhkv->bhv", q[:, i], state))
        scaled_fp16 = (state / scales[:, None, :]).half().float() * scales[:, None, :]
        state = torch.where(mask[..., None], scaled_fp16, recover_int8(state, scales, order, inverse))
    return torch.stack(values, dim=1)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("original", type=Path)
    parser.add_argument("w8a8", type=Path)
    parser.add_argument("reference", type=Path, help="Existing six-configuration replay JSON.")
    parser.add_argument("out", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--readout-ablation", action="store_true")
    parser.add_argument("--readout-plan", type=Path,
                        help="Write the calibrated readout policy instead of scoring the held-out streams.")
    parser.add_argument("--row-rule", choices=("layer_decay", "layer_readout", "layer_transport"),
                        default="layer_decay")
    parser.add_argument("--freeze-codec", type=Path)
    args = parser.parse_args()
    frozen_codec = json.loads(args.freeze_codec.read_text()) if args.freeze_codec else None
    device = torch.device(args.device)
    torch.backends.cuda.matmul.allow_tf32 = False
    recorded = json.loads(args.reference.read_text())
    dirs = (args.original, args.w8a8)
    indexes = [json.loads((root / "model.safetensors.index.json").read_text())["weight_map"] for root in dirs]
    text = json.loads((args.original / "config.json").read_text())["text_config"]
    cfg = (text["linear_num_key_heads"], text["linear_num_value_heads"], text["linear_key_head_dim"])
    width, heads = cfg[-1], cfg[1]
    if text["linear_value_head_dim"] != width or width % GROUP:
        raise ValueError("Unexpected head dimensions")
    group_payload = width + 4 * (width // GROUP)
    mixed_payload = (2 * width + width + 4) * width * heads // 2
    kept_rows = (mixed_payload // heads - width * group_payload) // (2 * width - group_payload)
    row_payload = heads * (kept_rows * 2 * width + (width - kept_rows) * group_payload)
    seed = torch.Generator(device="cpu").manual_seed(recorded["seed"])
    hidden_size = text["hidden_size"]
    original_inputs = [torch.randn(1, n, hidden_size, generator=seed) for n in (48, 96, 192)]
    hashes = [hashlib.sha256(x.numpy().tobytes()).hexdigest() for x in original_inputs]
    if hashes != recorded["input_sha256"]:
        raise ValueError("Replay input identity mismatch.")
    fit_generator = torch.Generator(device="cpu").manual_seed(20261215)
    fitting, tuning = [torch.randn(1, 1024, hidden_size, generator=fit_generator).to(device) for _ in range(2)]
    if args.readout_ablation:
        test_generator = torch.Generator(device="cpu").manual_seed(381474)
        holdouts = [torch.randn(1, n, hidden_size, generator=test_generator) for n in (384, 768)]
    else:
        holdouts = original_inputs[1:]
    test_hashes = [hashlib.sha256(x.numpy().tobytes()).hexdigest() for x in holdouts]
    keys = ("in_proj_qkv.weight", "in_proj_a.weight", "in_proj_b.weight",
            "conv1d.weight", "A_log", "dt_bias")
    layers = []
    plans = {}
    for original in recorded["layers"]:
        name = original["layer"]
        w8a8 = load_block(dirs[1], indexes[1], name, keys + ("in_proj_qkv.weight_scale",), device)
        index = name.split(".")[-2]
        frozen = None if frozen_codec is None else frozen_codec["layers"][index]
        learned = calibrate_fit(projections(fitting, w8a8, True, *cfg),
                                projections(tuning, w8a8, True, *cfg), kept_rows, frozen)
        if args.readout_plan:
            scales, order, _, mask = learned[args.row_rule]
            plans[index] = {
                "value_scales": scales.tolist(),
                "value_order": order.squeeze(-2).tolist(),
                "fp16_rows": mask.flatten().nonzero().flatten().tolist(),
            }
            print(f"calibrated {name} ({len(plans)}/{recorded['expected_layers']})", flush=True)
            continue
        bf16 = load_block(dirs[0], indexes[0], name, keys, device)
        layer = {"layer": name, "holdout": {}}
        for holdout in holdouts:
            x = holdout.to(device)
            teacher, _ = replay(projections(x, bf16, False, *cfg), ("fp32",) * heads)
            projected = projections(x, w8a8, True, *cfg)
            variants = learned if args.readout_ablation else {"decay_grouped": learned["decay_grouped"]}
            scores = {}
            for mode, plan in variants.items():
                error = errors(replay_rows(projected, plan), teacher)
                if not error.isfinite().all().item():
                    raise ValueError(f"Nonfinite block output at {name}.")
                scores[mode] = {
                    "mean_head_worst_quarter_nmse": error.mean().item(),
                    "max_head_worst_quarter_nmse": error.max().item(),
                    "state_payload_bytes": row_payload,
                }
            if args.readout_ablation:
                kept = set(original["adaptive_fp16_heads"])
                layout = tuple("fp16" if h in kept else "int8" for h in range(heads))
                value, bytes_used = replay(projected, layout)
                score = errors(value, teacher)
                scores["adaptive_head"] = {
                    "mean_head_worst_quarter_nmse": score.mean().item(),
                    "max_head_worst_quarter_nmse": score.max().item(),
                    "state_payload_bytes": bytes_used,
                }
            layer["holdout"][str(x.shape[1])] = scores if args.readout_ablation else scores["decay_grouped"]
        layers.append(layer)
        print(f"verified {name} ({len(layers)}/{recorded['expected_layers']})", flush=True)
        args.out.write_text(json.dumps({
            "scope": "DAMP-style decay risk at matched payload, synthetic trained block replay",
            "checkpoints": recorded["checkpoints"],
            "input_sha256": hashes,
            "holdout_sha256": test_hashes,
            "anchors": ANCHORS,
            "decay_horizon": HORIZON,
            "scale_exponents": SCALE_EXPONENTS,
            "protected_rows_per_head": kept_rows,
            "layers": layers,
        }, indent=2) + "\n")
    if args.readout_plan:
        args.readout_plan.write_text(json.dumps({
            "scope": "layer-wide state allocation using the selected diagonal score",
            "ranking": args.row_rule,
            "frozen_codec_sha256": hashlib.sha256(args.freeze_codec.read_bytes()).hexdigest() if args.freeze_codec else None,
            "model_revision": recorded["checkpoints"][1]["revision"],
            "group_size": GROUP,
            "calibration_sha256": [
                hashlib.sha256(x.cpu().numpy().tobytes()).hexdigest() for x in (fitting, tuning)
            ],
            "layers": plans,
        }, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
