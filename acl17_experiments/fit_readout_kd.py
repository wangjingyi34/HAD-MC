"""Distil FP32-state W8A8 readouts into the fixed SSRA student on synthetic streams."""
import argparse
import hashlib
import json
from pathlib import Path

import torch

from export_decay_plan import replay_rows
from qwen4_gdn_replay import errors, load_block, projections, replay


def layout(layer, device, keep=None):
    scale = torch.tensor(layer['value_scales'], device=device)
    order = torch.tensor(layer['value_order'], device=device)[:, None, :]
    rows = torch.tensor(layer['fp16_rows'], device=device)
    mask = torch.zeros(scale.numel(), dtype=torch.bool, device=device)
    mask[rows] = True
    if keep is not None:
        scale = scale.gather(-1, keep)
        full_rank = order.squeeze(1).argsort(-1).gather(-1, keep)
        order = full_rank.argsort(dim=-1, stable=True)[:, None, :]
    return scale, order, order.argsort(-1), mask.reshape(-1, 128)


def pick_value_channels(student, teacher, width):
    # Magnitude of the teacher-feature gradient at a half-open value gate.
    gradient = ((0.5 * student - teacher) * student).abs().mean(dim=(0, 1))
    return gradient.argsort(descending=True, stable=True)[:, :width].sort(-1).values


def gain(student, teacher):
    energy = student.square().sum(dim=(0, 1))
    ridge = 0.1 * energy + 1e-10
    dot = (student * teacher).sum(dim=(0, 1))
    # Identity-centred diagonal feature alignment. Freeze the deployed BF16 gains.
    return ((dot + ridge) / (energy + ridge)).clamp(0.75, 1.25).bfloat16().float()


def project_values(projected, keep):
    q, k, values, decay, beta = projected
    return q, k, values.gather(-1, keep.expand(*values.shape[:2], -1, -1)), decay, beta


def scatter_values(readout, keep, width):
    expanded = keep.expand(*readout.shape[:2], -1, -1)
    return readout.new_zeros(*readout.shape[:-1], width).scatter(-1, expanded, readout)


def hash_tensor(x):
    return hashlib.sha256(x.cpu().numpy().tobytes()).hexdigest()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('row_plan', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    device = torch.device(args.device)
    plan = json.loads(args.row_plan.read_text())
    index = json.loads((args.checkpoint / 'model.safetensors.index.json').read_text())['weight_map']
    config = json.loads((args.checkpoint / 'config.json').read_text())['text_config']
    dims = tuple(config[k] for k in ('linear_num_key_heads', 'linear_num_value_heads', 'linear_key_head_dim'))
    assert dims == (16, 32, 128) and plan['group_size'] == 32
    train_seed = 481203
    test_seed = 381474
    train_rng = torch.Generator().manual_seed(train_seed)
    test_rng = torch.Generator().manual_seed(test_seed)
    fit = torch.randn(1, 512, config['hidden_size'], generator=train_rng)
    heldout = [torch.randn(1, size, config['hidden_size'], generator=test_rng) for size in (384, 768)]
    assert hash_tensor(fit) not in plan['calibration_sha256']
    keys = ('in_proj_qkv.weight', 'in_proj_qkv.weight_scale', 'in_proj_a.weight',
            'in_proj_b.weight', 'conv1d.weight', 'A_log', 'dt_bias')
    prefixes = {key.rsplit('.linear_attn.', 1)[0].split('.')[-1]: key.rsplit('.', 2)[0]
                for key in index if key.endswith('.linear_attn.in_proj_qkv.weight')}
    records, gains = {}, {}
    for number, layer in sorted(plan['layers'].items(), key=lambda item: int(item[0])):
        weights = load_block(args.checkpoint, index, prefixes[number], keys, device)
        fitted = projections(fit.to(device), weights, True, *dims)
        teacher, _ = replay(fitted, ('fp32',) * 32)
        static = layout(layer, device)
        fitted_rows = replay_rows(fitted, static)
        correction = gain(fitted_rows[:, 1:], teacher[:, 1:])
        keep = pick_value_channels(fitted_rows[:, 1:], teacher[:, 1:], 96)
        pruned = layout(layer, device, keep)
        pruned_fit = replay_rows(project_values(fitted, keep), pruned)
        pruned_gain = gain(pruned_fit[:, 1:], teacher[:, 1:].gather(-1, keep.expand(1, teacher.shape[1] - 1, -1, -1)))
        gains[number] = correction.cpu().tolist()
        variants = {}
        for stream in heldout:
            projected = projections(stream.to(device), weights, True, *dims)
            reference, _ = replay(projected, ('fp32',) * 32)
            ssra = replay_rows(projected, static)
            narrow = replay_rows(project_values(projected, keep), pruned)
            expanded = scatter_values(narrow, keep, dims[-1])
            expanded_kd = scatter_values(narrow * pruned_gain, keep, dims[-1])
            outputs = {'ssra': ssra, 'ssra_kd': ssra * correction,
                       'ssra_gsp_proxy': expanded, 'ssra_gsp_proxy_kd': expanded_kd}
            metrics = {name: float(errors(values[:, 1:], reference[:, 1:]).mean())
                       for name, values in outputs.items()}
            if not all(torch.isfinite(torch.tensor(list(metrics.values())))):
                raise ValueError(f'Non-finite error in layer {number}')
            variants[str(stream.shape[1])] = metrics
        records[number] = {'value_indices_for_96_channel_proxy': keep.cpu().tolist(), 'nmse': variants}
        print('completed layer', number, flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    data = {'model_revision': plan['model_revision'], 'row_plan_sha256': hashlib.sha256(args.row_plan.read_bytes()).hexdigest(),
            'fit_seed': train_seed, 'fit_sha256': hash_tensor(fit), 'heldout_seed': test_seed,
            'heldout_sha256': [hash_tensor(x) for x in heldout], 'layers': records}
    (args.out / 'ablation.json').write_text(json.dumps(data, separators=(',', ':')) + '\n')
    (args.out / 'readout-kd-gains.json').write_text(json.dumps({
        'model_revision': plan['model_revision'], 'row_plan_sha256': data['row_plan_sha256'],
        'fit_sha256': data['fit_sha256'], 'gains': gains,
    }, separators=(',', ':')) + '\n')


if __name__ == '__main__':
    main()
