"""Fit the feasible full-model GDN projection, width, row and readout profiles."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics

import torch

import export_decay_plan as row_codec
from export_decay_plan import calibrate_fit, replay_rows
from fit_readout_kd import gain
from joint_grid import dense_recurrence, inputs, projected, slice_projection
from qwen4_gdn_replay import errors, load_block


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('full', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--retain', type=int, default=96)
    parser.add_argument('--bf16-layers', type=int, default=10)
    parser.add_argument('--group', type=int, default=32)
    args = parser.parse_args()
    device = torch.device('cuda')
    source, full = args.source, args.full
    assert args.retain % args.group == 0 and 128 % args.group == 0
    row_codec.GROUP = args.group
    meta = [p.parent / 'checkpoint.ready.json' for p in (source, full)]
    indices = [json.loads((p / 'model.safetensors.index.json').read_text())['weight_map'] for p in (source, full)]
    config = json.loads((source / 'config.json').read_text())['text_config']
    dims = tuple(config[k] for k in ('linear_num_key_heads', 'linear_num_value_heads', 'linear_key_head_dim'))
    assert dims == (16, 32, 128)
    layers = {key.rsplit('.', 2)[0].split('.')[-2]: key.rsplit('.', 2)[0] for key in indices[0]
              if key.endswith('.linear_attn.in_proj_qkv.weight')}
    assert len(layers) == 30
    weight_keys = ('in_proj_qkv.weight', 'conv1d.weight', 'in_proj_a.weight', 'in_proj_b.weight', 'A_log', 'dt_bias')
    placement_keys = ('in_proj_qkv.weight_scale',)
    stream_config = {'fit': (1024, 17822), 'scale': (1024, 23844), 'gain': (512, 30693),
                     'oracle': (64, 30961)}
    streams = {key: inputs(n, seed, config['hidden_size'], device) for key, (n, seed) in stream_config.items()}
    baseline = {}
    for index, name in layers.items():
        quant = load_block(source, indices[0], name, weight_keys + placement_keys, device)
        high = quant | load_block(full, indices[1], name, ('in_proj_qkv.weight',), device)
        native = dense_recurrence(projected(streams['fit'], high, False, dims, 128))
        w8 = dense_recurrence(projected(streams['fit'], quant, True, dims, 128))
        sensitivity = float(errors(w8, native).mean())
        # Gradient of teacher-matching loss with respect to a shared half-open channel gate.
        gate_gradient = ((.5 * native - native) * native).abs().mean(dim=(0, 1, 2))
        keep = gate_gradient.argsort(descending=True, stable=True)[:args.retain].sort().values
        baseline[index] = {'sensitivity': sensitivity, 'keep': keep.cpu().tolist()}
        print('ranked', index, flush=True)
    protected = sorted(baseline, key=lambda k: (-baseline[k]['sensitivity'], int(k)))[:args.bf16_layers]
    layouts = {f'{p}{g}': {} for p in (0, 1) for g in (0, 1)}
    oracle_errors = []
    for index, name in layers.items():
        quant = load_block(source, indices[0], name, weight_keys + placement_keys, device)
        high = quant | load_block(full, indices[1], name, ('in_proj_qkv.weight',), device)
        teacher = dense_recurrence(projected(streams['gain'], high, False, dims, 128))
        keep = torch.tensor(baseline[index]['keep'], device=device).expand(dims[1], -1)
        unpruned = projected(streams['oracle'], high, False, dims, 128)
        reduced = projected(streams['oracle'], slice_projection(high, keep, dims), False, dims, args.retain)
        target = dense_recurrence(unpruned)[..., keep[0]]
        actual = dense_recurrence(reduced)
        torch.testing.assert_close(actual, target, atol=1e-5, rtol=5e-4)
        # A reduced RMS denominator reproduces the original with this epsilon and norm gain.
        norm = load_block(source, indices[0], name, ('norm.weight',), device)['norm.weight'].float()
        ratio = 128 / args.retain
        eps = config['rms_norm_eps']
        zeroed = torch.zeros_like(dense_recurrence(unpruned))
        zeroed[..., keep[0]] = target
        masked = (zeroed * norm * (zeroed.square().mean(-1, keepdim=True) + eps).rsqrt())[..., keep[0]]
        physical = actual * (norm[keep[0]] * ratio**.5) * (actual.square().mean(-1, keepdim=True) + eps * ratio).rsqrt()
        torch.testing.assert_close(physical, masked, atol=1e-4, rtol=5e-4)
        oracle_errors.append({'layer': int(index), 'variance_formula_max_error': float((physical - masked).abs().max()),
                              'recurrent_max_error': float((actual - target).abs().max())})
        for lpq in (0, 1):
            use_int8 = bool(lpq and index not in protected)
            for gsp in (0, 1):
                source_tensors = quant if use_int8 else high
                width = args.retain if gsp else 128
                weights = slice_projection(source_tensors, keep, dims) if gsp else source_tensors
                ps = {k: projected(streams[k], weights, use_int8, dims, width) for k in ('fit', 'scale', 'gain')}
                row_plan = calibrate_fit(ps['fit'], ps['scale'], 57)['layer_readout']
                scales, order, _, mask = row_plan
                student_original = dense_recurrence(ps['gain'])
                student_packed = replay_rows(ps['gain'], row_plan)
                reference = teacher[..., keep[0]] if gsp else teacher
                gain_dense = gain(student_original[:, 1:], reference[:, 1:])
                gain_packed = gain(student_packed[:, 1:], reference[:, 1:])
                layouts[f'{lpq}{gsp}'][index] = {'value_scales': scales.tolist(), 'value_order': order.squeeze(-2).tolist(),
                        'fp16_rows': mask.flatten().nonzero().flatten().tolist(), 'gain_dense': gain_dense.tolist(),
                        'gain_packed': gain_packed.tolist()}
        print('calibrated', index, flush=True)
    record = {'source_models': [json.loads(p.read_text()) for p in meta], 'width': args.retain,
              'bf16_layers_when_lpq_active': [int(index) for index in protected],
              'group_size': args.group, 'streams': {key: {'tokens': n, 'seed': seed,
                 'sha256': hashlib.sha256(streams[key].cpu().numpy().tobytes()).hexdigest()}
               for key, (n, seed) in stream_config.items()}, 'calibration': baseline,
              'oracle_errors': oracle_errors, 'oracle_median_max': statistics.median(
                  x['variance_formula_max_error'] for x in oracle_errors), 'variants': layouts}
    args.output.write_text(json.dumps(record, separators=(',', ':')) + '\n')


if __name__ == '__main__':
    main()
