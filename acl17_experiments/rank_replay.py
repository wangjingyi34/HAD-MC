"""Replay fixed equal-byte layouts against a W8A8 native-state teacher."""
import argparse
import hashlib
import json
from pathlib import Path

import torch

from export_decay_plan import replay_rows
from fit_readout_kd import layout
from joint_grid import dense_recurrence, inputs
from qwen4_gdn_replay import errors, load_block, projections


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('shard', type=int)
    args = parser.parse_args()
    root = args.root
    model = root / 'checkpoint'
    plans = {'decay': 'decay-new-rows.json', 'ssra': 'readout-rows.json',
             'transport': 'acl17-transport-frozen-rows.json'}
    raw = {k: (root / 'study' / filename).read_bytes() for k, filename in plans.items()}
    records = {k: json.loads(blob) for k, blob in raw.items()}
    for key in ('group_size', 'model_revision', 'calibration_sha256'):
        assert len({str(plan[key]) for plan in records.values()}) == 1
    layers = records['ssra']['layers']
    device = torch.device('cuda')
    torch.backends.cuda.matmul.allow_tf32 = False
    config = json.loads((model / 'config.json').read_text())['text_config']
    dims = tuple(config[k] for k in ('linear_num_key_heads', 'linear_num_value_heads', 'linear_key_head_dim'))
    assert dims == (16, 32, 128)
    index = json.loads((model / 'model.safetensors.index.json').read_text())['weight_map']
    keys = ('in_proj_qkv.weight', 'in_proj_qkv.weight_scale', 'in_proj_a.weight',
            'in_proj_b.weight', 'conv1d.weight', 'A_log', 'dt_bias')
    prefixes = {key.rsplit('.', 2)[0].split('.')[-2]: key.rsplit('.', 2)[0]
                for key in index if key.endswith('.linear_attn.in_proj_qkv.weight')}
    streams = {(seed, n): inputs(n, seed, config['hidden_size'], device)
               for seed in (89761, 90679) for n in (384, 768)}
    with args.out.open('w', buffering=1) as file:
        print(json.dumps({'plan_sha256': {k: hashlib.sha256(v).hexdigest() for k, v in raw.items()},
             'streams': {str(k): hashlib.sha256(x.cpu().numpy().tobytes()).hexdigest() for k, x in streams.items()},
             'model_revision': records['ssra']['model_revision'], 'device': torch.cuda.get_device_name(device),
             'shard': args.shard}), file=file)
        for ordinal, number in enumerate(sorted(layers, key=int)):
            if ordinal % 4 != args.shard:
                continue
            teacher = load_block(model, index, prefixes[number], keys, device)
            precision = {key: layout(plan['layers'][number], device) for key, plan in records.items()}
            assert all(len(p['layers'][number]['fp16_rows']) == 1824 for p in records.values())
            for key in ('value_scales', 'value_order'):
                assert all(p['layers'][number][key] == layers[number][key] for p in records.values())
            trace_scores = []
            for (seed, n), stream in streams.items():
                projected = projections(stream, teacher, True, *dims)
                reference = dense_recurrence(projected)
                nmse = {name: float(errors(replay_rows(projected, row_plan), reference).mean())
                        for name, row_plan in precision.items()}
                trace_scores.append({'seed': seed, 'length': n, 'nmse': nmse})
            print(json.dumps({'layer': int(number), 'metrics': trace_scores}), file=file)
            print(f'Completed {number}', flush=True)


if __name__ == '__main__':
    main()
