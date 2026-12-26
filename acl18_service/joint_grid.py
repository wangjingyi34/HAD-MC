"""Materialize a four-operator factorial grid on trained Qwen4 GDN blocks."""
import argparse
import hashlib
from itertools import product
import json
from pathlib import Path
import time

import torch

from export_decay_plan import calibrate_fit, replay_rows, update
from fit_readout_kd import gain, pick_value_channels, project_values, scatter_values
from qwen4_gdn_replay import errors, load_block, projections


def dense_recurrence(projected):
    q, k, values, decay, beta = projected
    state = values.new_zeros((q.shape[0], q.shape[2], k.shape[-1], values.shape[-1]))
    result = []
    for token in range(q.shape[1]):
        state = update(state, k[:, token], values[:, token], decay[:, token], beta[:, token])
        result.append(torch.einsum('bhk,bhkv->bhv', q[:, token], state))
    return torch.stack(result, dim=1)


def slice_projection(tensors, keep, dimensions):
    key_heads, _, width = dimensions
    offset = 2 * key_heads * width
    copied = dict(tensors)
    value = offset + torch.arange(keep.shape[0], device=keep.device)[:, None] * width + keep
    indices = torch.cat((torch.arange(offset, device=keep.device), value.flatten()))
    for name in ('in_proj_qkv.weight', 'conv1d.weight', 'in_proj_qkv.weight_scale'):
        if name in copied:
            copied[name] = copied[name].index_select(0, indices)
    return copied


def projected(x, tensors, quantized, dimensions, kept_width):
    # Keep the query and key normalization over the original width when pruning values.
    if kept_width == dimensions[-1]:
        return projections(x, tensors, quantized, *dimensions)
    import torch.nn.functional as F
    key_heads, value_heads, width = dimensions
    weight = tensors['in_proj_qkv.weight'].float()
    if quantized:
        scale = (x.abs().amax(-1, keepdim=True) / 127).clamp_min(1e-12)
        x_project = (x / scale).round().clamp(-127, 127) * scale
        weight = weight * tensors['in_proj_qkv.weight_scale']
    else:
        x_project = x
    qkv = F.linear(x_project, weight)
    conv = tensors['conv1d.weight'].float()[:, 0]
    span = conv.shape[-1]
    padded = F.pad(qkv, (0, 0, span - 1, 0))
    qkv = F.silu(sum(padded[:, i:i + x.shape[1]] * conv[:, i] for i in range(span)))
    q, k, v = qkv.split((key_heads * width, key_heads * width, value_heads * kept_width), dim=-1)
    q, k = (F.normalize(z.reshape(*x.shape[:2], key_heads, width), dim=-1)
            .repeat_interleave(value_heads // key_heads, dim=-2) for z in (q, k))
    v = v.reshape(*x.shape[:2], value_heads, kept_width)
    a = F.linear(x, tensors['in_proj_a.weight'].float())
    b = F.linear(x, tensors['in_proj_b.weight'].float())
    decay = torch.exp(-torch.exp(tensors['A_log'].float()) * F.softplus(a + tensors['dt_bias'].float()))
    return q * width ** -0.5, k, v, decay, b.sigmoid()


def candidate(projection, plan, coefficient, keep, width):
    output = dense_recurrence(projection) if plan is None else replay_rows(projection, plan)
    if coefficient is not None:
        output = output * coefficient
    return output if keep is None else scatter_values(output, keep, width)


def profile_bytes(tensors, dimensions, value_width, plan, coefficient):
    heads, key_width = dimensions[1:]
    weights = sum(t.numel() * t.element_size() for t in tensors.values())
    if plan is None:
        payload = 4 * heads * key_width * value_width
    else:
        fp16 = int(plan[-1].sum())
        row_count = heads * key_width
        payload = fp16 * value_width * 2 + (row_count - fp16) * (value_width + 4 * value_width // 32)
    adapter = 0 if coefficient is None else coefficient.numel() * 2
    return weights, payload, adapter


def durations(run, device):
    times = []
    for repetition in range(3):
        torch.cuda.synchronize(device)
        start = time.perf_counter()
        run()
        torch.cuda.synchronize(device)
        times.append(1000 * (time.perf_counter() - start))
    return sorted(times)[1]


def inputs(length, seed, hidden, device):
    return torch.randn(1, length, hidden, generator=torch.Generator().manual_seed(seed)).to(device)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('original', type=Path)
    parser.add_argument('w8a8', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--shard', type=int, required=True)
    parser.add_argument('--shards', type=int, default=4)
    args = parser.parse_args()
    device = torch.device('cuda')
    torch.backends.cuda.matmul.allow_tf32 = False
    sources = (args.original, args.w8a8)
    indices = [json.loads((p / 'model.safetensors.index.json').read_text())['weight_map'] for p in sources]
    config = json.loads((args.original / 'config.json').read_text())['text_config']
    dimensions = tuple(config[k] for k in ('linear_num_key_heads', 'linear_num_value_heads', 'linear_key_head_dim'))
    assert dimensions == (16, 32, 128)
    width = dimensions[-1]
    prefixes = sorted({n.rsplit('.', 2)[0] for n in indices[0] if n.endswith('.linear_attn.in_proj_qkv.weight')},
                      key=lambda p: int(p.split('.')[-2]))
    assert len(prefixes) == 30
    keys = ('in_proj_qkv.weight', 'conv1d.weight', 'in_proj_a.weight', 'in_proj_b.weight', 'A_log', 'dt_bias')
    lengths = dict(fit=1024, scale=1024, adapter=256, development=192, test=384, timed=48)
    seeds = dict(fit=72131, scale=72349, adapter=72611, development=73463, test=74177, timed=75323)
    streams = {name: inputs(length, seeds[name], config['hidden_size'], device) for name, length in lengths.items()}
    meta = {'checkpoints': [json.loads((p.parent / 'checkpoint.ready.json').read_text()) for p in sources],
            'device': torch.cuda.get_device_name(device), 'torch': str(torch.__version__), 'shard': args.shard,
            'lengths': lengths, 'stream_seeds': seeds, 'stream_sha256':
                {name: hashlib.sha256(x.cpu().numpy().tobytes()).hexdigest() for name, x in streams.items()}}
    with args.out.open('w', buffering=1) as out:
        print(json.dumps(meta), file=out)
        for position in range(args.shard, len(prefixes), args.shards):
            prefix = prefixes[position]
            bf16 = load_block(sources[0], indices[0], prefix, keys, device)
            stored_int8 = load_block(sources[1], indices[1], prefix, keys + ('in_proj_qkv.weight_scale',), device)
            mixed = bf16 | {name: stored_int8[name] for name in ('in_proj_qkv.weight', 'in_proj_qkv.weight_scale')}
            teacher = {name: dense_recurrence(projections(streams[name], bf16, False, *dimensions))
                       for name in ('adapter', 'development', 'test')}
            table = {}
            for lpq, gsp in product((0, 1), repeat=2):
                tensors = (bf16, mixed)[lpq]
                full = projections(streams['fit'], tensors, bool(lpq), *dimensions)
                retained = None
                if gsp:
                    prior = dense_recurrence(full)
                    target = dense_recurrence(projections(streams['fit'], bf16, False, *dimensions))
                    retained = pick_value_channels(prior, target, 96)
                    tensors = slice_projection(tensors, retained, dimensions)
                value_width = 96 if gsp else width
                ps = {name: projected(stream, tensors, bool(lpq), dimensions, value_width)
                      for name, stream in streams.items()}
                if gsp:
                    torch.testing.assert_close(ps['fit'][2], project_values(full, retained)[2], atol=1e-5, rtol=1e-4)
                    for field in (0, 1, 3, 4):
                        torch.testing.assert_close(ps['fit'][field], full[field], atol=1e-5, rtol=1e-4)
                rows = calibrate_fit(ps['fit'], ps['scale'], 57)['layer_readout']
                for ssra, kd in product((0, 1), repeat=2):
                    plan = rows if ssra else None
                    coef = None
                    if kd:
                        student = candidate(ps['adapter'], plan, None, None, width)
                        target = teacher['adapter'] if retained is None else teacher['adapter'].gather(
                            -1, retained.expand(*student.shape[:2], -1, -1))
                        coef = gain(student[:, 1:], target[:, 1:])
                    score = {}
                    for split in ('development', 'test'):
                        prediction = candidate(ps[split], plan, coef, retained, width)
                        score[f'{split}_nmse'] = float(errors(prediction[:, 1:], teacher[split][:, 1:]).mean())
                    def run():
                        p = projected(streams['timed'], tensors, bool(lpq), dimensions, value_width)
                        return candidate(p, plan, coef, retained, width)
                    run()
                    ms = durations(run, device)
                    storage = profile_bytes(tensors, dimensions, value_width, plan, coef)
                    table[f'{lpq}{gsp}{ssra}{kd}'] = {'ms': ms, 'weight_bytes': storage[0],
                                  'state_payload_bytes': storage[1], 'adapter_bytes': storage[2], **score}
            print(json.dumps({'layer': prefix, 'ordinal': position, 'recipes': table}), file=out)
            print(f'Completed {position + 1}/30', flush=True)


if __name__ == '__main__':
    main()
