"""Check the persistent packed kernel against an unpack-update-repack oracle."""
import argparse
import json
from pathlib import Path

import torch

from packed_core import prepare, update
from readout_state import ReadoutLayout


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('recipe', type=Path)
    parser.add_argument('result', type=Path)
    args = parser.parse_args()
    plan = json.loads(args.recipe.read_bytes())
    gen = torch.Generator().manual_seed(304778)
    reports = []
    for width, label in ((128, '10'), (plan['width'], '11')):
        def sample(shape, scale, dtype=torch.float32):
            return (scale * torch.randn(*shape, generator=gen)).cuda().to(dtype)
        source = sample((32, width, 128), .05)
        layout = ReadoutLayout(plan['variants'][label]['0'], source, plan['group_size'])
        direct, oracle = layout.encode(source), layout.encode(source)
        maps = prepare(layout)
        aa = sample((32,), .3)
        dt = sample((32,), .15)
        output = torch.empty((32,width), dtype=torch.bfloat16, device='cuda')
        state = torch.empty_like(source)
        out_errors = []
        for token in range(12):
            qkv = sample((4096+32*width,), .3, torch.bfloat16)
            a = sample((32,), .4, torch.bfloat16)
            b = sample((32,), .4, torch.bfloat16)
            update(qkv, a, b, aa, dt, direct, maps, output)
            layout.restore(oracle, state)
            q,k,v = qkv.float().split((2048,2048,32*width))
            q = q.reshape(16,128).repeat_interleave(2, dim=0)
            k = k.reshape(16,128).repeat_interleave(2, dim=0)
            q = q * torch.rsqrt(q.square().sum(-1, keepdim=True)+1e-6) * 128**-.5
            k = k * torch.rsqrt(k.square().sum(-1, keepdim=True)+1e-6)
            decay = torch.exp(-torch.exp(aa)*torch.nn.functional.softplus(a.float()+dt))
            beta = b.float().sigmoid()
            state *= decay[:,None,None]
            innovation = (v.reshape(32,width) - torch.einsum('hvk,hk->hv',state,k)) * beta[:,None]
            state += innovation[:,:,None]*k[:,None,:]
            reference = torch.einsum('hvk,hk->hv',state,q)
            oracle = layout.encode(state)
            residual = output.float() - reference
            out_errors.append({'token':token, 'absolute_max':float(residual.abs().max()),
               'relative_l2':float(residual.norm() / reference.norm().clamp_min(1e-9))})
        assert max(r['relative_l2'] for r in out_errors) < .015, out_errors
        reports.append({'width': width, 'payload_bytes': direct.nbytes(), 'token_errors': out_errors})
    args.result.write_text(json.dumps(reports, indent=2)+'\n')


if __name__ == '__main__':
    main()
