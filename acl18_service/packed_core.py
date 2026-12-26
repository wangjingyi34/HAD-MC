"""A singleton GDN recurrent step on persistent grouped INT8/FP16 rows."""
import torch
import triton as tr
import triton.language as tl


@tr.jit
def _step(QKV, A, B, A_LOG, DT_BIAS, HIGH, LOW, Q_SCALE, HIGH_MAP, LOW_MAP,
          ORDER, VALUE_SCALE, OUT, KEY: tl.constexpr, VALUE: tl.constexpr, GROUP: tl.constexpr):
    head = tl.program_id(0)
    group = tl.program_id(1)
    rk = tl.arange(0, KEY)
    rv = group * GROUP + tl.arange(0, GROUP)
    row = head * KEY + rk
    read_high = tl.load(HIGH_MAP + row)
    read_low = tl.load(LOW_MAP + row)
    hp = read_high[:, None] * VALUE + rv[None, :]
    lp = read_low[:, None] * VALUE + rv[None, :]
    sp = read_low * (VALUE // GROUP) + group
    high_state = tl.load(HIGH + hp, read_high[:, None] >= 0, 0).to(tl.float32)
    low_state = tl.load(LOW + lp, read_low[:, None] >= 0, 0).to(tl.float32)
    low_scale = tl.load(Q_SCALE + sp, read_low >= 0, 0)
    state = tl.where(read_high[:, None] >= 0, high_state, low_state * low_scale[:, None])

    mapped = tl.load(ORDER + head * VALUE + rv)
    value_scale = tl.load(VALUE_SCALE + head * VALUE + mapped)
    q = tl.load(QKV + (head // 2) * KEY + rk).to(tl.float32)
    k = tl.load(QKV + 16 * KEY + (head // 2) * KEY + rk).to(tl.float32)
    v = tl.load(QKV + 32 * KEY + head * VALUE + mapped).to(tl.float32) / value_scale
    q *= tl.rsqrt(tl.sum(q*q) + 1e-6) * (KEY ** -.5)
    k *= tl.rsqrt(tl.sum(k*k) + 1e-6)
    a = tl.load(A + head).to(tl.float32) + tl.load(DT_BIAS + head).to(tl.float32)
    decay = tl.exp(-tl.exp(tl.load(A_LOG + head).to(tl.float32)) * tl.where(a<=20, tl.log(1+tl.exp(a)), a))
    beta = tl.sigmoid(tl.load(B + head).to(tl.float32))
    state *= decay
    innovation = (v - tl.sum(k[:, None] * state, axis=0)) * beta
    next_state = state + k[:, None] * innovation[None, :]
    output = tl.sum(q[:, None] * next_state, axis=0) * value_scale
    tl.store(OUT + head * VALUE + mapped, output)

    tl.store(HIGH + hp, next_state.to(tl.float16), read_high[:, None] >= 0)
    scale = tl.max(tl.abs(next_state), axis=1) / 127
    scale = tl.where(scale > 0, scale, 1.)
    codes = tl.clamp(tl.extra.libdevice.rint(next_state / scale[:,None]), -127, 127).to(tl.int8)
    tl.store(LOW + lp, codes, read_low[:, None] >= 0)
    tl.store(Q_SCALE + sp, scale, read_low >= 0)


def prepare(layout):
    high = torch.full((32*128,), -1, dtype=torch.int32, device=layout.high_rows.device)
    low = high.clone()
    for mapping, rows in ((high, layout.high_rows), (low, layout.low_rows)):
        mapping[rows] = torch.arange(rows.numel(), device=rows.device, dtype=mapping.dtype)
    return high, low, layout.order[:, 0, :].contiguous(), layout.scales[:, 0, :].contiguous()


def update(qkv, a, b, log, bias, packed, maps, out):
    value = out.shape[-1]
    group = packed.codes.shape[-1]
    if qkv.numel() != 4096 + 32*value or not out.is_contiguous():
        raise ValueError('Expected one contiguous singleton readout and GDN projection.')
    _step[(32, value//group)](qkv.contiguous(), a.contiguous(), b.contiguous(), log, bias,
                            packed.high, packed.codes, packed.scale, *maps, out, 128, value, group,
                            num_warps=4, enable_fp_fusion=True)
