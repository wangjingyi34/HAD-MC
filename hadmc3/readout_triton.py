"""Fused recurrent update over packed grouped INT8/FP16 state.

One program owns a 32-value group for one head. State stays in calibrated
scaled/permuted coordinates. Output values are restored to original order.
"""
import triton as tr
import triton.language as tl


@tr.jit
def update_kernel(
    Q, K, V, DECAY, BETA, HIGH, LOW, Q_SCALE,
    HIGH_ROWS, LOW_ROWS, ORDER, SCALE, OUT,
    ROWS: tl.constexpr, VALUES: tl.constexpr, GROUP: tl.constexpr,
):
    head = tl.program_id(0)
    group = tl.program_id(1)
    keys = tl.arange(0, ROWS)
    dims = group * GROUP + tl.arange(0, GROUP)
    row = head * ROWS + keys
    high = tl.load(HIGH_ROWS + row)
    low = tl.load(LOW_ROWS + row)
    high_pos = high[:, None] * VALUES + dims[None, :]
    low_pos = low[:, None] * VALUES + dims[None, :]
    scale_pos = low * (VALUES // GROUP) + group

    high_state = tl.load(HIGH + high_pos, high[:, None] >= 0, 0).to(tl.float32)
    low_state = tl.load(LOW + low_pos, low[:, None] >= 0, 0).to(tl.float32)
    quant_scale = tl.load(Q_SCALE + scale_pos, low >= 0, 0)
    state = tl.where(high[:, None] >= 0, high_state, low_state * quant_scale[:, None])
    state *= tl.load(DECAY + head)
    key = tl.load(K + row)
    query = tl.load(Q + row)
    original = tl.load(ORDER + head * VALUES + dims)
    value_scale = tl.load(SCALE + head * VALUES + original)
    value = tl.load(V + head * VALUES + original) / value_scale
    innovation = (value - tl.sum(key[:, None] * state, axis=0)) * tl.load(BETA + head)
    updated = state + key[:, None] * innovation[None, :]
    out = tl.sum(query[:, None] * updated, axis=0) * value_scale
    tl.store(OUT + head * VALUES + original, out)

    tl.store(HIGH + high_pos, updated.to(tl.float16), high[:, None] >= 0)
    next_scale = tl.max(tl.abs(updated), axis=1) / 127.0
    next_scale = tl.where(next_scale > 0, next_scale, 1.0)
    scaled = updated / next_scale[:, None]
    rounded = tl.extra.libdevice.rint(scaled)
    codes = tl.clamp(rounded, -127.0, 127.0).to(tl.int8)
    tl.store(LOW + low_pos, codes, low[:, None] >= 0)
    tl.store(Q_SCALE + scale_pos, next_scale, low >= 0)


def update(query, key, value, decay, beta, packed, high_map, low_map, order, scale, out, *, warps=4):
    heads, key_width = query.shape
    value_width = value.shape[-1]
    group_size = packed.codes.shape[-1]
    update_kernel[(heads, value_width // group_size)](
        query, key, value, decay, beta, packed.high, packed.codes, packed.scale,
        high_map, low_map, order, scale, out,
        key_width, value_width, group_size, num_warps=warps, enable_fp_fusion=True,
    )
