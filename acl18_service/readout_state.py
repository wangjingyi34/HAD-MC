"""Pack a Qwen GDN state using a frozen layer-wide row allocation."""
from dataclasses import dataclass

import torch


@dataclass
class PackedRows:
    high: torch.Tensor
    codes: torch.Tensor
    scale: torch.Tensor

    def nbytes(self):
        return sum(t.numel() * t.element_size() for t in (self.high, self.codes, self.scale))


class ReadoutLayout:
    """Convert native [head, value, key] storage to grouped [head, key, value] rows."""

    def __init__(self, plan, state, group_size):
        heads, values, keys = state.shape
        if values % group_size:
            raise ValueError("Value width does not divide the quantization group size.")
        self.shape = (heads, keys, values)
        self.group_size = group_size
        scales = torch.tensor(plan["value_scales"], dtype=torch.float32, device=state.device)
        order = torch.tensor(plan["value_order"], dtype=torch.long, device=state.device)
        indices = plan["fp16_rows"]
        if scales.shape != (heads, values) or not torch.isfinite(scales).all() or not (scales > 0).all():
            raise ValueError("Invalid calibrated value scales.")
        if order.shape != (heads, values) or not torch.equal(
            order.sort(dim=-1).values, torch.arange(values, device=state.device).expand(heads, -1),
        ):
            raise ValueError("Each head requires a permutation of all value channels.")
        if not indices or len(set(indices)) != len(indices) or any(
            type(index) is not int or not 0 <= index < heads * keys for index in indices
        ):
            raise ValueError("Invalid FP16 row assignment.")
        rows = torch.arange(heads * keys, device=state.device)
        self.high_rows = torch.tensor(indices, dtype=torch.long, device=state.device)
        mask = torch.ones_like(rows, dtype=torch.bool)
        mask[self.high_rows] = False
        self.low_rows = rows[mask]
        self.scales = scales[:, None, :]
        self.order = order[:, None, :].expand(self.shape)
        self.inverse = order.argsort(dim=-1)[:, None, :].expand(self.shape)

    def encode(self, state):
        values = self.shape[-1]
        rows = (state.transpose(-1, -2).float() / self.scales).gather(-1, self.order)
        rows = rows.reshape(-1, values)
        high = rows.index_select(0, self.high_rows).half()
        low = rows.index_select(0, self.low_rows).reshape(-1, values // self.group_size, self.group_size)
        scale = low.abs().amax(dim=-1, keepdim=True) / 127
        scale = torch.where(scale > 0, scale, 1.0)
        codes = (low / scale).round().clamp(-127, 127).to(torch.int8)
        return PackedRows(high, codes, scale)

    def restore(self, packed, native_state):
        values = self.shape[-1]
        rows = self.scales.new_empty((self.shape[0] * self.shape[1], values))
        rows.index_copy_(0, self.high_rows, packed.high.float())
        rows.index_copy_(0, self.low_rows, (packed.codes.float() * packed.scale).reshape(-1, values))
        state = rows.reshape(self.shape).gather(-1, self.inverse) * self.scales
        native_state.copy_(state.transpose(-1, -2))
