"""Batched PyTorch reference cache for Gated DeltaNet-shaped projections.

The CUDA/HIP or CPU device is inherited from caller tensors. This is a modular
reference operator. It does not replace vLLM's paged or fused recurrent cache.
"""
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class StateGroup:
    heads: torch.Tensor
    values: torch.Tensor
    scales: torch.Tensor | None = None

    def decode(self):
        value = self.values.float()
        return value if self.scales is None else value * self.scales

    def bytes(self):
        tensors = (self.values,) if self.scales is None else (self.values, self.scales)
        return sum(tensor.numel() * tensor.element_size() for tensor in tensors)


def encode(heads, state, precision):
    if precision == "fp32":
        return StateGroup(heads, state.float())
    if precision == "fp16":
        return StateGroup(heads, state.half())
    if precision == "int8":
        scale = state.abs().amax(dim=-1, keepdim=True) / 127
        scale = torch.where(scale > 0, scale, 1.0)
        return StateGroup(heads, (state / scale).round().clamp(-127, 127).to(torch.int8), scale)
    raise ValueError(f"Unsupported precision {precision}")


class RecurrentStateCache:
    """Pack per-head state [batch, value_heads, key_width, value_width]."""

    def __init__(self, *, batch, key_width, value_width, precisions, device):
        if not precisions or min(batch, key_width, value_width) <= 0:
            raise ValueError("The cache needs positive dimensions and at least one head.")
        self.batch = batch
        self.head_count = len(precisions)
        self.key_width = key_width
        self.value_width = value_width
        self.groups = {}
        for precision in dict.fromkeys(precisions):
            heads = torch.tensor(
                [i for i, current in enumerate(precisions) if current == precision],
                device=device, dtype=torch.long,
            )
            state = torch.zeros(batch, len(heads), key_width, value_width, device=device)
            self.groups[precision] = encode(heads, state, precision)

    @property
    def storage_bytes(self):
        return sum(group.bytes() for group in self.groups.values())

    @torch.inference_mode()
    def step(self, query, key, value, decay, beta):
        """Return one [batch, value_heads, value_width] output.

        The caller supplies already mapped/scaled query and key heads and the
        activated decay and update gates for each value head.
        """
        qk_shape = (self.batch, self.head_count, self.key_width)
        value_shape = (self.batch, self.head_count, self.value_width)
        gate_shape = (self.batch, self.head_count)
        if query.shape != qk_shape or key.shape != qk_shape or value.shape != value_shape:
            raise ValueError("Unexpected projected q, k or v shape.")
        if decay.shape != gate_shape or beta.shape != gate_shape:
            raise ValueError("Decay and beta require one scalar per sequence and value head.")
        result = torch.empty(value_shape, dtype=torch.float32, device=value.device)
        for precision, group in self.groups.items():
            heads = group.heads
            q = query.index_select(1, heads).float()
            k = key.index_select(1, heads).float()
            v = value.index_select(1, heads).float()
            decay_h = decay.index_select(1, heads).float()[..., None, None]
            beta_h = beta.index_select(1, heads).float()[..., None, None]
            state = group.decode() * decay_h
            residual = v - torch.einsum("bhk,bhkv->bhv", k, state)
            state = state + beta_h * k.unsqueeze(-1) * residual.unsqueeze(-2)
            result.index_copy_(1, heads, torch.einsum("bhk,bhkv->bhv", q, state))
            self.groups[precision] = encode(heads, state, precision)
        return result
