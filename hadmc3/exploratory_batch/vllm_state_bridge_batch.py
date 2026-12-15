"""Research bridge for Qwen GDN decode on the pinned HCU image.

The active recurrent payload is packed between decode steps. The native arena
remains reserved as kernel workspace. This bridge tests numerical behavior and
reports codec cost; it does not measure allocator savings.
"""
import functools
import json
import os
from pathlib import Path

import torch

from torch_gdn import encode


def install(mode, artifact_dir):
    if mode not in {"audit", "int8", "fixed", "adaptive"}:
        raise ValueError(f"Unknown recurrent experiment mode: {mode}")
    from vllm.forward_context import get_forward_context
    from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import QwenGatedDeltaNetAttention

    artifact = Path(artifact_dir)
    artifact.mkdir(parents=True, exist_ok=True)
    plan_path = artifact.parent / "adaptive-heads.json"
    plan = json.loads(plan_path.read_text()) if mode == "adaptive" else {}
    max_sequences = int(os.environ.get("HADMC_MAX_SEQS", "1"))
    audit = {}
    reported = set()

    def state_bridge(native):
        @functools.wraps(native)
        def inner(self, *args, **kwargs):
            if getattr(self, "_hadmc_inside_core", False):
                return native(self, *args, **kwargs)
            raw = get_forward_context().attn_metadata
            meta = raw.get(self.prefix) if isinstance(raw, dict) else None
            if meta is None:
                return native(self, *args, **kwargs)
            if meta.spec_sequence_masks is not None:
                raise RuntimeError("HAD-MC bridge requires speculative decoding to be disabled.")
            if max_sequences == 1 and meta.num_prefills:
                if meta.num_decodes:
                    raise RuntimeError("Mixed prefill/decode is unsupported in the singleton bridge.")
                self._hadmc_pending = {}
                return native(self, *args, **kwargs)
            count = meta.num_decodes
            if count > max_sequences or (max_sequences == 1 and count and meta.num_actual_tokens != 1):
                raise RuntimeError("Unexpected decode batch.")
            arena = self.kv_cache[1]
            pending = getattr(self, "_hadmc_pending", {})
            # Restore retained rows before allocator-visible page reuse. Disabled
            # prefix caching and no-preemption scheduling are required.
            for slot, groups in pending.items():
                for group in groups:
                    arena[slot].index_copy_(0, group.heads, group.decode().to(arena.dtype))
            self._hadmc_pending = {}
            if count:
                rows = meta.non_spec_state_indices_tensor
                if rows is None or rows.ndim != 1 or rows.numel() < count:
                    raise RuntimeError("Unexpected GDN state index shape.")
                slots = rows[:count].tolist()
                if len(set(slots)) != count or not all(0 <= slot < arena.shape[0] for slot in slots):
                    raise RuntimeError("Unexpected GDN state slots.")
            else:
                slots = []
            self._hadmc_inside_core = True
            try:
                output = native(self, *args, **kwargs)
            finally:
                self._hadmc_inside_core = False

            for slot in slots:
                state = arena[slot]
                if state.ndim != 3 or state.shape[0] != self.num_v_heads // self.tp_size:
                    raise RuntimeError(f"Unsupported GDN view {tuple(state.shape)}.")
                heads = torch.arange(state.shape[0], device=state.device)
                if mode == "audit":
                    quantized = encode(heads, state, "int8").decode()
                    native_float = state.float()
                    delta = (quantized - native_float).square().flatten(1).sum(dim=1)
                    energy = native_float.square().flatten(1).sum(dim=1).clamp_min(1e-12)
                    score = (delta / energy).tolist()
                    old = audit.setdefault(self.prefix, [0.0] * len(score))
                    audit[self.prefix] = [max(a, b) for a, b in zip(old, score, strict=True)]
                    (artifact / "audit.json").write_text(json.dumps(audit, sort_keys=True))
                    continue
                if mode == "int8":
                    groups = (encode(heads, state, "int8"),)
                else:
                    chosen = list(range(state.shape[0] // 2)) if mode == "fixed" else plan[self.prefix]
                    if len(chosen) != state.shape[0] // 2 or len(set(chosen)) != len(chosen) or any(
                        type(head) is not int or not 0 <= head < state.shape[0] for head in chosen
                    ):
                        raise ValueError(f"Invalid head policy for {self.prefix}.")
                    mask = torch.zeros(state.shape[0], device=state.device, dtype=torch.bool)
                    mask[chosen] = True
                    kept, quantized = heads[mask], heads[~mask]
                    groups = (encode(kept, state.index_select(0, kept), "fp16"),
                              encode(quantized, state.index_select(0, quantized), "int8"))
                self._hadmc_pending[slot] = groups
                state.zero_()
                if self.prefix not in reported:
                    reported.add(self.prefix)
                    with (artifact / "codec-events.jsonl").open("a") as stream:
                        stream.write(json.dumps({
                            "layer": self.prefix, "policy": mode, "active_state_shape": list(state.shape),
                            "native_active_row_bytes": state.numel() * state.element_size(),
                            "packed_payload_bytes": sum(group.bytes() for group in groups),
                            "native_arena_retained": True,
                        }) + "\n")
            return output
        return inner

    for method in ("_forward_core", "_forward_core_rocm"):
        setattr(QwenGatedDeltaNetAttention, method,
                state_bridge(getattr(QwenGatedDeltaNetAttention, method)))


if os.environ.get("HADMC_GDN_MODE", "off") != "off":
    install(os.environ["HADMC_GDN_MODE"], os.environ["HADMC_PHASE_DIR"])


# vLLM imports this module in the worker process to resolve the extension class.
if os.environ.get("HADMC_W8A8") == "1":
    from hcu_vllm_das.qwen4.worker_quant_audit import QuantizationAuditWorker as StateWorkerExtension
else:
    class StateWorkerExtension:
        """Import-triggered bridge for the original checkpoint."""
