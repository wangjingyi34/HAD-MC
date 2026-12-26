"""Research bridge for singleton Qwen GDN decode on the pinned HCU image.

The active recurrent payload is packed between decode steps. The native arena
remains reserved as kernel workspace. This bridge tests numerical behavior and
reports codec cost; it does not measure allocator savings.
"""
import functools
import hashlib
import json
import os
from pathlib import Path

import torch

from readout_state import ReadoutLayout
from torch_gdn import encode


def install(mode, artifact_dir):
    if mode not in {"audit", "int8", "fixed", "adaptive", "readout"}:
        raise ValueError(f"Unknown recurrent experiment mode: {mode}")
    from vllm.forward_context import get_forward_context
    from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import QwenGatedDeltaNetAttention

    artifact = Path(artifact_dir)
    artifact.mkdir(parents=True, exist_ok=True)
    plan_path = artifact.parent / "adaptive-heads.json"
    plan = json.loads(plan_path.read_text()) if mode == "adaptive" else {}
    if mode == "readout":
        plan = json.loads((artifact.parent / "readout-rows.json").read_text())
        if (len(plan["layers"]) != 30 or plan["group_size"] != 32
                or plan["model_revision"] != "1bc336de1ec1367dd1a706290a74c7b0948d6585"):
            raise ValueError("The readout layout requires a calibrated plan for the pinned W8A8 model.")
    adapter = None
    if os.environ.get("HADMC_ENABLE_READOUT_KD") == "1":
        if mode != "readout":
            raise ValueError("The readout adapter is fitted to the SSRA plan.")
        adapter = json.loads((artifact.parent / "ssra-kd-fit" / "readout-kd-gains.json").read_text())
        row_file = artifact.parent / "readout-rows.json"
        if (adapter["model_revision"] != plan["model_revision"]
                or adapter["row_plan_sha256"] != hashlib.sha256(row_file.read_bytes()).hexdigest()
                or adapter["gains"].keys() != plan["layers"].keys()):
            raise ValueError("The distilled gains do not match the installed row plan.")
    audit = {}
    reported_kd = set()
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
            if meta.num_prefills:
                if meta.num_decodes:
                    raise RuntimeError("Mixed prefill/decode is unsupported in the singleton bridge.")
                self._hadmc_pending = None
                return native(self, *args, **kwargs)
            if not meta.num_decodes:
                return native(self, *args, **kwargs)
            if meta.num_decodes != 1 or meta.num_actual_tokens != 1:
                raise RuntimeError("HAD-MC bridge requires one decode row and one actual token.")
            rows = meta.non_spec_state_indices_tensor
            if rows is None or rows.numel() != 1:
                raise RuntimeError("Unexpected GDN state index shape.")
            slot = int(rows.reshape(-1)[0].item())
            arena = self.kv_cache[1]
            if not 0 <= slot < arena.shape[0]:
                raise RuntimeError("Unexpected GDN state slot.")
            state = arena[slot]
            if state.ndim != 3 or state.shape[0] != self.num_v_heads // self.tp_size:
                raise RuntimeError(f"Unsupported GDN view {tuple(state.shape)}.")
            pending = getattr(self, "_hadmc_pending", None)
            if pending is not None:
                pending_slot, groups = pending
                if pending_slot != slot:
                    raise RuntimeError("GDN row moved during singleton decoding.")
                if mode == "readout":
                    self._hadmc_readout_layout.restore(groups, state)
                else:
                    for group in groups:
                        state.index_copy_(0, group.heads, group.decode().to(state.dtype))
            self._hadmc_inside_core = True
            try:
                output = native(self, *args, **kwargs)
            finally:
                self._hadmc_inside_core = False

            if adapter is not None and pending is not None:
                core_output = kwargs["core_attn_out"] if "core_attn_out" in kwargs else args[3]
                if not hasattr(self, "_hadmc_kd_gain"):
                    layer = self.prefix.split(".")[-2]
                    self._hadmc_kd_gain = torch.tensor(adapter["gains"][layer], dtype=core_output.dtype,
                                                          device=core_output.device)
                    if self._hadmc_kd_gain.shape != core_output.shape[-2:]:
                        raise ValueError("The distilled gains and recurrent readout shape differ.")
                core_output[:1].mul_(self._hadmc_kd_gain)
                if self.prefix not in reported_kd:
                    reported_kd.add(self.prefix)
                    with (artifact / "kd-events.jsonl").open("a") as stream:
                        stream.write(json.dumps({
                            "layer": self.prefix, "shape": list(self._hadmc_kd_gain.shape),
                            "gain_bytes": self._hadmc_kd_gain.numel() * self._hadmc_kd_gain.element_size(),
                            "gain_dtype": str(self._hadmc_kd_gain.dtype), "row_plan_sha256": adapter["row_plan_sha256"],
                        }) + "\n")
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
                return output
            if mode == "readout":
                if not hasattr(self, "_hadmc_readout_layout"):
                    layer = self.prefix.split(".")[-2]
                    self._hadmc_readout_layout = ReadoutLayout(plan["layers"][layer], state, plan["group_size"])
                groups = self._hadmc_readout_layout.encode(state)
                payload = groups.nbytes()
            elif mode == "int8":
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
            self._hadmc_pending = (slot, groups)
            state.zero_()
            if self.prefix not in reported:
                reported.add(self.prefix)
                with (artifact / "codec-events.jsonl").open("a") as stream:
                    stream.write(json.dumps({
                        "layer": self.prefix, "policy": mode, "active_state_shape": list(state.shape),
                        "native_active_row_bytes": state.numel() * state.element_size(),
                        "packed_payload_bytes": payload if mode == "readout" else sum(group.bytes() for group in groups),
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
