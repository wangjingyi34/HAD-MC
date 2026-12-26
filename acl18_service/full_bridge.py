"""Instrument and load a shape-consistent full Qwen4 GDN recipe in vLLM."""
from contextlib import ExitStack
from functools import wraps
import hashlib
import json
import os
from pathlib import Path
import re

import torch
from safetensors import safe_open

from readout_state import ReadoutLayout


MATCH = re.compile(r'(?:^|\.)layers\.(\d+)\.linear_attn\.(.+)$')


def trim(name, tensor, indices):
    keep = torch.tensor(indices, dtype=torch.long, device=tensor.device)
    v = (torch.arange(32, device=tensor.device)[:, None] * 128 + keep).flatten()
    if name.startswith('in_proj_qkv.') or name == 'conv1d.weight':
        qkv = torch.cat((torch.arange(4096, device=tensor.device), v + 4096))
        return tensor.index_select(0, qkv)
    if name.startswith('in_proj_z.'):
        return tensor.index_select(0, v)
    if name == 'out_proj.weight':
        return tensor.index_select(1, v)
    if name == 'norm.weight':
        corrected = tensor.index_select(0, keep).float() * (128 / len(indices)) ** .5
        return corrected.to(tensor.dtype)
    return tensor


def install(profile, recipe_file, full_checkpoint, artifact):
    from vllm.forward_context import get_forward_context
    from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn as gdn
    from vllm.model_executor.model_loader.default_loader import DefaultModelLoader

    recipe = json.loads(recipe_file.read_bytes())
    manifest = recipe['calibration']
    lpq, gsp, ssra, kd = (bit == '1' for bit in profile)
    direct_enabled = bool(ssra and os.environ.get('ACL18_DIRECT_PACKED') == '1')
    toggle = artifact/'runtime-mode.txt' if os.environ.get('ACL18_RUNTIME_SWITCH') == '1' else None
    if direct_enabled or toggle is not None:
        from packed_core import prepare as prepare_packed, update as update_packed
    expected_width = recipe['width'] if gsp else 128
    use_bf16 = set(manifest) if not lpq else {str(i) for i in recipe['bf16_layers_when_lpq_active']}
    archive = recipe['variants'][profile[:2]]
    full_index = json.loads((full_checkpoint / 'model.safetensors.index.json').read_text())['weight_map']
    recipe_hash = hashlib.sha256(recipe_file.read_bytes()).hexdigest()
    gdn.GDN_AITER_TRITON_AVAILABLE = False
    cls = gdn.QwenGatedDeltaNetAttention
    create = cls.create_qkvz_proj
    native_init = cls.__init__
    all_weights = DefaultModelLoader.get_all_weights
    materialized, prefill_seen, decode_seen = set(), set(), set()

    @wraps(all_weights)
    def edited_weights(self, *args, **kwargs):
        with ExitStack() as stack:
            safe = {}
            for tensor_name, weight in all_weights(self, *args, **kwargs):
                match = MATCH.search(tensor_name)
                if match is None or match[1] not in manifest:
                    yield tensor_name, weight
                    continue
                layer, key = match.groups()
                replaced = False
                if layer in use_bf16 and key.startswith(('in_proj_qkv.', 'in_proj_z.')):
                    if key.endswith('.weight_scale'):
                        continue
                    if key.endswith('.weight'):
                        shard = full_index[tensor_name]
                        if shard not in safe:
                            safe[shard] = stack.enter_context(safe_open(full_checkpoint / shard, framework='pt'))
                        weight = safe[shard].get_tensor(tensor_name)
                        replaced = True
                old_shape = list(weight.shape)
                if gsp:
                    weight = trim(key, weight, manifest[layer]['keep'])
                if replaced or old_shape != list(weight.shape):
                    with (artifact/'tensor-events.jsonl').open('a') as stream:
                        print(json.dumps({'layer': layer, 'key': key, 'original_shape': old_shape,
                              'shape': list(weight.shape), 'dtype': str(weight.dtype),
                              'loaded_original_bf16': replaced}), file=stream)
                yield tensor_name, weight

    @wraps(create)
    def precision_projection(self, hidden_size, key_dim, value_dim, quant_config, prefix):
        match = MATCH.search(prefix)
        if match is not None and match[1] in use_bf16:
            quant_config = None
        return create(self, hidden_size, key_dim, value_dim, quant_config, prefix)

    @wraps(native_init)
    def init(self, *args, **kwargs):
        native_init(self, *args, **kwargs)
        match = MATCH.search(self.prefix + '.unit')
        if not match or match[1] not in manifest:
            return
        layer = match[1]
        if self.head_v_dim != expected_width or self.head_k_dim != 128:
            raise ValueError(f'Unexpected GDN shape in layer {layer}')
        self.enable_packed_recurrent_decode = False
        if gsp:
            self.norm.eps *= 128 / expected_width
        self._acl18_layer = layer

    def wrap(native):
        @wraps(native)
        def wrapped(self, *args, **kwargs):
            nonlocal direct_enabled
            layer = getattr(self, '_acl18_layer', None)
            raw = get_forward_context().attn_metadata
            meta = raw.get(self.prefix) if isinstance(raw, dict) else None
            if layer is None or meta is None or getattr(self, '_acl18_inside', False):
                return native(self, *args, **kwargs)
            if layer not in materialized:
                projection = self.in_proj_qkvz
                method = type(projection.quant_method).__name__
                weight_dtype = str(projection.weight.dtype)
                high = layer in use_bf16
                if high and (weight_dtype != 'torch.bfloat16' or 'Unquantized' not in method):
                    raise ValueError(f'BF16 projection failed to load in layer {layer}: {method}/{weight_dtype}')
                if not high and (weight_dtype != 'torch.int8' or 'Unquantized' in method):
                    raise ValueError(f'INT8 projection failed to load in layer {layer}: {method}/{weight_dtype}')
                materialized.add(layer)
                print_event('layer-events.jsonl', {'layer': layer, 'value_width': self.head_v_dim,
                            'key_width': self.head_k_dim, 'precision': weight_dtype, 'projection_method': method,
                            'projection_shape': list(projection.weight.shape), 'epsilon': self.norm.eps,
                            'artifact_sha256': recipe_hash})
            if meta.spec_sequence_masks is not None:
                raise RuntimeError('Speculative requests are outside the singleton protocol.')
            if meta.num_prefills:
                if toggle is not None and layer == '0':
                    mode = toggle.read_text().strip()
                    if mode not in ('standard', 'direct'):
                        raise RuntimeError('Unrecognized timing mode.')
                    direct_enabled = mode == 'direct'
                if meta.num_decodes:
                    raise RuntimeError('Mixed prefill/decode is outside the singleton protocol.')
                self._acl18_pending = None
                output = native(self, *args, **kwargs)
                if layer not in prefill_seen:
                    prefill_seen.add(layer)
                    print_event('prefill-events.jsonl', {'layer': layer, 'state_shape': list(self.kv_cache[1].shape[1:]),
                                'conv_shape': list(self.kv_cache[0].shape[1:]),
                                'backend': self.gdn_prefill_backend})
                return output
            if not meta.num_decodes:
                return native(self, *args, **kwargs)
            if meta.num_decodes != 1 or meta.num_actual_tokens != 1:
                raise RuntimeError('Expected singleton decode.')
            rows = meta.non_spec_state_indices_tensor
            if rows is None or rows.numel() != 1:
                raise RuntimeError('Expected one state slot.')
            slot = int(rows.reshape(-1)[0].item())
            state = self.kv_cache[1][slot]
            if state.shape != (32, expected_width, 128) or state.dtype != torch.float32:
                raise RuntimeError(f'Unexpected active GDN state: {state.shape}/{state.dtype}.')
            layout = None
            pending = None
            if ssra:
                if not hasattr(self, '_acl18_layout'):
                    self._acl18_layout = ReadoutLayout(archive[layer], state, recipe['group_size'])
                layout = self._acl18_layout
                pending = getattr(self, '_acl18_pending', None)
                if pending is not None:
                    previous, group = pending
                    if previous != slot:
                        raise RuntimeError('State slot moved within a singleton request.')
                    if not direct_enabled:
                        layout.restore(group, state)
            if direct_enabled and pending is not None:
                if native.__name__ != '_forward_core':
                    raise RuntimeError('Direct packed serving requires the standard GDN entry point.')
                names = ('mixed_qkv', 'b', 'a', 'core_attn_out')
                arguments = dict(zip(names, args)) | kwargs
                conv_cache = self.kv_cache[0]
                if not gdn.is_conv_state_dim_first():
                    conv_cache = conv_cache.transpose(-1, -2)
                conv = gdn.causal_conv1d_update(arguments['mixed_qkv'][:1], conv_cache,
                       self.conv1d.weight.view(self.conv1d.weight.size(0), self.conv1d.weight.size(2)),
                       self.conv1d.bias, self.activation, conv_state_indices=rows, validate_data=False)
                if not hasattr(self, '_acl18_packed_maps'):
                    self._acl18_packed_maps = prepare_packed(layout)
                update_packed(conv, arguments['a'][:1], arguments['b'][:1], self.A_log, self.dt_bias,
                              group, self._acl18_packed_maps, arguments['core_attn_out'][:1])
                if not getattr(self, '_acl18_packed_logged', False):
                    self._acl18_packed_logged = True
                    print_event('direct-events.jsonl', {'layer': layer, 'width': expected_width,
                                'payload_bytes': group.nbytes(), 'kernel': 'grouped-triton'})
                output = None
            else:
                self._acl18_inside = True
                try:
                    output = native(self, *args, **kwargs)
                finally:
                    self._acl18_inside = False
            if kd:
                core = kwargs['core_attn_out'] if 'core_attn_out' in kwargs else args[3]
                if not hasattr(self, '_acl18_gain'):
                    name = 'gain_packed' if ssra else 'gain_dense'
                    coefficient = torch.tensor(archive[layer][name], device=core.device, dtype=core.dtype)
                    if coefficient.shape != core.shape[-2:]:
                        raise RuntimeError('Incompatible readout gain shape.')
                    self._acl18_gain = coefficient
                core[:1].mul_(self._acl18_gain)
            size = state.numel() * state.element_size()
            if ssra:
                if direct_enabled and pending is not None:
                    packed = group
                else:
                    packed = layout.encode(state)
                    self._acl18_pending = slot, packed
                    state.zero_()
                size = packed.nbytes()
            if layer not in decode_seen:
                decode_seen.add(layer)
                print_event('decode-events.jsonl', {'layer': layer, 'state_shape': list(state.shape),
                             'payload_bytes': size, 'arena_bytes': self.kv_cache[1].numel() * state.element_size(),
                             'packed': ssra, 'kd': kd, 'gain_bytes': self._acl18_gain.numel() * 2 if kd else 0,
                             'native_arena_retained': True, 'decode_backend': self.gdn_decode_kernel,
                             'packed_fast_path': self.enable_packed_recurrent_decode})
            return output
        return wrapped

    def print_event(name, event):
        with (artifact/name).open('a') as stream:
            print(json.dumps(event), file=stream)

    cls.create_qkvz_proj = precision_projection
    cls.__init__ = init
    cls._forward_core = wrap(cls._forward_core)
    cls._forward_core_rocm = wrap(cls._forward_core_rocm)
    DefaultModelLoader.get_all_weights = edited_weights


if 'ACL18_PROFILE' in os.environ:
    install(os.environ['ACL18_PROFILE'], Path(os.environ['ACL18_RECIPE']),
            Path(os.environ['ACL18_ORIGINAL']), Path(os.environ['ACL18_RUN']))

from hcu_vllm_das.qwen4.worker_quant_audit import QuantizationAuditWorker as FullRecipeWorker
