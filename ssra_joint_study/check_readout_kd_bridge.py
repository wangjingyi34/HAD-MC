"""Exercise the deployment wrapper with its actual plan and gains and a local fake vLLM core."""
import importlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parent
META = SimpleNamespace(num_prefills=0, num_decodes=1, num_actual_tokens=1,
                       non_spec_state_indices_tensor=torch.tensor([0]), spec_sequence_masks=None)


class StubCore:
    def __init__(self, layer):
        self.prefix = f'language_model.model.layers.{layer}.linear_attn'
        self.num_v_heads = 32
        self.tp_size = 1
        self.kv_cache = (None, torch.zeros(1, 32, 128, 128))

    def _forward_core(self, mixed_qkv, b, a, core_attn_out):
        self.kv_cache[1][0].add_(0.004)
        core_attn_out.fill_(1.0)

    def _forward_core_rocm(self, qkvz, ba, z_out, core_attn_out):
        self._forward_core(qkvz, ba, z_out, core_attn_out)


def main():
    names = ('vllm.forward_context',
             'vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn')
    context, module = map(ModuleType, names)
    module.QwenGatedDeltaNetAttention = StubCore
    context.get_forward_context = lambda: fake_context
    with tempfile.TemporaryDirectory() as temp:
        study = Path(temp)
        for key in ('readout-rows.json', 'ssra-kd-fit/readout-kd-gains.json'):
            dest = study / key
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / 'study' / key, dest)
        target = study / 'test'
        env = {'HADMC_GDN_MODE': 'readout', 'HADMC_PHASE_DIR': str(target),
               'HADMC_ENABLE_READOUT_KD': '1', 'HADMC_W8A8': '0'}
        with patch.dict(sys.modules, dict(zip(names, (context, module)))), patch.dict(os.environ, env):
            importlib.import_module('vllm_readout_kd_bridge')
        gains = json.loads((study / 'ssra-kd-fit/readout-kd-gains.json').read_text())['gains']
        for layer, gain in gains.items():
            core = StubCore(layer)
            fake_context.attn_metadata = {core.prefix: META}
            output = torch.empty(1, 32, 128, dtype=torch.bfloat16)
            core._forward_core(None, None, None, output)
            assert output.eq(1).all(), 'The first decode must remain unchanged'
            core._forward_core(None, None, None, output)
            assert torch.equal(output[0], torch.tensor(gain, dtype=torch.bfloat16))
        for name, nbytes, key in (('codec', 794112, 'packed_payload_bytes'),
                                   ('kd', 8192, 'gain_bytes')):
            events = [json.loads(row) for row in (target / f'{name}-events.jsonl').read_text().splitlines()]
            assert len(events) == 30 and all(row[key] == nbytes for row in events)
        print('30 layer plans: exact gain, identity before packed decode, unchanged payload')


fake_context = SimpleNamespace(attn_metadata={})
if __name__ == '__main__':
    main()
