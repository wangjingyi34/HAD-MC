"""Recompute the four recurrent-composition rows from archived per-block records."""
from hashlib import sha256
from pathlib import Path
from statistics import mean
import json

ROOT = Path(__file__).resolve().parent
CALIBRATION = ROOT / 'study' / 'ssra-kd-fit'
VARIANTS = ('ssra', 'ssra_kd', 'ssra_gsp_proxy', 'ssra_gsp_proxy_kd')


def payload(width):
    return 30 * width * (2 * 1824 + (1 + 4 / 32) * (4096 - 1824)) / (2**20)


def main():
    ablation = json.loads((CALIBRATION / 'ablation.json').read_text())
    adapter = json.loads((CALIBRATION / 'readout-kd-gains.json').read_text())
    row_path = ROOT / 'study' / 'readout-rows.json'
    row_plan = json.loads(row_path.read_text())
    assert ablation['row_plan_sha256'] == adapter['row_plan_sha256'] == sha256(row_path.read_bytes()).hexdigest()
    assert ablation['model_revision'] == adapter['model_revision'] == row_plan['model_revision']
    assert ablation['fit_sha256'] == adapter['fit_sha256']
    assert ablation['fit_sha256'] not in ablation['heldout_sha256'] + row_plan['calibration_sha256']
    layers = ablation['layers']
    assert len(layers) == 30 and layers.keys() == adapter['gains'].keys() == row_plan['layers'].keys()
    for name, record in layers.items():
        gain = adapter['gains'][name]
        selected = record['value_indices_for_96_channel_proxy']
        assert len(gain) == len(selected) == 32
        assert all(len(channels) == len(set(channels)) == 96 and min(channels) >= 0 and max(channels) < 128
                   for channels in selected)
        assert all(len(head) == 128 and all(0.75 <= value <= 1.25 for value in head) for head in gain)
    results = {key: {'payload_MiB': payload(96 if 'gsp' in key else 128)} for key in VARIANTS}
    for length in ('384', '768'):
        per_layer = [record['nmse'][length] for record in layers.values()]
        for key in VARIANTS:
            results[key][length] = {'mean_nmse_times_1000': 1000 * mean(row[key] for row in per_layer),
                                    'lower_than_ssra_layers': sum(row[key] < row['ssra'] for row in per_layer)}
    (ROOT / 'kd-analysis.json').write_text(json.dumps(results, indent=2) + '\n')


if __name__ == '__main__':
    main()
