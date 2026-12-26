"""Validate paired serving records and fit a three-plan PPO precision selector."""
from collections import Counter
from hashlib import sha256
from math import ceil, comb, exp
from pathlib import Path
from random import Random
from statistics import mean, median
import json

ROOT = Path(__file__).resolve().parent
PLANS = ("native", "decay", "readout")
WEIGHTS = (0.5, 0.3, 0.2)
SEEDS = (11, 23, 47, 89, 97)
NATIVE_BYTES = 30 * 32 * 128 * 128 * 4
MIXED_BYTES = 30 * (1824 * 128 * 2 + (4096 - 1824) * (128 + 4 * (128 // 32)))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read_jsonl(path):
    return [json.loads(row) for row in path.read_text().splitlines()]


def folder(plan):
    return ROOT / 'records' / 'study' / f'ssra-new-{plan}-triton'


def verify_runtime():
    runs = [json.loads((folder(plan) / 'run-record.json').read_text()) for plan in PLANS]
    assert len({run['physical_bus'] for run in runs}) == 3
    for key in ('model_revision', 'image_digest', 'device', 'checkpoint'):
        assert len({run[key] for run in runs}) == 1
    reference = runs[0]['serve_argv'].copy()
    port_index = reference.index('--port') + 1
    extension_index = reference.index('--worker-extension-cls') + 1
    for run in runs:
        flags = run['serve_argv'].copy()
        flags[port_index] = reference[port_index]
        flags[extension_index] = reference[extension_index]
        assert flags == reference
    for plan in PLANS[1:]:
        events = read_jsonl(folder(plan) / 'codec-events.jsonl')
        assert len(events) == len({event['layer'] for event in events}) == 30
        assert sum(event['packed_payload_bytes'] for event in events) == MIXED_BYTES
        assert sum(event['native_active_row_bytes'] for event in events) == NATIVE_BYTES
        assert all(event['native_arena_retained'] for event in events)
    assert not (folder('native') / 'codec-events.jsonl').exists()
    plans = [json.loads((ROOT / 'study' / file).read_text())
             for file in ('decay-new-rows.json', 'readout-rows.json')]
    decay, readout = plans
    assert decay['model_revision'] == readout['model_revision'] == runs[0]['model_revision']
    assert decay['calibration_sha256'] == readout['calibration_sha256']
    assert decay['group_size'] == readout['group_size'] == 32
    assert decay['layers'].keys() == readout['layers'].keys()
    assert len(decay['layers']) == 30
    for layer, a in decay['layers'].items():
        b = readout['layers'][layer]
        assert a['value_scales'] == b['value_scales'] and a['value_order'] == b['value_order']
        for plan in (a, b):
            rows = plan['fp16_rows']
            assert len(rows) == len(set(rows)) == 1824 and min(rows) >= 0 and max(rows) < 4096
        assert set(a['fp16_rows']) != set(b['fp16_rows'])


def verify_phase(phase, manifest):
    source = ROOT / f'ssra-{phase}.jsonl'
    assert digest(source) == manifest[phase]['sha256']
    cohort = read_jsonl(source)
    target_count = 6 if phase == 'dev' else 10
    assert len(cohort) == manifest[phase]['count'] == 14 * target_count
    ids = [row['id'] for row in cohort]
    assert len(set(ids)) == len(ids)
    assert set(Counter(row['category'] for row in cohort).values()) == {target_count}
    outputs = {}
    for plan in PLANS:
        measurement = json.loads((folder(plan) / f'{phase}.json').read_text())
        assert measurement['heldout_sha256'] == digest(source)
        assert measurement['scored_rows'] == len(cohort)
        assert (measurement['structured_prefix'], measurement['max_tokens'], measurement['concurrency']) == (True, 12, 1)
        results = measurement['requests']
        assert [row['id'] for row in results] == ids
        for row, gold in zip(results, cohort):
            assert row['correct'] == (row['prediction'] == gold['answer'])
            assert row['latency_ms'] > 0
        assert abs(measurement['accuracy'] - mean(row['correct'] for row in results)) < 1e-10
        outputs[plan] = results
    return set(ids), outputs


def summarize(outputs, acc_reference):
    summary = {}
    latency_reference = mean(row['latency_ms'] for row in outputs['native'])
    for plan, rows in outputs.items():
        latency = sorted(row['latency_ms'] for row in rows)
        payload = NATIVE_BYTES if plan == 'native' else MIXED_BYTES
        saving = 1 - payload / NATIVE_BYTES
        gain = max(0, 1 - mean(latency) / latency_reference)
        reward = [WEIGHTS[0] * row['correct'] / acc_reference + WEIGHTS[1] * saving + WEIGHTS[2] * gain for row in rows]
        summary[plan] = {
            'correct': sum(row['correct'] for row in rows),
            'parsed': sum(row['prediction'] is not None and row['prediction'] != '' for row in rows),
            'n': len(rows), 'bytes': payload, 'mean_ms': mean(latency),
            'median_ms': median(latency), 'p95_ms': latency[ceil(0.95 * len(rows)) - 1],
            'reward': mean(reward), 'request_rewards': reward,
        }
    return summary


def softmax(logits):
    weights = [exp(logit - max(logits)) for logit in logits]
    return [weight / sum(weights) for weight in weights]


def train_ppo(dev, seed):
    """Categorical actor, scalar critic, one-step buffered outcomes, exact gradients."""
    rng = Random(seed)
    logits = [0.0] * len(PLANS)
    value = 0.0
    for _ in range(150):
        old = softmax(logits)
        actions = rng.choices(range(len(PLANS)), weights=old, k=252)
        rewards = [rng.choice(dev[PLANS[action]]['request_rewards']) for action in actions]
        advantages = [reward - value for reward in rewards]
        for _ in range(4):
            current = softmax(logits)
            gradient = [0.0] * len(PLANS)
            for action, advantage in zip(actions, advantages):
                ratio = current[action] / old[action]
                clipped = (advantage > 0 and ratio > 1.2) or (advantage < 0 and ratio < 0.8)
                if clipped:
                    continue
                for index, probability in enumerate(current):
                    gradient[index] += advantage * ratio * ((index == action) - probability)
            logits = [logit + 0.3 * step / len(actions) for logit, step in zip(logits, gradient)]
        value += 0.1 * (mean(rewards) - value)
    prob = softmax(logits)
    return {'seed': seed, 'probabilities': dict(zip(PLANS, prob)),
            'plan': PLANS[max(range(len(PLANS)), key=prob.__getitem__)]}


def paired(left, right):
    favor_left = sum(a['correct'] and not b['correct'] for a, b in zip(left, right))
    favor_right = sum(b['correct'] and not a['correct'] for a, b in zip(left, right))
    discordant = favor_left + favor_right
    probability = min(1.0, 2 * sum(comb(discordant, k) for k in range(min(favor_left, favor_right) + 1)) / (2**discordant))
    return {'favor_left': favor_left, 'favor_right': favor_right, 'mcnemar_p': probability}


def main():
    verify_runtime()
    manifest = json.loads((ROOT / 'cohort.json').read_text())
    dev_ids, dev_rows = verify_phase('dev', manifest)
    acc_reference = mean(row['correct'] for row in dev_rows['native'])
    dev = summarize(dev_rows, acc_reference)
    policies = [train_ppo(dev, seed) for seed in SEEDS]
    selector = {
        'policies': policies, 'selected_plan': policies[0]['plan'],
        'exhaustive_dev_argmax': max(PLANS, key=lambda plan: dev[plan]['reward']),
        'fit_hashes': {plan: digest(folder(plan) / 'dev.json') for plan in PLANS},
        'weights': WEIGHTS, 'native_dev_accuracy': acc_reference,
    }
    (ROOT / 'policy.json').write_text(json.dumps(selector, indent=2) + '\n')
    test_ids, test_rows = verify_phase('test', manifest)
    assert dev_ids.isdisjoint(test_ids)
    test = summarize(test_rows, acc_reference)
    comparisons = {f'{left}_vs_{right}': paired(test_rows[left], test_rows[right])
                   for left, right in (('readout', 'native'), ('readout', 'decay'), ('decay', 'native'))}
    for results in (dev, test):
        for values in results.values():
            del values['request_rewards']
    live = json.loads((folder(selector['selected_plan']) / 'policy-live.json').read_text())
    assert live['heldout_sha256'] == manifest['test']['sha256']
    original = test_rows[selector['selected_plan']]
    assert len(live['requests']) == len(original)
    fields = ('id', 'prediction', 'correct')
    for first, second in zip(original, live['requests']):
        assert all(first[field] == second[field] for field in fields)
    live_summary = {'n': len(original), 'identical_parser_outcomes': len(original),
                    'correct': sum(row['correct'] for row in live['requests']),
                    'mean_ms': live['mean_latency_ms'],
                    'p95_ms': live['p95_latency_ms_nearest_rank']}
    result = {'selected_endpoint_repeat': live_summary, 'dev': dev, 'test': test, 'paired_test': comparisons, 'selector': selector}
    (ROOT / 'analysis.json').write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
