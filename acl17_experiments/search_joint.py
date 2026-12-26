"""Compare equal-budget proposal policies over measured factorial replay grids."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import statistics

import torch
from torch import nn
from torch.distributions import Categorical

SEEDS = (124, 376, 552, 860, 914)
HORIZON = 6
ROLLOUTS = 256


def load(directory):
    measurements = []
    signatures = []
    for index in range(4):
        path = directory / f'grid-{index}.jsonl'
        raw = path.read_bytes()
        meta, *rows = map(json.loads, raw.splitlines())
        assert meta['shard'] == index
        signatures.append({'sha256': hashlib.sha256(raw).hexdigest(), **meta})
        measurements.extend(rows)
    assert sorted(row['ordinal'] for row in measurements) == list(range(30))
    for row in measurements:
        assert set(row['recipes']) == {f'{p:04b}' for p in range(16)}
        assert all(math.isfinite(v) and v >= 0 for candidate in row['recipes'].values()
                   for v in candidate.values())
    assert all(s['stream_sha256'] == signatures[0]['stream_sha256'] for s in signatures)
    return sorted(measurements, key=lambda row: row['ordinal']), signatures


def feature(grid, code, split='development'):
    reference, row = grid['0000'], grid[f'{code:04b}']
    quality = (1 + reference[f'{split}_nmse']) / (1 + row[f'{split}_nmse'])
    total = lambda r: r['weight_bytes'] + r['state_payload_bytes'] + r['adapter_bytes']
    size = 1 - total(row) / total(reference)
    latency = max(0, 1 - row['ms'] / reference['ms'])
    return quality, size, latency


def reward(grid, code, split='development'):
    return sum(value * weight for value, weight in zip(feature(grid, code, split), (.5, .3, .2)))


def state(grid, code, visited):
    flags = tuple(float(i == '1') for i in f'{code:04b}')
    availability = tuple(float(p not in visited) for p in range(16))
    return torch.tensor((*flags, *feature(grid, code), len(visited) / (HORIZON + 1), *availability))


class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = nn.Sequential(nn.Linear(24, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU())
        self.actor = nn.Linear(64, 4)
        self.critic = nn.Linear(64, 1)

    def forward(self, observation, mask):
        hidden = self.backbone(observation)
        logits = self.actor(hidden).masked_fill(~mask, float('-inf'))
        return Categorical(logits=logits), self.critic(hidden).squeeze(-1)


def neighbors(code):
    return tuple(code ^ (1 << j) for j in range(3, -1, -1))


@torch.no_grad()
def rollout(policy, grid, sample):
    current = 0
    visited = [current]
    trajectory = []
    for _ in range(HORIZON):
        choices = neighbors(current)
        mask = torch.tensor([code not in visited for code in choices])
        if not mask.any():
            break
        observation = state(grid, current, visited)
        distribution, value = policy(observation, mask)
        action = distribution.sample() if sample else distribution.logits.argmax()
        current = choices[action.item()]
        visited.append(current)
        trajectory.append((observation, mask, action, distribution.log_prob(action), value, reward(grid, current)))
    return visited, trajectory


def train(training, seed):
    torch.manual_seed(seed)
    rng = random.Random(seed)
    policy = Policy()
    optimizer = torch.optim.Adam(policy.parameters(), lr=3e-4)
    n_queries = 0
    for _ in range(ROLLOUTS // 16):
        samples = []
        for episode in range(16):
            grid = rng.choice(training)
            _, path = rollout(policy, grid, True)
            n_queries += len(path)
            next_value = advantage = 0.0
            for obs, mask, action, old, val, measured in reversed(path):
                delta = measured + .99 * next_value - val.item()
                advantage = delta + .99 * .95 * advantage
                samples.append((obs, mask, action, old, advantage, advantage + val.item()))
                next_value = val.item()
        obs, masks, actions, old, advantages, targets = zip(*samples)
        obs, masks, actions, old = map(torch.stack, (obs, masks, actions, old))
        advantages, targets = torch.tensor(advantages), torch.tensor(targets)
        advantages = (advantages - advantages.mean()) / advantages.std().clamp_min(1e-8)
        for _ in range(4):
            distribution, values = policy(obs, masks)
            ratio = (distribution.log_prob(actions) - old).exp()
            actor = torch.minimum(ratio * advantages, ratio.clamp(.8, 1.2) * advantages)
            loss = -actor.mean() + .5 * (values - targets).square().mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return policy, n_queries


def evaluate(grid, trajectory):
    def select(path):
        return max(path, key=lambda code: (reward(grid, code), -code))
    best = select(trajectory)
    oracle = select(range(16))
    return {'codes': [f'{p:04b}' for p in trajectory], 'winner': f'{best:04b}',
            'development_reward': reward(grid, best), 'test_reward': reward(grid, best, 'test'),
            'development_regret': reward(grid, oracle) - reward(grid, best),
            'test_nmse': grid[f'{best:04b}']['test_nmse'],
            'test_reward_by_budget': [reward(grid, select(trajectory[:1 + budget]), 'test')
                                      for budget in (2, 4, HORIZON)]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('grid_dir', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    measurements, signatures = load(args.grid_dir)
    training = [r['recipes'] for r in measurements if r['ordinal'] % 5 != 4]
    testing = [r for r in measurements if r['ordinal'] % 5 == 4]
    outcomes = []
    for seed in SEEDS:
        policy, train_queries = train(training, seed)
        rng = random.Random(seed)
        for row in testing:
            grid = row['recipes']
            priority = sorted(range(1, 16), key=lambda code: (code.bit_count(), -code))
            ppo, _ = rollout(policy, grid, False)
            shuffled = rng.sample(list(range(1, 16)), HORIZON)
            graph = [0]
            while len(graph) <= HORIZON:
                moves = [code for code in neighbors(graph[-1]) if code not in graph]
                if not moves:
                    break
                graph.append(rng.choice(moves))
            visits = {'ppo': ppo, 'random_grid': [0, *shuffled], 'random_edits': graph,
                      'enumeration_prefix': [0, *priority[:HORIZON]], 'fixed_all': [0, 15],
                      'exhaustive_oracle': list(range(16))}
            outcomes.append({'seed': seed, 'layer': row['ordinal'], 'training_queries': train_queries,
                             **{method: evaluate(grid, path) for method, path in visits.items()}})
    methods = tuple(visits)
    summary = {method: {field: statistics.mean(r[method][field] for r in outcomes) for field in
                        ('development_reward', 'test_reward', 'development_regret', 'test_nmse')}
               for method in methods}
    for method in methods:
        summary[method]['new_candidates'] = statistics.mean(len(r[method]['codes']) - 1 for r in outcomes)
        summary[method]['test_reward_by_budget'] = [statistics.mean(r[method]['test_reward_by_budget'][j]
                for r in outcomes) for j in range(3)]
    args.output.write_text(json.dumps({'scope': 'PPO on previously measured trained-layer replay grids',
        'horizon': HORIZON, 'train_rollouts_per_seed': ROLLOUTS, 'torch': str(torch.__version__),
        'heldout_ordinals': [r['ordinal'] for r in testing], 'grid_signatures': signatures,
        'outcomes': outcomes, 'summary': summary}, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
