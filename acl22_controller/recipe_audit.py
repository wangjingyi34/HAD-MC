"""Recompute reward terms and trace coverage from the archived HAD-MC grids."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import mean


OPERATORS = ("LPQ", "GSP", "SSRA", "KD")
WEIGHTS = (0.5, 0.3, 0.2)
METHODS = {
    "ppo": "transferred_ppo",
    "random_edits": "random_local",
    "random_grid": "random_grid",
    "enumeration_prefix": "systematic",
}


def load(path):
    return json.loads(path.read_text())


def reward_terms(grid, key, split):
    baseline, candidate = grid["0000"], grid[key]
    quality = candidate["splits"][split]["correct"] / baseline["splits"][split]["correct"]
    footprint = 1 - candidate["state_payload_mib"] / baseline["state_payload_mib"]
    time = max(0, 1 - candidate["splits"]["timed"]["mean_ms"] / baseline["splits"]["timed"]["mean_ms"])
    terms = [w * value for w, value in zip(WEIGHTS, (quality, footprint, time))]
    return {"quality": terms[0], "footprint": terms[1], "latency": terms[2], "total": sum(terms)}


def edit_counts(paths):
    changes = Counter()
    for path in paths:
        assert path[0] == "0000" and len(path) == len(set(path))
        for old, new in zip(path, path[1:]):
            edited = [op for op, a, b in zip(OPERATORS, old, new) if a != b]
            assert len(edited) == 1
            changes.update(edited)
    return {op: changes[op] for op in OPERATORS}


def audit(root):
    block = load(root / "acl17_experiments/data/ppo-full.json")
    serving = load(root / "acl18_service/data/summary.json")
    grid = serving["grids"]
    assert set(grid) == {f"{i:04b}" for i in range(16)}
    block_outcomes, serving_outcomes = block["outcomes"], serving["policy"]
    block_paths = [row["ppo"]["codes"] for row in block_outcomes]
    serving_paths = [row["transferred_ppo"]["path"] for row in serving_outcomes]
    assert all(len(path) == 7 for path in block_paths + serving_paths)

    comparisons = {}
    for method, counterpart in METHODS.items():
        block_values = [
            mean(row[method]["test_reward_by_budget"][j] for row in block_outcomes)
            for j in range(3)
        ]
        test_values = []
        for row in serving_outcomes:
            visited = row[counterpart]["path"]
            best = max(visited, key=lambda code: (reward_terms(grid, code, "development")["total"], -int(code, 2)))
            assert best == row[counterpart]["winner"]
            measured = reward_terms(grid, best, "test")["total"]
            assert abs(measured - row[counterpart]["test_reward"]) < 1e-12
            test_values.append(measured)
        comparisons[method] = {"blocks_at_2_4_6": block_values, "serving_at_6": mean(test_values)}

    scores = {key: reward_terms(grid, key, "development") for key in grid}
    winner = max(scores, key=lambda code: (scores[code]["total"], -int(code, 2)))
    assert winner == "0011"
    assert {case["full_grid"]["winner"] for case in serving_outcomes} == {winner}
    by_seed = sorted(serving_outcomes, key=lambda row: row["seed"])
    first_kd = next(row for row in by_seed if edit_counts([row["transferred_ppo"]["path"]])["KD"])
    example_traces = []
    for row in (by_seed[0], first_kd):
        trace = row["transferred_ppo"]
        example_traces.append({
            "seed": row["seed"],
            "path": trace["path"],
            "winner": trace["winner"],
            "development_rewards": [scores[code]["total"] for code in trace["path"]],
        })
    return {
        "profile_order": OPERATORS,
        "example_serving_traces": example_traces,
        "block_trials": len(block_paths),
        "serving_trials": len(serving_paths),
        "ppo_block_edit_counts": edit_counts(block_paths),
        "ppo_serving_edit_counts": edit_counts(serving_paths),
        "held_out_rewards": comparisons,
        "full_grid_development_winner": winner,
        "development_reward_terms": scores,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive_root", type=Path, help="Directory containing acl17_experiments and acl18_service.")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    data = audit(args.archive_root)
    args.out.write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main()
