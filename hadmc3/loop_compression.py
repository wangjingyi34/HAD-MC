"""Gated-delta reference harness for HAD-MC's recurrent state compression."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PackedState:
    values: np.ndarray
    scales: np.ndarray | None = None

    @property
    def nbytes(self):
        return self.values.nbytes + (0 if self.scales is None else self.scales.nbytes)

    def unpack(self):
        values = self.values.astype(np.float32, copy=False)
        return values if self.scales is None else values * self.scales


def pack_state(state, precision):
    if precision in ("fp32", "fp16"):
        return PackedState(state.astype(precision.replace("fp", "float")))
    if precision != "int8":
        raise ValueError(f"Unknown state precision: {precision}")
    scales = np.max(np.abs(state), axis=-1, keepdims=True) / np.float32(127)
    scales[scales == 0] = 1
    values = np.rint(state / scales).clip(-127, 127).astype(np.int8)
    return PackedState(values, scales)


def normalize(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


def gated_delta_step(query, key, value, decay, beta, packed, state_precision):
    """Update a packed K-by-V state for one value head.

    Inputs are backend-projected vectors. Apply the checkpoint's query/key
    normalization, scaling and head mapping before calling this reference
    function. Decay is already exponentiated and beta is already activated.
    """
    state = packed.unpack()
    query, key, value = (np.asarray(x, dtype=np.float32) for x in (query, key, value))
    if state.ndim != 2 or query.shape != key.shape or state.shape != (key.size, value.size):
        raise ValueError("Expected same-width query/key and a K-by-V recurrent state.")
    if query.ndim != 1 or value.ndim != 1:
        raise ValueError("Use one value head per call.")
    decayed = np.float32(decay) * state
    residual = value - key @ decayed
    updated = decayed + np.float32(beta) * np.outer(key, residual)
    return query @ updated, pack_state(updated, state_precision)


def run_head(inputs, weights, state_precision, weight_precision):
    """Run a single token stream, storing packed state between recurrent steps."""
    projections = weights if weight_precision == "fp32" else pack_state(weights, weight_precision).unpack()
    embedded = inputs @ projections
    query, key, value = np.split(embedded, 3, axis=-1)
    query, key = normalize(query), normalize(key)
    width = query.shape[-1]
    packed = pack_state(np.zeros((width, width), dtype=np.float32), state_precision)
    output = []
    for q, k, v in zip(query, key, value, strict=True):
        current, packed = gated_delta_step(q, k, v, 0.985, 0.65, packed, state_precision)
        output.append(current)
    return np.stack(output), packed


def trajectory_error(result, reference):
    """Score worst quarter of a rollout to expose accumulating recurrence error."""
    result_chunks = np.array_split(result, 4)
    reference_chunks = np.array_split(reference, 4)
    return max(
        float(np.sum((out - target) ** 2) / max(float(np.sum(target ** 2)), 1e-12))
        for out, target in zip(result_chunks, reference_chunks, strict=True)
    )


def calibrate(streams, weights, state_budget, total_budget, weight_precisions=("fp32", "int8")):
    """Select a feasible joint policy using training-side rollout errors only.

    Each head is evaluated using the same calibration streams and teacher.
    Independent head errors are aggregated by the worst selected head. State
    byte cost includes scales and is taken from actual packed buffers.
    """
    state_precisions = ("fp32", "fp16", "int8")
    width = weights.shape[-1] // 3
    zero_state = np.zeros((width, width), dtype=np.float32)
    costs = {precision: pack_state(zero_state, precision).nbytes for precision in state_precisions}
    teachers = [[run_head(stream, head, "fp32", "fp32")[0] for stream in streams] for head in weights]
    choices = []
    for weight_precision in weight_precisions:
        scores = [
            {
                precision: max(
                    trajectory_error(run_head(stream, head, precision, weight_precision)[0], target)
                    for stream, target in zip(streams, head_targets, strict=True)
                )
                for precision in state_precisions
            }
            for head, head_targets in zip(weights, teachers, strict=True)
        ]
        weight_bytes = sum(pack_state(head, weight_precision).nbytes for head in weights)
        # Feasibility at a maximum error threshold decomposes by head.
        thresholds = sorted({score for head_scores in scores for score in head_scores.values()})
        for threshold in thresholds:
            eligible = [
                [precision for precision in state_precisions if head_scores[precision] <= threshold]
                for head_scores in scores
            ]
            if any(not head_choices for head_choices in eligible):
                continue
            plan = tuple(
                min(head_choices, key=lambda precision: (costs[precision], head_scores[precision]))
                for head_choices, head_scores in zip(eligible, scores, strict=True)
            )
            state_bytes = sum(costs[precision] for precision in plan)
            if state_bytes <= state_budget and state_bytes + weight_bytes <= total_budget:
                errors = [head_score[precision] for head_score, precision in zip(scores, plan, strict=True)]
                choices.append((max(errors), state_bytes + weight_bytes, float(np.mean(errors)),
                                state_bytes, weight_precision, plan))
                break
    if not choices:
        raise ValueError("No recurrent-state configuration fits the requested byte budget.")
    worst, total_bytes, mean, state_bytes, weight_precision, plan = min(choices)
    return {
        "state_precision_by_head": plan,
        "weight_precision": weight_precision,
        "state_bytes": state_bytes,
        "total_payload_bytes": total_bytes,
        "calibration_worst_quarter_nmse": worst,
        "calibration_mean_head_nmse": mean,
    }
