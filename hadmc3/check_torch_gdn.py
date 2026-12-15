"""Compare the Torch adapter with the NumPy recurrence reference on CPU or HIP."""
import argparse

import numpy as np
import torch

from loop_compression import gated_delta_step, pack_state
from torch_gdn import RecurrentStateCache


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    rng = np.random.default_rng(17)
    precisions = ["int8", "fp32", "fp16", "int8"]
    width, value_width, batch = 8, 16, 2
    cache = RecurrentStateCache(batch=batch, key_width=width, value_width=value_width,
                                precisions=precisions, device=args.device)
    expected = [
        [pack_state(np.zeros((width, value_width), np.float32), p) for p in precisions]
        for _ in range(batch)
    ]
    assert cache.storage_bytes == batch * width * (2 * (value_width + 4) + 6 * value_width)
    for _ in range(12):
        query = rng.normal(0, 0.1, (batch, len(precisions), width)).astype(np.float32)
        key = rng.normal(0, 0.1, query.shape).astype(np.float32)
        value = rng.normal(0, 0.3, (batch, len(precisions), value_width)).astype(np.float32)
        decay = rng.uniform(0.9, 1, query.shape[:2]).astype(np.float32)
        beta = rng.uniform(0, 1, query.shape[:2]).astype(np.float32)
        actual = cache.step(*(torch.as_tensor(x, device=args.device) for x in (query, key, value, decay, beta)))
        target = np.empty_like(value)
        for b in range(batch):
            for h, precision in enumerate(precisions):
                target[b, h], expected[b][h] = gated_delta_step(
                    query[b, h], key[b, h], value[b, h], decay[b, h], beta[b, h], expected[b][h], precision,
                )
        np.testing.assert_allclose(actual.cpu().numpy(), target, atol=5e-6, rtol=1e-4)
    print(f"PyTorch gated-delta packed state agrees with reference on {args.device}.")


if __name__ == "__main__":
    main()
