# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Benchmark of a jitted MLP forward pass (evaluation fixture; not executed)."""

import time

import jax
import jax.numpy as jnp


@jax.jit
def forward(params, x):
    for w in params:
        x = jax.nn.relu(x @ w)
    return x


def main():
    keys = jax.random.split(jax.random.PRNGKey(0), 5)
    params = [jax.random.normal(k, (4096, 4096), dtype=jnp.bfloat16) for k in keys[:4]]
    x = jax.random.normal(keys[4], (8192, 4096), dtype=jnp.bfloat16)

    start = time.perf_counter()
    for _ in range(100):
        y = forward(params, x)
    elapsed = time.perf_counter() - start
    print(f"forward: {elapsed / 100 * 1e3:.3f} ms/iter")
    return y


if __name__ == "__main__":
    main()
