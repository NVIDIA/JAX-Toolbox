# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Training loop (evaluation fixture; not executed)."""

import jax
import numpy as np

from pipeline import batches, init_state, train_step  # train_step is jax.jit-compiled


def main():
    state = init_state(jax.random.PRNGKey(0))
    best = float("inf")
    history = []
    for step, batch in enumerate(batches()):
        state, loss, grad_norm = train_step(state, batch)
        loss_value = float(loss)
        history.append(np.asarray(grad_norm))
        if loss_value < best:
            best = loss_value
        if step == 199:
            break
    return best, history


if __name__ == "__main__":
    main()
