# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Language-model training loop (evaluation fixture; not executed)."""

import jax
import optax

from data import load_batches  # yields {"tokens": int32[32, L], "mask": float32[32, L]}
from model import init_model, loss_fn

optimizer = optax.adamw(3e-4)


@jax.jit
def train_step(params, opt_state, tokens, mask):
    loss, grads = jax.value_and_grad(loss_fn)(params, tokens, mask)
    updates, opt_state = optimizer.update(grads, opt_state, params)
    return optax.apply_updates(params, updates), opt_state, loss


def main():
    params = init_model(jax.random.PRNGKey(0))
    opt_state = optimizer.init(params)
    # Each batch is padded only to its own longest sequence, so L changes per batch.
    for step, batch in enumerate(load_batches("train", batch_size=32)):
        params, opt_state, loss = train_step(
            params, opt_state, batch["tokens"], batch["mask"]
        )
        if step == 39:
            break


if __name__ == "__main__":
    main()
