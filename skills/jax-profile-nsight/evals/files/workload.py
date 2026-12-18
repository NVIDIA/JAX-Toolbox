# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Project snapshot supplied for report-only preservation checks."""

import jax
import jax.numpy as jnp


@jax.jit
def projection_step(x, weights):
    return jnp.tanh(x @ weights)
