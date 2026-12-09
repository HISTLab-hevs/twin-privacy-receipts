# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 HISTLab-hevs
"""Global RNG seeding for the GP engine, so each round's search can be seeded."""

import random

import numpy as np
import torch


def set_global_seed(seed, deterministic=False):
    """Seeds every global RNG the GP engine draws from, for reproducibility.

    These are Python's "random" module, NumPy's global generator, Torch on CPU and, if CUDA
    is available, Torch on every GPU.

    Args:
        seed: Integer seed value. If None, no seeding is performed.
        deterministic: If True, also make cuDNN deterministic and turn off its benchmark mode
            (may slow down training).
    """
    if seed is None:
        return

    # Cast to int to ensure valid seed type
    seed = int(seed)

    # Seed Python's random module
    random.seed(seed)

    # Seed NumPy
    np.random.seed(seed)

    # Seed Torch CPU
    torch.manual_seed(seed)

    # Seed Torch CUDA if available
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # Optionally enable deterministic behavior in Torch
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
