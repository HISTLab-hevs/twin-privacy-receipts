# SPDX-License-Identifier: MIT
"""Tasks: what is trained, on which data, and how it is scored.

Everything that protects people (the device's guard, the ledger, the accountant, the
coordinator's receipts and the independent checker) is the same for every task. A task
is a module in this package, named by the run configuration's "task" key, that provides:

    new_model_from_config(cfg)              initial model for this run
    to_numpy(model), from_numpy(arrays)     model <-> named arrays (what devices send)
    select_participants(data_dir, n, seed, alpha)
                                            the people in the run, one per client; alpha is the
                                            Dirichlet concentration of their label mix (non-IID)
    participant_data(data_dir, person)      one person's training data; it never leaves
                                            their device
    train_local(model, *data, epochs, lr, seed)
                                            local training; the same seed must give the same
                                            model, as the attack on real records repeats it
    public_loader(data_dir, split, limit)   public "validation" and "test" data
    evaluate(model, loader)                 metrics, at least "auroc", "accuracy", "loss" and
                                            "majority" (the share of the larger class, which
                                            the demo prints next to the accuracy)

The model is a torch.nn.Module (FedGP loads its evolved weights into it).

"diabetes_mlp" is the demo's task.
"""

from __future__ import annotations

import importlib
from types import ModuleType


def load(name: str) -> ModuleType:
    """Imports a task module of this package.

    Args:
        name: The module's name, e.g. "diabetes_mlp" (the "task" key of the run configuration).

    Returns:
        The task module.
    """
    return importlib.import_module(f"{__name__}.{name}")
