# SPDX-License-Identifier: MIT
"""Central reference: the demo's MLP trained on pooled visits, without federation or noise.

Two groups are pooled: the 256 demo people, and all the participants. Training stops early on
the public validation cohort and the model is scored on the held-out test cohort. Writes
results/central.json.

    uv run python scripts/central.py
"""

from __future__ import annotations

import json
import tomllib
from pathlib import Path

import numpy as np
import torch

from twin_privacy_receipts.tasks import diabetes_mlp as task

ROOT = Path(__file__).resolve().parent.parent
SEEDS, MAX_EPOCHS, PATIENCE, LR, BATCH = 5, 200, 10, 0.1, 64


def train(x: torch.Tensor, y: torch.Tensor, seed: int, val, test) -> float:
    """Trains one model with early stopping on the validation AUROC.

    Args:
        x: The pooled, scaled features.
        y: The pooled labels.
        seed: The seed of the model's initialisation and of each epoch's shuffling.
        val: The public validation loader, for early stopping.
        test: The held-out test loader.

    Returns:
        The test AUROC of the epoch with the best validation AUROC. Training stops after
        "PATIENCE" epochs without a better one, or at "MAX_EPOCHS".
    """
    model = task.new_model(seed)
    best, state, bad = -1.0, None, 0
    for epoch in range(MAX_EPOCHS):
        task.train_local(model, x, y, epochs=1, lr=LR, seed=seed * 1000 + epoch, batch_size=BATCH)
        auroc = task.evaluate(model, val)["auroc"]
        if auroc > best:
            best, state, bad = auroc, {k: w.clone() for k, w in model.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    model.load_state_dict(state)
    return task.evaluate(model, test)["auroc"]


def main() -> None:
    """Trains "SEEDS" models per group, prints the mean and spread, writes results/central.json."""
    data = str(ROOT / "data")
    scenario = tomllib.loads((ROOT / "scenario.toml").read_text())
    alpha = scenario.get("data", {}).get("dirichlet_alpha")
    table = task.load_table(str(Path(data) / "participants.csv"))
    mean, std = task.scaling(data)
    val, test = task.public_loader(data, "validation"), task.public_loader(data, "test")
    groups = {"the 256 demo people": task.select_participants(data, 256, 2026, alpha=alpha),
              "all participants": list(table)}
    out = {}
    for name, people in groups.items():
        x = np.concatenate([table[p][0] for p in people])
        y = np.concatenate([table[p][1] for p in people])
        xt, yt = torch.from_numpy((x - mean) / std), torch.from_numpy(y)
        scores = [train(xt, yt, 2026 + s, val, test) for s in range(SEEDS)]
        out[name] = {"people": len(people), "visits": int(len(y)), "auroc_mean": round(float(np.mean(scores)), 4),
                     "auroc_sd": round(float(np.std(scores, ddof=1)), 4), "per_seed": [round(s, 4) for s in scores]}
        print(f"{name:20} {len(people):4} people {len(y):6} visits  test AUROC "
              f"{np.mean(scores):.3f} ± {np.std(scores, ddof=1):.3f}")
    (ROOT / "results" / "central.json").write_text(json.dumps(
        {"what": "the demo's MLP trained centrally on pooled visits, no noise, early stopping on the public "
                 f"validation cohort (patience {PATIENCE}), SGD lr {LR}, batch {BATCH}, {SEEDS} seeds",
         "dirichlet_alpha": alpha, "results": out}, indent=1) + "\n")


if __name__ == "__main__":
    main()
