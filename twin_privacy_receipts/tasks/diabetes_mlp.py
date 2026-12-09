# SPDX-License-Identifier: MIT
"""The demo's task: a small MLP on synthetic visits (see tasks/__init__.py).

The task: from one adult visit (age, sex, BMI, systolic and diastolic blood pressure),
predict whether the synthetic person has an active prediabetes or type 2 diabetes
diagnosis on that date. Data come from Synthea v4.0.0 (see data/README.md).

Feature scaling uses constants computed from the public validation cohort, never from
a participant's own data, so scaling itself reveals nothing about them.
"""

from __future__ import annotations

import csv
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

FEATURES = ["age", "male", "bmi", "sbp", "dbp"]
HIDDEN = 256


class Net(nn.Module):
    """Small MLP: 5 features, one hidden layer (ReLU), 2 output logits.

    Each hidden unit adds 8 parameters (5 input weights, 1 bias, 2 output weights) and the
    output layer has 2 biases, so an update has 8 * hidden + 2 numbers: 2,050 with the default
    256 units.

    Attributes:
        hidden: The hidden layer.
        out: The output layer.
    """

    def __init__(self, hidden: int = HIDDEN) -> None:
        super().__init__()
        self.hidden = nn.Linear(len(FEATURES), hidden)
        self.out = nn.Linear(hidden, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out(torch.relu(self.hidden(x)))


def new_model(seed: int, hidden: int = HIDDEN) -> Net:
    """A freshly initialised model; the same seed gives the same weights.

    Args:
        seed: The seed of PyTorch's global generator, which this call sets.
        hidden: The number of hidden units.

    Returns:
        The model.
    """
    torch.manual_seed(seed)
    return Net(hidden)


def new_model_from_config(cfg) -> Net:
    """The run's initial model, from the "seed" and "hidden-units" of its configuration."""
    return new_model(int(cfg["seed"]), int(cfg.get("hidden-units", HIDDEN)))


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
@lru_cache(maxsize=None)
def load_table(path: str) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Reads one cohort table. The result is cached, so the arrays must not be changed.

    Args:
        path: The CSV file (see data/README.md for its columns).

    Returns:
        {person: (features, labels)}: a float32 array with one row per visit and the columns
        of "FEATURES", and an int64 array of 0/1 labels, both in file order.
    """
    rows: dict[str, list] = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            rows.setdefault(r["person"], []).append(r)
    return {
        person: (
            np.array([[float(r[k]) for k in FEATURES] for r in rs], dtype=np.float32),
            np.array([int(r["label"]) for r in rs], dtype=np.int64),
        )
        for person, rs in rows.items()
    }


def stack(table: dict[str, tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    """All the people's visits of a table as one feature array and one label array."""
    xs, ys = zip(*table.values())
    return np.concatenate(xs), np.concatenate(ys)


@lru_cache(maxsize=None)
def scaling(data_dir: str) -> tuple[np.ndarray, np.ndarray]:
    """Per-feature mean and standard deviation of the public validation cohort.

    Args:
        data_dir: The folder with "validation.csv".

    Returns:
        (mean, std), one value per feature, used to scale every cohort.
    """
    x, _ = stack(load_table(str(Path(data_dir) / "validation.csv")))
    return x.mean(axis=0), x.std(axis=0)


def select_participants(data_dir: str, n: int, seed: int, alpha: float | None = None, min_visits: int = 15,
                        max_visits: int = 60) -> list[str]:
    """Picks n people from the participants cohort, reproducibly. One person per client.

    Only people with a typical amount of adult history are eligible. With "alpha", the
    clients' label mix is non-IID by a Dirichlet draw (Hsu et al., 2019): each client's share of
    positive visits is drawn from Dir(alpha * prior), where the prior is the pooled share of
    positive visits of the eligible people, and the client is the person not yet chosen whose
    own share is closest. A smaller alpha makes the clients more different; data are never
    moved between people. Without "alpha", half the people are drawn from those who have the
    outcome at some point and half from those who never do.

    Args:
        data_dir: The folder with "participants.csv".
        n: The number of people.
        seed: The seed of the draw.
        alpha: The Dirichlet concentration, or None for the half-and-half draw.
        min_visits: The fewest visits an eligible person has.
        max_visits: The most visits an eligible person has.

    Returns:
        The ids of the n people, all different, in client order.

    Raises:
        ValueError: If "alpha" is not positive, or there are too few eligible people.
    """
    table = load_table(str(Path(data_dir) / "participants.csv"))
    eligible = sorted(p for p, (x, _) in table.items() if min_visits <= len(x) <= max_visits)
    rng = np.random.default_rng(seed)
    if alpha is not None:
        if not alpha > 0 or n > len(eligible):
            raise ValueError("alpha must be positive and n at most the number of eligible people")
        share = {p: float(table[p][1].mean()) for p in eligible}
        prior = float(np.concatenate([table[p][1] for p in eligible]).mean())
        targets = rng.dirichlet([alpha * prior, alpha * (1 - prior)], size=n)[:, 0]
        pool = [str(p) for p in rng.permutation(eligible)]  # random order breaks ties
        chosen = []
        for target in targets:
            best = min(range(len(pool)), key=lambda i: abs(share[pool[i]] - target))
            chosen.append(pool.pop(best))
        return chosen
    with_outcome = [p for p in eligible if table[p][1].any()]
    without = [p for p in eligible if not table[p][1].any()]
    k = n // 2
    chosen = list(rng.choice(with_outcome, size=k, replace=False)) + list(
        rng.choice(without, size=n - k, replace=False))
    order = rng.permutation(n)
    return [str(chosen[i]) for i in order]


def participant_data(data_dir: str, person: str) -> tuple[torch.Tensor, torch.Tensor]:
    """One person's training data, as it is on their device.

    Args:
        data_dir: The folder with the cohort tables.
        person: The person's id in "participants.csv".

    Returns:
        The scaled features (one row per visit) and the labels.
    """
    x, y = load_table(str(Path(data_dir) / "participants.csv"))[person]
    mean, std = scaling(data_dir)
    return torch.from_numpy((x - mean) / std), torch.from_numpy(y)


def public_loader(data_dir: str, split: str, batch_size: int = 1024, limit: int | None = None) -> DataLoader:
    """Loader over a public cohort.

    Args:
        data_dir: The folder with the cohort tables.
        split: "validation" or "test".
        batch_size: The loader's batch size.
        limit: If set, keeps a fixed random sample of this many rows. (The first rows would be
            a handful of people, since the file is ordered by person, and FedGP would fit its
            rule to them.)

    Returns:
        A loader of (scaled features, labels) batches, in a fixed order.
    """
    x, y = stack(load_table(str(Path(data_dir) / f"{split}.csv")))
    if limit:
        keep = np.random.default_rng(0).permutation(len(y))[:limit]
        x, y = x[keep], y[keep]
    mean, std = scaling(data_dir)
    ds = TensorDataset(torch.from_numpy((x - mean) / std), torch.from_numpy(y))
    return DataLoader(ds, batch_size=batch_size, shuffle=False)


# ---------------------------------------------------------------------------
# Training and evaluation
# ---------------------------------------------------------------------------
def train_local(model: Net, x: torch.Tensor, y: torch.Tensor, epochs: int, lr: float,
                seed: int, batch_size: int = 16) -> float:
    """Plain mini-batch SGD on one person's visits, with cross-entropy loss.

    Args:
        model: The model, trained in place.
        x: The scaled features, one row per visit.
        y: The labels.
        epochs: The number of passes over the visits.
        lr: The learning rate.
        seed: The seed of the shuffling; the same seed and model give the same result.
        batch_size: The mini-batch size.

    Returns:
        The last epoch's mean loss.
    """
    gen = torch.Generator().manual_seed(seed)
    loader = DataLoader(TensorDataset(x, y), batch_size=batch_size, shuffle=True, generator=gen)
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    model.train()
    last = 0.0
    for _ in range(epochs):
        total, n = 0.0, 0
        for xb, yb in loader:
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            total += loss.item() * len(yb)
            n += len(yb)
        last = total / max(1, n)
    return last


@torch.no_grad()
def evaluate(model: Net, loader: DataLoader) -> dict[str, float]:
    """Scores a model on a cohort.

    Args:
        model: The model.
        loader: A loader of (features, labels) batches (see "public_loader").

    Returns:
        A dict with "accuracy" (at a 0.5 threshold on the positive class's probability),
        "auroc", "loss" (mean cross-entropy) and "majority" (the share of the larger class,
        i.e. the accuracy of always guessing it).
    """
    model.eval()
    scores, labels, loss_sum, n = [], [], 0.0, 0
    loss_fn = nn.CrossEntropyLoss(reduction="sum")
    for xb, yb in loader:
        out = model(xb)
        loss_sum += loss_fn(out, yb).item()
        scores.append(torch.softmax(out, dim=1)[:, 1])
        labels.append(yb)
        n += len(yb)
    s = torch.cat(scores).numpy()
    y = torch.cat(labels).numpy()
    return {
        "accuracy": float(((s > 0.5) == y).mean()),
        "auroc": float(roc_auc_score(y, s)),
        "loss": loss_sum / max(1, n),
        "majority": float(max(y.mean(), 1 - y.mean())),
    }


def to_numpy(model: Net) -> dict[str, np.ndarray]:
    """The model's weights as named float32 arrays, in "state_dict" order."""
    return {k: v.detach().cpu().numpy().astype(np.float32) for k, v in model.state_dict().items()}


def from_numpy(arrays: dict[str, np.ndarray]) -> Net:
    """A model with the given weights; its hidden size is read from "hidden.weight"."""
    model = Net(int(np.asarray(arrays["hidden.weight"]).shape[0]))
    model.load_state_dict({k: torch.from_numpy(np.asarray(v, dtype=np.float32)) for k, v in arrays.items()})
    return model
