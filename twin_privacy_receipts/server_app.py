# SPDX-License-Identifier: MIT
"""Flower ServerApp: the coordinator for the task named in the run configuration.

The receipts, the uniform averaging of protected updates and FedGP are in strategy.py;
this app only sets up the task's model and scores it on public data.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from flwr.app import ArrayRecord, ConfigRecord, Context, MetricRecord
from flwr.serverapp import Grid, ServerApp

from twin_privacy_receipts import tasks
from twin_privacy_receipts.strategy import BudgetAwareStrategy, say, to_record

app = ServerApp()


@app.main()
def main(grid: Grid, context: Context) -> None:
    """Runs the federation and writes the coordinator's result.

    The model is scored on the public validation people after every round and on the public
    test people at the end ("coordinator/result.json"). With "save-view", the initial model,
    the model after every round and the final model are kept in "coordinator/models.npz".

    Args:
        grid: Flower's interface to the client nodes.
        context: The Flower context, with the run's public settings.
    """
    cfg = context.run_config
    task = tasks.load(str(cfg["task"]))
    torch.set_num_threads(1)  # the simulated clients share this machine's cores
    run_dir = Path(str(cfg["run-dir"]))
    data_dir = str(cfg["data-dir"])
    val, test = task.public_loader(data_dir, "validation"), task.public_loader(data_dir, "test")
    history = []

    def evaluate_fn(server_round: int, arrays: ArrayRecord) -> MetricRecord:
        """Scores a round's model on the public validation people."""
        m = task.evaluate(task.from_numpy(dict(zip(arrays.keys(), arrays.to_numpy_ndarrays()))), val)
        history.append({"round": server_round, **m})
        return MetricRecord({k: m[k] for k in ("accuracy", "auroc", "loss")})

    strategy = BudgetAwareStrategy(cfg, run_dir, task)
    initial = to_record(task.to_numpy(task.new_model_from_config(cfg)))
    result = strategy.start(grid=grid, initial_arrays=initial, num_rounds=int(cfg["num-server-rounds"]),
                            train_config=ConfigRecord({}), evaluate_fn=evaluate_fn)

    final = task.from_numpy(dict(zip(result.arrays.keys(), result.arrays.to_numpy_ndarrays())))
    if strategy.save_view:  # the public checkpoints: the initial model and the model after every round
        np.savez(run_dir / "coordinator" / "models.npz",
                 initial=np.concatenate([np.ravel(a) for a in initial.to_numpy_ndarrays()]),
                 rounds=np.stack(strategy.checkpoints),
                 final=np.concatenate([np.ravel(a) for a in result.arrays.to_numpy_ndarrays()]))
    test_metrics = task.evaluate(final, test)
    (run_dir / "coordinator" / "result.json").write_text(json.dumps({
        "strategy": strategy.method, "noise": str(cfg["noise-label"]),
        "rounds": int(cfg["num-server-rounds"]), "participants": strategy.n,
        "validation_per_round": history, "test": test_metrics,
    }, indent=2) + "\n")
    say(f"Trained model on held-out people: AUROC {test_metrics['auroc']:.3f}, "
        f"accuracy {test_metrics['accuracy']:.3f}")
