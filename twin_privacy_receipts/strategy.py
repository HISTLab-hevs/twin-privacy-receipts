# SPDX-License-Identifier: MIT
"""The coordinator's side of Privacy Receipts, the same for every task.

The coordinator receives, from each device, either a protected update with a ledger
anchor (entry number and hash) or a bare "declined". It never sees data, sample counts,
losses, caps or reasons. It keeps a receipt for every reply, with the SHA-256 of the
update it received, so an independent verifier can match receipts to ledgers.
Lines starting with MARK are the demo's own output; everything else is Flower's log.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import ModuleType

import numpy as np
import torch
from flwr.app import Array, ArrayRecord, ConfigRecord, MetricRecord
from flwr.serverapp import Grid
from flwr.serverapp.strategy import FedAvg

from twin_privacy_receipts.device import pid_for
from twin_privacy_receipts.privacy import update_digest

MARK = "§"  # starts the demo's own output lines, which cli.py picks out of Flower's log
# FedGP default settings ("full"), and a smaller search for the CPU demo ("demo").
FEDGP_PRESETS = {
    "full": dict(
        individuals=50, generations=20, elitism_size=1, mutation_rate=0.4, crossover_rate=0.6,
        gp_patience=4, mutation_type="mutUniform", selection_type="selTournament",
        min_tree_size=False, max_tree_size=5, crossover_type="cxOnePoint",
        gp_inizialization="genHalfAndHalf", gp_transfer_learning="full_reuse",
        available_primitives="torch.add,torch.sub,torch.mul,torch_protected_div,"
                             "torch_mean,torch_median,torch.abs,torch_protected_sqrt",
        fitness_rows=None,
    ),
}
FEDGP_PRESETS["demo"] = dict(FEDGP_PRESETS["full"], individuals=20, generations=10, gp_patience=3,
                             fitness_rows=2000)
FEDGP_GROUPS = 8  # FedGP combines 8 fixed groups of people


def say(text: str) -> None:
    """Prints one line of the demo's own output."""
    print(f"{MARK} {text}", flush=True)


def to_record(arrays: dict) -> ArrayRecord:
    """Named arrays as a Flower ArrayRecord of float32 arrays."""
    return ArrayRecord({k: Array(np.asarray(v, dtype=np.float32)) for k, v in arrays.items()})


class BudgetAwareStrategy(FedAvg):
    """Flower's FedAvg with three changes.

    Replies may be refusals, every reply gets a receipt, and devices send protected *updates*
    that are averaged uniformly (a sample count would itself leak information, so none is
    sent). With the "fedgp" strategy the average is replaced by FedGP's evolved rule in the
    rounds where that rule does at least as well on public validation data.

    Attributes:
        n: The number of participants the run expects in every round.
        method: "fedavg" or "fedgp".
        server_lr: The server learning rate applied to the mean update.
        coord_dir: The coordinator's folder of the run.
        receipts: The coordinator's receipts file, one JSON line per reply.
        save_view: Whether every update received and every round's model are kept.
        checkpoints: The flat model after every round so far.
    """

    def __init__(self, cfg, run_dir: Path, task: ModuleType | None = None):
        """Sets up the coordinator for one run.

        Args:
            cfg: The run's configuration.
            run_dir: The run's folder; the coordinator writes under "coordinator/".
            task: The task module; only FedGP needs it.
        """
        self.n = int(cfg["num-participants"])
        self.task = task  # FedGP needs the task's model and public validation data
        super().__init__(fraction_train=1.0, fraction_evaluate=0.0, min_train_nodes=self.n,
                         min_available_nodes=self.n)
        self.cfg = cfg
        self.method = str(cfg["strategy"])
        self.server_lr = float(cfg["server-learning-rate"])
        self.coord_dir = run_dir / "coordinator"
        self.coord_dir.mkdir(parents=True, exist_ok=True)
        self.receipts = self.coord_dir / "receipts.jsonl"
        # The coordinator keeps every update it received and every round's model. It needs the
        # updates to remove a person later (removal.py), and the auditor attacks them as a
        # curious coordinator could (audit.py). The round models are public checkpoints.
        self.save_view = bool(cfg.get("save-view", False))
        self.checkpoints: list[np.ndarray] = []
        self.current: ArrayRecord | None = None
        self.population = None  # FedGP population carried across rounds

    def configure_train(self, server_round: int, arrays: ArrayRecord, config: ConfigRecord, grid: Grid):
        """Keeps the round's model (the updates are added to it), then lets FedAvg ask every node."""
        self.current = arrays
        return super().configure_train(server_round, arrays, config, grid)

    def _receipt(self, **fields) -> None:
        """Appends one receipt, as a JSON line, to the coordinator's receipts file."""
        with self.receipts.open("a") as f:
            f.write(json.dumps(fields, sort_keys=True) + "\n")

    def aggregate_train(self, server_round: int, replies):
        """Aggregates a round's replies and keeps the resulting model as a checkpoint.

        Args:
            server_round: The round.
            replies: The nodes' replies: protected updates, refusals or failures.

        Returns:
            The new model and the round's metrics (updates received, devices that declined).
        """
        arrays, metrics = self._aggregate(server_round, replies)
        self.checkpoints.append(np.concatenate([np.ravel(a) for a in arrays.to_numpy_ndarrays()]))
        return arrays, metrics

    def _aggregate(self, server_round: int, replies):
        """Writes a receipt for every reply and adds the mean update to the round's model.

        Args:
            server_round: The round.
            replies: The nodes' replies.

        Returns:
            The new model, model + server_lr * mean(updates) or FedGP's rule if it applies, and
            the round's metrics. The model is unchanged when no update arrived.
        """
        keys = list(self.current.keys())
        global_np = self.current.to_numpy_ndarrays()
        updates: dict[str, list[np.ndarray]] = {}
        declined: list[str] = []
        for msg in replies:
            if msg.has_error():
                self._receipt(round=server_round, node=msg.metadata.src_node_id, kind="failure",
                              reason=msg.error.reason)
                continue
            status = msg.content["status"]
            pid = str(status.get("participant", "?"))
            if status["status"] != "sent" or "update" not in msg.content:
                self._receipt(round=server_round, participant=pid, kind="declined")
                declined.append(pid)
                continue
            update = msg.content["update"].to_numpy_ndarrays()
            self._receipt(round=server_round, participant=pid, kind="update", sha256=update_digest(update),
                          ledger_seq=int(status["ledger_seq"]), ledger_hash=str(status["ledger_hash"]))
            updates[pid] = update

        say(f"Round {server_round}  coordinator received {len(updates)}/{self.n} updates"
            + (f"; nothing from {', '.join(sorted(declined))}" if declined else ""))
        if not updates:
            return self.current, MetricRecord({"updates": 0})
        if self.save_view:
            view = self.coord_dir / "view"
            view.mkdir(exist_ok=True)
            np.savez(view / f"round-{server_round:02d}.npz", pids=np.array(list(updates)),
                     updates=np.stack([np.concatenate([np.ravel(a) for a in u]) for u in updates.values()]))

        mean = [np.mean([u[i] for u in updates.values()], axis=0) for i in range(len(keys))]
        new = [g + self.server_lr * m for g, m in zip(global_np, mean)]
        if self.method == "fedgp":
            evolved = self._fedgp(server_round, keys, global_np, updates, fedavg=new)
            if evolved is not None:
                new = evolved
        return to_record(dict(zip(keys, new))), MetricRecord({"updates": len(updates),
                                                              "declined": len(declined)})

    def _fedgp(self, server_round, keys, global_np, updates, fedavg):
        """FedGP over FEDGP_GROUPS fixed groups of people.

        Person i always belongs to group i mod k. A group's input is the global model plus
        the mean of its members' protected updates (the global model if none sent one), so
        the GP trees keep their arity and meaning when people stop. FedGP sees only
        protected updates and the public validation cohort: the guarantee is unchanged.

        Args:
            server_round: The round.
            keys: The names of the model's arrays.
            global_np: The round's model, one array per key.
            updates: {participant: protected update} of this round.
            fedavg: The model plain averaging gives, the baseline the evolved rule must beat.

        Returns:
            The model the best evolved rule gives, one array per key, or None when that rule
            failed the search's own screening or scored below FedAvg on the validation rows
            (the caller then keeps FedAvg's model).
        """
        import logging

        logging.getLogger().addHandler(logging.NullHandler())  # keep gp.py's basicConfig a no-op
        from twin_privacy_receipts.fedgp import gp

        p = FEDGP_PRESETS[str(self.cfg["fedgp-preset"])]
        k = min(FEDGP_GROUPS, self.n)
        task = self.task
        global_model = task.from_numpy(dict(zip(keys, global_np)))
        slots = []
        for g in range(k):
            members = [updates[pid_for(i)] for i in range(g, self.n, k) if pid_for(i) in updates]
            weights = [gw + (np.mean([m[j] for m in members], axis=0) if members else 0)
                       for j, gw in enumerate(global_np)]
            slots.append({key: torch.from_numpy(np.asarray(w, np.float32)) for key, w in zip(keys, weights)})
        save = self.coord_dir / "fedgp"
        save.mkdir(exist_ok=True)
        fitness_data = task.public_loader(str(self.cfg["data-dir"]), "validation", limit=p["fitness_rows"])
        model, best, self.population = gp.main(
            global_model, slots, fitness_data,
            p["individuals"], p["generations"], p["elitism_size"], p["mutation_rate"],
            p["crossover_rate"], str(save), p["gp_patience"], "cpu", p["mutation_type"],
            p["selection_type"], p["min_tree_size"], p["max_tree_size"],
            p["available_primitives"], p["crossover_type"], p["gp_inizialization"],
            p["gp_transfer_learning"], self.population, seed=int(self.cfg["seed"]) + server_round,
        )
        evolved = list(task.to_numpy(model).values())
        # gp.main applies its best individual even when no individual passed the
        # search's own screening (every one scored the worst fitness because its weights were
        # non-finite or above the magnitude limit). Applying such a rule makes the global
        # weights explode, and the next round inherits them. Apply only a rule that passed.
        passed = (best.fitness.valid and best.fitness.values[0] > gp._worst_fitness()
                  and all(np.isfinite(a).all() and np.abs(a).max() <= gp._WEIGHT_MAGNITUDE_LIMIT
                          for a in evolved))
        # The search can also return a rule that scores below plain averaging (with a small
        # population it may not rediscover the mean). FedAvg is therefore the baseline the
        # evolved rule must beat on the same validation rows, with the search's own scorer.
        from twin_privacy_receipts.fedgp.evaluate import evaluate as gp_evaluate
        fedavg_fitness = gp_evaluate(task.from_numpy(dict(zip(keys, fedavg))), fitness_data, "cpu")[1]
        beats = passed and best.fitness.values[0] >= fedavg_fitness
        with (save / "rules.txt").open("a") as f:
            f.write(f"round {server_round}: {'applied' if beats else 'not applied, FedAvg used'} "
                    f"(fitness {best.fitness.values[0]:.4f} vs FedAvg {fedavg_fitness:.4f}, "
                    f"passed screening: {passed}): {best}\n")
        if not beats:
            say(f"  FedGP's best rule did not beat averaging on validation "
                f"({best.fitness.values[0]:.3f} vs {fedavg_fitness:.3f}); FedAvg is used this round")
            return None
        say(f"  FedGP picked a rule over {k} groups ({len(best)} nodes, depth {best.height}; "
            f"validation accuracy {best.fitness.values[0]:.3f} vs FedAvg {fedavg_fitness:.3f})")
        return evolved
