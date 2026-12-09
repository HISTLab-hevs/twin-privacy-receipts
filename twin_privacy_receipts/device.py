# SPDX-License-Identifier: MIT
"""A person's device: their preferences, their noise secret and their ledger.

Everything here is set by the person (in the demo, by "twin-privacy-receipts demo" acting for
them) and stays on the device. The coordinator's run config only announces the public
session parameters (rounds, clipping norm, noise multiplier); it cannot change a cap,
switch noise off, or read the secret.

In a Flower deployment each SuperNode is started with "--node-config device-dir=...".
In the simulation, the device folder is "<state-dir>/p<NN>" for partition NN-1.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path

from twin_privacy_receipts.privacy import Ledger, PrivacyBudget, new_device_secret


def pid_for(index: int) -> str:
    """The participant id of a simulated device: partition 0 is "p01"."""
    return f"p{index + 1:02d}"


@dataclass
class Preferences:
    """What the person set on their device ("preferences.json").

    Attributes:
        pid: The participant id, e.g. "p01".
        person: Which synthetic person's records live on this device.
        cap_epsilon: The person's lifetime epsilon cap.
        delta: The delta of the person's (epsilon, delta) statement.
        add_noise: False only for the throw-away no-DP comparison run.
        withdraw_before_round: Demo script: the person withdraws consent before this round, so
            nothing is sent from it on.
        canary: Planted by an auditor: the device sends a secret, not a trained update.
    """

    pid: str
    person: str
    cap_epsilon: float
    delta: float
    add_noise: bool = True
    withdraw_before_round: int | None = None
    canary: bool = False


class Device:
    """A device folder: "preferences.json", "secret.key" and "ledger.jsonl".

    Attributes:
        root: The device folder.
        prefs: The person's preferences.
        ledger: The person's ledger.
        budget: The person's privacy budget, read from the ledger.
    """

    def __init__(self, root: Path):
        """Opens an existing device folder (see "create" for a new one)."""
        self.root = Path(root)
        self.prefs = Preferences(**json.loads((self.root / "preferences.json").read_text()))
        self.ledger = Ledger(self.root / "ledger.jsonl")
        self.budget = PrivacyBudget(self.ledger)

    @property
    def secret(self) -> str:
        """The device's noise secret, hex-encoded. It is read when needed and never sent."""
        return (self.root / "secret.key").read_text().strip()

    @classmethod
    def create(cls, root: Path, prefs: Preferences, purpose: str) -> "Device":
        """Sets up a device as the person would, and records their consent.

        A secret that already exists is kept; a new one is written with owner-only permissions.

        Args:
            root: The device folder; created if missing.
            prefs: The person's preferences, written to "preferences.json".
            purpose: What the person consents to, written to the ledger with the cap and delta.

        Returns:
            The device.
        """
        root = Path(root)
        root.mkdir(parents=True, exist_ok=True)
        (root / "preferences.json").write_text(json.dumps(asdict(prefs), indent=2) + "\n")
        key = root / "secret.key"
        if not key.exists():
            fd = os.open(key, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "w") as f:
                f.write(new_device_secret() + "\n")
        device = cls(root)
        device.budget.grant(cap_epsilon=prefs.cap_epsilon, delta=prefs.delta, purpose=purpose)
        return device

    @classmethod
    def from_context(cls, context) -> "Device":
        """The device of the Flower node that is running.

        Args:
            context: The Flower context. In a deployment the node config names the folder
                ("device-dir"); in the simulation it is "<state-dir>/p<NN>" for the node's
                partition.

        Returns:
            The device.
        """
        configured = context.node_config.get("device-dir")
        if configured:
            return cls(Path(str(configured)))
        index = int(context.node_config["partition-id"])
        return cls(Path(str(context.run_config["state-dir"])) / pid_for(index))
