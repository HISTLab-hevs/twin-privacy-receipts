# SPDX-License-Identifier: MIT
"""PrivacyGuardMod: the only way out of the device.

A Flower client mod wraps the ClientApp. For every training request it:
  1. applies consent changes and asks the person's budget whether one more release fits
     under their cap; if not, it records the refusal and replies without training;
  2. lets the ClientApp train and return its raw update;
  3. rejects anything that is not exactly one update with the expected keys;
  4. clips the update and adds Gaussian noise seeded from the device secret and the
     ledger position (so a seed is never reused, whatever the coordinator sends);
  5. writes the release to the ledger (fsync'ed) and only then sends the protected update
     plus the ledger anchor (entry number and hash). Metrics, counts, losses and the
     refusal reason never leave the device.

Any Flower ClientApp can use it: "ClientApp(mods=[PrivacyGuardMod()])".
"""

from __future__ import annotations

import numpy as np
from flwr.app import Array, ArrayRecord, ConfigRecord, Context, Message, MessageType, RecordDict

from twin_privacy_receipts.device import Device
from twin_privacy_receipts.privacy import BudgetError, Decision, clip_and_noise, noise_seed, update_digest

MARK = "§"  # starts the demo's own output lines, which cli.py picks out of Flower's log


def _reply(msg: Message, status: dict, update: ArrayRecord | None = None) -> Message:
    """The only message that leaves the device: a status, and the protected update if any.

    Args:
        msg: The coordinator's request, which this replies to.
        status: The status fields: "sent" with the ledger anchor, or a bare refusal.
        update: The protected update; None when nothing is sent.

    Returns:
        The reply message.
    """
    content = RecordDict({"status": ConfigRecord(status)})
    if update is not None:
        content["update"] = update
    return Message(content=content, reply_to=msg)


def _device_says(pid: str, text: str) -> None:
    """Prints a line the person would see on their device (shown in the demo's output)."""
    print(f"{MARK} [device {pid}] {text}", flush=True)


class PrivacyGuardMod:
    """Flower client mod that decides what may leave a device (see the module docstring)."""

    def __call__(self, msg: Message, ctxt: Context, call_next) -> Message:
        """Handles one request from the coordinator.

        Args:
            msg: The request. Only training requests are served.
            ctxt: The Flower context: the run's public settings and this node's device folder.
            call_next: The ClientApp (or the next mod), which trains and returns the raw update.

        Returns:
            The reply: the protected update with its ledger anchor (entry number and hash), or
            a refusal that carries no reason.
        """
        if msg.metadata.message_type != MessageType.TRAIN:
            # This demo sends nothing else; anything unexpected is refused, not forwarded.
            return _reply(msg, {"status": "refused-message-type"})

        device = Device.from_context(ctxt)
        prefs, budget = device.prefs, device.budget
        cfg = ctxt.run_config
        server_round = int(msg.content["config"]["server-round"])
        run_id = str(cfg["run-label"])
        z, clip = float(cfg["noise-multiplier"]), float(cfg["clip-norm"])

        # 1. Consent and cap, before any training.
        if prefs.withdraw_before_round is not None and server_round >= prefs.withdraw_before_round \
                and not budget.withdrawn:
            budget.withdraw(note=f"demo scenario: withdrawn before round {prefs.withdraw_before_round}")
            _device_says(prefs.pid, "consent withdrawn by the person; nothing more will be sent")
        decision = budget.check(z)
        if not decision.allowed:
            budget.record_decline(run_id=run_id, round_=server_round, decision=decision)
            if decision.reason == "cap":
                _device_says(prefs.pid, f"next upload would bring epsilon to {decision.epsilon_after:.2f} "
                                        f"> cap {budget.cap:.2f}; not sent")
            return _reply(msg, {"participant": prefs.pid, "status": "declined"})

        # 2-3. Train, then accept only one update with the keys that were sent to us.
        sent_keys = list(msg.content["arrays"].keys())
        out = call_next(msg, ctxt)
        records = [] if out.has_error() else list(out.content.array_records.values())
        if len(records) != 1 or list(records[0].keys()) != sent_keys:
            budget.record_decline(run_id=run_id, round_=server_round,
                                  decision=Decision(False, "invalid-update", budget.epsilon_spent()))
            return _reply(msg, {"participant": prefs.pid, "status": "declined"})
        update = records[0].to_numpy_ndarrays()

        # 4. Protect. The seed depends on the device secret and the next ledger position.
        seed = None
        try:
            if prefs.add_noise:
                seed = noise_seed(device.secret, "release", len(device.ledger.entries()))
                update, _ = clip_and_noise(update, clip, z, seed)
            else:
                update = [np.asarray(u, np.float32) for u in update]
            # 5. Write-ahead: on disk before it is handed to the network.
            entry = budget.record_release(run_id=run_id, round_=server_round, clip_norm=clip,
                                          noise_multiplier=z, digest=update_digest(update), seed=seed,
                                          protected=prefs.add_noise)
        except (ValueError, BudgetError) as exc:
            budget.record_decline(run_id=run_id, round_=server_round,
                                  decision=Decision(False, f"invalid-update: {exc}", budget.epsilon_spent()))
            return _reply(msg, {"participant": prefs.pid, "status": "declined"})

        record = ArrayRecord({k: Array(np.asarray(u)) for k, u in zip(sent_keys, update)})
        return _reply(msg, {"participant": prefs.pid, "status": "sent", "ledger_seq": entry["seq"],
                            "ledger_hash": entry["hash"]}, record)
