# SPDX-License-Identifier: MIT
"""Flower ClientApp: one client is one synthetic person's device, for any task.

The app itself only trains: it returns the raw update. Everything that decides what may
leave the device (consent, cap, clipping, noise, ledger) is in PrivacyGuardMod, which
wraps the app and is the only path to the network.
"""

from __future__ import annotations

from flwr.app import Array, ArrayRecord, Context, Message, RecordDict
from flwr.clientapp import ClientApp

from twin_privacy_receipts import audit, tasks
from twin_privacy_receipts.device import Device
from twin_privacy_receipts.guard import PrivacyGuardMod

app = ClientApp(mods=[PrivacyGuardMod()])


@app.train()
def train(msg: Message, context: Context) -> Message:
    """Trains the round's model on this person's data and returns the raw update.

    Local training is seeded from the run's seed and the round only, so it can be repeated
    from public information (the attack on real records in audit.py does so).

    Args:
        msg: The coordinator's request: the round's model ("arrays") and the round number.
        context: The Flower context: the run's public settings and this node's device folder.

    Returns:
        A message with one "update" record, local model minus round model, under the keys of
        the model that was sent. A canary returns its crafted update instead. Nothing here is
        clipped or noised: PrivacyGuardMod does that before anything is sent.
    """
    cfg = context.run_config
    task = tasks.load(str(cfg["task"]))
    device = Device.from_context(context)
    server_round = int(msg.content["config"]["server-round"])

    global_arrays: ArrayRecord = msg.content["arrays"]
    keys = list(global_arrays.keys())
    global_np = global_arrays.to_numpy_ndarrays()
    if device.prefs.canary:
        # A canary planted by an auditor: it sends its secret instead of training. The guard
        # still clips, noises and records it, exactly as for everyone else.
        secret = audit.canary_update(device.root, [g.shape for g in global_np], float(cfg["clip-norm"]))
        return Message(content=RecordDict({"update": ArrayRecord({k: Array(v) for k, v in zip(keys, secret)})}),
                       reply_to=msg)
    model = task.from_numpy(dict(zip(keys, global_np)))
    data = task.participant_data(str(cfg["data-dir"]), device.prefs.person)
    task.train_local(model, *data, epochs=int(cfg["local-epochs"]), lr=float(cfg["learning-rate"]),
                     seed=int(cfg["seed"]) * 1000 + server_round)
    local = task.to_numpy(model)
    update = {k: Array(local[k] - g) for k, g in zip(keys, global_np)}
    return Message(content=RecordDict({"update": ArrayRecord(update)}), reply_to=msg)
