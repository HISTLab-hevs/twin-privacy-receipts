# SPDX-License-Identifier: MIT
"""Split every device's z after its own removal into the part the others' clipped updates carry,
where anything left of the device would show, and the part the others' noise carries, which is
how the devices' noises of a round happen to line up. Reads finished run folders.

    uv run python scripts/removal_parts.py runs/<name> [runs/<name> ...]
"""
import json
import sys
from pathlib import Path

import numpy as np

from twin_privacy_receipts import removal
from twin_privacy_receipts.device import Device

for run_dir in map(Path, sys.argv[1:]):
    run = json.loads((run_dir / "run.json").read_text())
    label = run["run_label"]
    sigma = float(run["noise_multiplier"]) * float(run.get("config", {}).get("clip-norm", 0.5))
    view = removal.load_view(run_dir / "coordinator")
    numbers = len(next(iter(view[0].values())))
    devices = {p.name: Device(p) for p in sorted(Path(run["state_dir"]).iterdir()) if (p / "ledger.jsonl").exists()}
    noise = {pid: removal.own_noise(dev, label, numbers) for pid, dev in devices.items()}
    from_noise, from_updates = [], []
    for pid in devices:
        a = b = norm = 0.0
        for rnd, updates in enumerate(view, start=1):
            if rnd not in noise[pid] or pid not in updates:
                continue
            others = [q for q in updates if q != pid]
            mean = np.mean([updates[q] for q in others], axis=0, dtype=np.float64)   # the round, without this device
            eta = np.sum([noise[q][rnd] for q in others if rnd in noise[q]], axis=0) / len(others)
            a += float(eta @ noise[pid][rnd])
            b += float((mean - eta) @ noise[pid][rnd])
            norm += float(mean @ mean)
        if norm:
            from_noise.append(a / (sigma * norm ** 0.5))
            from_updates.append(b / (sigma * norm ** 0.5))
    z = np.add(from_noise, from_updates)
    print(f"{run_dir.name}: {len(z)} devices, {numbers:,} numbers per update\n"
          f"  mean z after the removal {z.mean():+.3f} = the others' noise {np.mean(from_noise):+.3f} "
          f"+ the others' updates {np.mean(from_updates):+.3f}\n"
          f"  the mean of a run has standard deviation {np.sqrt(2 / len(z)):.3f} from the noise alone; "
          f"{100 * np.mean(z > 2.326):.1f}% of the devices are above the 1% threshold")
