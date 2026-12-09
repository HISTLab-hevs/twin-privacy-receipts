# SPDX-License-Identifier: MIT
"""The checker recomputes each receipt's mu from the noise and clipping it states: a device that
records a smaller mu (and so a smaller epsilon) than its noise gives is caught, even when its
ledger and the coordinator's anchors are otherwise consistent. No Flower run."""

import json
import subprocess
import sys
from pathlib import Path

from twin_privacy_receipts.device import Device, Preferences
from twin_privacy_receipts.privacy import GENESIS, entry_hash, epsilon_for_delta

VERIFIER = Path(__file__).resolve().parent.parent / "twin_privacy_receipts" / "verify_run.py"
DIGEST = "d" * 64


def _run(tmp_path: Path) -> tuple[Path, dict]:
    state = tmp_path / "devices"
    device = Device.create(state / "p01", Preferences(pid="p01", person="x", cap_epsilon=8.0, delta=1e-5),
                           purpose="test")
    release = device.budget.record_release(run_id="run", round_=1, clip_norm=0.5, noise_multiplier=3.0,
                                           digest=DIGEST, seed=b"s" * 32)
    (tmp_path / "run.json").write_text(json.dumps({"state_dir": str(state), "rounds": 1, "run_label": "run"}))
    (tmp_path / "coordinator").mkdir()
    (tmp_path / "coordinator" / "result.json").write_text("{}\n")
    _anchor(tmp_path, release)
    return state / "p01" / "ledger.jsonl", release


def _anchor(tmp_path: Path, release: dict) -> None:
    (tmp_path / "coordinator" / "receipts.jsonl").write_text(json.dumps(
        {"round": 1, "participant": "p01", "kind": "update", "sha256": DIGEST,
         "ledger_seq": release["seq"], "ledger_hash": release["hash"]}) + "\n")


def _check(tmp_path: Path) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-I", "-S", str(VERIFIER), str(tmp_path)], capture_output=True, text=True)


def test_honest_receipt_passes(tmp_path):
    _run(tmp_path)
    out = _check(tmp_path)
    assert out.returncode == 0, out.stdout


def test_receipt_that_understates_mu_is_caught(tmp_path):
    ledger, _ = _run(tmp_path)
    entries = [json.loads(line) for line in ledger.read_text().splitlines()]
    # The device records a tenth of the true mu and the matching (smaller) epsilon, re-chains its
    # ledger and anchors the coordinator to the rewritten entry: only the noise contradicts it.
    prev, rewritten = GENESIS, []
    for e in entries:
        body = {k: v for k, v in e.items() if k != "hash"}
        if body["kind"] == "release":
            body["mu"] = body["mu"] / 10
            body["mu_total"] = body["mu"]
            body["epsilon_total"] = epsilon_for_delta(body["mu"], body["delta"])
        body["prev"] = prev
        e = {**body, "hash": entry_hash(prev, body)}
        rewritten.append(e)
        prev = e["hash"]
    ledger.write_text("".join(json.dumps(e, sort_keys=True) + "\n" for e in rewritten))
    _anchor(tmp_path, next(e for e in rewritten if e["kind"] == "release"))
    out = _check(tmp_path)
    assert out.returncode == 1 and "mu or sensitivity does not match" in out.stdout, out.stdout
