# SPDX-License-Identifier: MIT
"""End to end: run the demo (with canaries), check it passes, then tamper with a ledger and check the
verifier notices. Takes about a minute (it starts a Flower simulation)."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.slow
def test_demo_end_to_end_and_tamper_detection():
    out = subprocess.run([sys.executable, "-m", "twin_privacy_receipts.cli", "demo", "--participants", "16",
                          "--canaries", "16", "--no-baseline"], cwd=ROOT, capture_output=True, text=True, timeout=900)
    assert out.returncode == 0, out.stdout[-3000:] + out.stderr[-3000:]
    assert "nothing from p03" in out.stdout and "p05" in out.stdout
    assert "ok   the attacks stay within the receipts" in out.stdout
    assert "Attacks on 16 real people's records" in out.stdout
    assert "ok   after the removal, p05's own test finds no trace" in out.stdout
    run_dir = sorted((ROOT / "runs").glob("*-fedavg-n16"))[-1]
    result = json.loads((run_dir / "verification.json").read_text())
    assert all(c["ok"] for c in result["checks"])
    assert result["people"]["p03"]["stopped_from_round"] == 3
    assert result["people"]["p05"]["stopped_from_round"] == 4
    # p05's device kept a receipt of its own check of the removal.
    p05 = [json.loads(line) for line in (run_dir / "devices" / "p05" / "ledger.jsonl").read_text().splitlines()]
    assert p05[-1]["kind"] == "removal_checked" and not p05[-1]["trace_found"]

    # Cut the last line of p01's ledger: the coordinator's anchor no longer matches.
    ledger = run_dir / "devices" / "p01" / "ledger.jsonl"
    lines = ledger.read_text().splitlines()
    ledger.write_text("\n".join(lines[:-1]) + "\n")
    verifier = ROOT / "twin_privacy_receipts" / "verify_run.py"
    tampered = subprocess.run([sys.executable, "-I", "-S", str(verifier), str(run_dir)],
                              capture_output=True, text=True)
    assert tampered.returncode == 1 and "FAIL" in tampered.stdout


def test_demo_output_drops_ray_colours_and_repeat_notes():
    from twin_privacy_receipts.cli import _mark_text
    repeat = ("\x1b[36m(ClientAppActor pid=1)\x1b[0m § [device p03] not sent\x1b[32m "
              "[repeated 3x across cluster] (Ray deduplicates logs by default.)\x1b[0m")
    assert _mark_text(repeat) == ("[device p03] not sent", True)
    assert _mark_text("INFO : § Round 3  coordinator received 63/64 updates") == \
        ("Round 3  coordinator received 63/64 updates", False)
