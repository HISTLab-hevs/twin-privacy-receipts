# SPDX-License-Identifier: MIT
"""Independent check of a finished run. Standard library only, no project imports.

Usage:  python -I -S verify_run.py RUN_DIR
(-I -S: isolated mode, no site-packages, so this file cannot use anything but the stdlib.)

It reads the devices' ledgers and the coordinator's receipts, and checks:
  1. the run completed every round;
  2. every ledger's hash chain is intact;
  3. every anchor the coordinator kept (entry number + hash) is still in the device's
     ledger, so a ledger cut short or rewritten after the fact is caught;
  4. every update the coordinator received matches a release the device recorded first;
  5. every release of this run states where the noise was added and what the guarantee
     relies on;
  6. epsilon, recomputed here from each receipt's noise multiplier and clipping norm (not from
     the mu it records) with a separate implementation, never exceeded the person's cap and
     matches what the device recorded;
  7. after a device stopped (cap or withdrawal), the coordinator received nothing more: one
     check for every person who stopped.
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

GENESIS = "0" * 64


def phi(x: float) -> float:
    """Standard normal distribution function, from the complementary error function."""
    return 0.5 * math.erfc(-x / math.sqrt(2))


def epsilon(mu: float, delta: float) -> float:
    """Smallest epsilon for which mu-Gaussian DP implies (epsilon, delta)-DP.

    Written apart from privacy.py on purpose: bisection on
    delta(eps) = Phi(-eps/mu + mu/2) - e^eps * Phi(-eps/mu - mu/2).

    Args:
        mu: The total Gaussian-DP parameter.
        delta: The delta of the (epsilon, delta) statement.

    Returns:
        The epsilon; 0.0 when "mu" is 0 or less, or when "delta" already holds at epsilon 0.
    """
    def d(eps: float) -> float:
        """delta(eps); the second term is taken in log space, as e^eps can overflow."""
        b = -eps / mu - mu / 2
        tail = 0.0 if phi(b) == 0 else math.exp(eps + math.log(phi(b)))
        return phi(-eps / mu + mu / 2) - tail
    if mu <= 0 or d(0.0) <= delta:
        return 0.0
    lo, hi = 0.0, 1.0
    while d(hi) > delta:
        hi *= 2
    for _ in range(100):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if d(mid) > delta else (lo, mid)
    return hi


def read_jsonl(path: Path) -> list[dict]:
    """The entries of a JSON-lines file, in order; an empty list if the file is missing."""
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def chain_ok(entries: list[dict]) -> tuple[bool, str]:
    """Recomputes a ledger's hash chain.

    Args:
        entries: The ledger's entries, in file order.

    Returns:
        (True, "ok"), or False with the first entry that breaks the chain and how.
    """
    prev = GENESIS
    for i, e in enumerate(entries):
        body = {k: v for k, v in e.items() if k != "hash"}
        canonical = json.dumps(body, sort_keys=True, separators=(",", ":"))
        if e.get("seq") != i or e.get("prev") != prev:
            return False, f"entry {i}: broken link"
        if hashlib.sha256((prev + canonical).encode()).hexdigest() != e.get("hash"):
            return False, f"entry {i}: content does not match its hash"
        prev = e["hash"]
    return True, "ok"


def verify(run_dir: Path) -> dict:
    """Runs every check of the module docstring on a finished run.

    Args:
        run_dir: The run's folder, with run.json, the coordinator's receipts and the devices'
            ledgers.

    Returns:
        A dict with "checks", a list of {"ok", "check"} in the order printed, and "people":
        for each device its cap, its uploads in this run, how many the coordinator received,
        epsilon spent, and from which round it stopped and why.
    """
    run = json.loads((run_dir / "run.json").read_text())
    state_dir, rounds, label = Path(run["state_dir"]), int(run["rounds"]), run["run_label"]
    receipts = read_jsonl(run_dir / "coordinator" / "receipts.jsonl")
    devices = sorted(p for p in state_dir.iterdir() if (p / "ledger.jsonl").exists())
    checks: list[dict] = []

    def check(ok: bool, text: str) -> None:
        """Adds one check and its outcome to the report."""
        checks.append({"ok": bool(ok), "check": text})

    seen = {r["round"] for r in receipts}
    done = (run_dir / "coordinator" / "result.json").exists() and seen == set(range(1, rounds + 1))
    check(done, f"the run completed all {rounds} rounds" + ("" if done else f" (rounds seen: {sorted(seen)})"))

    people, broken, missing_anchor, unmatched, over_cap, mismatch = {}, [], [], [], [], []
    unstated = []
    for dev in devices:
        pid = dev.name
        entries = read_jsonl(dev / "ledger.jsonl")
        ok, msg = chain_ok(entries)
        if not ok:
            broken.append(f"{pid}: {msg}")
        by_seq = {e["seq"]: e for e in entries}
        mine = [r for r in receipts if r.get("participant") == pid and r["kind"] == "update"]
        for r in mine:
            e = by_seq.get(r["ledger_seq"])
            if e is None or e["hash"] != r["ledger_hash"]:
                missing_anchor.append(f"{pid} entry {r['ledger_seq']}")
            elif e["kind"] != "release" or e["round"] != r["round"] or e["update_sha256"] != r["sha256"] \
                    or e.get("run_id") != label:
                unmatched.append(f"{pid} round {r['round']}")

        grants = [e for e in entries if e["kind"] == "consent_granted"]
        cap = min((g["cap_epsilon"] for g in grants), default=0.0)
        delta = grants[0]["delta"] if grants else 0.5
        mu_sq = 0.0
        for e in entries:
            if e["kind"] == "release":
                # mu comes from the noise and clipping the receipt states, never from the mu it
                # records: updates clipped to C differ by at most 2C, and the noise std is zC.
                z, clip = float(e.get("noise_multiplier", 0)), float(e.get("clip_norm", 0))
                if z * clip <= 0:
                    over_cap.append(f"{pid} entry {e['seq']} (no noise)")
                    continue
                mu = 2.0 / z
                if abs(float(e.get("sensitivity", -1)) - 2 * clip) > 1e-9 or abs(float(e["mu"]) - mu) > 1e-9:
                    mismatch.append(f"{pid} entry {e['seq']} (mu or sensitivity does not match z and C)")
                mu_sq += mu ** 2
                eps = epsilon(math.sqrt(mu_sq), delta)
                if eps > cap + 1e-9:
                    over_cap.append(f"{pid} entry {e['seq']}")
                if abs(eps - e["epsilon_total"]) > 1e-6:
                    mismatch.append(f"{pid} entry {e['seq']}")
        this_run = [e for e in entries if e.get("run_id") == label]
        for e in this_run:
            if e["kind"] == "release" and (e.get("noise_added_by") != ("device" if e.get("protected", True) else "none")
                                           or not e.get("guarantee_relies_on")):
                unstated.append(f"{pid} entry {e['seq']}")
        stop = min((e["round"] for e in this_run if e["kind"] == "declined"), default=None)
        reason = next((e["reason"] for e in this_run if e["kind"] == "declined"), None)
        late = [r["round"] for r in mine if stop is not None and r["round"] >= stop]
        people[pid] = {
            "cap": cap, "uploads_this_run": sum(e["kind"] == "release" for e in this_run),
            "received_by_coordinator": len(mine), "epsilon_spent": epsilon(math.sqrt(mu_sq), delta),
            "stopped_from_round": stop, "stop_reason": reason, "received_after_stop": late,
        }

    check(not broken, f"{len(devices) - len(broken)}/{len(devices)} ledger hash chains intact"
          + (f" ({'; '.join(broken)})" if broken else ""))
    check(not missing_anchor, "every anchor the coordinator kept is still in the device's ledger"
          + (f" (missing: {missing_anchor})" if missing_anchor else ""))
    check(not unmatched, "every update the coordinator received matches a release the device recorded first"
          + (f" (unmatched: {unmatched})" if unmatched else ""))
    check(not unstated, "every receipt states where the noise was added and what the guarantee relies on"
          + (f" (missing or wrong: {unstated})" if unstated else ""))
    check(not over_cap and not mismatch, "epsilon recomputed from each receipt's noise and clipping never "
          "exceeds any cap and matches every ledger" + (f" (over cap: {over_cap}; mismatch: {mismatch})" if over_cap or mismatch else ""))
    for pid, info in people.items():
        if info["stopped_from_round"] is not None:
            why = "their cap" if info["stop_reason"] == "cap" else (
                "withdrawing consent" if info["stop_reason"] == "withdrawn" else info["stop_reason"])
            check(not info["received_after_stop"],
                  f"coordinator received {len(info['received_after_stop'])} updates from {pid} after "
                  f"{why} (rounds {info['stopped_from_round']}-{rounds})")
    return {"checks": checks, "people": people}


def main() -> int:
    """Checks the run folder named on the command line and writes "verification.json" in it.

    Returns:
        The exit code: 0 if every check passed, 1 if one failed, 2 on wrong usage.
    """
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    run_dir = Path(sys.argv[1])
    result = verify(run_dir)
    (run_dir / "verification.json").write_text(json.dumps(result, indent=2) + "\n")
    for c in result["checks"]:
        print(f"  {'ok  ' if c['ok'] else 'FAIL'} {c['check']}")
    return 0 if all(c["ok"] for c in result["checks"]) else 1


if __name__ == "__main__":
    sys.exit(main())
