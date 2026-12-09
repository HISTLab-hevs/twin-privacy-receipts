# SPDX-License-Identifier: MIT
"""How well does the demo system work? Repeat the demo and summarise.

For each strategy and number of people, run the demo several times (fresh noise each
time) and report: did every privacy check pass, how long it took, and the held-out AUROC
with and without noise (mean and spread over repeats).

    uv run python scripts/benchmark.py --repeats 5 --participants 8 64 128 256 --strategies fedavg fedgp
"""

from __future__ import annotations

import argparse
import itertools
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def one_run(strategy: str, n: int, hidden: int | None = None, cap: float | None = None, canaries: int = 0,
            alpha: float | None = None) -> dict:
    """Runs the demo once, in its own process, and reads its summary.

    Args:
        strategy: "fedavg" or "fedgp".
        n: The number of people.
        hidden: The MLP's hidden units; None for the demo's default.
        cap: An epsilon cap for everyone; None for the caps of scenario.toml.
        canaries: The number of canary people to plant.
        alpha: The Dirichlet concentration of the people's label mix; None for scenario.toml's.

    Returns:
        A dict with "checks_passed", "seconds", the AUROC and accuracy with and without noise,
        the run's name and, when the run has them, its "attacks" and every device's own
        "removal" test. A run that left no summary gives "failed" instead of the results.
    """
    t0 = time.time()
    # Without canaries by default: the usefulness results are for the people alone (make audit runs the attacks).
    cmd = [sys.executable, "-m", "twin_privacy_receipts.cli", "demo", "--strategy", strategy, "--participants", str(n),
           "--canaries", str(canaries)]
    suffix = ""
    if hidden:
        cmd += ["--hidden", str(hidden)]
        suffix += f"-h{hidden}"
    if alpha:
        cmd += ["--alpha", f"{alpha:g}"]
        suffix += f"-a{alpha:g}"
    if cap:
        cmd += ["--cap", f"{cap:g}"]
        suffix += f"-e{cap:g}"
    out = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    seconds = time.time() - t0
    run_dir = sorted((ROOT / "runs").glob(f"*-{strategy}-n{n}{suffix}"), key=lambda p: p.stat().st_mtime)[-1]
    if not (run_dir / "summary.json").exists():
        print(f"  run {run_dir.name} failed: {(out.stdout + out.stderr).strip().splitlines()[-1:]}", flush=True)
        return {"checks_passed": False, "seconds": seconds, "run": run_dir.name, "failed": True}
    summary = json.loads((run_dir / "summary.json").read_text())
    return {
        "checks_passed": out.returncode == 0 and all(c["ok"] for c in summary["checks"]),
        "seconds": seconds,
        "auroc_noise": summary["with_noise"]["auroc"],
        "auroc_no_noise": summary["without_noise"]["auroc"],
        "accuracy_noise": summary["with_noise"]["accuracy"],
        "accuracy_no_noise": summary["without_noise"]["accuracy"],
        "run": run_dir.name,
        **({"attacks": summary["attacks"]} if "attacks" in summary else {}),
        **({"removal": summary["removal"]["every_device"]} if "removal" in summary else {}),
    }


def pooled_attacks(runs: list[dict]) -> dict:
    """Pools the canaries, and the real people, of all runs.

    Args:
        runs: The results of "one_run".

    Returns:
        {"<with_noise|without_noise>/<view>": the right guesses over all runs, their share, its
        95% interval and the epsilon it shows}, for the views the runs have ("coordinator_view",
        "released_model", "own_record"), plus the "receipts" of the first run with attacks.
    """
    from twin_privacy_receipts.audit import shown_epsilon, wilson
    out = {}
    for noise in ("with_noise", "without_noise"):
        for view, unit in (("coordinator_view", "canaries"), ("released_model", "canaries"), ("own_record", "people")):
            gs = [r["attacks"][noise][view] for r in runs if view in r.get("attacks", {}).get(noise, {})]
            if not gs:
                continue
            right, n = sum(g["right"] for g in gs), sum(g[unit] for g in gs)
            delta = 1e-5  # the delta of scenario.toml
            out[f"{noise}/{view}"] = {unit: n, "right": right, "share_right": right / n,
                                      "interval": list(wilson(right, n)), "epsilon_shown": shown_epsilon(right, n, delta)}
    rec = next(r["attacks"]["with_noise"]["receipts"] for r in runs if "attacks" in r)
    out["receipts"] = rec
    return out


def fmt(xs: list[float]) -> str:
    """Mean ± sample standard deviation to 3 decimals; the value alone for a single run."""
    return f"{statistics.mean(xs):.3f} ± {statistics.stdev(xs):.3f}" if len(xs) > 1 else f"{xs[0]:.3f}"


def main() -> None:
    """Runs every combination asked for and writes all the runs to "runs/benchmark-<time>.json"."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--participants", type=int, nargs="+", default=[8, 64, 128, 256])
    ap.add_argument("--strategies", nargs="+", default=["fedavg", "fedgp"])
    ap.add_argument("--hidden", type=int, nargs="+", default=[None], help="MLP sizes (contexts)")
    ap.add_argument("--caps", type=float, nargs="+", default=[None], help="epsilon caps for everyone (contexts)")
    ap.add_argument("--alphas", type=float, nargs="+", default=[None], help="Dirichlet concentrations (contexts)")
    ap.add_argument("--canaries", type=int, default=0, help="canary people per run, for the attacks (pooled)")
    args = ap.parse_args()

    results = {}
    for strategy in args.strategies:
        for n, hidden, cap, alpha in itertools.product(args.participants, args.hidden, args.caps, args.alphas):
            name = (f"{strategy}-n{n}" + (f"-h{hidden}" if hidden else "") + (f"-a{alpha:g}" if alpha else "")
                    + (f"-e{cap:g}" if cap else ""))
            all_runs = [one_run(strategy, n, hidden, cap, args.canaries, alpha) for _ in range(args.repeats)]
            results[name] = all_runs
            runs = [r for r in all_runs if not r.get("failed")]
            if not runs:
                print(f"{name:22} all {len(all_runs)} runs failed", flush=True)
                continue
            print(f"{name:22} checks {sum(r['checks_passed'] for r in all_runs)}/{len(all_runs)}  "
                  f"AUROC no noise {fmt([r['auroc_no_noise'] for r in runs])}  "
                  f"with noise {fmt([r['auroc_noise'] for r in runs])}  "
                  f"time {statistics.mean(r['seconds'] for r in runs):.0f} s", flush=True)
            if any("attacks" in r for r in runs):  # canaries if any, and the attack on real records
                pooled = pooled_attacks(runs)
                results[name + "/attacks-pooled"] = pooled
                for k, g in pooled.items():
                    if k != "receipts":
                        print(f"  {k:36} right {100 * g['share_right']:.1f}% "
                              f"({100 * g['interval'][0]:.1f}-{100 * g['interval'][1]:.1f}%) of "
                              f"{g.get('canaries', g.get('people'))}, "
                              f"epsilon shown at least {g['epsilon_shown']:.2f}", flush=True)
                print(f"  receipts: epsilon {pooled['receipts']['epsilon']:.2f}, at most "
                      f"{100 * pooled['receipts']['share_right_at_most']:.1f}% right", flush=True)
            tests = [r["removal"] for r in runs if "removal" in r]
            if tests:  # every device's own test, pooled over runs
                n = sum(t["devices"] for t in tests)
                pooled_removal = {
                    "devices": n, "stated_power": statistics.mean(t["stated_power"] for t in tests),
                    "held_found": sum(t["held"]["found"] * t["devices"] for t in tests) / n,
                    "removed_found": sum(t["removed"]["found"] * t["devices"] for t in tests) / n,
                    "removed_mean_z": sum(t["removed"]["mean_z"] * t["devices"] for t in tests) / n,
                    "later_rounds_found": sum(t["removed_later_rounds"]["found"] * t["devices"] for t in tests) / n,
                    "later_rounds_mean_z": sum(t["removed_later_rounds"]["mean_z"] * t["devices"] for t in tests) / n}
                results[name + "/removal-pooled"] = pooled_removal
                print(f"  own test, {n} devices: finds its uploads {100 * pooled_removal['held_found']:.1f}% "
                      f"(stated {100 * pooled_removal['stated_power']:.0f}%), after removal "
                      f"{100 * pooled_removal['removed_found']:.1f}%, in what later rounds kept "
                      f"{100 * pooled_removal['later_rounds_found']:.1f}%", flush=True)
    out = ROOT / "runs" / f"benchmark-{time.strftime('%Y%m%d-%H%M%S')}.json"
    out.write_text(json.dumps(results, indent=2) + "\n")
    print(f"details: {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
