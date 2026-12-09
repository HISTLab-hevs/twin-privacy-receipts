# SPDX-License-Identifier: MIT
"""Command line: "twin-privacy-receipts demo" and "twin-privacy-receipts verify RUN_DIR".

"demo" runs five steps:
  1. before joining: each person's device is set up from scenario.toml, shows what the
     session would cost them, and records their consent and cap in its ledger;
  2. the federation, through "flwr run" (then the same run without noise, for usefulness);
  3. an independent, standard-library-only check of the ledgers against the receipts;
  4. attacks on canary people planted by an auditor and on real people's records, set
     against their receipts;
  5. the removal of whoever withdrew, checked by their own device.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
import tomllib
from pathlib import Path

import numpy as np

from twin_privacy_receipts import audit, removal, tasks
from twin_privacy_receipts.device import Device, Preferences, pid_for
from twin_privacy_receipts.privacy import best_guess, compose, epsilon_for_delta, noise_multiplier_for, release_mu

ROOT = Path(__file__).resolve().parent.parent
MARK = "§"
SUPERLINK_PORT = "39191"  # not Flower's default 39091, so another Flower project is never reused
# Ray colours its log lines and, when a worker repeats a line, prints it again later with a
# "[repeated Nx across cluster]" note. Only the text after MARK is shown, without either.
_ANSI = re.compile(r"\x1b\[[0-9;]*m")
_RAY_REPEAT = re.compile(r"\s*\[repeated \d+x across cluster\].*$")


def _mark_text(line: str) -> tuple[str, bool]:
    """The text after MARK, and whether this is Ray's repeat of a line already shown."""
    text = _ANSI.sub("", line.split(MARK, 1)[1])
    repeated = bool(_RAY_REPEAT.search(text))
    return _RAY_REPEAT.sub("", text).strip(), repeated


def app_config() -> dict:
    """The run configuration's defaults, from "[tool.flwr.app.config]" in pyproject.toml."""
    with (ROOT / "pyproject.toml").open("rb") as f:
        return dict(tomllib.load(f)["tool"]["flwr"]["app"]["config"])


def scenario() -> dict:
    """The demo's people (caps, delta, withdrawals, canaries), from scenario.toml."""
    with (ROOT / "scenario.toml").open("rb") as f:
        return tomllib.load(f)


def _toml_value(v) -> str:
    """A value as "flwr run --run-config" wants it written (TOML)."""
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, str):
        return "'" + v.replace("'", "") + "'"
    return repr(v)


def group_ids(pids: list[str]) -> str:
    """Participant ids with consecutive runs folded: p01, p02, p04, p05 -> 'p01-p02, p04-p05'."""
    nums = sorted(int(p[1:]) for p in pids)
    out, start = [], None
    for i, n in enumerate(nums):
        start = n if start is None else start
        if i + 1 == len(nums) or nums[i + 1] != n + 1:
            out.append(f"p{start:02d}" if start == n else f"p{start:02d}-p{n:02d}")
            start = None
    return ", ".join(out)


def grouped_rows(rows: dict[str, tuple]) -> list[tuple[str, tuple]]:
    """Merges people whose rows are identical, keeping first-appearance order.

    Args:
        rows: {participant id: the values of that person's table row}.

    Returns:
        (label, row) pairs; the label is the group's ids as "group_ids" writes them, with the
        size of the group when it has more than one person.
    """
    groups: dict[tuple, list[str]] = {}
    for pid, row in rows.items():
        groups.setdefault(row, []).append(pid)
    return [(group_ids(p) + (f" ({len(p)})" if len(p) > 1 else ""), row) for row, p in groups.items()]


# ---------------------------------------------------------------------------
# Step 1: before joining
# ---------------------------------------------------------------------------
def join(cfg: dict, sc: dict, state_dir: Path, add_noise: bool = True, quiet: bool = False,
         canary_key: dict | None = None) -> None:
    """Step 1: sets up every device and prints what each one shows before joining.

    Each real person's device gets the cap, delta and scripted withdrawal of scenario.toml and
    records the consent in its ledger; the canaries, if any, get the default cap.

    Args:
        cfg: The run configuration.
        sc: The scenario (see "scenario").
        state_dir: Where the device folders are created, one per participant.
        add_noise: False only for the comparison run without noise.
        quiet: If True, the devices are set up and nothing is printed.
        canary_key: The auditor's key, {canary id: secret}; they take the last participant ids.
    """
    canary_key = canary_key or {}
    n, rounds = int(cfg["num-participants"]) - len(canary_key), int(cfg["num-server-rounds"])
    z, clip, delta = float(cfg["noise-multiplier"]), float(cfg["clip-norm"]), float(sc["delta"])
    alpha = sc.get("data", {}).get("dirichlet_alpha")
    people = tasks.load(str(cfg["task"])).select_participants(str(cfg["data-dir"]), n, int(cfg["seed"]),
                                                              alpha=None if alpha is None else float(alpha))
    for pid, secret in canary_key.items():  # the auditor plants its canaries, with the default cap
        prefs = Preferences(pid=pid, person="canary", cap_epsilon=float(sc["default_cap"]), delta=delta,
                            add_noise=add_noise, canary=True)
        audit.plant(Device.create(state_dir / pid, prefs, purpose="canary planted by an auditor").root, secret)
    rows = {}
    for i, person in enumerate(people):
        pid = pid_for(i)
        prefs = Preferences(pid=pid, person=person, cap_epsilon=float(sc.get("caps", {}).get(pid, sc["default_cap"])),
                            delta=delta, add_noise=add_noise,
                            withdraw_before_round=sc.get("withdrawals", {}).get(pid))
        device = Device.create(state_dir / pid, prefs, purpose="federated training of the demo classifier")
        plan = device.budget.plan(rounds, z)
        rows[pid] = (plan["cap"], plan["epsilon_if_all"], plan["uploads_within_cap"], plan["epsilon_spent"])
    if quiet:
        return
    mu1 = release_mu(z)
    mu_all = compose([mu1] * rounds)
    task = tasks.load(str(cfg["task"]))
    numbers = sum(v.size for v in task.to_numpy(task.new_model_from_config(cfg)).values())
    finds = removal.power(rounds, numbers, int(cfg["num-participants"]), z)
    print("\nBefore joining (what each person's device shows)")
    print("  protects  : everything this device uploads, i.e. what training learns from all of this person's records")
    print("  against   : the coordinator and anyone who receives the trained model")
    print(f"  how       : each update is clipped to norm {clip:g} and gets Gaussian noise of std {z * clip:g}, "
          f"from a secret kept on the device")
    print(f"  meaning   : for any two versions of this person's data, the chance of anything the coordinator "
          f"or a model user sees changes by at most e^epsilon, plus {delta:g}")
    print(f"              e.g. after all {rounds} uploads, anyone guessing one yes/no secret about this person "
          f"from everything this device sent is right at most {100 * best_guess(mu_all):.0f}% of the time "
          f"(50% is chance)")
    print("  relies on : only that this device runs the published client; the noise is added here, so the "
          "guarantee does not depend on the coordinator or the other participants")
    print("  not hidden: whether, when and how often the person took part")
    print(f"  can check : whether a published model still holds this device's uploads, for instance after a "
          f"withdrawal, with the noise only this device can regenerate")
    print(f"              with {numbers:,} numbers per update and {int(cfg['num-participants'])} devices, it finds "
          f"all {rounds} uploads {removal.share(finds)} of the time, at {100 * removal.FALSE_ALARMS:.0f}% false alarms")
    print(f"  over time : the device adds every upload to its ledger (one upload costs epsilon "
          f"{epsilon_for_delta(mu1, delta):.2f} alone) and stops before the person's lifetime cap\n")
    print(f"  {'people':28} {'cap eps':>8} {'eps if all ' + str(rounds) + ' sent':>17} "
          f"{'uploads within cap':>19} {'already spent':>14}")
    for label, (cap, eps_all, within, spent) in grouped_rows(rows):
        print(f"  {label:28} {cap:8.2f} {eps_all:17.2f} {within:>12} of {rounds} {spent:14.2f}")
    if canary_key:
        print(f"  plus {len(canary_key)} canary people ({group_ids(list(canary_key))}), planted by an auditor: each "
              f"hides one random yes/no secret in its updates, with the default cap")


# ---------------------------------------------------------------------------
# Step 2: the federation
# ---------------------------------------------------------------------------
def flower_env() -> dict:
    """The environment "flwr" is run with: its state in the repository, its own port, no telemetry."""
    env = dict(os.environ)
    env.update({
        "FLWR_HOME": str(ROOT / ".flwr"),          # keep Flower's state inside the repository
        "FLWR_LOCAL_SUPERLINK_HTTP_API_PORT": SUPERLINK_PORT,
        "FLWR_TELEMETRY_ENABLED": "0",             # no usage reporting from a privacy demo
        "FLWR_DISABLE_UPDATE_CHECK": "1",
        "RAY_USAGE_STATS_ENABLED": "0",
        "PYTHONUNBUFFERED": "1",
    })
    return env


def _flwr() -> str:
    """The "flwr" executable: the one on PATH, else the one next to this Python."""
    return shutil.which("flwr") or str(Path(sys.executable).parent / "flwr")


def _run_status(run_id: str) -> str:
    """The status "flwr ls" reports for a run, e.g. "finished:completed"; "unknown" if it cannot be read."""
    out = subprocess.run([_flwr(), "ls", "--run-id", run_id, "--format", "json"], cwd=ROOT,
                         env=flower_env(), capture_output=True, text=True)
    try:
        return json.loads(out.stdout)["runs"][0]["status"]
    except (ValueError, KeyError, IndexError):
        return "unknown"


def federate(cfg: dict, overrides: dict, log_path: Path, show: bool, timeout: float = 1800) -> None:
    """Runs "flwr run --stream", then waits until the run has really finished.

    The log stream can end before the run does, so the run status is polled and the
    demo's own lines are recovered from the full log. Exits the process if the run cannot be
    started or does not end as completed.

    Args:
        cfg: The run configuration; the number of participants sets the number of SuperNodes.
        overrides: The run-config values passed to "flwr run".
        log_path: Where Flower's whole output is written.
        show: Whether the demo's own lines (after MARK) are printed.
        timeout: The longest wait, in seconds, for the run to finish after the stream ended.
    """
    run_config = " ".join(f"{k}={_toml_value(v)}" for k, v in overrides.items())
    cmd = [_flwr(), "run", str(ROOT), "--stream", "--run-config", run_config,
           "--federation-config", f"num-supernodes={int(cfg['num-participants'])}"]
    log_path.parent.mkdir(parents=True, exist_ok=True)
    shown: list[str] = []
    run_id = None
    with log_path.open("w") as log, subprocess.Popen(
            cmd, cwd=ROOT, env=flower_env(), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1) as proc:
        for line in proc.stdout:
            log.write(line)
            if run_id is None and "Successfully started run" in line:
                run_id = line.split()[-1].strip()
            if MARK in line:
                text, repeated = _mark_text(line)
                shown.append(text)
                if show and not repeated:
                    print("  " + text)
    if proc.returncode != 0 or run_id is None:
        sys.exit(f"flwr run failed (exit {proc.returncode}); see {log_path}")

    deadline = time.time() + timeout
    status = _run_status(run_id)
    while not status.startswith("finished") and time.time() < deadline:
        time.sleep(2)
        status = _run_status(run_id)
    full = subprocess.run([_flwr(), "log", run_id, "--show"], cwd=ROOT, env=flower_env(),
                          capture_output=True, text=True).stdout
    with log_path.open("a") as log:
        log.write("\n# --- full run log (flwr log --show) ---\n" + full)
    marks = [_mark_text(line) for line in full.splitlines() if MARK in line]
    for text, repeated in marks[len(shown):]:
        if show and not repeated:
            print("  " + text)
    shutil.rmtree(ROOT / ".flwr" / "runtime-envs" / run_id, ignore_errors=True)
    if status != "finished:completed":
        sys.exit(f"Flower run {run_id} ended with status '{status}'; see {log_path}")


def stop_local_superlink() -> None:
    """Stops our local SuperLink only: "flwr run" leaves one running in the background."""
    subprocess.run(["pkill", "-f", str(ROOT / ".flwr" / "local-superlink")], check=False, capture_output=True)


# ---------------------------------------------------------------------------
# Steps 3 to 5: the independent check, the attacks, the removal
# ---------------------------------------------------------------------------
def _scorer(cfg: dict | None):
    """A scorer for removal.report: flat model -> metrics on the public test people.

    Args:
        cfg: The run's public settings ("config" in run.json), or None.

    Returns:
        The scoring function, or None without settings.
    """
    if not cfg:
        return None
    task = tasks.load(str(cfg["task"]))
    template = task.to_numpy(task.new_model_from_config(cfg))
    cuts = np.cumsum([v.size for v in template.values()])[:-1]
    test = task.public_loader(str(cfg["data-dir"]), "test")

    def score(flat) -> dict:
        """The task's metrics for a flat model, on the test people."""
        arrays = {k: part.reshape(v.shape).astype(np.float32)
                  for (k, v), part in zip(template.items(), np.split(np.asarray(flat), cuts))}
        return task.evaluate(task.from_numpy(arrays), test)
    return score


def verify(run_dir: Path) -> bool:
    """Steps 3 to 5 on a finished run: the checker, the attacks and the removal test.

    The checker (verify_run.py) runs in a separate, isolated Python process. Prints the
    report and writes "summary.json" in the run folder.

    Args:
        run_dir: The run's folder.

    Returns:
        True if every check passed, the attacks stayed within the receipts and no withdrawn
        person's test found a trace after the removal.
    """
    run_dir = Path(run_dir)
    print("\nVerification (standard library only, reading files)")
    verifier = Path(__file__).with_name("verify_run.py")
    checked = subprocess.run([sys.executable, "-I", "-S", str(verifier), str(run_dir)],
                             capture_output=True, text=True)
    print(checked.stdout.rstrip() or checked.stderr.rstrip())
    ok = checked.returncode == 0
    result = json.loads((run_dir / "verification.json").read_text())

    canaries = set(json.loads((run_dir / "run.json").read_text()).get("canaries", []))
    print("\nPer-person ledgers (read from each device)" + (", canaries left out" if canaries else ""))
    print(f"  {'people':28} {'cap eps':>8} {'uploads':>8} {'received':>9} {'eps spent':>10}  stopped")
    rows = {pid: (p["cap"], p["uploads_this_run"], p["received_by_coordinator"], round(p["epsilon_spent"], 6),
                  f"from round {p['stopped_from_round']} ({p['stop_reason']})" if p["stopped_from_round"] else "-")
            for pid, p in result["people"].items() if pid not in canaries}
    for label, (cap, up, rec, spent, stop) in grouped_rows(rows):
        print(f"  {label:28} {cap:8.2f} {up:8} {rec:9} {spent:10.2f}  {stop}")

    summary = dict(result)
    for name, key in (("coordinator", "with_noise"), ("baseline/coordinator", "without_noise")):
        res = run_dir / name / "result.json"
        if res.exists():
            summary[key] = json.loads(res.read_text())["test"]
    if "with_noise" in summary and "without_noise" in summary:
        a, b = summary["with_noise"], summary["without_noise"]
        print("\nUsefulness on held-out synthetic people")
        print(f"  AUROC     without noise {b['auroc']:.3f}   with noise {a['auroc']:.3f}   (0.5 = chance)")
        print(f"  accuracy  without noise {b['accuracy']:.3f}   with noise {a['accuracy']:.3f}   "
              f"(always guessing the majority class: {a['majority']:.3f})")
    attacks = audit.report(run_dir, run_dir / "baseline")
    if attacks is not None:
        summary["attacks"] = attacks
        ok = ok and attacks["within_receipts"]
    removed = removal.report(run_dir, evaluate=_scorer(json.loads((run_dir / "run.json").read_text()).get("config")))
    if removed is not None:
        summary["removal"] = removed
        ok = ok and removed["ok"]
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=float) + "\n")
    print(f"\nSummary: {run_dir.relative_to(ROOT) if run_dir.is_relative_to(ROOT) else run_dir}/summary.json")
    return ok


# ---------------------------------------------------------------------------
def demo(args) -> int:
    """Runs the demo end to end and leaves everything in "runs/<label>/".

    Args:
        args: The parsed command line (see "main").

    Returns:
        The exit code: 0 if every check passed, 1 otherwise.
    """
    t0 = time.time()
    cfg, sc = app_config(), scenario()
    cfg["strategy"] = args.strategy
    people = int(args.participants or sc["participants"])
    n_canaries = int(sc.get("audit", {}).get("canaries", 0) if args.canaries is None else args.canaries)
    cfg["num-participants"] = people + n_canaries
    canary_key = audit.new_key([pid_for(people + j) for j in range(n_canaries)])
    suffix = ""
    if args.hidden:     # context: a larger or smaller model, so more or fewer numbers per update
        cfg["hidden-units"] = args.hidden
        suffix += f"-h{args.hidden}"
    if args.alpha:      # context: how non-IID the people are (Dirichlet concentration of their label mix)
        sc.setdefault("data", {})["dirichlet_alpha"] = args.alpha
        suffix += f"-a{args.alpha:g}"
    if args.cap:        # context: everyone has this cap, and the noise is set so all rounds fit in it
        sc["default_cap"] = args.cap
        sc["caps"] = {pid: min(c, args.cap) for pid, c in sc.get("caps", {}).items()}
        cfg["noise-multiplier"] = noise_multiplier_for(args.cap, int(cfg["num-server-rounds"]), float(sc["delta"]))
        suffix += f"-e{args.cap:g}"
    label = f"{time.strftime('%Y%m%d-%H%M%S')}-{args.strategy}-n{people}{suffix}"
    run_dir = (ROOT / "runs" / label).resolve()
    state_dir = run_dir / "devices"
    cfg.update({"data-dir": str((ROOT / "data").resolve()), "state-dir": str(state_dir),
                "run-dir": str(run_dir), "run-label": label, "noise-label": "local",
                "num-canaries": n_canaries, "save-view": True})
    run_dir.mkdir(parents=True)
    # The session's public settings, kept with the run so that it can be attacked and checked again later.
    public = {k: cfg[k] for k in ("task", "hidden-units", "seed", "clip-norm", "local-epochs", "learning-rate",
                                  "server-learning-rate", "data-dir")}
    if canary_key:  # the auditor's key: only the auditor holds it
        (run_dir / "auditor").mkdir()
        (run_dir / "auditor" / "canaries.json").write_text(json.dumps(canary_key, indent=2) + "\n")
    (run_dir / "run.json").write_text(json.dumps({"state_dir": str(state_dir), "run_label": label,
                                                  "rounds": cfg["num-server-rounds"], "strategy": args.strategy,
                                                  "participants": cfg["num-participants"],
                                                  "hidden_units": int(cfg["hidden-units"]),
                                                  "noise_multiplier": float(cfg["noise-multiplier"]),
                                                  "canaries": sorted(canary_key),
                                                  "config": public}, indent=2) + "\n")

    join(cfg, sc, state_dir, canary_key=canary_key)
    h = int(cfg["hidden-units"])
    who = f"{people} people" + (f" and {n_canaries} canaries" if n_canaries else "")
    alpha = sc.get("data", {}).get("dirichlet_alpha")
    if alpha is not None:
        who += f" (one person per client, non-IID: label mix from a Dirichlet with alpha {float(alpha):g})"
    print(f"\nFederated training: {who}, {cfg['num-server-rounds']} rounds, "
          f"{args.strategy}, MLP with {h} hidden units ({8 * h + 2:,} numbers per update), Flower simulation")
    keys = ("data-dir", "state-dir", "run-dir", "run-label", "strategy", "num-participants", "noise-label",
            "task", "hidden-units", "noise-multiplier", "num-canaries", "save-view")
    try:
        federate(cfg, {k: cfg[k] for k in keys}, run_dir / "flower.log", show=True)
        if not args.no_baseline:
            print("  (the same run without noise, for the usefulness comparison ...)")
            base_dir = run_dir / "baseline"
            base = dict(cfg, **{"state-dir": str(base_dir / "devices"), "run-dir": str(base_dir),
                                "run-label": label + "-baseline", "noise-label": "none"})
            base_dir.mkdir(parents=True)
            (base_dir / "run.json").write_text(json.dumps({"state_dir": str(base_dir / "devices"),
                                                           "noise": "none", "run_label": label + "-baseline",
                                                           "noise_multiplier": float(cfg["noise-multiplier"]),
                                                           "canaries": sorted(canary_key)}, indent=2) + "\n")
            join(base, sc, base_dir / "devices", add_noise=False, quiet=True, canary_key=canary_key)
            federate(base, {k: base[k] for k in keys}, base_dir / "flower.log", show=False)
    finally:
        stop_local_superlink()
    ok = verify(run_dir)
    print(f"Finished in {time.time() - t0:.0f} s")
    return 0 if ok else 1


def main() -> None:
    """Entry point of "twin-privacy-receipts": "demo" or "verify RUN_DIR"."""
    ap = argparse.ArgumentParser(prog="twin-privacy-receipts")
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("demo", help="run the demo end to end")
    d.add_argument("--strategy", choices=["fedavg", "fedgp"], default="fedavg")
    d.add_argument("--participants", type=int, help="number of people (default: scenario.toml)")
    d.add_argument("--hidden", type=int, help="hidden units of the MLP (default 256, i.e. 2,050 numbers per update)")
    d.add_argument("--alpha", type=float, help="Dirichlet concentration of the people's label mix "
                                              "(default: scenario.toml; smaller is more non-IID)")
    d.add_argument("--cap", type=float, help="give everyone this epsilon cap and set the noise so all rounds fit")
    d.add_argument("--canaries", type=int, help="canary people to plant for the attacks (default: scenario.toml)")
    d.add_argument("--no-baseline", action="store_true", help="skip the run without noise")
    v = sub.add_parser("verify", help="check a finished run's ledgers against the coordinator's receipts")
    v.add_argument("run_dir")
    args = ap.parse_args()
    if args.cmd == "demo":
        sys.exit(demo(args))
    sys.exit(0 if verify(Path(args.run_dir)) else 1)


if __name__ == "__main__":
    main()
