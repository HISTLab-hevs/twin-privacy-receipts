# SPDX-License-Identifier: MIT
"""Attacks on canary people: what one person's updates reveal, set against their receipts.

A canary is a synthetic person that an auditor plants among the participants. Its device
does not train. Every round it sends the same crafted update, a secret direction scaled to
the clipping norm, times a secret sign (+1 or -1): one random yes/no secret, the worst case
for that person, because their whole update carries it. The update goes through the same
guard as everyone's (clipped, noised, recorded in the canary's ledger), so the canary has
receipts like anyone else. Only the auditor holds the directions and the signs.

The attacker then guesses each canary's sign from what it can see:
  - the coordinator's view: every update the canary sent, as the coordinator received it;
  - the released model: the change from the initial to the final model.
The guess is the sign of the projection onto the canary's direction, the best test when the
noise is Gaussian. Without noise it is always right; with the device's noise the receipts
bound it. A receipt of mu-Gaussian DP allows at most Phi(mu / 2) of these guesses to be
right (50% is chance), whatever the attacker does. The audit reports the share of correct
guesses with a 95% interval, and the epsilon the attack shows: the lower end of a one-sided
95% interval on that share, turned into mu and then epsilon with the receipts' own curve (the
noise is Gaussian). Canaries with random directions follow Andrew et al. (ICLR 2024).

If a device added less noise than its receipts state, the coordinator's view would show it:
the guesses would be right more often than the receipts allow (tests/test_audit.py).

Attacks on real people's records
    A canary is the worst case. The second attack is aimed at each real person's own record.
    The attacker is the coordinator and holds two full records: the person's own and a
    stranger's (another participant's). It knows the task, every round's model and every update
    the person's device sent, and guesses which of the two records the device holds. Local
    training is reproducible from the model and the round, so the attacker computes the update
    each record would give and takes the likelihood ratio, the best test against Gaussian
    noise. This is the game the receipts are about (this person's data, or someone else's in
    their place), played with real records, so the same bound applies: at most Phi(mu / 2).
"""

from __future__ import annotations

import json
import math
import secrets
from pathlib import Path

import numpy as np
from scipy.stats import norm

from twin_privacy_receipts import tasks
from twin_privacy_receipts.device import Device
from twin_privacy_receipts.privacy import best_guess, epsilon_for_delta

CANARY_FILE = "canary.json"  # on the canary's device: its secret sign and direction seed


# ---------------------------------------------------------------------------
# Planting (the auditor) and sending (the canary's device)
# ---------------------------------------------------------------------------
def new_key(pids: list[str]) -> dict:
    """The auditor's key: one random sign and one direction seed per canary.

    Half of the canaries get each sign (one more -1 when their number is odd), so always
    guessing one sign is right half of the time.

    Args:
        pids: The canaries' participant ids.

    Returns:
        {pid: {"sign": +1 or -1, "seed": the seed of its direction}}. Only the auditor holds it.
    """
    rng = np.random.default_rng(secrets.randbits(64))
    signs = np.array([1] * (len(pids) // 2) + [-1] * (len(pids) - len(pids) // 2))
    rng.shuffle(signs)
    return {pid: {"sign": int(s), "seed": int(rng.integers(2**63))} for pid, s in zip(pids, signs)}


def plant(device_root: Path, secret: dict) -> None:
    """Writes a canary's secret (its sign and direction seed) to its device folder.

    Args:
        device_root: The canary's device folder.
        secret: The canary's entry of the auditor's key (see "new_key").
    """
    (Path(device_root) / CANARY_FILE).write_text(json.dumps(secret) + "\n")


def direction(seed: int, size: int) -> np.ndarray:
    """A canary's secret direction: a random unit vector, the same for the same seed.

    Args:
        seed: The direction seed of the auditor's key.
        size: The number of values in one update.

    Returns:
        A vector of L2 norm 1.
    """
    v = np.random.default_rng(seed).standard_normal(size)
    return v / np.linalg.norm(v)


def canary_update(device_root: Path, shapes: list[tuple], clip_norm: float) -> list[np.ndarray]:
    """The canary's update: sign * C * direction, just inside the clipping norm.

    The factor 1 - 1e-6 keeps the norm within C after the cast to float32.

    Args:
        device_root: The canary's device folder, where "plant" left its secret.
        shapes: The shapes of the model's arrays, in the order the device sends them.
        clip_norm: C.

    Returns:
        The update, one float32 array per shape.
    """
    secret = json.loads((Path(device_root) / CANARY_FILE).read_text())
    sizes = [int(np.prod(s)) for s in shapes]
    flat = secret["sign"] * clip_norm * (1 - 1e-6) * direction(secret["seed"], sum(sizes))
    parts = np.split(flat, np.cumsum(sizes)[:-1])
    return [p.reshape(s).astype(np.float32) for p, s in zip(parts, shapes)]


def flatten(arrays) -> np.ndarray:
    """All the values of the arrays, in order, as one float64 vector."""
    return np.concatenate([np.asarray(a, np.float64).ravel() for a in arrays])


# ---------------------------------------------------------------------------
# The attack (the auditor, reading the coordinator's files)
# ---------------------------------------------------------------------------
def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a share of k successes out of n.

    Args:
        k: The number of successes.
        n: The number of trials.
        z: The normal quantile of the interval: 1.96 for a two-sided 95% interval; 1.645 and
            3.09 make either end a one-sided 95% and 99.9% bound.

    Returns:
        The lower and upper end, within [0, 1]; (0.0, 1.0) when n is 0.
    """
    if n == 0:
        return 0.0, 1.0
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def shown_epsilon(right: int, n: int, delta: float) -> float:
    """The epsilon a share of right guesses shows, with 95% confidence.

    The one-sided 95% lower end of the share is turned into mu = 2 * Phi^-1(share), the inverse
    of "best_guess", and then into epsilon on the receipts' own curve.

    Args:
        right: The number of right guesses.
        n: The number of guesses.
        delta: The receipts' delta.

    Returns:
        A lower bound on epsilon; 0.0 when the lower end of the share is not above one half.
    """
    low = wilson(right, n, z=1.645)[0]
    if low <= 0.5:
        return 0.0
    return epsilon_for_delta(2 * float(norm.ppf(low)), delta)


def guesses(scores: np.ndarray, signs: np.ndarray, delta: float, unit: str = "canaries") -> dict:
    """Scores the attacker's guesses: the guess is the sign of each score.

    Args:
        scores: One attack statistic per secret.
        signs: The true answers, +1 or -1.
        delta: The receipts' delta, for "shown_epsilon".
        unit: What is counted ("canaries" or "people"); the key under which the count is
            returned.

    Returns:
        A dict with the count under "unit", "right", "share_right", "interval" (two-sided 95%
        Wilson interval of the share) and "epsilon_shown".
    """
    right = int(np.sum(np.sign(scores) == signs))
    return {unit: len(signs), "right": right, "share_right": right / len(signs),
            "interval": list(wilson(right, len(signs))), "epsilon_shown": shown_epsilon(right, len(signs), delta)}


def attack(run_dir: Path, key: dict) -> dict:
    """Guesses every canary's sign from the coordinator's view and from the released model.

    From the view, the statistic is the sum over the rounds of the projection of the canary's
    update onto its direction; from the model, the projection of the change from the initial
    to the final model.

    Args:
        run_dir: A finished run's folder (run.json, the coordinator's files, the devices).
        key: The auditor's key (see "new_key").

    Returns:
        A dict with "noise" (where the run's noise was added), "receipts" (the largest mu and
        epsilon among the canaries, and the share of right guesses they allow) and the result
        of "guesses" for "coordinator_view" and "released_model".
    """
    run_dir = Path(run_dir)
    run = json.loads((run_dir / "run.json").read_text())
    coord = run_dir / "coordinator"
    models = np.load(coord / "models.npz")
    size = models["initial"].size
    pids = sorted(key)
    dirs = {pid: direction(key[pid]["seed"], size) for pid in pids}
    signs = np.array([key[pid]["sign"] for pid in pids])

    view = {pid: 0.0 for pid in pids}
    for path in sorted((coord / "view").glob("round-*.npz")):
        data = np.load(path)
        for pid, row in zip(data["pids"], data["updates"]):
            if str(pid) in view:
                view[str(pid)] += float(row @ dirs[str(pid)])
    shift = models["final"] - models["initial"]
    model = np.array([float(shift @ dirs[pid]) for pid in pids])

    devices = {pid: Device(Path(run["state_dir"]) / pid) for pid in pids}
    delta = devices[pids[0]].budget.delta
    mus = [d.budget.mu_spent() for d in devices.values()]
    eps = [d.budget.epsilon_spent() for d in devices.values()]
    return {
        "noise": run.get("noise", "device"),
        "receipts": {"mu": max(mus), "epsilon": max(eps), "share_right_at_most": best_guess(max(mus))},
        "coordinator_view": guesses(np.array([view[p] for p in pids]), signs, delta),
        "released_model": guesses(model, signs, delta),
    }


# ---------------------------------------------------------------------------
# The attack on real people's records (the coordinator, holding two candidate records)
# ---------------------------------------------------------------------------
def record_attack(run_dir: Path, cfg: dict) -> dict | None:
    """For every real person: own record or a stranger's? Guessed from every update they sent.

    The attacker recomputes the update each of the two records would give in every round and
    sums the log-likelihood ratio of what the device really sent.

    Args:
        run_dir: A finished run's folder, with the coordinator's view and every round's model.
        cfg: The run's public settings ("config" in run.json).

    Returns:
        The result of "guesses" (unit "people"), plus "receipts" and, when the devices added
        noise, "mu_between_the_two_records" (how far apart the two records' updates are, in
        units of the noise std) and "share_right_expected" (the mean of Phi(mu / 2) over the
        people). None if the run kept no round models or has fewer than two real people.
    """
    run_dir = Path(run_dir)
    run = json.loads((run_dir / "run.json").read_text())
    coord = run_dir / "coordinator"
    if not (coord / "models.npz").exists() or "rounds" not in np.load(coord / "models.npz"):
        return None
    models = np.load(coord / "models.npz")
    checkpoints = np.vstack([models["initial"][None, :], models["rounds"]])
    task = tasks.load(str(cfg["task"]))
    template = task.to_numpy(task.new_model_from_config(cfg))
    cuts = np.cumsum([v.size for v in template.values()])[:-1]

    def named(flat: np.ndarray) -> dict:
        """A flat model as the task's named arrays."""
        return {k: part.reshape(v.shape).astype(np.float32)
                for (k, v), part in zip(template.items(), np.split(flat, cuts))}

    canaries = set(run.get("canaries", []))
    devices = {p.name: Device(p) for p in sorted(Path(run["state_dir"]).iterdir())
               if (p / "ledger.jsonl").exists() and p.name not in canaries}
    pids = sorted(devices)
    if len(pids) < 2:
        return None
    noisy = bool(devices[pids[0]].prefs.add_noise)
    clip = float(cfg["clip-norm"])
    # The stranger: another participant's record, by a fixed random pairing.
    rng = np.random.default_rng(int(cfg["seed"]))
    order = [str(p) for p in rng.permutation(pids)]
    step = int(rng.integers(1, len(order)))
    stranger = {pid: devices[order[(i + step) % len(order)]].prefs.person for i, pid in enumerate(order)}

    def would_send(person: str, rnd: int) -> np.ndarray:
        """The update this record gives in this round, before the noise (as client_app and the guard do)."""
        start = named(checkpoints[rnd - 1])
        model = task.from_numpy(start)
        task.train_local(model, *task.participant_data(str(cfg["data-dir"]), person),
                         epochs=int(cfg["local-epochs"]), lr=float(cfg["learning-rate"]),
                         seed=int(cfg["seed"]) * 1000 + rnd)
        u = flatten(task.to_numpy(model).values()) - flatten(start.values())
        n = float(np.linalg.norm(u))
        return u * min(1.0, clip / n) if noisy and n > 0 else u

    score = {pid: 0.0 for pid in pids}
    gap = {pid: 0.0 for pid in pids}
    for path in sorted((coord / "view").glob("round-*.npz")):
        rnd = int(path.stem.split("-")[1])
        data = np.load(path)
        for pid, row in zip(data["pids"], data["updates"]):
            pid = str(pid)
            if pid not in score:
                continue
            own, other = would_send(devices[pid].prefs.person, rnd), would_send(stranger[pid], rnd)
            # log-likelihood ratio of "own record" against "the stranger's", up to the noise variance
            score[pid] += float(row.astype(np.float64) @ (own - other)) - float(own @ own - other @ other) / 2
            gap[pid] += float((own - other) @ (own - other))

    delta = devices[pids[0]].budget.delta
    mus = [d.budget.mu_spent() for d in devices.values()]
    out = guesses(np.array([score[p] for p in pids]), np.ones(len(pids)), delta, unit="people")
    out["receipts"] = {"mu": max(mus), "epsilon": max(d.budget.epsilon_spent() for d in devices.values()),
                       "share_right_at_most": best_guess(max(mus))}
    if noisy:  # how far apart the two records' updates really are, in the receipts' unit
        sigma = float(run["noise_multiplier"]) * clip
        real = np.sqrt(np.array([gap[p] for p in pids])) / sigma
        out["mu_between_the_two_records"] = {"median": float(np.median(real)), "p05": float(np.percentile(real, 5)),
                                             "p95": float(np.percentile(real, 95))}
        out["share_right_expected"] = float(np.mean(norm.cdf(real / 2)))
    return out


def _pct(x: float) -> str:
    """A share as a whole percentage."""
    return f"{100 * x:.0f}%"


def _row(label: str, g: dict) -> str:
    """One line of the attack tables, from a result of "guesses"."""
    lo, hi = g["interval"]
    return (f"  {label:36} {_pct(g['share_right']):>5} ({_pct(lo)}-{_pct(hi)})"
            f"      at least {g['epsilon_shown']:.2f}")


def report(run_dir: Path, baseline_dir: Path | None = None) -> dict | None:
    """Runs the attacks on a finished run (and its no-noise twin) and prints the tables.

    Writes the result to "audit.json" in the run folder.

    Args:
        run_dir: The run's folder.
        baseline_dir: The folder of the same run without noise, if there is one.

    Returns:
        A dict with "with_noise", "without_noise" (if a baseline was attacked) and
        "within_receipts": whether every attack on the run with noise stays within the bound
        its receipts state. None if there was nothing to attack.
    """
    run_dir = Path(run_dir)
    run = json.loads((run_dir / "run.json").read_text())
    cfg = run.get("config")
    key_path = run_dir / "auditor" / "canaries.json"
    key = json.loads(key_path.read_text()) if key_path.exists() else {}
    has_baseline = baseline_dir is not None and (Path(baseline_dir) / "coordinator" / "models.npz").exists()
    out: dict = {"with_noise": {}, "without_noise": {}}
    if key:
        out["with_noise"] = attack(run_dir, key)
        if has_baseline:
            out["without_noise"] = attack(baseline_dir, key)
    if cfg:
        records = record_attack(run_dir, cfg)
        if records:
            out["with_noise"]["own_record"] = records
            out["with_noise"].setdefault("receipts", records["receipts"])
        if records and has_baseline:
            out["without_noise"]["own_record"] = record_attack(baseline_dir, cfg)
    out = {k: v for k, v in out.items() if v}
    if "with_noise" not in out:
        return None
    noise, plain = out["with_noise"], out.get("without_noise", {})
    rec = noise["receipts"]
    head = f"  {'the attacker sees':36} {'guessed right (95% CI)':22} {'epsilon the attack shows'}"
    tested = []
    if key:
        print(f"\nAttacks on {len(key)} canary people (each hides one random yes/no secret in its updates)")
        print(head)
        print(_row("every update a canary sent", noise["coordinator_view"]))
        print(_row("the released model", noise["released_model"]))
        if "coordinator_view" in plain:
            print(_row("without noise: every update", plain["coordinator_view"]))
            print(_row("without noise: the released model", plain["released_model"]))
        tested += [(noise["coordinator_view"], "canaries"), (noise["released_model"], "canaries")]
    if "own_record" in noise:
        g = noise["own_record"]
        print(f"\nAttacks on {g['people']} real people's records (the attacker holds the person's record and a "
              f"stranger's,\nand guesses which of the two the device holds)")
        print(head)
        print(_row("every update the person sent", g))
        if "own_record" in plain:
            print(_row("without noise: every update", plain["own_record"]))
        m = g["mu_between_the_two_records"]
        print(f"  the two records' updates are mu {m['median']:.2f} apart (median; {m['p05']:.2f}-{m['p95']:.2f} for "
              f"9 people in 10), of the {g['receipts']['mu']:.2f} the receipts allow")
        tested.append((g, "people"))
    # Pass or fail at 99.9% (one-sided): with the device's noise the attack on a canary's updates
    # sits right at the bound, so the lower end of the 95% interval printed above passes it in
    # one honest run in forty.
    within = all(wilson(g["right"], g[unit], z=3.09)[0] <= rec["share_right_at_most"] for g, unit in tested)
    out["within_receipts"] = within
    print(f"  the receipts say epsilon {rec['epsilon']:.2f}: no attack can be right more than "
          f"{_pct(rec['share_right_at_most'])} of the time (50% is chance)")
    print(f"  {'ok  ' if within else 'FAIL'} the attacks stay within the receipts (tested at 99.9%)")
    (run_dir / "audit.json").write_text(json.dumps(out, indent=2, default=float) + "\n")
    return out
