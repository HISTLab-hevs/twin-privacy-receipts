# SPDX-License-Identifier: MIT
"""Client-side privacy budget: accountant, mechanism, ledger and budget.

Everything a person's device needs to compute, enforce and later check their own
differential-privacy budget lives in this one file, so it can be read in one sitting.

What is protected
    One client holds one person's data. Before anything leaves the device the client
    clips the update to L2 norm C and adds Gaussian noise N(0, (zC)^2 I). For any two
    versions of this person's data, the distribution of everything the client uploads
    changes by at most e^epsilon plus delta; whatever the coordinator computes from the
    uploads, and the released model, inherit this. It does not hide whether, when or how
    often the person took part.

Neighbouring datasets
    Replace-one: this person's data versus anyone else's in their place. Participation is
    visible, so add/remove adjacency does not describe what is protected. Two clipped
    updates can differ by up to 2C: one release is mu = 2/z Gaussian-DP.

Accounting
    Gaussian mechanisms compose exactly in Gaussian DP (Dong, Roth & Su, 2022):
    mu_total = sqrt(sum mu_i^2), also when the person stops at a cap chosen in advance
    (a privacy filter; Smith & Thakurta, 2022). The (epsilon, delta) curve of mu-GDP is
    delta(eps) = Phi(-eps/mu + mu/2) - e^eps * Phi(-eps/mu - mu/2).
    There is no amplification by subsampling: the client knows it was selected.

Noise secrecy
    The noise seed is derived from a secret that never leaves the device. The ledger
    stores only a commitment (SHA-256) to each seed, so the person can later prove what
    noise was used without anyone being able to remove it in the meantime.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.stats import norm

SENSITIVITY_FACTOR = 2.0  # replace-one adjacency: sensitivity = 2C
GENESIS = "0" * 64


# ---------------------------------------------------------------------------
# Accountant
# ---------------------------------------------------------------------------
def release_mu(noise_multiplier: float) -> float:
    """Gaussian-DP parameter of one release.

    Two updates clipped to C differ by at most 2C and the noise std is z*C, so
    mu = 2C / (zC) = 2 / z.

    Args:
        noise_multiplier: z, the noise std in units of the clipping norm C.

    Returns:
        mu = 2 / z.

    Raises:
        ValueError: If "noise_multiplier" is not positive.
    """
    if not noise_multiplier > 0:
        raise ValueError("noise_multiplier must be positive")
    return SENSITIVITY_FACTOR / noise_multiplier


def compose(mus) -> float:
    """Exact composition of Gaussian-DP releases.

    Args:
        mus: The mu of every release (any iterable of floats).

    Returns:
        mu_total = sqrt(sum mu_i^2); 0.0 when there is no release.
    """
    return math.sqrt(sum(m * m for m in mus))


def _check_delta(delta: float) -> None:
    """Raises ValueError unless "delta" is in (0, 1)."""
    if not 0 < delta < 1:
        raise ValueError("delta must be in (0, 1)")


def delta_for_epsilon(epsilon: float, mu: float) -> float:
    """Smallest delta such that a mu-GDP mechanism is (epsilon, delta)-DP.

    delta(eps) = Phi(-eps/mu + mu/2) - e^eps * Phi(-eps/mu - mu/2) (Dong, Roth & Su, 2022).

    Args:
        epsilon: The epsilon at which the curve is read (0 or more).
        mu: The mechanism's Gaussian-DP parameter.

    Returns:
        delta(epsilon); 0.0 when "mu" is 0 or less (nothing was released).
    """
    if mu <= 0:
        return 0.0
    a = -epsilon / mu + mu / 2
    b = -epsilon / mu - mu / 2
    # log-space for the second term: e^eps can overflow while Phi(b) underflows
    return float(norm.cdf(a) - math.exp(epsilon + norm.logcdf(b)))


def epsilon_for_delta(mu: float, delta: float) -> float:
    """Smallest epsilon such that a mu-GDP mechanism is (epsilon, delta)-DP.

    Found by bisection on "delta_for_epsilon", which falls as epsilon grows.

    Args:
        mu: The mechanism's Gaussian-DP parameter.
        delta: The delta of the (epsilon, delta) statement, in (0, 1).

    Returns:
        The epsilon, taken from the upper end of the last bracket so that it is never
        understated; 0.0 when "mu" is 0 or less, or when "delta" already holds at epsilon 0.

    Raises:
        ValueError: If "delta" is not in (0, 1).
    """
    _check_delta(delta)
    if mu <= 0 or delta_for_epsilon(0.0, mu) <= delta:
        return 0.0
    lo, hi = 0.0, 1.0
    while delta_for_epsilon(hi, mu) > delta:
        hi *= 2
    for _ in range(100):
        mid = (lo + hi) / 2
        if delta_for_epsilon(mid, mu) > delta:
            lo = mid
        else:
            hi = mid
    return hi


def noise_multiplier_for(cap_epsilon: float, uploads: int, delta: float) -> float:
    """Smallest noise multiplier for which "uploads" releases stay within "cap_epsilon".

    Used when a run fixes the cap and every round must fit. "uploads" releases at z compose
    to mu_total = sqrt(uploads) * 2 / z, so bisection finds the largest mu_total whose epsilon
    is within the cap and z = 2 * sqrt(uploads) / mu_total.

    Args:
        cap_epsilon: The epsilon that all the releases together must not exceed.
        uploads: The number of releases.
        delta: The delta of the (epsilon, delta) statement, in (0, 1).

    Returns:
        z, rounded up to 3 decimals (more noise, so the cap still holds).

    Raises:
        ValueError: If "cap_epsilon" is not positive, "uploads" is below 1 or "delta" is not
            in (0, 1).
    """
    if not cap_epsilon > 0 or uploads < 1:
        raise ValueError("cap_epsilon must be positive and uploads at least 1")
    lo, hi = 1e-6, 1.0
    while epsilon_for_delta(hi, delta) < cap_epsilon:
        hi *= 2
    for _ in range(100):  # epsilon grows with mu: find the largest total mu within the cap
        mid = (lo + hi) / 2
        if epsilon_for_delta(mid, delta) <= cap_epsilon:
            lo = mid
        else:
            hi = mid
    z = SENSITIVITY_FACTOR * math.sqrt(uploads) / lo
    return math.ceil(z * 1000) / 1000


def best_guess(mu: float) -> float:
    """Highest share of right guesses any attacker can reach on one yes/no secret.

    The secret is which of two versions of this person's data the device holds, both equally
    likely. Under mu-GDP no test is right more often than Phi(mu / 2); 0.5 is chance.

    Args:
        mu: The person's total Gaussian-DP parameter.

    Returns:
        Phi(mu / 2), between 0.5 and 1.
    """
    return float(norm.cdf(mu / 2))


def detection_power(mu: float, false_positive_rate: float = 0.01) -> float:
    """Best true-positive rate of any test that tells this person's data from a replacement.

    This is the mu-GDP trade-off curve read at one false-positive rate.

    Args:
        mu: The person's total Gaussian-DP parameter.
        false_positive_rate: alpha, how often the test may wrongly say "this person's data".

    Returns:
        Phi(Phi^-1(alpha) + mu).
    """
    return float(norm.cdf(norm.ppf(false_positive_rate) + mu))


# ---------------------------------------------------------------------------
# Mechanism
# ---------------------------------------------------------------------------
def new_device_secret() -> str:
    """A new 256-bit device secret, hex-encoded, from the operating system's random source."""
    return os.urandom(32).hex()


def noise_seed(secret_hex: str, label: str, position: int) -> bytes:
    """Seed of one release's noise: HMAC-SHA256(device secret, "<label>|<position>").

    The guard passes the ledger position the release is about to take, so a seed is never
    used twice, whatever the coordinator sends. The seed never leaves the device; the ledger
    keeps its SHA-256 as a commitment.

    Args:
        secret_hex: The device secret, hex-encoded.
        label: What the seed is for; the guard uses "release".
        position: The ledger entry number ("seq") of the release.

    Returns:
        The 32-byte seed.
    """
    return hmac.new(bytes.fromhex(secret_hex), f"{label}|{position}".encode(), hashlib.sha256).digest()


def clip_and_noise(update: list[np.ndarray], clip_norm: float, noise_multiplier: float,
                   seed: bytes) -> tuple[list[np.ndarray], float]:
    """Clips the whole update to L2 norm C, then adds N(0, (zC)^2) to every coordinate.

    The norm is taken over all the arrays together. An update already within C is not scaled.

    Args:
        update: The raw update, one array per model tensor.
        clip_norm: C, the L2 bound.
        noise_multiplier: z; the noise std is z * C.
        seed: The 32-byte noise seed (see "noise_seed").

    Returns:
        The protected update (float32 arrays of the same shapes) and the L2 norm before
        clipping.

    Raises:
        ValueError: If the update holds NaN or infinite values, which clipping cannot bound.
    """
    norm_before = math.sqrt(sum(float(np.sum(u.astype(np.float64) ** 2)) for u in update))
    if not math.isfinite(norm_before):
        raise ValueError("update contains NaN or infinite values")
    scale = min(1.0, clip_norm / norm_before) if norm_before > 0 else 1.0
    sigma = noise_multiplier * clip_norm
    rng = np.random.default_rng(np.frombuffer(seed, dtype=np.uint32))
    protected = [
        (u.astype(np.float64) * scale + rng.normal(0.0, sigma, size=u.shape)).astype(np.float32)
        for u in update
    ]
    return protected, norm_before


def update_digest(arrays: list[np.ndarray]) -> str:
    """SHA-256 over the float32 bytes of the arrays, in order.

    Client and coordinator compute it the same way, so a received update can be matched to a
    ledger entry.

    Args:
        arrays: The update as sent, one array per model tensor.

    Returns:
        The digest, in hex.
    """
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(a, dtype=np.float32).tobytes())
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Ledger
# ---------------------------------------------------------------------------
# Where the noise was added, and what the person's guarantee then relies on. Every release
# receipt states both. The demo adds the noise on the device; adding it at the coordinator or
# once on a secure sum (with the assumption each relies on) is part of the funded work.
GUARANTEES = {
    "device": "only that this device runs the published client; not the coordinator, "
              "not the other participants",
    "none": "no protection: a throw-away no-DP baseline ledger, never used to send",
}


def entry_hash(prev: str, body: dict) -> str:
    """Hash of one ledger entry, chained to the entry before it.

    Args:
        prev: The hash of the previous entry ("GENESIS" for the first).
        body: The entry without its own "hash" field.

    Returns:
        SHA-256, in hex, of "prev" followed by the body as canonical JSON (sorted keys, no
        spaces).
    """
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256((prev + canonical).encode()).hexdigest()


class Ledger:
    """Append-only, hash-chained JSON-lines file kept on the person's device.

    An entry is flushed and fsync'ed before the caller acts on it: a release entry is on
    disk before the update is handed to the network, so if writing fails nothing is sent.
    Each upload also carries its entry's (seq, hash) to the coordinator, which keeps them
    as anchors: a ledger cut short later no longer contains them, so truncation is caught.

    Attributes:
        path: The ledger file; it is created with the first entry.
    """

    def __init__(self, path: Path):
        self.path = Path(path)

    def entries(self) -> list[dict]:
        """Every entry, in the order written; an empty list if the file does not exist yet."""
        if not self.path.exists():
            return []
        with self.path.open() as f:
            return [json.loads(line) for line in f if line.strip()]

    def append(self, kind: str, **fields) -> dict:
        """Appends one entry and fsyncs it before returning.

        Args:
            kind: The entry type: "consent_granted", "consent_withdrawn", "release", "declined"
                or "removal_checked".
            **fields: The entry's own fields.

        Returns:
            The entry as written, with its "seq", "ts", "prev" and "hash".
        """
        entries = self.entries()
        prev = entries[-1]["hash"] if entries else GENESIS
        body = {"seq": len(entries), "ts": round(time.time(), 3), "kind": kind, **fields, "prev": prev}
        entry = {**body, "hash": entry_hash(prev, body)}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a") as f:
            f.write(json.dumps(entry, sort_keys=True) + "\n")
            f.flush()
            os.fsync(f.fileno())
        return entry

    def verify(self) -> tuple[bool, str]:
        """Recomputes the hash chain.

        Returns:
            (True, "ok"), or False with the first entry that breaks the chain and how.
        """
        prev = GENESIS
        for i, entry in enumerate(self.entries()):
            body = {k: v for k, v in entry.items() if k != "hash"}
            if entry.get("seq") != i or entry.get("prev") != prev:
                return False, f"entry {i}: broken link"
            if entry_hash(prev, body) != entry.get("hash"):
                return False, f"entry {i}: content does not match its hash"
            prev = entry["hash"]
        return True, "ok"


# ---------------------------------------------------------------------------
# Budget
# ---------------------------------------------------------------------------
@dataclass
class Decision:
    """Whether one more release may be sent.

    Attributes:
        allowed: True if the release fits the person's consent and cap.
        reason: "ok", "cap", "withdrawn" or "no-consent" from "PrivacyBudget.check". The guard
            also records "invalid-update" (followed by the error, if there is one) when it
            rejects what the ClientApp returned.
        epsilon_after: Epsilon if the release were sent ("ok" and "cap"); otherwise epsilon
            spent so far.
    """

    allowed: bool
    reason: str
    epsilon_after: float


class BudgetError(RuntimeError):
    """Raised when a release would break the person's consent or cap, or a grant would change delta."""


class PrivacyBudget:
    """A person's lifetime budget, derived entirely from their own ledger.

    Nothing is cached: every answer is recomputed from the ledger's entries.

    Attributes:
        ledger: The person's ledger.
    """

    def __init__(self, ledger: Ledger):
        self.ledger = ledger

    # --- state read from the ledger -------------------------------------
    def consent(self) -> dict | None:
        """The latest "consent_granted" entry, or None if consent was never given."""
        grants = [e for e in self.ledger.entries() if e["kind"] == "consent_granted"]
        return grants[-1] if grants else None

    @property
    def withdrawn(self) -> bool:
        """True once consent was withdrawn; a later grant does not undo it."""
        return any(e["kind"] == "consent_withdrawn" for e in self.ledger.entries())

    @property
    def cap(self) -> float:
        """The person's lifetime epsilon cap; 0.0 before any consent."""
        c = self.consent()
        return float(c["cap_epsilon"]) if c else 0.0

    @property
    def delta(self) -> float:
        """The ledger's delta; before any consent 0.5, a placeholder (nothing can be released)."""
        c = self.consent()
        return float(c["delta"]) if c else 0.5

    def releases(self) -> list[dict]:
        """Every "release" entry (the receipts), in the order written."""
        return [e for e in self.ledger.entries() if e["kind"] == "release"]

    def mu_spent(self) -> float:
        """mu_total of every release so far, over all runs."""
        return compose(e["mu"] for e in self.releases())

    def epsilon_spent(self) -> float:
        """Epsilon of every release so far, at the ledger's delta."""
        return epsilon_for_delta(self.mu_spent(), self.delta)

    # --- actions ---------------------------------------------------------
    def grant(self, cap_epsilon: float, delta: float, purpose: str) -> dict:
        """Records consent.

        A lifetime cap can only be lowered and delta cannot change, otherwise the reported
        epsilon would stop being a guarantee.

        Args:
            cap_epsilon: The cap asked for; the entry holds the lower of this and the current
                cap.
            delta: The ledger's delta, in (0, 1).
            purpose: What the person consents to, in words.

        Returns:
            The "consent_granted" entry.

        Raises:
            ValueError: If "cap_epsilon" is not positive or "delta" is not in (0, 1).
            BudgetError: If "delta" differs from the one the ledger already has.
        """
        _check_delta(delta)
        if not cap_epsilon > 0:
            raise ValueError("cap must be positive")
        current = self.consent()
        if current is not None:
            if float(current["delta"]) != float(delta):
                raise BudgetError("delta is fixed for the lifetime of a ledger")
            cap_epsilon = min(cap_epsilon, float(current["cap_epsilon"]))
        return self.ledger.append("consent_granted", cap_epsilon=cap_epsilon, delta=delta, purpose=purpose)

    def withdraw(self, note: str = "") -> dict:
        """Records that the person withdrew consent; "check" refuses every release afterwards.

        Args:
            note: Why or when, in words.

        Returns:
            The "consent_withdrawn" entry.
        """
        return self.ledger.append("consent_withdrawn", note=note)

    def plan(self, rounds: int, noise_multiplier: float) -> dict:
        """What joining a session would cost, given what is already spent.

        Args:
            rounds: The number of releases the session asks for.
            noise_multiplier: z of every release.

        Returns:
            A dict with "rounds", "epsilon_if_all" (epsilon after all of them), "epsilon_spent",
            "cap", "delta" and "uploads_within_cap" (how many of them fit under the cap).
        """
        mu = release_mu(noise_multiplier)
        spent = [self.mu_spent()]
        allowed = 0
        while allowed < rounds and epsilon_for_delta(compose(spent + [mu] * (allowed + 1)), self.delta) <= self.cap:
            allowed += 1
        return {
            "rounds": rounds,
            "epsilon_if_all": epsilon_for_delta(compose(spent + [mu] * rounds), self.delta),
            "epsilon_spent": self.epsilon_spent(),
            "cap": self.cap,
            "delta": self.delta,
            "uploads_within_cap": allowed,
        }

    def check(self, noise_multiplier: float) -> Decision:
        """Would one more release stay within the person's consent and cap?

        Args:
            noise_multiplier: z of the release.

        Returns:
            The decision and its reason (see "Decision").
        """
        if self.consent() is None:
            return Decision(False, "no-consent", self.epsilon_spent())
        if self.withdrawn:
            return Decision(False, "withdrawn", self.epsilon_spent())
        eps_after = epsilon_for_delta(compose([self.mu_spent(), release_mu(noise_multiplier)]), self.delta)
        if eps_after > self.cap:
            return Decision(False, "cap", eps_after)
        return Decision(True, "ok", eps_after)

    def record_release(self, *, run_id: str, round_: int, clip_norm: float, noise_multiplier: float,
                       digest: str, seed: bytes | None, protected: bool = True) -> dict:
        """Records a release before it is sent.

        "protected=False" is only used by the no-DP utility baseline, on throw-away ledgers
        that follow the same accounting so that the same people stop at the same rounds.

        Args:
            run_id: The run's label.
            round_: The server round.
            clip_norm: C.
            noise_multiplier: z.
            digest: "update_digest" of the update exactly as it will be sent.
            seed: The noise seed, of which only the SHA-256 is stored; None if no noise was
                added.
            protected: Whether the device added the noise.

        Returns:
            The "release" entry (the receipt), already on disk.

        Raises:
            BudgetError: If the release would break the person's consent or cap.
        """
        decision = self.check(noise_multiplier)
        if not decision.allowed:
            raise BudgetError(f"release refused: {decision.reason}")
        mu = release_mu(noise_multiplier)
        mu_total = compose([self.mu_spent(), mu])
        return self.ledger.append(
            "release", run_id=run_id, round=round_, protected=protected, clip_norm=clip_norm,
            noise_multiplier=noise_multiplier, sensitivity=SENSITIVITY_FACTOR * clip_norm,
            mu=mu, mu_total=mu_total, epsilon_total=epsilon_for_delta(mu_total, self.delta),
            delta=self.delta, update_sha256=digest,
            noise_commitment=hashlib.sha256(seed).hexdigest() if seed else None,
            noise_added_by="device" if protected else "none",
            guarantee_relies_on=GUARANTEES["device" if protected else "none"],
        )

    def record_decline(self, *, run_id: str, round_: int, decision: Decision) -> dict:
        """Records that nothing was sent in a round, and why.

        Args:
            run_id: The run's label.
            round_: The server round.
            decision: The refusal; its reason and epsilon are written to the entry.

        Returns:
            The "declined" entry.
        """
        return self.ledger.append("declined", run_id=run_id, round=round_, reason=decision.reason,
                                  epsilon_if_sent=decision.epsilon_after)
