# SPDX-License-Identifier: MIT
"""The attack on canaries: right as often as the receipts allow, and it catches a device that
adds less noise than its receipts state. No Flower run: each canary's update goes through the
guard's own clipping and noise, many times over."""

import os

import numpy as np

from twin_privacy_receipts import audit
from twin_privacy_receipts.privacy import best_guess, clip_and_noise, compose, epsilon_for_delta, release_mu

SHAPES = [(16, 5), (16,), (2, 16), (2,)]  # the demo's MLP with 16 hidden units: 130 numbers
CLIP, Z, ROUNDS, DELTA = 0.5, 3.0, 6, 1e-5


def _guesses(n_canaries: int, noise_used: float, tmp_path) -> tuple[dict, dict]:
    """Plant canaries, send ROUNDS noisy updates each, and guess their signs from the sum."""
    key = audit.new_key([f"c{i}" for i in range(n_canaries)])
    size = sum(int(np.prod(s)) for s in SHAPES)
    scores, signs = [], []
    for pid, secret in key.items():
        root = tmp_path / pid
        root.mkdir()
        audit.plant(root, secret)
        update = audit.canary_update(root, SHAPES, CLIP)
        assert np.linalg.norm(audit.flatten(update)) <= CLIP
        u = audit.direction(secret["seed"], size)
        total = 0.0
        for r in range(ROUNDS):
            noisy, _ = clip_and_noise(update, CLIP, noise_used, os.urandom(32))
            total += float(audit.flatten(noisy) @ u)
        scores.append(total)
        signs.append(secret["sign"])
    receipts_mu = compose([release_mu(Z)] * ROUNDS)
    return audit.guesses(np.array(scores), np.array(signs), DELTA), {"mu": receipts_mu}


def test_attack_reaches_but_does_not_exceed_the_receipts(tmp_path):
    g, rec = _guesses(1500, Z, tmp_path)
    allowed = best_guess(rec["mu"])  # 79% for six uploads at z = 3
    assert abs(g["share_right"] - allowed) < 0.04
    # Tested at 99.9%, as the demo does. The epsilon the attack shows is a 95% bound, so with
    # fresh noise it passes the receipts' epsilon in one honest run in twenty: not asserted here.
    assert audit.wilson(g["right"], g["canaries"], z=3.09)[0] <= allowed


def test_attack_catches_a_device_that_adds_half_the_noise(tmp_path):
    g, rec = _guesses(600, Z / 2, tmp_path)  # receipts still say z = 3
    assert audit.wilson(g["right"], g["canaries"], z=3.09)[0] > best_guess(rec["mu"])
    assert g["epsilon_shown"] > epsilon_for_delta(rec["mu"], DELTA)


def test_without_noise_every_secret_is_guessed(tmp_path):
    key = audit.new_key(["a", "b", "c", "d"])
    assert sorted(s["sign"] for s in key.values()) == [-1, -1, 1, 1]
    for pid, secret in key.items():
        (tmp_path / pid).mkdir()
        audit.plant(tmp_path / pid, secret)
        update = audit.flatten(audit.canary_update(tmp_path / pid, SHAPES, CLIP))
        assert np.sign(update @ audit.direction(secret["seed"], update.size)) == secret["sign"]
