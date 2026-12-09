# SPDX-License-Identifier: MIT
"""Unit tests for the accountant, mechanism, ledger and budget."""

import json
import math

import numpy as np
import pytest

from twin_privacy_receipts.privacy import (
    BudgetError, Ledger, PrivacyBudget, clip_and_noise, compose, delta_for_epsilon,
    detection_power, epsilon_for_delta, noise_multiplier_for, noise_seed, release_mu,
)
from twin_privacy_receipts.verify_run import epsilon as independent_epsilon

SCENARIO = [2.7534, 4.0892, 5.1748, 6.1292, 6.9992, 7.8089]  # z=3, delta=1e-5, uploads 1..6


def test_scenario_table():
    mu = release_mu(3.0)
    assert mu == pytest.approx(2 / 3)
    for k, expected in enumerate(SCENARIO, start=1):
        assert epsilon_for_delta(compose([mu] * k), 1e-5) == pytest.approx(expected, abs=1e-3)


def test_matches_google_dp_accounting():
    dp = pytest.importorskip("dp_accounting")
    for z, k in [(3.0, 1), (3.0, 6), (1.5, 4), (8.0, 10)]:
        acc = dp.pld.PLDAccountant(value_discretization_interval=1e-4)
        # sensitivity 2C with noise std zC is the same as sensitivity 1 with std z/2
        acc.compose(dp.GaussianDpEvent(z / 2), k)
        ours = epsilon_for_delta(compose([release_mu(z)] * k), 1e-5)
        assert ours == pytest.approx(acc.get_epsilon(1e-5), abs=2e-3)


def test_independent_accountant_agrees():
    for mu in [0.1, 0.667, 1.63, 3.0]:
        assert independent_epsilon(mu, 1e-5) == pytest.approx(epsilon_for_delta(mu, 1e-5), abs=1e-9)


@pytest.mark.parametrize("cap", [1.0, 2.0, 4.0, 8.0])
def test_noise_multiplier_for_a_cap_fits_every_round(cap):
    z = noise_multiplier_for(cap, 6, 1e-5)
    assert epsilon_for_delta(compose([release_mu(z)] * 6), 1e-5) <= cap
    assert epsilon_for_delta(compose([release_mu(z - 0.01)] * 6), 1e-5) > cap  # no more noise than needed


def test_delta_curve_and_power():
    assert delta_for_epsilon(0.0, 1.0) == pytest.approx(2 * 0.5 * math.erfc(-0.5 / math.sqrt(2)) - 1, abs=1e-9)
    assert detection_power(compose([release_mu(3.0)] * 6), 0.01) == pytest.approx(0.244, abs=0.002)
    with pytest.raises(ValueError):
        epsilon_for_delta(1.0, 0.0)


def test_clip_and_noise():
    big = [np.full((3, 4), 10.0, np.float32), np.full(2, 10.0, np.float32)]
    seed = noise_seed("00" * 32, "release", 1)
    out, norm_before = clip_and_noise(big, clip_norm=1.0, noise_multiplier=0.0001, seed=seed)
    assert norm_before > 1
    assert math.sqrt(sum(float((o.astype(np.float64) ** 2).sum()) for o in out)) == pytest.approx(1.0, abs=1e-2)
    # noise std is z*C
    zero = [np.zeros(200_000, np.float32)]
    noisy, _ = clip_and_noise(zero, clip_norm=0.5, noise_multiplier=3.0, seed=seed)
    assert noisy[0].std() == pytest.approx(1.5, rel=0.01)
    with pytest.raises(ValueError):
        clip_and_noise([np.array([1.0, np.nan], np.float32)], 1.0, 3.0, seed)


def test_seeds_never_repeat_across_ledger_positions():
    s = "11" * 32
    assert noise_seed(s, "release", 1) != noise_seed(s, "release", 2)
    assert noise_seed(s, "release", 1) != noise_seed("22" * 32, "release", 1)


def _budget(tmp_path, cap=5.0):
    b = PrivacyBudget(Ledger(tmp_path / "ledger.jsonl"))
    b.grant(cap_epsilon=cap, delta=1e-5, purpose="test")
    return b


def _release(b, r):
    return b.record_release(run_id="t", round_=r, clip_norm=1.0, noise_multiplier=3.0, digest="x" * 64,
                            seed=b"\x00" * 32)


def test_guard_stops_exactly_at_cap(tmp_path):
    b = _budget(tmp_path, cap=5.0)
    assert b.plan(6, 3.0)["uploads_within_cap"] == 2
    _release(b, 1)
    _release(b, 2)
    d = b.check(3.0)
    assert not d.allowed and d.reason == "cap" and d.epsilon_after == pytest.approx(5.1748, abs=1e-3)
    with pytest.raises(BudgetError):
        _release(b, 3)  # the ledger itself refuses an over-cap release


def test_withdrawal_blocks_everything(tmp_path):
    b = _budget(tmp_path, cap=50.0)
    _release(b, 1)
    b.withdraw()
    assert b.check(3.0).reason == "withdrawn"
    with pytest.raises(BudgetError):
        _release(b, 2)


def test_cap_can_only_go_down_and_delta_is_fixed(tmp_path):
    b = _budget(tmp_path, cap=5.0)
    b.grant(cap_epsilon=100.0, delta=1e-5, purpose="try to raise")
    assert b.cap == 5.0
    b.grant(cap_epsilon=3.0, delta=1e-5, purpose="lower")
    assert b.cap == 3.0
    with pytest.raises(BudgetError):
        b.grant(cap_epsilon=3.0, delta=1e-3, purpose="change delta")


def test_ledger_detects_tampering(tmp_path):
    b = _budget(tmp_path, cap=50.0)
    _release(b, 1)
    _release(b, 2)
    assert b.ledger.verify()[0]
    lines = b.ledger.path.read_text().splitlines()
    entry = json.loads(lines[1])
    entry["mu"] = 0.0  # pretend the first release cost nothing
    lines[1] = json.dumps(entry, sort_keys=True)
    b.ledger.path.write_text("\n".join(lines) + "\n")
    assert not b.ledger.verify()[0]


def test_every_receipt_states_where_the_noise_was_added(tmp_path):
    b = _budget(tmp_path, cap=50.0)
    entry = _release(b, 1)
    assert entry["noise_added_by"] == "device"
    assert "not the coordinator" in entry["guarantee_relies_on"]
    assert b.ledger.verify()[0]   # the new fields are inside the hash chain
