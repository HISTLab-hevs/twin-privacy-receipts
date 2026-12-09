# SPDX-License-Identifier: MIT
"""A device's own test of a published model: it finds its uploads when they are in the model,
as often as it states in advance, and finds nothing once the coordinator has removed them.
No Flower run: each device's update goes through the guard's own clipping, noise and ledger."""

import numpy as np
import pytest
from scipy.stats import norm

from twin_privacy_receipts import removal
from twin_privacy_receipts.device import Device, Preferences
from twin_privacy_receipts.privacy import clip_and_noise, noise_seed, update_digest

CLIP, Z, ROUNDS, DELTA, RUN = 0.5, 3.0, 6, 1e-5, "test-run"
PEOPLE, NUMBERS = 32, 200  # sqrt(6 * 200 / 32) is about 6: a device should nearly always find itself


def _federation(tmp_path, people=PEOPLE, numbers=NUMBERS):
    """A federation of "people" devices: each sends ROUNDS protected updates of a common direction,
    and FedAvg averages them."""
    rng = np.random.default_rng(0)
    common = rng.standard_normal(numbers)
    devices = {}
    for i in range(people):
        pid = f"p{i + 1:02d}"
        prefs = Preferences(pid=pid, person=pid, cap_epsilon=8.0, delta=DELTA)
        devices[pid] = Device.create(tmp_path / pid, prefs, purpose="test")
    view = []
    for rnd in range(1, ROUNDS + 1):
        received = {}
        for pid, dev in devices.items():
            update = [common + 0.3 * rng.standard_normal(numbers)]
            seed = noise_seed(dev.secret, "release", len(dev.ledger.entries()))  # as the guard does
            protected, _ = clip_and_noise(update, CLIP, Z, seed)
            dev.budget.record_release(run_id=RUN, round_=rnd, clip_norm=CLIP, noise_multiplier=Z,
                                      digest=update_digest(protected), seed=seed)
            received[pid] = protected[0]
        view.append(received)
    return devices, view


def test_a_device_finds_its_uploads_and_no_longer_after_removal(tmp_path):
    devices, view = _federation(tmp_path)
    initial = np.zeros(NUMBERS)
    published = removal.recompute(initial, view, without=set())
    held = [removal.own_test(dev, RUN, published) for dev in devices.values()]
    removed = [removal.own_test(dev, RUN, removal.recompute(initial, view, without={pid}))
               for pid, dev in devices.items()]

    stated = removal.power(ROUNDS, NUMBERS, PEOPLE, Z)
    assert stated > 0.95
    assert np.mean([t["found"] for t in held]) >= stated - 0.1    # as often as stated before joining
    assert all(t["uploads"] == ROUNDS for t in held)
    # Without its uploads, a device's z is one standard normal draw: about 1% false alarms.
    zs = np.array([t["z"] for t in removed])
    assert abs(zs.mean()) < 4 / np.sqrt(PEOPLE) and 0.5 < zs.std() < 1.5
    assert np.mean([t["found"] for t in removed]) <= 0.13
    # Nobody trained on anybody's model here, so later rounds inherited nothing either.
    assert np.mean([t["p_later"] < removal.FALSE_ALARMS for t in removed]) <= 0.13


def test_a_coordinator_that_keeps_half_of_an_upload_is_still_found(tmp_path):
    numbers = 4 * NUMBERS  # z is about 12 when the uploads are in the model, so about 6 at half weight
    devices, view = _federation(tmp_path, numbers=numbers)
    pid, dev = next(iter(devices.items()))
    half = [dict(received, **{pid: received[pid] / 2}) for received in view]  # "removed", but only by half
    assert removal.own_test(dev, RUN, removal.recompute(np.zeros(numbers), half, without=set()))["found"]


def test_a_device_that_never_joined_finds_nothing(tmp_path):
    devices, view = _federation(tmp_path)
    published = removal.recompute(np.zeros(NUMBERS), view, without=set())
    _, other_view = _federation(tmp_path / "elsewhere", people=8)
    outsiders = [Device(tmp_path / "elsewhere" / f"p{i + 1:02d}") for i in range(8)]
    zs = [removal.own_test(dev, RUN, published)["z"] for dev in outsiders]
    assert max(zs) < norm.isf(1e-4)


def test_the_noise_is_tied_to_the_receipts(tmp_path):
    devices, view = _federation(tmp_path, people=2)
    dev = next(iter(devices.values()))
    (dev.root / "secret.key").write_text("00" * 32 + "\n")  # another key: the commitments no longer match
    with pytest.raises(ValueError):
        removal.own_noise(dev, RUN, NUMBERS)


def test_stated_power_grows_with_the_update_and_shrinks_with_the_crowd():
    assert removal.power(6, 130, 384, Z) < 0.3 < 0.99 < removal.power(6, 2050, 384, Z)
    assert removal.power(6, 2050, 384, Z) > removal.power(6, 2050, 20000, Z)
    assert removal.power(0, 2050, 384, Z) == removal.FALSE_ALARMS


def test_the_noises_of_different_devices_do_not_line_up():
    """Every device's test is made against the others' noise. What they share is how the noises
    of a round line up, |sum|^2 - sum of |.|^2: zero on average if the devices' generators,
    seeded from their own secrets at the same ledger position, are independent."""
    from twin_privacy_receipts.privacy import new_device_secret
    people, numbers, shared = 8, 512, []
    for _ in range(400):
        noise = np.stack([np.random.default_rng(np.frombuffer(noise_seed(new_device_secret(), "release", 3), dtype=np.uint32))
                          .normal(0.0, 1.0, numbers) for _ in range(people)])
        lined_up = float(np.sum(noise.sum(0) ** 2) - np.sum(noise ** 2))
        shared.append(lined_up / np.sqrt(2 * numbers * people * (people - 1)))  # in standard deviations
    assert abs(np.mean(shared)) < 4 / np.sqrt(len(shared))
    assert 0.8 < np.std(shared) < 1.2
