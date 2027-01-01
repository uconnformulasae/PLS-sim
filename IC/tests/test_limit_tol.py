"""The stopping tolerance of the grip-limit search (sim.limit_tol, Vehicle._bisect).

0 is the reference: every halving, as the search always ran. A tolerance may only cost accuracy it can bound: the
limit it returns is one the car can hold, and lies within the tolerance of the reference. Small grids keep this quick.
"""
import os
from pathlib import Path

import numpy as np
import pytest

import fsae_pt as fp
import fsae_vd as vd
from fsae_vd import vehicle as V
from fsae_vd.fingerprint import fingerprint

ROOT = Path(__file__).resolve().parents[1]
SPEEDS = np.array([8.0, 15.0, 25.0])
TOL = 0.01


def car(tol=None):
    os.chdir(ROOT)                                       # the configs' relative paths are written from IC/
    cfg = vd.load_config(ROOT / "configs" / "ct17_baseline.yaml")
    if tol is not None:
        cfg.sim.limit_tol = tol
    return fp.PTVehicle(cfg, fp.load_pt_config(ROOT / "configs" / "ct17_powertrain.yaml"))


@pytest.fixture(autouse=True)
def nothing_kept():
    V.ggv_forget()
    yield
    V.ggv_forget()


def test_the_reference_is_the_default():
    assert car().cfg.sim.limit_tol == 0.0                # no config sets it: stored results use every halving
    assert V.Vehicle.BISECT_TOL == 0.0


def test_a_stopped_search_is_feasible_and_within_its_tolerance():
    ref, fast = car(), car(TOL)
    for limit, args in (("ay_max", (SPEEDS,)), ("ax_accel_max", (SPEEDS, np.zeros(3))), ("ax_brake_max", (SPEEDS, np.zeros(3)))):
        a, b = getattr(ref, limit)(*args), getattr(fast, limit)(*args)
        assert np.all(b <= a + 1e-9), limit              # the lower end of the bracket: never more than the car has
        assert np.all(a - b < TOL), (limit, a - b)


def test_it_stops_early():
    calls = {"ref": 0, "fast": 0}
    for name, veh in (("ref", car()), ("fast", car(TOL))):
        margins = veh.margins
        def counted(*a, _m=margins, _n=name, **k):
            calls[_n] += 1
            return _m(*a, **k)
        veh.margins = counted
        veh.ay_max(SPEEDS)
    assert calls["ref"] == 40 and calls["fast"] < 20, calls


def test_a_tolerance_is_another_car_to_the_kept_envelopes():
    assert fingerprint(car()) != fingerprint(car(TOL))   # a preview's envelope is never handed to a full run
