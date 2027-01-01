"""Kept grip envelopes (fsae_vd.vehicle: Vehicle.ggv reuses an envelope built for a vehicle holding the same numbers).

The rule under test: a kept envelope is handed back only when it is exactly what building it again would give.
Small grids keep this quick.
"""
import os
from pathlib import Path

import numpy as np
import pytest

import fsae_pt as fp
import fsae_vd as vd
from fsae_vd import vehicle as V
from fsae_vd.fingerprint import Unreadable, fingerprint

ROOT = Path(__file__).resolve().parents[1]
GRID = dict(n_v=4, n_ay=3)


def car(**tires):
    os.chdir(ROOT)                                       # the configs' relative paths are written from IC/
    cfg = vd.load_config(ROOT / "configs" / "ct17_baseline.yaml")
    for k, v in tires.items():
        setattr(cfg.tires, k, v)
    return fp.PTVehicle(cfg, fp.load_pt_config(ROOT / "configs" / "ct17_powertrain.yaml"))


def flat(g):
    return np.concatenate([g.v, g.frac, g.ay_max, g.ax_acc.ravel(), g.ax_brk.ravel()])


def built_fresh(veh, traction=True):
    """The envelope with nothing kept: what the model computes."""
    old = os.environ.get("LAPSIM_GGV_CACHE")
    os.environ["LAPSIM_GGV_CACHE"] = "0"
    try:
        return flat(veh.traction_ggv(**GRID) if traction else veh.ggv(**GRID))
    finally:
        os.environ.pop("LAPSIM_GGV_CACHE") if old is None else os.environ.__setitem__("LAPSIM_GGV_CACHE", old)


@pytest.fixture(autouse=True)
def nothing_kept():
    V.ggv_forget()
    yield
    V.ggv_forget()


def test_kept_envelope_is_the_built_one():
    truth = built_fresh(car())
    first, n0 = flat(car().traction_ggv(**GRID)), dict(V.GGV_STATS)
    again = flat(car().traction_ggv(**GRID))             # another vehicle object, same numbers
    assert V.GGV_STATS["reused"] == n0["reused"] + 1 and V.GGV_STATS["built"] == n0["built"]
    assert np.array_equal(first, truth) and np.array_equal(again, truth)


def test_power_limited_and_tire_limited_are_kept_apart():
    veh = car()
    t, p = flat(veh.traction_ggv(**GRID)), flat(veh.ggv(**GRID))
    assert not np.array_equal(t, p)
    assert np.array_equal(flat(veh.traction_ggv(**GRID)), t) and np.array_equal(flat(veh.ggv(**GRID)), p)
    assert np.array_equal(p, built_fresh(veh, traction=False))


def test_a_different_car_is_not_given_the_kept_one():
    base = flat(car().traction_ggv(**GRID))
    grippy = car(lambda_mu=vd.load_config(ROOT / "configs" / "ct17_baseline.yaml").tires.lambda_mu * 1.1)
    got = flat(grippy.traction_ggv(**GRID))
    assert not np.array_equal(got, base) and np.array_equal(got, built_fresh(grippy))


def test_a_change_after_the_vehicle_was_built_is_seen():
    veh = car()
    before = flat(veh.traction_ggv(**GRID))
    veh.m *= 1.15                                        # not through the config: the vehicle itself
    after = flat(veh.traction_ggv(**GRID))
    assert not np.array_equal(after, before) and np.array_equal(after, built_fresh(veh))


def test_another_grid_is_another_envelope():
    veh = car()
    assert veh.traction_ggv(n_v=4, n_ay=3).ax_acc.shape == (4, 3)
    assert veh.traction_ggv(n_v=5, n_ay=3).ax_acc.shape == (5, 3)


def test_the_caller_gets_its_own_copy():
    veh = car()
    g = veh.traction_ggv(**GRID)
    keep = g.ax_acc.copy()
    g.ax_acc[:] = 0.0
    assert np.array_equal(veh.traction_ggv(**GRID).ax_acc, keep)


def test_using_the_vehicle_does_not_change_its_fingerprint():
    veh = car()
    f0 = fingerprint(veh)
    veh.traction_ggv(**GRID)
    veh.margins(np.array([15.0]), np.array([0.0]), np.array([5.0]))
    assert fingerprint(veh) == f0 == fingerprint(car())


def test_what_cannot_be_read_is_computed_not_guessed():
    class Opaque:
        __slots__ = ()
    with pytest.raises(Unreadable):
        fingerprint(Opaque())
    veh = car()
    veh.odd = Opaque()
    n0 = dict(V.GGV_STATS)
    a, b = flat(veh.traction_ggv(**GRID)), flat(veh.traction_ggv(**GRID))
    assert V.GGV_STATS["built"] == n0["built"] + 2 and V.GGV_STATS["reused"] == n0["reused"] and np.array_equal(a, b)


def test_fingerprint_reads_values_not_identity():
    assert fingerprint({"a": [1.0, np.arange(3)], "f": (lambda k: lambda x: k * x)(2.0)}) == \
        fingerprint({"f": (lambda k: lambda x: k * x)(2.0), "a": [1.0, np.arange(3)]})
    assert fingerprint((lambda k: lambda x: k * x)(2.0)) != fingerprint((lambda k: lambda x: k * x)(3.0))
    assert fingerprint(1) != fingerprint(1.0) != fingerprint("1")
    assert fingerprint(np.arange(3)) != fingerprint(np.arange(3.0))


def test_envelopes_shared_through_a_folder(tmp_path, monkeypatch):
    """LAPSIM_GGV_DIR: another process (here: this one, with its memory emptied) reads the envelope instead of building it."""
    monkeypatch.setenv("LAPSIM_GGV_DIR", str(tmp_path))
    built = flat(car().traction_ggv(**GRID))
    assert len(list(tmp_path.glob("*.npz"))) == 1
    V.ggv_forget()
    n0 = dict(V.GGV_STATS)
    read = flat(car().traction_ggv(**GRID))
    assert V.GGV_STATS["built"] == n0["built"] and V.GGV_STATS.get("from_folder", 0) == n0.get("from_folder", 0) + 1
    assert np.array_equal(read, built) and np.array_equal(read, built_fresh(car()))
    next(tmp_path.glob("*.npz")).write_bytes(b"half a file")           # a damaged file is built again, not trusted
    V.ggv_forget()
    assert np.array_equal(flat(car().traction_ggv(**GRID)), built)
