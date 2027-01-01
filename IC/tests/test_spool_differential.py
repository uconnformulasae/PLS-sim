"""A locked differential (differential.type "spool") is its own case in the corner and multibody models.

Until 2026-12-30 only "drexler" was read there, so a spool was solved as an open differential. On the skidpad the
three differ clearly: an open differential lets the rear wheels turn at their own speeds; a spool holds them together,
drives the inside wheel harder and pushes the car out of the turn, as the car's Drexler does once it has locked.
"""
import contextlib
import dataclasses as dc
import io

import pytest

pytest.importorskip("casadi")


@pytest.fixture(scope="module")
def laps():
    from fsae_vd.golden import golden_study
    from fsae_vd.mb_sensitivity import _at
    from fsae_vd.mb_study import MBSettings
    from fsae_vd.ocp import LapOCP
    S0 = golden_study()
    st = MBSettings(model="corner", driveline="halfshafts", compare_logs=False, replay=False)
    out = {}
    for kind in ("open", "drexler", "spool"):
        S = _at(S0, "pt:differential.type", kind)
        with contextlib.redirect_stdout(io.StringIO()):
            model = S.model(st)
            r = LapOCP(model, S0.track("skidpad"), dc.replace(S0.ocp_options("skidpad", st), build_solver=False)).solve_steady()
        assert r.success, kind
        out[kind] = (r.time, r.df.iloc[0], model)
    return out


def test_spool_holds_the_rear_wheels_together(laps):
    spin = {k: abs(float(x.omega_rr - x.omega_rl)) for k, (_, x, _) in laps.items()}
    assert spin["open"] > 3.0                                         # rad/s: each wheel on its own path
    assert spin["spool"] < 0.5 and spin["spool"] <= spin["drexler"] + 1e-6
    push = {k: float(x.Fx_rl - x.Fx_rr) for k, (_, x, _) in laps.items()}      # inside minus outside drive force, N
    assert abs(push["open"]) < 30 and push["spool"] > 100


def test_spool_is_not_the_open_differential(laps):
    t = {k: v[0] for k, v in laps.items()}
    assert t["spool"] > t["open"] + 0.05                              # the locked axle costs time on the skidpad
    assert t["spool"] == pytest.approx(t["drexler"], abs=0.01)        # the car's Drexler is locked there already
    assert laps["spool"][2].diff_type == "spool" and laps["open"][2].diff is None
