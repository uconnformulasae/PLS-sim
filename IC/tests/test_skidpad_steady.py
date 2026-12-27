"""The skidpad is a steady circle on the driven radius, not a lap that pumps throttle and steer for time."""
import math

import numpy as np
import pytest

pytest.importorskip("casadi")


@pytest.fixture(scope="module")
def study():
    from fsae_vd.golden import golden_study
    return golden_study()


def test_skidpad_is_steady_on_the_driven_circle(study):
    from fsae_vd.mb_study import MBSettings
    r = study.run("skidpad", MBSettings(model="corner", driveline="halfshafts", ds=1.0, compare_logs=False))
    R = study.configs()[0].events.skidpad_driven_radius
    assert r.track.length == pytest.approx(2 * math.pi * R, rel=1e-3)
    df = r.df
    for c in ("speed", "delta", "T_drive", "n"):
        assert np.ptp(df[c]) < 1e-6 * max(1.0, abs(df[c]).max()), c
    assert r.time == pytest.approx(2 * math.pi * R / df["speed"].iloc[0], rel=1e-3)
    assert r.ocp.constr_viol < 1e-6
    # it is held in the time domain, and it is a limit: the replayed car neither gains time nor leaves the circle
    assert r.replay.completed and abs(r.replay.time / r.time - 1) < 0.005 and r.replay.max_offset_error < 0.05


def test_steady_solve_needs_a_circle(study):
    from fsae_vd.mb_study import MBSettings
    with pytest.raises(ValueError, match="circle"):
        study.optimizer("acceleration", MBSettings(model="axle")).solve_steady()


def test_steady_calibration_hits_its_target(study):
    from fsae_vd.ocp import calibrate_lambda_skidpad
    lam, t, _ = calibrate_lambda_skidpad(study.vehicle(), 5.20, model="axle")
    assert t == pytest.approx(5.20, rel=0.002) and 0.4 < lam < 0.9
