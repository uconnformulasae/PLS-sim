"""The figure-eight skidpad's path (the drive itself takes minutes: roadmap, golden laps)."""
import math

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("casadi")
from fsae_vd import skidpad8 as E


@pytest.mark.parametrize("R", [8.5, 8.77])
def test_path(R):
    t = E.figure_eight(R)
    c = t.info["crossings"]
    assert c.size == 5
    # each lap between crossings is one turn: the circle, less what the two transitions cut off
    assert np.all(np.abs(np.diff(c) / (2 * math.pi * R) - 1) < 0.01)
    assert np.diff(c)[0] == pytest.approx(np.diff(c)[-1], abs=0.02)          # right and left are mirror images
    on = np.abs(np.abs(t.kappa) - 1 / R) < 1e-9
    for sign, x0 in ((-1, E.CENTERS / 2), (1, -E.CENTERS / 2)):              # right circle first, then left
        k = on & (np.sign(t.kappa) == sign)
        r = np.hypot(t.x[k] - x0, t.y[k])
        assert np.allclose(r, R, atol=0.02)
    s = np.interp(c, t.s, t.x)
    assert abs(s[2]) < 0.02 and s[0] == pytest.approx(-s[-1], abs=0.02)
    assert np.max(np.abs(np.diff(t.kappa) / np.diff(t.s))) < 1 / (R * 4)      # steering rate: no steps in curvature


def test_circles_must_not_overlap():
    with pytest.raises(ValueError):
        E.figure_eight(9.2)


def test_assess_times_the_second_lap_of_each_side():
    import types
    t = E.figure_eight(8.77)
    geo = types.SimpleNamespace(track_front=1.19, track_rear=1.17)
    veh = types.SimpleNamespace(cfg=types.SimpleNamespace(geometry=geo, tires=types.SimpleNamespace(width=0.19)))
    s = np.linspace(0, t.length, 5000)
    r = E.assess(pd.DataFrame({"s": s, "t": s / 10.8, "n": 0.0 * s}), t, veh, 5.09, 1.0)
    assert r.completed and r.right == pytest.approx(r.left, abs=0.01) and r.time == pytest.approx(np.diff(t.info["crossings"])[1] / 10.8, abs=0.01)
    assert r.clearance == pytest.approx(min(8.77 - 0.69 - E.R_INNER, E.R_OUTER - 8.77 - 0.69), abs=0.01)
    cut = E.assess(pd.DataFrame({"s": s[:2500], "t": s[:2500] / 10.8, "n": 0.0 * s[:2500]}), t, veh, 5.09, 1.0)
    assert not cut.completed and np.isnan(cut.time)


def test_plan_stays_on_its_own_line():
    """The reference must not contradict itself: a car sliding at beta follows the line only with its heading at -beta.
    (With the heading left at 0 the plan drifted off its line at 0.5 m/s and the driver sprinted and braked to fix it.)"""
    pytest.importorskip("casadi")
    import casadi as ca
    from fsae_vd.golden import golden_study
    from fsae_vd.mb_events import predictive_settings
    m = golden_study().model(predictive_settings("skidpad", model="corner"))
    tr = E.figure_eight()
    ref, st, _p = E.plan(m, tr, 0.97)
    n, k = list(m.x_names), int(np.argmin(np.abs(ref.s_mesh - 60.0)))          # settled on the right circle
    x, u, kap = ref.x_mesh[:, k], ref.u_mesh[:, k], float(np.interp(ref.s_mesh[k], tr.s, tr.kappa))
    xd = np.asarray(ca.DM(m.f_time(x, u, m.solve_algebraic(x, u, kap), kap)[0])).ravel()
    assert abs(x[n.index("v")]) > 0.3                                            # it does slide
    assert np.max(np.abs(xd[[n.index(q) for q in ("n", "xi", "u", "v", "r")]])) < 2e-3
    assert np.hypot(x[n.index("u")], x[n.index("v")]) == pytest.approx(0.97 * 2 * np.pi * 8.77 / st.time, rel=1e-4)
