"""The quasi-steady lap takes each station's cornering speed where the lateral demand meets the envelope, not the
nearest speed below it in the solver's list of 600: that rounding made the skidpad lap 0.6 % slow and made it jump by
0.5 % whenever an input moved the car's top speed (binder, Verification 5)."""
import numpy as np
import pytest

from fsae_vd.golden import golden_study
from fsae_vd.track import circle


@pytest.fixture(scope="module")
def car():
    from fsae_pt.tables import PTTables
    from fsae_pt.vehicle_pt import PTVehicle
    S = golden_study()
    veh = PTVehicle(S.cfg0, S.ptc0)
    return veh, veh.traction_ggv(), PTTables(veh)


def test_limit_is_the_crossing_and_does_not_depend_on_the_top_speed(car):
    from legacy.qss.lapsim import _v_lateral_limit
    from legacy.qss.lapsim_pt import skidpad_time
    _, tg, _ = car
    R = np.array([5.0, 8.77, 9.125, 15.0, 30.0])
    exact = np.array([skidpad_time(None, tg, r)[1] for r in R])
    tops = (25.0, 31.3, 38.65, 39.15, 39.65)                         # the list of speeds moves with the top speed
    for top in tops:
        assert _v_lateral_limit(1.0 / R, tg, top) == pytest.approx(exact, abs=1e-5), f"top speed {top} m/s"
    assert _v_lateral_limit(np.array([0.0, 1e3]), tg, 30.0) == pytest.approx([30.0, 0.5])   # straight; nothing fits


def test_skidpad_lap_is_the_steady_circle(car):
    from legacy.qss.lapsim_pt import skidpad_time, solve_pt
    veh, tg, T = car
    lap = solve_pt(circle(8.77, 0.25), veh, tg, T, v0=None, flying=True)
    t, _ = skidpad_time(veh, tg, 8.77)
    assert lap.time == pytest.approx(t, rel=2e-4)
