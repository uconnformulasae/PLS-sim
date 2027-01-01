"""Optimizer starting lap driven by the chassis model itself (fsae_vd.driver_guess): no quasi-steady input."""
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("casadi")

from fsae_vd import driver_guess as DG
from fsae_vd import golden as G
from fsae_vd.ocp import LapOCP, OCPOptions, SteadyState
from fsae_vd.track import circle, from_xy


@pytest.fixture(scope="module")
def veh():
    from fsae_pt.vehicle_pt import PTVehicle
    from fsae_vd.vehicle import for_model
    st = G.golden_study()
    return for_model(PTVehicle(st.cfg0, st.ptc0), "corner")


@pytest.fixture(scope="module")
def model(veh):
    from fsae_vd.chassis_corner_sym import CornerChassisModel
    return CornerChassisModel(veh, saturate_drive=False, driveline="halfshafts")


@pytest.fixture(scope="module")
def limits(model):
    return DG.model_limits(model, np.geomspace(0.005, 0.12, 6))


def slalom():
    """150 m: a straight, then a +-2.5 m slalom (~0.06 1/m peak curvature)."""
    x = np.arange(0.0, 150.0, 0.5)
    y = 2.5 * np.sin(2 * np.pi * x / 40.0) * np.clip((x - 30.0) / 30.0, 0, 1)
    return from_xy(x, y, 0.5, 0.02, name="slalom", closed=False)


def test_split_axle_trims_converge(model):
    """The side-gear row is stiff: SteadyState must still trim the split axle (plain Newton fallback)."""
    ss = SteadyState(model)
    for k in (0.02, 0.11):
        out = ss.trim(10.0, k, 0.0, True)
        assert out is not None and out[4] == 1.0, k


def test_model_limits(limits):
    v = limits["v_corner"]
    assert np.all(np.diff(v) <= 0.1), v                    # tighter corner, lower speed
    ay = limits["ay_corner"]
    assert 10.0 < ay[-1] < 25.0, ay                          # ~1-2.5 g at the skidpad radius
    assert 8.0 < limits["a_brake"] < 25.0
    assert limits["a_drive"][0] > limits["a_drive"][-1] >= 0.0


def test_model_limits_in_the_tightest_corners(model):
    """3-5 m radius: a car that does not slide has a large body slip and steer there, which is not a loss of grip.
    The big steer angle costs some lateral grip (0.67 of the 8 m corner here); a search that gave up read 0.2."""
    lim = DG.model_limits(model, np.array([0.12, 0.235, 0.30]))
    assert np.all(lim["ay_corner"] > 0.6 * lim["ay_corner"][0]), lim["v_corner"]


def test_speed_plan_respects_the_limits(limits):
    tr = slalom()
    plan = DG.speed_plan(tr, limits, 0.9, v0=1.0)
    k = np.abs(np.interp(plan["s"], tr.s, tr.kappa))
    vc = 0.9 * np.interp(np.log(np.maximum(k, 0.005)), np.log(limits["kappa"]), limits["v_corner"])
    assert np.all(plan["v"] <= vc + 1e-6)
    assert plan["v"].iloc[0] <= 1.0 + 1e-9
    assert plan["ax"].max() < 15.0 and plan["ax"].min() > -15.0


def test_driven_lap_is_a_usable_guess(model):
    tr = slalom()
    g = DG.driver_guess(model, tr, v0=1.0, n_kappa=6)
    assert g.info["n_max"] < DG.N_FAIL
    assert g.x_mesh.shape == (model.nx, g.s_mesh.size)
    assert g.u_mesh.shape == (model.nu, g.s_mesh.size - 1)
    assert g.s_mesh[-1] == pytest.approx(tr.length)
    xn = list(model.x_names)
    assert g.x_mesh[xn.index("u")].min() >= 1.0
    assert 5.0 < g.info["lap_time"] < 40.0


def test_pedals_give_the_torque_asked_for():
    """The engine's braking counts: engine and brakes together make the torque, and the brakes only what the engine cannot."""
    for T in (300.0, 50.0, 0.0, -40.0, -100.0, -900.0):
        drive, brake = DG.pedals(T, -100.0, 250.0)
        assert drive - brake == pytest.approx(min(T, 250.0))
        assert brake == 0.0 or drive == -100.0


def test_driver_holds_the_plan(model, limits):
    """Through a slalom and its braking and drive zones the car stays at the planned speed (it used to run up to 1 m/s
    under it). At 60 % of the limits, about the logged drivers' pace; near the limit the pedals ease off for wheel slip."""
    tr = slalom()
    plan = DG.speed_plan(tr, limits, 0.6, v0=10.0)
    lap, err = DG.drive_lap(model, tr, plan, v0=10.0)
    assert err == ""
    on = lap["s"] > 20.0
    e = (lap["u"] - np.interp(lap["s"], plan["s"], plan["v"]))[on]
    assert abs(e.mean()) < 0.1 and np.sqrt(np.mean(e ** 2)) < 0.2, (e.mean(), e.std())


def test_plan_profile(model):
    """The model's own speed plan as the trims' profile: at the model's limits, positive, a lap time."""
    tr = slalom()
    p = DG.plan_profile(model, tr, v0=1.0, n_kappa=6)
    assert p.s.shape == p.v.shape == p.ax.shape
    assert p.v.min() > 0.0 and p.v[0] <= 1.0 + 1e-9
    assert 5.0 < p.time < 40.0


def test_speed_plan_with_a_driver_pattern(limits):
    """Shares for corners, drive and braking: a gentler foot is slower on the straights, not in the corners."""
    from fsae_vd.track import from_csv
    tr = from_csv(Path(__file__).resolve().parents[1] / "data" / "tracks" / "ic_tracks2026" / "endurance_2026_full_site.csv")
    full, soft = DG.speed_plan(tr, limits, 0.9), DG.speed_plan(tr, limits, 0.9, pattern=(1.0, 0.5, 0.6))
    assert np.allclose(full["v"], DG.speed_plan(tr, limits, 0.9, pattern=(1, 1, 1))["v"])
    assert np.all(soft["v"] <= full["v"] + 1e-9) and soft["v"].max() < full["v"].max() - 1.0
    assert soft["v"].min() == pytest.approx(full["v"].min(), rel=0.01)


def test_driven_line_opens_only_the_tight_corners():
    """A closed course with a 5 m hairpin at each end: the line opens the hairpins, stays inside the cones and on the center line
    elsewhere, and its curvature still turns once round."""
    a = np.linspace(-np.pi / 2, np.pi / 2, 40)
    x = np.r_[np.linspace(0, 60, 120, endpoint=False), 60 + 5 * np.cos(a), np.linspace(60, 0, 120, endpoint=False), -5 * np.cos(a)]
    y = np.r_[np.full(120, -5.0), 5 * np.sin(a), np.full(120, 5.0), -5 * np.sin(a)]
    tr = from_xy(x, y, 0.5, 0.05, name="hairpins", closed=True).with_width(2.25)
    ln = DG.driven_line(tr, 7.0)
    n = 2.25 - ln.w_left
    assert ln.closed and ln.length == pytest.approx(tr.length, abs=4.0)
    for apex in (np.argmax(ln.x), np.argmin(ln.x)):                          # wide in, cut in at the apex, wide out (left turns)
        assert n[apex] > -0.05 and n[apex] - max(np.roll(n, -apex)[14], np.roll(n, -apex)[-14]) > 0.5
    assert np.abs(tr.kappa).max() > 1 / 6 and np.abs(ln.kappa).max() < 1 / 6.5
    assert np.abs(n).max() <= 2.25 - 0.7 + 1e-6 and min(ln.w_left.min(), ln.w_right.min()) >= 0.7 - 1e-6
    straight = np.abs(ln.x - 30.0) < 10.0
    assert np.abs(n[straight]).max() < 0.1
    assert np.trapezoid(ln.kappa, ln.s) == pytest.approx(np.trapezoid(tr.kappa, tr.s), abs=0.02)
    assert np.hypot(np.diff(ln.x), np.diff(ln.y)).sum() == pytest.approx(ln.length, rel=0.01)
    assert DG.driven_line(tr, 3.0) is tr                      # nothing tighter than that: the course itself
    with pytest.raises(ValueError):
        DG.driven_line(slalom())


def test_optimizer_from_the_speed_plan(veh):
    """Skidpad circle from trims on the model's own speed plan: no quasi-steady solve, a certified optimum."""
    from fsae_vd.ocp import min_time_lap
    tr = circle(float(veh.cfg.events.skidpad_radius), 0.25)
    r, _ = min_time_lap(veh, tr, "corner", OCPOptions(ds=2.0, half_width=0.75), start="plan")
    assert r.success and r.optimal
    assert r.qss_time is None
    assert 4.0 < r.time < 6.0


@pytest.mark.slow
def test_optimizer_from_the_driven_lap(veh):
    """Skidpad circle: the driven start and the speed plan find the same lap, which pumps throttle and steer and beats the
    steady circle by 3-4 %. The quasi-steady trims start on the steady circle, a local optimum, and stay there
    (2027-01-01: driver 4.991 s, plan 4.992 s, trim 5.165 s, steady circle 5.178 s)."""
    from fsae_vd.ocp import min_time_lap
    tr = circle(float(veh.cfg.events.skidpad_radius), 0.25)
    opts = OCPOptions(ds=1.0, half_width=0.75)
    rd, _ = min_time_lap(veh, tr, "corner", opts, start="driver")
    rt, _ = min_time_lap(veh, tr, "corner", opts, start="trim")
    rp, _ = min_time_lap(veh, tr, "corner", opts, start="plan")
    rs, _ = min_time_lap(veh, tr, "corner", opts, start="steady")
    assert rd.success and rt.success and rp.success and rs.success
    assert rd.qss_time is None and rp.qss_time is None       # no quasi-steady solve on these paths
    assert rd.time == pytest.approx(rp.time, rel=0.002)      # the free lap does not depend on where it starts
    # the trims: still a steady circle, on the inside of the lane, so a little quicker than the one on the center line
    assert np.ptp(rt.df["T_drive"]) < 1.0
    assert 0.99 * rs.time < rt.time <= rs.time
    # pumping is worth a few percent: much more would be a fault in the model, none a start stuck on the steady circle
    for r in (rd, rp):
        assert np.ptp(r.df["T_drive"]) > 50.0
        assert 0.94 * rt.time < r.time < 0.98 * rt.time
