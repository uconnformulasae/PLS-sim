"""Optimizer starting lap driven by the chassis model itself (fsae_vd.driver_guess): no quasi-steady input."""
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


def test_plan_profile(model):
    """The model's own speed plan as the trims' profile: at the model's limits, positive, a lap time."""
    tr = slalom()
    p = DG.plan_profile(model, tr, v0=1.0, n_kappa=6)
    assert p.s.shape == p.v.shape == p.ax.shape
    assert p.v.min() > 0.0 and p.v[0] <= 1.0 + 1e-9
    assert 5.0 < p.time < 40.0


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
    """Skidpad circle: the optimal lap from the driven start equals the one from the quasi-steady trims."""
    from fsae_vd.ocp import min_time_lap
    tr = circle(float(veh.cfg.events.skidpad_radius), 0.25)
    opts = OCPOptions(ds=1.0, half_width=0.75)
    rd, _ = min_time_lap(veh, tr, "corner", opts, start="driver")
    rt, _ = min_time_lap(veh, tr, "corner", opts, start="trim")
    rp, _ = min_time_lap(veh, tr, "corner", opts, start="plan")
    assert rd.success and rt.success and rp.success
    assert rp.time == pytest.approx(rt.time, rel=0.002)
    assert rd.qss_time is None                               # no quasi-steady solve on the driver path
    assert rd.time == pytest.approx(rt.time, rel=0.005)
