"""Minimum-lap-time optimal control (step 4): collocation, constraints, and agreement with the
quasi-steady lap simulation where the two should agree (steady skidpad, straight-line acceleration)."""
from pathlib import Path

import numpy as np
import pytest

ca = pytest.importorskip("casadi")

import fsae_vd as vd
from fsae_vd.chassis_sym import ChassisModel
from fsae_vd.chassis_corner_sym import CornerChassisModel
from fsae_vd.ocp import LapOCP, OCPOptions, drive_limit_for, min_time_lap
from fsae_vd.powertrain_sym import PowertrainSym
from fsae_vd.track import circle, straight

CFG = Path(__file__).resolve().parents[1] / "configs" / "ct17_baseline.yaml"


@pytest.fixture(scope="module")
def veh():
    cfg = vd.load_config(CFG)
    cfg.powertrain.max_power = 60e3
    return vd.Vehicle(cfg)


@pytest.fixture(scope="module")
def skidpad(veh):
    tr = circle(veh.cfg.events.skidpad_radius, 0.25)
    return tr, vd.solve(tr, veh, veh.ggv(n_v=20, n_ay=10), flying=True)


@pytest.fixture(scope="module")
def axle_model(veh):
    return drive_limit_for(ChassisModel(vd.for_model(veh, "axle")), PowertrainSym.from_vehicle(veh))   # its own lambda_mu


def test_radau_coefficients(axle_model, skidpad):
    o = LapOCP(axle_model, skidpad[0], OCPOptions(ds=5.0))
    assert o.B.sum() == pytest.approx(1.0)
    # collocation derivative matrix differentiates polynomials of degree <= d exactly
    tau = o.tau
    for p in (lambda t: t ** 3 - 2 * t, lambda t: 1 + t ** 2):
        dp = (p(tau + 1e-7) - p(tau - 1e-7)) / 2e-7
        assert np.allclose(o.C.T @ p(tau), dp, atol=1e-5)


def test_skidpad_axle_model(axle_model, skidpad):
    tr, qss = skidpad
    center = LapOCP(axle_model, tr, OCPOptions(ds=1.0, half_width=0.75)).solve(qss)
    assert center.success
    assert center.time == pytest.approx(qss.time, rel=0.03)            # steady state: close to quasi-steady
    lane = LapOCP(axle_model, tr, OCPOptions(ds=1.0, half_width=1.5))
    wide = lane.solve(qss)
    assert wide.success and wide.time < center.time                    # the 3 m lane allows a tighter line
    assert wide.df["n"].max() <= lane.n_max + 1e-6
    assert wide.df["n"].mean() > 0.9 * lane.n_max                       # left turn: hugs the inside (+n)
    assert (wide.df["F_brake"] > 50.0).sum() <= 1                       # no sustained brake-steer (penalty)


def test_skidpad_corner_model(veh, skidpad):
    tr, qss = skidpad
    M = CornerChassisModel(vd.for_model(veh, "corner"), saturate_drive=False)   # its own lambda_mu
    r = LapOCP(M, tr, OCPOptions(ds=1.0, half_width=0.75)).solve(qss)
    assert r.success
    assert r.time == pytest.approx(qss.time, rel=0.03)
    df = r.df
    assert (df["Fz_fr"] > df["Fz_fl"]).all()                            # left turn: right wheels loaded
    assert np.degrees(df["phi"]).mean() > 0.5                            # rolls right
    assert (df["T_drive"] <= df["T_drive_max"] + 1.0).all()


def test_acceleration_open_track(axle_model, veh):
    tr = straight(75.0, 0.5)
    qss = vd.solve(tr, veh, veh.ggv(n_v=20, n_ay=10), v0=1.0)
    o = LapOCP(axle_model, tr, OCPOptions(ds=1.5, v0=1.0))
    r = o.solve(qss)
    assert r.success
    assert r.time == pytest.approx(qss.time, rel=0.05)
    df = r.df
    assert df["u"].is_monotonic_increasing                               # flat out the whole way
    assert np.abs(df["n"]).max() < 0.05 and np.abs(df["delta"]).max() < 0.01
    pt = PowertrainSym.from_vehicle(veh)
    limit = pt.T_max(df["u"].to_numpy() / pt.r) / pt.r
    assert (df["F_drive"].to_numpy() <= limit + 5.0).all()                # powertrain force limit


def test_steering_rate_respected(axle_model, skidpad):
    tr, qss = skidpad
    o = LapOCP(axle_model, tr, OCPOptions(ds=1.0, half_width=1.5, steer_rate=0.5))
    r = o.solve(qss)
    dt = np.diff(r.df["t"].to_numpy())
    dd = np.abs(np.diff(r.df["delta"].to_numpy()))
    assert np.all(dd <= 0.5 * dt * 1.05 + 1e-6)


@pytest.mark.slow
def test_min_time_lap_helper_corner_acceleration(veh):
    r, ocp = min_time_lap(veh, straight(75.0, 0.5), "corner", OCPOptions(ds=2.5, v0=1.0))
    assert r.success and 3.0 < r.time < 5.0


# ------------------------------------------------------------------ warm start and convergence aids
def test_steady_state_trim(axle_model, veh):
    from fsae_vd.chassis_corner_sym import CornerChassisModel
    from fsae_vd.ocp import SteadyState
    for m in (axle_model, CornerChassisModel(vd.for_model(veh, "corner"), saturate_drive=False)):
        ss = SteadyState(m)
        # 14 m/s on R 20 m (1.0 g) + 1 m/s^2: inside both models' steady limit with the MF 6.1 tire (the axle model
        # holds ~1.2 g steady at its calibrated grip; 15 m/s, used with the simple tire, is 4 % beyond it)
        out = ss.trim(14.0, 1 / 20.0, 1.0, True)
        assert out is not None
        x, u, z, y, f = out
        assert f == 1.0
        xd, g = m.f_time(x, u, z, 1 / 20.0)
        xd, g = np.asarray(xd).ravel(), np.asarray(g).ravel()
        names = list(m.x_names)
        assert xd[names.index("u")] == pytest.approx(1.0, abs=1e-5)                  # the asked acceleration
        assert abs(xd[names.index("r")]) < 1e-5 and abs(xd[names.index("v")]) < 1e-5  # steady cornering
        assert np.max(np.abs(g)) < 1e-5
        assert u[list(m.u_names).index("delta")] > 0                                   # left turn: steer left


def test_trimmed_guess_and_mesh_refinement(axle_model, skidpad):
    tr, qss = skidpad
    coarse = LapOCP(axle_model, tr, OCPOptions(ds=2.0, half_width=1.5))
    Xk, Xc, Zc, U = coarse.initial_guess(qss)
    assert coarse.trim_failures == 0
    assert np.abs(Xc[list(axle_model.x_names).index("alpha_fr")]).max() > 0.01       # slip angles carry the load
    r1 = coarse.solve(qss)
    assert r1.success and r1.optimal and r1.constr_viol < 1e-6
    fine = LapOCP(axle_model, tr, OCPOptions(ds=1.0, half_width=1.5))
    r2 = fine.solve(guess=r1)                                          # warm start across meshes
    assert r2.success and r2.iterations < 60
    assert r2.time == pytest.approx(r1.time, rel=0.01)                 # mesh-converged


def test_violation_counts_rows_and_bounds():
    """The settle stop and ``success`` share one measure: a bound breach counts as much as a row breach."""
    from fsae_vd.ocp import _violation
    lb, ub = np.zeros(3), np.ones(3)
    v, vg, vw = _violation(np.array([0.5, 1.0 + 7e-6, 0.2]), np.array([0.0]), lb, ub, np.zeros(1), np.zeros(1))
    assert vg == 0.0 and vw == pytest.approx(7e-6) and v == vw
    v, vg, vw = _violation(np.full(3, 0.5), np.array([2e-6]), lb, ub, np.zeros(1), np.zeros(1))
    assert vw == 0.0 and v == vg == pytest.approx(2e-6)


def test_settle_stop_is_a_consistent_lap(axle_model, skidpad):
    """The settle stop judges the iterate by g recomputed at x (not the g IPOPT hands the callback), so a
    settled lap always passes the success check."""
    tr, qss = skidpad
    ocp = LapOCP(axle_model, tr, OCPOptions(ds=2.0, half_width=1.5, settle=(5, 1e-3)))
    r = ocp.solve(qss)
    assert r.status == "Lap_Time_Settled"
    assert r.success and r.constr_viol <= 1e-6
