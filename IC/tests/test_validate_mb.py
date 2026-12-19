"""Validation tools for the multibody laps (step 5): time-domain replay, the independent numpy
transient model, staged solves, and the log helpers."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ca = pytest.importorskip("casadi")

import fsae_vd as vd
from fsae_vd.chassis_corner_sym import CornerChassisModel
from fsae_vd.chassis_sym import ChassisModel
from fsae_vd.ocp import LapOCP, OCPOptions, drive_limit_for
from fsae_vd.powertrain_sym import PowertrainSym
from fsae_vd.track import circle
from fsae_vd.validate_mb import chassis_check, log_accel_time, replay, speed_trace_error

ROOT = Path(__file__).resolve().parents[1]
CFG = ROOT / "configs" / "ct17_baseline.yaml"


@pytest.fixture(scope="module")
def setup():
    cfg = vd.load_config(CFG)
    cfg.powertrain.max_power = 60e3
    veh = vd.Vehicle(cfg)
    tr = circle(cfg.events.skidpad_radius, 0.25)
    qss = vd.solve(tr, veh, veh.ggv(n_v=20, n_ay=10), flying=True)
    return veh, tr, qss


@pytest.fixture(scope="module")
def axle(setup):
    veh, tr, qss = setup
    m = drive_limit_for(ChassisModel(veh), PowertrainSym.from_vehicle(veh))
    ocp = LapOCP(m, tr, OCPOptions(ds=1.0, half_width=0.75))
    return m, ocp, ocp.solve(qss)


def test_replay_axle_model(setup, axle):
    veh, tr, qss = setup
    m, ocp, res = axle
    rp = replay(m, tr, res, dt=0.01, driver="simple")
    assert rp.completed
    assert rp.time == pytest.approx(res.time, rel=0.005)
    assert rp.max_offset_error < 0.05


def test_replay_corner_model(setup):
    veh, tr, qss = setup
    m = CornerChassisModel(vd.for_model(veh, "corner"), saturate_drive=False)   # its own lambda_mu
    res = LapOCP(m, tr, OCPOptions(ds=1.0, half_width=0.75)).solve(qss)
    rp = replay(m, tr, res, dt=0.01, driver="simple")
    assert rp.completed
    assert rp.time == pytest.approx(res.time, rel=0.01)
    assert rp.max_offset_error < 0.05 and rp.max_speed_error < 0.02


def test_predictive_driver_reproduces_the_optimum_on_the_lap(setup, axle):
    """On the optimal lap the look-ahead plan is the optimal lap: its first input is the optimal input."""
    from fsae_vd.predictive_driver import PredictiveDriver
    veh, tr, qss = setup
    m, ocp, res = axle
    d = PredictiveDriver(m, tr, res)
    k = 10
    u = d(res.x_mesh[:, k], float(res.s_mesh[k]), res.u_mesh[:, k - 1])
    assert d.failures == 0
    assert u == pytest.approx(res.u_mesh[:, k], rel=0.05, abs=0.01 * np.abs(res.u_mesh[:, k]).max())


def test_replay_predictive_axle_model(setup, axle):
    veh, tr, qss = setup
    m, ocp, res = axle
    rp = replay(m, tr, res, dt=0.01, driver="predictive")
    assert rp.completed
    assert rp.time == pytest.approx(res.time, rel=0.01)
    assert rp.max_offset_error < 0.05


def test_replay_predictive_corner_model(setup):
    veh, tr, qss = setup
    m = CornerChassisModel(vd.for_model(veh, "corner"), saturate_drive=False)
    res = LapOCP(m, tr, OCPOptions(ds=1.0, half_width=0.75)).solve(qss)
    rp = replay(m, tr, res, dt=0.01, driver="predictive")
    assert rp.completed
    assert rp.time == pytest.approx(res.time, rel=0.01)
    assert rp.max_offset_error < 0.05


def test_independent_chassis_drives_the_optimal_profile(setup, axle):
    veh, tr, qss = setup
    m, ocp, res = axle
    cc = chassis_check(veh, tr, res)
    assert cc.summary["completed"]
    assert cc.summary["time_s"] == pytest.approx(res.time, rel=0.05)
    assert cc.summary["min_adaptive_grip_scale"] > 0.95                # barely had to back off


def test_staged_solve_matches_direct(setup, axle):
    veh, tr, qss = setup
    m, ocp, res = axle
    st = ocp.solve_staged(qss, widths=(0.1, None))
    assert len(st.stages) == 2 and st.stages[0].time > st.time - 1e-6
    assert st.time == pytest.approx(res.time, rel=2e-3)


def test_log_accel_time_and_trace_error():
    # roll up to the line at ~1.5 m/s, stop, then a constant 8 m/s^2 launch: 75 m in sqrt(2*75/8) s
    t = np.arange(0, 20, 0.01)
    v = np.where(t < 2, 1.5, 0.0)
    a = 8.0
    t_launch = 5.0
    v = np.where(t >= t_launch, a * (t - t_launch), v)
    s = np.r_[0, np.cumsum(0.5 * (v[1:] + v[:-1]) * 0.01)]
    df = pd.DataFrame({"t": t, "v_s": v, "s": s})
    times = log_accel_time(df)
    assert len(times) == 1
    assert times[0] == pytest.approx(np.sqrt(2 * 75 / a), abs=0.03)
    e = speed_trace_error(np.array([0, 10.0]), np.array([5.0, 5.0]), np.linspace(0, 10, 11), np.full(11, 4.0))
    assert e["rms"] == pytest.approx(1.0) and e["mean"] == pytest.approx(1.0)


@pytest.mark.slow
def test_logged_acceleration_runs():
    logs = ROOT / "data" / "logs"
    if not any(logs.glob("*Accel*.xrk")):
        pytest.skip("no acceleration logs")
    import fsae_pt.identify as idf
    times = [t for f in sorted(logs.glob("*Accel*.xrk")) for t in log_accel_time(idf.read_ecu(f))]
    assert times and all(4.0 < t < 6.5 for t in times)


def test_replay_start_speed(setup):
    """Open track, lumped-axle model: the replay starts at the first mesh point at >= 5 m/s."""
    from fsae_vd.track import straight
    veh, tr, qss = setup
    m = drive_limit_for(ChassisModel(veh), PowertrainSym.from_vehicle(veh))
    st = straight(60.0, 0.5)
    q = vd.solve(st, veh, veh.ggv(n_v=20, n_ay=10), v0=1.0)
    res = LapOCP(m, st, OCPOptions(ds=1.5, v0=1.0)).solve(q)
    rp = replay(m, st, res, dt=0.005)
    assert rp.completed and rp.df["u"].iloc[0] >= 5.0
    assert rp.time == pytest.approx(res.time, rel=0.02)
