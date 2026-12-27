"""V01 log replay (fsae_vd.replay_log) on a synthetic run, so it runs without the (git-ignored) AiM logs:
a 240 m slalom driven at a steady speed, with the lateral acceleration and yaw rate a car on that line has."""
import numpy as np
import pandas as pd
import pytest

pytest.importorskip("casadi")

from fsae_vd import golden as G
from fsae_vd import replay_log as RL
from fsae_vd.track import from_xy
from fsae_vd.units import G0


@pytest.fixture(scope="module")
def model():
    from fsae_pt.vehicle_pt import PTVehicle
    from fsae_vd.chassis_corner_sym import CornerChassisModel
    from fsae_vd.vehicle import for_model
    st = G.golden_study()
    return CornerChassisModel(for_model(PTVehicle(st.cfg0, st.ptc0), "corner"), driveline="halfshafts")


def synthetic_run(v):
    """A slalom (+-2.5 m, 40 m pitch: ~0.06 1/m peak curvature) driven at ``v`` m/s."""
    x = np.arange(0.0, 240.0, 0.5)
    y = 2.5 * np.sin(2 * np.pi * x / 40.0) * np.clip(x / 30.0, 0, 1)
    tr = from_xy(x, y, 0.5, 0.02, name="synthetic slalom", closed=False)
    s = tr.s
    k = tr.kappa
    df = pd.DataFrame({"t": s / v, "s": s, "v": np.full_like(s, v), "ax": 0.0, "ay": v * v * k,
                       "yaw_rate": v * k, "roll_rate": 0.0, "pitch_rate": 0.0, "throttle": 0.3,
                       "p_front": 0.0, "p_rear": 0.0})
    return RL.LoggedRun(tr.name, df, tr, [])


def test_speed_mode_follows_a_slalom(model):
    run = synthetic_run(12.0)
    r = RL.replay(model, run, mode="speed")
    assert r.completed, r.error
    assert r.metrics["resets"] == 0, r.events
    assert r.metrics["max_path_offset_m"] < 1.0
    assert r.metrics["ay_corr"] > 0.9
    assert r.metrics["yaw_rate_corr"] > 0.9
    assert abs(r.metrics["time_err_pct"]) < 5.0


def test_reset_where_the_model_cannot_follow(model):
    """At 3x the grip limit's speed the model must leave the line, be reset and still reach the end."""
    run = synthetic_run(12.0)
    run.df["v"] = 30.0
    run.df["ay"] = 30.0 ** 2 * run.track.kappa[np.searchsorted(run.track.s, run.df["s"]).clip(max=len(run.track.s) - 1)]
    assert np.abs(run.df["ay"]).max() > 2.5 * G0
    r = RL.replay(model, run, mode="speed")
    assert r.completed, r.error
    assert r.metrics["resets"] >= 1
    assert set(r.events.columns) >= {"s", "reason", "v_model", "v_log"}
    assert RL.replay(model, run, mode="speed", resets=False).completed is False


def test_pedals_mode_in_the_logged_gear(model):
    """gear="log": the engine torque at the driver's (logged) gear, its rpm from the model's rear wheels."""
    from fsae_vd.chassis_corner_sym import CornerChassisModel
    with pytest.raises(ValueError):                       # the default model clips the torque to its best gear
        RL.replay(model, synthetic_run(12.0), mode="pedals", gear="log")
    model = CornerChassisModel(model.veh, driveline="halfshafts", saturate_drive=False)
    run = synthetic_run(12.0)
    dt = model.veh.dt
    run.df["gear"], run.df["rpm"] = 3.0, float(dt.rpm(np.array([12.0]), np.array([3]))[0])
    r = RL.replay(model, run, mode="pedals", gear="log")
    assert r.completed, r.error
    used = r.df["gear_used"].dropna()
    assert len(used) and (used == 3).all()
    rpm_v = dt.rpm(r.df["v_model"].to_numpy(), np.full(len(r.df), 3))      # the model's own speed in 3rd
    assert np.nanmedian(r.df["rpm_model"] / rpm_v) == pytest.approx(1.0, rel=0.05)
    with pytest.raises(ValueError):
        RL.replay(model, run, mode="pedals", gear="best")


def test_track_torque_shape_scales_the_engine():
    """engine.track_shape multiplies torque_scale by rpm (flat beyond its ends); empty -> torque_scale alone."""
    from fsae_pt.engine import Engine
    pt = G.golden_study().ptc0.copy()
    rpm = np.array([5000.0, 8000.0, 10000.0, 13000.0])
    T0 = Engine(pt).torque_wot(rpm)
    pt.engine.track_shape_rpm, pt.engine.track_shape = [7000.0, 9000.0, 11000.0], [0.8, 1.0, 1.1]
    e = Engine(pt)
    assert np.allclose(e.scale(rpm) / pt.engine.torque_scale, [0.8, 0.9, 1.05, 1.1])
    assert np.allclose(e.torque_wot(rpm)[:3], T0[:3] * [0.8, 0.9, 1.05])
    op = e.operating_point(np.array([8000.0]), 0.5 * e.torque_wot(np.array([8000.0])))
    assert 0.0 < float(op["throttle"][0]) < 1.0
