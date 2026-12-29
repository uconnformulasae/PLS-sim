"""Aero model: calibration, attitude sensitivities, coupling to the vehicle, transient model."""
from pathlib import Path

import numpy as np
import pytest

import fsae_vd as vd
from fsae_vd import aero, aero_study as AS, multibody as mb
from fsae_vd.track import circle, straight, from_xy
from fsae_vd.units import G0

CFG = Path(__file__).resolve().parents[1] / "configs" / "ct17_baseline.yaml"


@pytest.fixture(scope="module")
def cfg():
    c = vd.load_config(CFG)
    c.powertrain.max_power = 60e3
    return c


@pytest.fixture(scope="module")
def veh(cfg):
    return vd.Vehicle(cfg)


def test_calibrated_to_coastdown_and_balance(cfg, veh):
    v = 45 * 0.44704
    st = veh.state(v, 0.0, 0.0)
    q = 0.5 * veh.rho * v ** 2
    assert float(st["downforce"] / q) == pytest.approx(cfg.aero.calib_ClA, rel=2e-3)
    assert float(st["drag"] / q) == pytest.approx(cfg.aero.calib_CdA, rel=2e-3)
    r = veh.aero_model.evaluate(np.ones(1))
    if cfg.aero.calib_front_fraction is not None:
        assert float(r["balance"][0]) == pytest.approx(cfg.aero.calib_front_fraction, abs=1e-3)
    else:
        # calibrated to the measured axle-load split (drag transfer included)
        assert float(st["aero_front"] / st["downforce"]) == pytest.approx(cfg.aero.calib_front_axle_share, abs=0.01)
        assert float(r["balance"][0]) > cfg.aero.calib_front_axle_share
    # density from the Michigan ambient
    assert cfg.aero.rho == pytest.approx(95.9e3 / (287.058 * 298.15), rel=1e-6)
    hot = cfg.copy().set("aero.ambient_temperature_C", 35.0)                     # and it follows a later change
    assert hot.aero.rho == pytest.approx(95.9e3 / (287.058 * 308.15), rel=1e-6)


def test_drag_moment_unloads_front(veh):
    r = veh.aero_model.evaluate(np.array(20.0))
    assert float(r["F_front"] / r["F"]) < float(r["balance"]) - 0.05


def test_attitude_sensitivities(cfg, veh):
    # the model's own physics, without the CFD attitude map (test_aero_coupling covers the map)
    c = cfg.copy()
    c.aero.attitude_map = None
    A = vd.Vehicle(c).aero_model
    v = np.array(20.0)
    base = float(A.evaluate(v)["F"])
    # nose-down pitch raises downforce (incidence + front wing nearer the ground)
    th = np.radians(0.5)
    assert float(A.evaluate(v, zf=th * veh.b, zr=-th * veh.a)["F"]) > base
    # yaw (straight-line body slip) loses downforce and adds drag, symmetric in sign
    y1, y2 = A.evaluate(v, beta=np.radians(8)), A.evaluate(v, beta=np.radians(-8))
    assert float(y1["F"]) < base and float(y1["F"]) == pytest.approx(float(y2["F"]))
    assert float(y1["D"]) > float(A.evaluate(v)["D"])
    # roll in a turn: aero rolling moment loads the outside
    assert float(A.evaluate(v, phi=np.radians(1.5), kappa=0.05)["Mx"]) > 0
    # ground effect: peak near h/c 0.11, falls further down
    fw = A.get("front_wing")
    g = A.ground_factor(np.array([0.4, 0.11, 0.04]) * fw.chord, fw)
    assert g[0] < g[1] and g[2] < g[1]


def test_constant_model_matches_old_behavior(cfg):
    c = cfg.copy()
    c.aero.model = "constant"
    c.aero.CdA = 1.2
    v = vd.Vehicle(c)
    ff, fr, d = v.aero(20.0)
    q = 0.5 * c.aero.rho * 400
    cla = c.aero.cla()
    assert float(ff) == pytest.approx(cla[0] * q) and float(d) == pytest.approx(1.2 * q)


def test_wings_off_variant(cfg, veh):
    c = AS.wings_off(cfg, veh)
    v = vd.Vehicle(c)
    st = v.state(20.0, 0.0, 0.0)
    assert float(st["downforce"]) < 0           # the body alone makes lift (AB38)
    assert c.mass.total < cfg.mass.total and c.mass.cg_height < cfg.mass.cg_height


def test_events_and_aero_channels(cfg, veh):
    th = np.linspace(0, 2 * np.pi, 400)
    r = 60 + 25 * np.sin(3 * th)
    tr = from_xy(r * np.cos(th), r * np.sin(th))
    res = vd.run_events(cfg, tracks={"autocross": tr, "endurance": tr})
    assert 3.2 < res.times["acceleration"] < 5.5
    assert 4.3 < res.times["skidpad"] < 6.0
    ch = AS.lap_channels(res.vehicle, res.laps["autocross"])
    assert {"front_wing_yaw_deg", "rear_wing_yaw_deg", "fw_clear_min_mm", "balance_cop"} <= set(ch.columns)
    assert ch["downforce"].max() > 300


def test_transient_skidpad_close_to_quasi_steady(cfg, veh):
    lap = vd.solve(circle(cfg.events.skidpad_radius), veh, veh.ggv(n_v=20, n_ay=10), flying=True)
    r = mb.Chassis(veh, driver_level=0.98).run(circle(cfg.events.skidpad_radius, 0.25), lap, name="skidpad")
    assert r.summary["completed"]
    assert r.summary["time_s"] == pytest.approx(lap.time / 0.98, rel=0.06)
    assert r.df["roll_deg"].iloc[-50:].mean() > 0.3          # left turn -> rolls right (+)
