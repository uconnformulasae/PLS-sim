"""Hub-motor layouts (drivetrain.layout = rear_hub / awd_hub): a motor at each driven wheel, no differential.
Physics consistency, not the car: the hub inputs are placeholders.

    cd EV && python -m pytest tests/test_hub_motors.py -q
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fsae_ev as ev  # noqa: E402

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def _car(layout, **sets):
    cfg, evc, bcfg, _ = ev.load_car()
    evc.drivetrain.layout = layout
    for k, v in sets.items():
        evc.set(k.replace("__", "."), v)
    veh = ev.EVVehicle(cfg, evc, bcfg)
    return cfg, evc, bcfg, veh


@pytest.fixture(scope="module")
def cars():
    out = {}
    for lay in ev.LAYOUTS:
        cfg, evc, bcfg, veh = _car(lay)
        out[lay] = (cfg, evc, bcfg, veh, veh.traction_ggv(n_v=14, n_ay=9))
    return out


def test_layout_names_and_config_files():
    cfg, evc, bcfg, _ = ev.load_car()
    assert evc.layout == "single" and evc.motors == (0, 1) and evc.drive_motor is evc.motor
    evc.drivetrain.layout = "tracked"
    with pytest.raises(ValueError):
        ev.EVVehicle(cfg, evc, bcfg)
    for f, lay, n in (("ev_hub_rear_powertrain.yaml", "rear_hub", 2), ("ev_hub_awd_powertrain.yaml", "awd_hub", 4)):
        e = ev.load_ev_config(CONFIGS / f)
        assert e.layout == lay and sum(e.motors) == n and e.drive_motor is e.hub.motor
        assert "hub.motor.peak_torque" in e.listed and e.accumulator.config_file       # the base car's pack


def test_mass_changes(cars):
    base = cars["single"][3]
    for lay in ("rear_hub", "awd_hub"):
        evc, veh = cars[lay][1], cars[lay][3]
        h, n = evc.hub, sum(evc.motors)
        assert veh.m == pytest.approx(base.m - h.removed_mass + n * (h.corner_mass + h.inverter_mass))
        assert veh.mu_r == pytest.approx(base.mu_r + h.corner_mass)
        assert veh.mu_f == pytest.approx(base.mu_f + (h.corner_mass if lay == "awd_hub" else 0.0))
        assert any("layout" in w for w in veh.warnings)
    assert cars["awd_hub"][3].ff > cars["rear_hub"][3].ff > base.ff               # weight moves forward
    assert cars["single"][0].mass.mass_no_driver == cars["awd_hub"][0].mass.mass_no_driver   # the config is not edited


def test_tables_are_all_motors_inside_the_pack(cars):
    for lay in ("rear_hub", "awd_hub"):
        veh = cars[lay][3]
        T, ep = veh.tables0, veh.ep
        assert ep.n == sum(veh.evc.motors) and ep.G == veh.evc.hub.ratio
        assert T.P_acc.max() <= ep.power_limit() * 1.001
        assert T.T.max() <= veh.evc.hub.motor.peak_torque * 1.001
        np.testing.assert_allclose(T.F, ep.n * T.T * ep.G * ep.eta / ep.r)
        assert np.all(T.T <= T.T_motor + 1e-6)                                   # the pack never adds torque
        i, _ = ep.pack.current(T.P_acc, float(ep.pack.voc(T.state.soc, T.state.temp)), ep.pack.r_sag(T.state.temp))
        assert i.max() <= min(ep.pack.discharge_current_limit(T.state.temp), ep.max_dc_current) * 1.001
        assert T.v_top <= ep.v_at(veh.evc.hub.motor.max_rpm) + 1e-6
    # four motors reach the accumulator power limit, two of this size do not
    assert cars["awd_hub"][3].tables0.P_acc.max() > cars["rear_hub"][3].tables0.P_acc.max()


def test_wheel_by_wheel_split(cars):
    v, ax, ay = np.array([12.0]), np.array([3.0]), np.array([8.0])
    rear = cars["rear_hub"][3].diff_state(v, ax, ay)
    assert rear["drive_w"]["fo"][0] == 0.0 and rear["drive_w"]["fi"][0] == 0.0
    assert rear["drive_w"]["ro"][0] + rear["drive_w"]["ri"][0] == pytest.approx(rear["drive"][0])
    assert rear["drive_w"]["ro"][0] > rear["drive_w"]["ri"][0] and rear["Mz"][0] > 0     # outside wheel drives harder
    awd = cars["awd_hub"][3]
    d = awd.diff_state(v, ax, ay)
    w, Fz = d["drive_w"], d["state"]["Fz"]
    assert sum(x[0] for x in w.values()) == pytest.approx(d["drive"][0])
    front = (w["fo"][0] + w["fi"][0]) / d["drive"][0]
    assert front == pytest.approx(float((Fz["fo"] + Fz["fi"])[0] / sum(Fz[k][0] for k in Fz)), abs=0.02)   # by axle load
    # no torque vectoring: equal torque left and right, no yaw moment; a fixed front share is kept
    *_, flat = _car("awd_hub", hub__torque_vectoring=0.0, hub__front_torque_share=0.3)
    d0 = flat.diff_state(v, ax, ay)
    assert d0["drive_w"]["ro"][0] == pytest.approx(d0["drive_w"]["ri"][0]) and abs(d0["Mz"][0]) < 1e-6
    assert (d0["drive_w"]["fo"][0] + d0["drive_w"]["fi"][0]) / d0["drive"][0] == pytest.approx(0.3)


def test_a_wheel_never_exceeds_its_motor(cars):
    veh = cars["awd_hub"][3]
    T = veh.tables0
    v = np.array([5.0, 10.0, 20.0])
    cap = np.interp(v, T.v, T.F_wheel)
    ax = 0.97 * np.interp(v, T.v, T.F) / veh.m - veh.resist(v) / veh.m          # nearly all the motors can give
    d = veh.diff_state(v, ax, np.array([0.0, 4.0, 4.0]))
    for k, x in d["drive_w"].items():
        assert np.all(x <= cap * 1.001), k
    assert sum(d["drive_w"].values()) == pytest.approx(d["drive"])


def test_events_and_what_the_layout_changes(cars):
    acc = {}
    for lay, (cfg, evc, bcfg, veh, tg) in cars.items():
        acc[lay] = ev.accel_run(veh, tg)
        assert acc[lay].pt["P_acc_kW"].max() <= veh.ep.power_limit() / 1e3 + 0.5
    # these placeholders: four small motors out-launch the single motor (traction), two fall short of it (torque)
    t = {k: r.summary["fsae_time_s"] for k, r in acc.items()}
    assert t["awd_hub"] < t["single"] < t["rear_hub"]
    assert acc["awd_hub"].pt["F_front_outer"].max() > 100.0 and acc["rear_hub"].pt["F_front_outer"].max() == 0.0
    assert np.isnan(acc["awd_hub"].pt["chain_tension"]).all()


def test_lap_energy_balance_and_front_regen(cars):
    regen = {}
    for lay in ("rear_hub", "awd_hub"):
        cfg, evc, bcfg, veh, tg = cars[lay]
        tr = ev.make_tracks(cfg)["endurance"]
        st = ev.PackState(0.8, 30.0, motor_temp=50.0)
        lr = ev.solve_ev(tr, veh, tg, veh.tables(st), flying=True, state=st)
        p, dt = lr.pt, np.diff(lr.t, append=lr.t[-1])
        assert -p["I_pack"].min() <= veh.ep.pack.charge_current_limit(0.8, 30.0) * 1.02
        cells = float(np.sum((p["V_pack"] * p["I_pack"] + p["loss_pack_W"]) * dt)) / 3.6e6
        assert ev.energy_breakdown(lr).sum() == pytest.approx(cells, rel=0.03)      # energy out = where it went
        assert (0.8 - lr.end_state.soc) * veh.ep.pack.q == pytest.approx(float(np.sum(p["I_pack"] * dt)), rel=0.01)
        assert np.all(p["F_brake_front"] >= -1e-6) and np.all(p["F_brake_rear"] >= -1e-6)
        assert np.abs(p["motor_torque"]).max() <= evc.hub.motor.peak_torque * 1.001
        assert p["P_acc_kW"].max() <= veh.ep.power_limit() / 1e3 * 1.001 and p["power_trim"].min() > 0.97
        assert set(np.unique(lr.limit)) <= set(ev.LIMITS)
        regen[lay] = (lr.summary["regen_kWh"], float(p["F_regen_front"].max()))
    assert regen["rear_hub"][1] == 0.0 and regen["awd_hub"][1] > 50.0              # the front motors brake too
    assert regen["awd_hub"][0] > regen["rear_hub"][0]


def test_gearing_sweep_steps_the_hub_ratio(cars):
    cfg, evc, bcfg, veh, tg = cars["awd_hub"]
    g = ev.gearing_sweep(cfg, evc, bcfg, tg, {}, ratios=[11.0, 15.0])
    assert g.loc[11.0, "top_speed_kph"] > g.loc[15.0, "top_speed_kph"]
