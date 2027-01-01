"""Endurance march on the multibody lap: energy stores and the first-order lap time, without running an optimizer."""
import copy
import types

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("casadi")
from fsae_vd import mb_endurance as E
from fsae_vd.powertrain_sym import PowertrainSym


@pytest.fixture(scope="module")
def ic():
    from fsae_vd.golden import golden_study
    return golden_study().vehicle()


def fake_lap(veh, L=2000.0, v=14.0, share=0.4, p_limit=None):
    """A lap at constant speed with ``share`` of the available torque on 80 % of it and braking on the rest."""
    pt = PowertrainSym.from_vehicle(veh, ev_power_limit=p_limit) if p_limit else PowertrainSym.from_vehicle(veh)
    n = 400
    s = np.linspace(L / n, L, n)
    w = np.full(n, v / pt.r)
    drive = np.arange(n) % 5 != 4
    T = np.where(drive, share * pt.T_max(w), 0.0)
    df = pd.DataFrame({"s": s, "t": s / v, "speed": v, "omega_axle": w, "T_drive": T, "T_brake": np.where(drive, 0.0, 400.0)})
    return pt, types.SimpleNamespace(time=L / v, df=df, success=True)


def fake_ocp(monkeypatch, pt, L, price):
    monkeypatch.setattr("fsae_vd.ocp.torque_price", lambda o, r: {"w": np.full(10, 14.0 / pt.r), "drive": np.full(10, price), "coast": np.zeros(10)})
    return types.SimpleNamespace(model=types.SimpleNamespace(pt=pt, bias=0.6), L=L)


def test_ic_torque_follows_the_coolant(ic):
    st = E.ICStore(ic)
    s = st.start()
    w = np.linspace(30, 90, 20)
    cold = st.limits(s).T_max(w)
    s.Tc = ic.ptc.engine.derate_start_temp + 10
    hot = st.limits(s).T_max(w)
    assert np.allclose(hot / cold, 1 - 10 * ic.ptc.engine.derate_per_degC, atol=0.012)
    assert np.allclose(cold / PowertrainSym.from_vehicle(ic).T_max(w), 1.0, atol=0.006)      # the 2026 car ran its normal map
    tuned = copy.copy(ic)
    tuned.ptc = ic.ptc.copy()
    tuned.ptc.fuel.endurance_tune_used = True
    tuned = E.ICStore(tuned)
    assert np.allclose(tuned.limits(tuned.start()).T_max(w) / cold, 0.973, atol=0.006)
    assert ic.engine.e.torque_scale == ic.ptc.engine.torque_scale        # the car itself is left alone


def test_ic_march(ic, monkeypatch):
    monkeypatch.setattr(ic.ptc.fuel, "start_fill", 8e-3)   # m^3: this made-up lap stays in 1st gear and burns more than the car's tank holds
    pt, lap = fake_lap(ic, share=0.2)
    ocp = fake_ocp(monkeypatch, pt, 2000.0, 1e-3)
    r = E.march(ocp, lap, ic, standing=1.5, dT_dm=0.02)
    d = r.laps
    assert len(d) == 11 and r.finished
    assert list(d.index[d.standing]) == [1, 6]
    assert d.coolant_C.iloc[3] > d.coolant_C.iloc[0] > ic.ptc.cooling.start_temp
    assert d.fuel_L.sum() == pytest.approx(ic.ptc.fuel.start_fill * 1e3 - d.fuel_left_L.iloc[-1], rel=1e-9)
    # torque price x the torque lost at the lap's mean coolant temperature, and the fuel burned so far taken off the mass
    w = np.full(10, 14.0 / pt.r)
    for i in (1, 3):
        k = float(ic.engine.derate(0.5 * (d.coolant_C.iloc[i - 1] + d.coolant_C.iloc[i])))
        lost = float(np.sum(pt.T_max(w) * (1 - k)) * 1e-3)
        burned = d.fuel_L.iloc[:i].sum() * 1e-3 * ic.engine.fuel.rho
        assert d.time_s.iloc[i] - lap.time == pytest.approx(lost - 0.02 * burned, abs=0.02)
    assert lost > 0.1                                 # the fourth lap runs hot enough to lose torque
    assert r.time == pytest.approx(d.time_s.sum())


def test_gears_follow_the_logged_shift_points(ic):
    st = E.ICStore(ic)
    s = st.start()
    pt = st.limits(s)
    up, down = ic.ptc.driver.upshift_rpm, ic.ptc.driver.downshift_rpm
    w = lambda rpm, g: rpm / pt.drivetrain.rpm(pt.r, g)
    n = [w(up[0] - 100, 1), w(up[0] + 100, 1), w(down[0] + 100, 2), w(down[0] - 100, 2)]
    assert list(st.gears(pt, s, np.array(n), np.zeros(4))) == [1, 2, 2, 1]                   # held between the two speeds
    x = np.array([w(8500, 3)])
    s.gear = 3
    assert st.gears(pt, s, x, np.zeros(1))[0] == 3
    assert st.gears(pt, s, x, 1.05 * st.crank_to_axle(pt, 3, np.array([8500.0]), pt.engine.torque_wot(np.array([8500.0]))))[0] == 2
    assert E.ICStore(ic).start().gear == 1


def test_part_load_and_trailing_fuel(ic):
    st = E.ICStore(ic)
    pt = st.limits(st.start())
    rpm = np.array([8500.0])
    w, g = rpm / pt.drivetrain.rpm(pt.r, 3), np.array([3])
    full = pt.engine.wot(rpm)
    f = lambda T: float(st.fuel_in_gear(pt, g, w, np.array([T]))[0][0] / full["m_fuel"][0])
    top = float(st.crank_to_axle(pt, 3, rpm, full["torque"])[0])
    d = ic.ptc.driver
    f0, trail = d.light_load_fuel, d.trail_throttle
    assert ic.ptc.engine.fuel_zero_torque < f0 < d.trail_fuel < 1.0                          # drivers burn more than a steady engine
    assert f(top) == pytest.approx(1.0, abs=0.01)
    assert f(0.5 * top) == pytest.approx(0.5 * (1 + f0), abs=0.02)
    assert f(-1.0) == pytest.approx(trail * d.trail_fuel + (1 - trail) * float(pt.engine.overrun_fuel(rpm)[0] / full["m_fuel"][0]), abs=1e-3)


def test_ic_out_of_fuel_is_flagged(ic, monkeypatch):
    pt, lap = fake_lap(ic, share=1.0)
    r = E.march(fake_ocp(monkeypatch, pt, 2000.0, 0.0), lap, ic, distance=60000.0)
    assert not r.finished and r.flags["out_of_fuel"] > 1


def test_cooling_fit_recovers_known_parameters(ic):
    from fsae_pt import identify
    from fsae_pt.thermal import Thermal
    true = ic.ptc.copy()
    true.cooling.heat_to_coolant, true.cooling.ua_ref, true.cooling.thermal_mass_coolant = 0.16, 520.0, 50000.0
    true.ambient.temperature = 30.0
    t = np.arange(0, 700, 0.5)
    v = 11 + 5 * np.sin(t / 9)
    rpm, rate = np.full(t.size, 8700.0), 3.4e-3 * (1 + 0.6 * np.sin(t / 60))
    P = rate * 1e-3 * ic.engine.fuel.rho * ic.engine.fuel.lhv
    log = pd.DataFrame({"t": t, "v_s": v, "rpm": rpm, "fuel_rate_lps": rate, "act": 30.0,
                        "ect": Thermal(true).simulate(t, v, rpm, P, Tc0=70.0)["Tc"]})
    _, info = identify.fit_thermal_stints({"a": log}, ic.ptc, stride=2)
    assert info["rms_C"]["a"] < 0.3               # the temperature comes back; the three parameters trade against each other
    assert info["heat_to_coolant"] == pytest.approx(0.16, rel=0.25)


def test_speed_dropouts_are_filled_from_the_engine(ic):
    from fsae_pt import identify
    p = ic.ptc
    g = np.repeat([2, 3], 100)
    fd = p.final_drive.rear_sprocket / p.final_drive.front_sprocket
    rpm = np.full(200, 9000.0)
    true = rpm * 2 * np.pi / 60 / (p.gearbox.primary_ratio * fd * np.asarray(p.gearbox.gear_ratios)[g - 1]) * 0.187
    log = pd.DataFrame({"v_s": true * 1.02, "rpm": rpm, "gear_raw": g + int(p.gearbox.gear_channel_offset)})
    log.loc[50:149, "v_s"] = 0.5                                     # the GPS drops out
    v = identify.engine_speed_repair(log, p)
    assert np.allclose(v[50:150], true[50:150]) and np.allclose(v[:50], 1.02 * true[:50])
    assert np.allclose(identify.engine_speed_repair(log.drop(columns="gear_raw"), p), log["v_s"])
