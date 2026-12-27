"""Endurance march on the multibody lap: energy stores and the first-order lap time, without running an optimizer."""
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
    assert np.allclose(cold / PowertrainSym.from_vehicle(ic).T_max(w), 0.973, atol=0.006)
    assert ic.engine.e.torque_scale == ic.ptc.engine.torque_scale        # the car itself is left alone


def test_ic_march(ic, monkeypatch):
    pt, lap = fake_lap(ic)
    ocp = fake_ocp(monkeypatch, pt, 2000.0, 1e-3)
    r = E.march(ocp, lap, ic, standing=1.5, dT_dm=0.02)
    d = r.laps
    assert len(d) == 11 and r.finished
    assert list(d.index[d.standing]) == [1, 6]
    assert d.coolant_C.iloc[3] > d.coolant_C.iloc[0] > ic.ptc.cooling.start_temp
    assert d.fuel_L.sum() == pytest.approx(ic.ptc.fuel.start_fill * 1e3 - d.fuel_left_L.iloc[-1], rel=1e-9)
    # lap 2: torque price x lost torque, and the fuel burned in lap 1 taken off the mass
    w = np.full(10, 14.0 / pt.r)
    lost = float(np.sum(pt.T_max(w) * (1 - d["torque_%"].iloc[1] / 100)) * 1e-3)
    burned = d.fuel_L.iloc[0] * 1e-3 * ic.engine.fuel.rho
    assert d.time_s.iloc[1] - lap.time == pytest.approx(lost - 0.02 * burned, abs=0.02)
    assert r.time == pytest.approx(d.time_s.sum())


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
