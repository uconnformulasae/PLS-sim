"""Endurance march of the electric car around a multibody lap: charge, temperatures, regen, the endurance power limit."""
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("casadi")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fsae_ev  # noqa: E402
from fsae_vd import mb_endurance as E
from fsae_vd.powertrain_sym import PowertrainSym


@pytest.fixture(scope="module")
def ev():
    return fsae_ev.study_ev(*fsae_ev.load_car()[:3]).vehicle()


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


def test_ev_march(ev, monkeypatch):
    lim = ev.ep.power_limit(endurance=True)
    pt, lap = fake_lap(ev, share=0.5, p_limit=lim)
    r = E.march(fake_ocp(monkeypatch, pt, 2000.0, 1e-3), lap, ev)
    d = r.laps
    assert (np.diff(d.soc) < 0).all() and d.cell_C.iloc[4] > d.cell_C.iloc[0]
    assert d.regen_kWh.iloc[-1] > 0                                         # below the regen SOC limit the motor brakes too
    # the charge taken out is the energy delivered plus the pack's own heat: a few percent more than the terminals see
    used = (ev.evc.accumulator.start_soc - d.soc.iloc[-1]) * ev.ep.pack.nominal_energy / 3.6e6
    assert 1.0 < used / d.energy_kWh.sum() < 1.15


def test_endurance_study_sets_the_ev_power_limit():
    S = fsae_ev.study_ev(*fsae_ev.load_car()[:3])
    e = E.endurance_study(S)
    assert e.vehicle().ep.power_limit() == pytest.approx(S.vehicle().ep.power_limit(endurance=True))
    assert "pt:strategy.power_limit" not in S.overrides


def test_endurance_lap_is_solved_with_regen():
    """A full pack takes no regen. The solved lap stands for the whole run, so it needs the mid-run limits."""
    S = fsae_ev.study_ev(*fsae_ev.load_car()[:3])
    w = np.linspace(40, 120, 9)
    assert np.allclose(PowertrainSym.from_vehicle(S.vehicle()).T_min(w), 0.0, atol=1e-6)
    mid = E.endurance_study(S).vehicle()
    assert (PowertrainSym.from_vehicle(mid).T_min(w) < -100).all()
    assert S.vehicle().evc.accumulator.start_soc == pytest.approx(0.98)      # the event still starts full


def test_a_lap_solved_with_the_wrong_regen_is_flagged(ev, monkeypatch):
    lim = ev.ep.power_limit(endurance=True)
    pt, lap = fake_lap(ev, share=0.5, p_limit=lim)                           # full pack: no regen in its limits
    ocp = fake_ocp(monkeypatch, pt, 2000.0, 0.0)
    price = {"w": np.full(10, 14.0 / pt.r), "drive": np.zeros(10), "coast": np.full(10, 1e-3)}
    monkeypatch.setattr("fsae_vd.ocp.torque_price", lambda o, r: price)
    r = E.march(ocp, lap, ev)
    assert any("regen" in n and "not reliable" in n for n in r.notes)
