"""Checks of the EV lap simulation (physics consistency, not the car: the inputs are placeholders).

    cd ev && python -m pytest tests/ -q
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fsae_ev as ev  # noqa: E402


@pytest.fixture(scope="module")
def car():
    cfg, evc, bcfg, status = ev.load_car()
    veh = ev.EVVehicle(cfg, evc, bcfg)
    return cfg, evc, bcfg, status, veh, veh.traction_ggv(n_v=14, n_ay=9)


def test_overlay_and_status(car):
    cfg, evc, bcfg, status, veh, _ = car
    assert cfg.powertrain.kind == "EV"
    assert cfg.geometry.wheelbase == pytest.approx(61 * 0.0254)          # inherited from the IC car
    assert set(status["status"]) <= {"PLACEHOLDER", "MISSING", "confirmed", "setting", "ASSUMED (see that file)"}
    c = ev.status_counts(status)
    assert c["placeholder"] + c["confirmed"] > 20


def test_confirmed_must_exist(tmp_path):
    f = tmp_path / "pt.yaml"
    f.write_text("confirmed: [motor.nope]\nmotor: {peak_torque: 200}\n")
    with pytest.raises(KeyError):
        ev.load_ev_config(f)


def test_tables_respect_limits(car):
    *_, veh, _ = car
    T, ep = veh.tables0, veh.ep
    assert T.P_acc.max() <= ep.power_limit() * 1.001
    assert T.T.max() <= ep.evc.motor.peak_torque * 1.001
    i, _ = ep.pack.current(T.P_acc, float(ep.pack.voc(T.state.soc, T.state.temp)), ep.pack.r_sag(T.state.temp))
    assert i.max() <= min(ep.pack.discharge_current_limit(T.state.temp), ep.evc.inverter.max_dc_current) * 1.001
    low = veh.tables(ev.PackState(0.15, 25.0))
    assert np.all(low.F <= T.F + 1e-6)                                   # less force at low SOC


def test_power_limit_strategy(car):
    cfg, evc, bcfg, _, _, tg = car
    e = evc.copy()
    e.set("strategy.power_limit", "40 kW")
    veh = ev.EVVehicle(cfg, e, bcfg)
    r = ev.accel_run(veh, tg)
    assert r.pt["P_acc_kW"].max() <= 40.5
    assert r.summary["fsae_time_s"] > ev.accel_run(car[4], tg).summary["fsae_time_s"]


def test_lap_energy_balance(car):
    cfg, *_, veh, tg = car
    tr = ev.make_tracks(cfg)["endurance"]
    st = ev.PackState(0.8, 30.0, motor_temp=50.0)
    lr = ev.solve_ev(tr, veh, tg, veh.tables(st), flying=True, state=st)
    p, dt = lr.pt, np.diff(lr.t, append=lr.t[-1])
    assert p["P_regen_kW"].max() > 1.0                                    # regen active below max_soc
    assert -p["I_pack"].min() <= veh.ep.pack.charge_current_limit(0.8, 30.0) * 1.02
    # energy taken from the cells = where it went (flying lap: no net kinetic energy change)
    cells = float(np.sum((p["V_pack"] * p["I_pack"] + p["loss_pack_W"]) * dt)) / 3.6e6
    assert ev.energy_breakdown(lr).sum() == pytest.approx(cells, rel=0.03)
    # charge balance
    dq = float(np.sum(p["I_pack"] * dt))
    assert (0.8 - lr.end_state.soc) * veh.ep.pack.q == pytest.approx(dq, rel=0.01)
    assert set(np.unique(lr.limit)) <= set(ev.LIMITS)


def test_endurance_runs_out_or_finishes(car):
    cfg, *_, veh, tg = car
    tr = ev.make_tracks(cfg)["endurance"]
    df, laps = ev.endurance(veh, tg, tr, 4 * tr.length)
    assert len(df) == 4 and df.attrs["finished"]
    assert np.all(np.diff(df["soc_end"]) < 0)
    assert df["cell_temp_end_C"].iloc[-1] > veh.evc.accumulator.start_temp


def test_ev_on_the_multibody_model():
    """fsae_ev.study_ev: the EV solved by the multibody optimizer, with its motor's force limit, no quasi-steady lap."""
    pytest.importorskip("casadi")
    from fsae_vd.mb_events import run_events_mb
    from fsae_vd.mb_study import MBSettings
    cfg, evc, bcfg, _ = ev.load_car()
    S = ev.study_ev(cfg, evc, bcfg)
    r = run_events_mb(S, events=("acceleration",), settings=MBSettings(model="axle", ds=1.0))
    lap = r.laps["acceleration"]
    assert 0.8 < lap.time / S.qss("acceleration").time < 1.1        # the archived solver's EV lap, as a check
    assert lap.grade in "AB" and lap.qss is None and r.points["acceleration"] > 4.5
    T = S.vehicle().tables0
    F, v = lap.df["F_drive"].to_numpy(), lap.df["speed"].to_numpy()
    assert np.all(F <= 1.02 * np.interp(v, T.v, T.F).max()) and F.max() > 500.0
