"""FSAE EV accumulator pipeline: numerics, data cleaning, estimation accuracy against known
truth, thermal estimate, state of power, compliance, live == post-run, outputs."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import fsae_ev_bms as ev  # noqa: E402
from fsae_ev_bms.cell import rc_weights, simulate  # noqa: E402

CFG = ROOT / "configs/ev_accumulator.yaml"


def _pack(ns=12, npar=4, **sets):
    cfg = ev.load_battery_config(CFG)
    cfg.pack.series, cfg.pack.parallel, cfg.pack.segments = ns, npar, max(1, ns // 6)
    cfg.sensors.current_noise = 0.5
    cfg.sensors.current_bias_std = 0.5
    cfg.limits.max_power = 80e3 * ns / 140
    for k, v in sets.items():
        cfg.set(k.replace("__", "."), v)
    return cfg


# --------------------------------------------------------------------------- numerics
def test_units_and_config():
    from fsae_ev_bms.units import parse_quantity as q
    assert q("14 mOhm") == pytest.approx(0.014) and q("80 kW") == 80e3 and q("6 MJ") == 6e6
    assert q("4.2 Ah") == pytest.approx(4.2 * 3600) and q("500 ms") == pytest.approx(0.5) and q("60 degC") == 60
    cfg = ev.load_battery_config(CFG)
    assert cfg.params().q[0] == pytest.approx(4 * 4.2 * 3600)
    assert ev.validate_config(cfg) == []


def test_config_validation_flags_rule_problems():
    cfg = ev.load_battery_config(CFG)
    cfg.pack.segments = 5                                      # 28s4p P42A per segment > 6 MJ
    msgs = " ".join(m for _, m in ev.validate_config(cfg))
    assert "segment energy" in msgs
    cfg.pack.series = 150                                      # 150 * 4.2 V = 630 V > 600 V
    assert any("pack voltage" in m for _, m in ev.validate_config(cfg))


def test_rc_step_exact_for_ramp():
    tau, R, k, T = 7.0, 0.004, 3.0, 2.5
    a, w0, w1 = rc_weights(T, tau)
    assert abs(R * w1 * k * T - (k * R / tau) * (tau * T - tau ** 2 * (1 - np.exp(-T / tau)))) < 1e-12


def test_thermal_discretisation_matches_fine_euler():
    cfg = _pack(ns=3)
    from fsae_ev_bms.thermal import _matrices
    Phi, Gam, _, _ = _matrices(cfg, 3, 1.0)
    PhiF, GamF, _, _ = _matrices(cfg, 3, 0.001)
    x = np.r_[30.0, 31, 32, 29, 29.5, 30, 25]
    q = np.array([5.0, 0.0, 2.0])
    y = x.copy()
    for _ in range(1000):
        y = PhiF @ y + GamF @ q
    assert np.allclose(Phi @ x + Gam @ q, y, atol=1e-9)
    # steady state: core - can = q * R_cs / Np, can - air = q * R_sa / Np (neighbours aside)
    z = x.copy()
    for _ in range(20000):
        z = Phi @ z + Gam @ np.full(3, 4.0)
    assert z[0] - z[3] == pytest.approx(4.0 * cfg.thermal.r_core_surface / 4, rel=1e-3)


# --------------------------------------------------------------------------- cleaning
# --------------------------------------------------------------------------- accuracy vs truth
# --------------------------------------------------------------------------- state of power
def test_state_of_power_is_achievable_and_tight():
    """Holding the predicted limit current for the horizon in the TRUE model lands on v_min."""
    cfg = _pack(ns=4)
    cfg.limits.i_dis_peak = 500.0                                # make voltage the binding limit
    p = cfg.params()
    soc, T, hz = np.array([0.3, 0.5, 0.8, 0.95]), np.full(4, 30.0), 10.0
    r = ev.sop.state_of_power(cfg, soc, np.zeros(4), np.zeros(4), np.zeros(4), np.full(4, -1.0), np.ones(4), T, hz)
    I = float(r["i_dis"][0])
    j = int(r["limit_cell_dis"][0])
    tt = np.linspace(0, hz, 1001)
    sim = simulate(p, tt, np.full(len(tt), I), temp=30.0, soc0=soc, h0=-1.0, substeps=4)
    v_end = sim["v"][-1, j]
    assert abs(v_end - (p.v_min + cfg.sop.voltage_margin)) < 0.005
    assert np.all(sim["v"][-1] >= p.v_min + cfg.sop.voltage_margin - 0.005)
    assert r["reason_dis"][0] == "voltage" and j == 0           # the emptiest cell limits


def test_sop_respects_temperature_and_current_limits():
    cfg = _pack(ns=2)
    hot = ev.sop.state_of_power(cfg, np.full(2, 0.8), np.zeros(2), np.zeros(2), np.zeros(2), np.zeros(2),
                                np.ones(2), np.array([55.0, 30.0]), 2.0)
    assert hot["i_dis"][0] <= cfg.limits.i_dis_peak * cfg.pack.parallel * 0.5 + 1e-6
    assert hot["reason_dis"][0] == "temperature" and hot["limit_cell_dis"][0] == 0
    cold = ev.sop.state_of_power(cfg, np.full(2, 0.5), np.zeros(2), np.zeros(2), np.zeros(2), np.zeros(2),
                                 np.ones(2), np.full(2, -5.0), 2.0)
    assert cold["i_chg"][0] == 0.0                               # no regen below the charge temperature


# --------------------------------------------------------------------------- compliance / outputs
def test_power_limit_detection():
    t = np.arange(0, 10, 0.01)
    p = np.full(len(t), 70e3)
    p[(t >= 2) & (t < 2.05)] = 90e3                              # 50 ms spike: allowed
    p[(t >= 5) & (t < 5.15)] = 90e3                              # 150 ms: continuous violation
    ev_, ev_avg, p_avg = ev.rules.power_violations(t, p, 80e3, 0.1, 0.5)
    assert len(ev_) == 1 and ev_[0]["t0"] == pytest.approx(5.0)
    assert len(ev_avg) == 0                                       # 500 ms average peaks at 76 kW
    assert np.nanmax(p_avg) == pytest.approx(70e3 + 20e3 * 0.15 / 0.5, rel=0.01)
    p[(t >= 7) & (t < 7.4)] = 90e3                               # 400 ms: average 86 kW
    assert len(ev.rules.power_violations(t, p, 80e3, 0.1, 0.5)[1]) == 1


# --------------------------------------------------------------------------- live
def test_can_decoding():
    spec = [{"id": 0x100, "start": 0, "length": 16, "scale": 0.1, "signed": True, "kind": "current"},
            {"id": 0x200, "start": 0, "length": 16, "scale": 1e-4, "kind": "cell_voltage", "count": 3, "mux_byte": 7}]
    src = ev.live.CANSource.__new__(ev.live.CANSource)
    src.by_id = {0x100: [spec[0]], 0x200: [spec[1]]}
    assert list(src.decode(0x100, (-1234).to_bytes(2, "little", signed=True) + bytes(6), 1.0)) == \
        [(1.0, "current", 0, pytest.approx(-123.4))]
    data = b"".join(int(round(v * 1e4)).to_bytes(2, "little") for v in (3.7, 3.71, 3.72)) + bytes([0, 2])
    assert [e[2] for e in src.decode(0x200, data, 2.0)] == [6, 7, 8]


def test_csv_round_trip(tmp_path):
    """A plain CSV export with typical EV channel names loads through the default regexes."""
    cfg = _pack(ns=3)
    import pandas as pd
    t = np.arange(0, 5, 0.01)
    df = pd.DataFrame({"Time": t, "IVT_I": 50 + 0 * t, "IVT_U1": 11.4 + 0 * t,
                       **{f"Cell_V_{k}": 3.8 + 0 * t for k in (1, 2, 3)}, "Temp_1": 30 + 0 * t})
    df.to_csv(tmp_path / "log.csv", index=False)
    d = ev.load_battery_log(tmp_path / "log.csv", cfg)
    assert d.v_cells.shape == (len(t), 3) and d.i[0] == 50 and d.temp_sensors.shape[1] == 1
