"""Battery-estimator checks: exact discretization identities, CAN decoding, configs and the CT17 logs."""
from pathlib import Path

import numpy as np
import pytest

import fsae_batt as fb
from fsae_batt.cell import rc_weights, simulate

LOG = Path("data/logs/2026_MIS_Endurance_Finn_2567.xrk")


def _pack(ns=6, npar=4, chem="nmc", **sets):
    cfg = fb.BatteryConfig(name="test")
    cfg.pack.series, cfg.pack.parallel = ns, npar
    cfg.cell.chemistry = chem
    cfg.sensors.current_noise = 0.5
    for k, v in sets.items():
        cfg.set(k.replace("__", "."), v)
    return cfg


# --------------------------------------------------------------------------- model
def test_ocv_table_inverse_and_slope():
    p = _pack(chem="lfp").params()
    s = np.linspace(0.01, 0.99, 50)
    assert np.allclose(p.ocv.inverse(p.ocv(s)), s, atol=1e-6)
    h = 1e-5
    num = (p.ocv(s + h) - p.ocv(s - h)) / (2 * h)
    assert np.allclose(p.ocv.slope(s), num, rtol=2e-2, atol=1e-3)


def test_rc_foh_is_exact_for_a_current_ramp():
    # dv/dt = -v/tau + i/C with i(t) = k t has the closed form below; one FOH step must hit it
    tau, R, k, T = 7.0, 0.004, 3.0, 2.5
    C = tau / R
    a, w0, w1 = rc_weights(T, tau)
    v_foh = R * (w0 * 0.0 + w1 * k * T)
    v_exact = (k / C) * (tau * T - tau ** 2 * (1 - np.exp(-T / tau)))
    assert abs(v_foh - v_exact) < 1e-12
    a, w0, w1 = rc_weights(1e-9, tau)                     # tiny dt stays finite
    assert np.isfinite([a, w0, w1]).all()


def test_coulomb_counting_is_exact():
    cfg = _pack(ns=1, npar=1)
    p = cfg.params()
    t = np.linspace(0, 100, 1001)
    i = 10 + 5 * np.sin(t)                                  # A, smooth
    out = simulate(p, t, i, soc0=0.8, substeps=1)
    q_exact = 10 * 100 + 5 * (1 - np.cos(100))
    assert abs((0.8 - out["soc"][-1, 0]) * p.q[0] - q_exact) / q_exact < 1e-4


def test_series_groups_carry_the_full_pack_current():
    # 1 s at 100 A in a 2s3p pack of 4.2 Ah cells: each group (12.6 Ah) loses 100/(12.6*3600)
    cfg = _pack(ns=2, npar=3)
    p = cfg.params()
    out = simulate(p, np.array([0.0, 1.0]), np.array([100.0, 100.0]), soc0=0.5)
    assert np.allclose(0.5 - out["soc"][-1], 100 / (3 * 4.2 * 3600), rtol=1e-9)


# --------------------------------------------------------------------------- live
def test_out_of_order_samples_are_sorted():
    cfg = _pack(ns=2)
    est = fb.PackEstimator(cfg, latency=0.1)
    est.current(0.00, 10.0)
    est.cell_voltages(0.05, [3.9, 3.9])
    est.current(0.03, 10.0)                  # arrives late
    est.current(0.10, 10.0)
    est.cell_voltages(0.15, [3.9, 3.9])
    est.current(0.20, 10.0)
    est.flush()
    assert est.ready and est.t == pytest.approx(0.20)


def test_can_decoding():
    spec = [{"id": 0x100, "start": 0, "length": 16, "scale": 0.1, "signed": True, "kind": "current"},
            {"id": 0x200, "start": 0, "length": 16, "scale": 1e-4, "kind": "cell_voltage", "count": 3, "mux_byte": 7}]
    src = fb.live.CANSource.__new__(fb.live.CANSource)
    src.by_id = {0x100: [spec[0]], 0x200: [spec[1]]}
    ev = list(src.decode(0x100, (-1234).to_bytes(2, "little", signed=True) + bytes(6), 1.0))
    assert ev == [(1.0, "current", 0, pytest.approx(-123.4))]
    data = b"".join(int(v * 1e4).to_bytes(2, "little") for v in (3.7, 3.71, 3.72)) + bytes([0, 2])
    ev = list(src.decode(0x200, data, 2.0))
    assert [e[2] for e in ev] == [6, 7, 8] and ev[1][3] == pytest.approx(3.71)


# --------------------------------------------------------------------------- identification
# --------------------------------------------------------------------------- config + real logs
def test_configs_load():
    for c in ("configs/ct17_battery.yaml", "configs/ev_accumulator_example.yaml"):
        cfg = fb.load_battery_config(c)
        p = cfg.params()
        assert p.n == cfg.pack.series and np.all(p.q > 0) and np.all(p.r0 > 0)
    ev = fb.load_battery_config("configs/ev_accumulator_example.yaml")
    assert ev.params().q[0] == pytest.approx(4 * 4.2 * 3600)


@pytest.mark.skipif(not LOG.exists(), reason="CT17 logs not present")
def test_ct17_lv_battery_from_logs():
    import fsae_pt as fp
    cfg = fb.load_battery_config("configs/ct17_battery.yaml")
    d = fb.load_battery_log(LOG, cfg, fp.load_pt_config("configs/ct17_powertrain.yaml"))
    assert d.current_source == "model" and d.mode == "pack"
    res = fb.estimate(d, cfg)
    assert np.all(np.isfinite(res.soc_pack)) and 0 <= res.soc_pack.min() and res.soc_pack.max() <= 1.05
    assert res.metrics["v_cell_min"] < 2.6                         # the cranking dip is in the log
