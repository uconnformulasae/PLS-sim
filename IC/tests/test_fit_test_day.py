"""tools/logs/fit_test_day.py gets back the drag, grade and torque shape a simulated test day was driven with."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("casadi")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "logs"))
G0 = 9.80665


def test_test_day_fit_recovers_drag_grade_and_torque_shape():
    import fit_test_day as T
    import fsae_pt as fp
    import fsae_vd as vd
    pt = fp.load_pt_config(ROOT / "configs/ct17_powertrain.yaml")
    veh = fp.PTVehicle(vd.load_config(ROOT / "configs/ct17_baseline.yaml"), pt)
    dt, m = veh.dt, veh.m + 6.0                       # weighed 6 kg heavier than the config
    CdA, Crr, grade, fs = 1.05, 0.026, 0.004, 50.0
    true = np.interp(T.BANDS, [6000, 9000, 12000], [0.90, 1.05, 1.0])
    rng = np.random.default_rng(1)

    def run(v0, sign, pull):
        t, v, out = 0.0, v0, []
        while (dt.rpm(v, 3) < 12900 if pull else v > 6.0) and t < 60:
            q = 0.5 * veh.cfg.aero.rho * v ** 2
            R = q * CdA + (m * G0 + (veh.claf + veh.clar) * q) * Crr + sign * m * G0 * grade
            rpm = float(dt.rpm(v, 3))
            if pull:
                Tc = float(veh.engine.torque_wot(np.array([rpm]))[0] / float(veh.engine.scale(rpm))
                           * pt.engine.torque_scale * np.interp(rpm, T.BANDS, true))
                lo, _ = dt.transmit(np.zeros(1), np.array([rpm]), np.array([3]))
                hi, _ = dt.transmit(np.ones(1), np.array([rpm]), np.array([3]))
                Tw = lo + (hi - lo) * (Tc - veh.elec.drag_torque(np.array([rpm])))
                a = (float(Tw[0]) / dt.r - R) / dt.equivalent_mass(3, m)
            else:
                a = -R / dt.equivalent_mass(1, m, clutch_slipping=True)
            out.append((t, v, a + rng.normal(0, 0.15), rpm if pull else 3000.0, 100.0 if pull else 0.0))
            v, t = v + a / fs, t + 1 / fs
        d = pd.DataFrame(out, columns=["t", "v_s", "a", "rpm", "tps"])
        s = np.cumsum(d["v_s"]) / fs * sign
        return d.assign(gear_raw=3 + int(pt.gearbox.gear_channel_offset), gear_cut=0, ay_imu=0.0, ax_imu=d["a"] / G0,
                        lat=42.0 + s / 111000.0, lon=-84.0)

    v6 = 4900 / float(dt.rpm(1.0, 3))
    coast = [T.window(d, 0, d["t"].iloc[-1]) for d in (run(25.0, 1, False), run(25.0, -1, False))]
    pulls = [T.window(d, 0, d["t"].iloc[-1]) for d in (run(v6, s, True) for s in (1, -1, 1, -1))]
    signs = T.directions(coast + pulls)
    assert signs == [1.0, -1.0, 1.0, -1.0, 1.0, -1.0]
    road = T.fit_coastdown(coast, signs[:2], veh, m)
    assert road["CdA"] == pytest.approx(CdA, abs=0.05)
    assert road["Crr"] == pytest.approx(Crr, abs=0.0015)
    assert road["grade"] == pytest.approx(grade, abs=0.0007)
    shape = T.band_shape(T.pull_torque(pulls, signs[2:], veh, pt, m, road), pt.engine.torque_scale)
    ok = shape["fitted"].to_numpy()
    assert ok.sum() >= 6
    assert np.allclose(shape["shape"][ok], true[ok], atol=0.03), shape
