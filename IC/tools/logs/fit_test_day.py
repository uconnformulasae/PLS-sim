"""Drag, rolling resistance and the engine's low-rpm torque from the straight-line test day (PLS-sim/docs/third_gear_pulls.md).

1. Coast-downs (clutch in, no brake, both directions):   m_eq (-a) = 0.5 rho v^2 CdA + (m g + downforce) Crr + d m g grade
   (d = +1 / -1 for the two directions, from the GPS heading): CdA, Crr and the track's grade.
2. Third-gear pulls (full throttle from about 6000 rpm):  F = m_eq a + that resistance, back through the driveline to
   crank torque (fsae_pt.identify.wot_points), against the dyno torque: engine.track_shape per 1000 rpm band.

    python tools/logs/fit_test_day.py --coast FILE.xrk 40 58 --coast FILE.xrk 92 110 --pull FILE.xrk 140 145 --pull ...
    ... --write        # store the torque shape in configs/ct17_powertrain.yaml (CdA and Crr are printed, not stored)

Times are seconds in the log (AiM Race Studio's time axis). FILE is looked up in data/logs. ``--mass`` is the car as it
ran (driver and fuel in): weigh it, the torque scales with it.
"""
from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools" / "logs"))
from fit_track_torque_shape import BANDS, build, write_shape  # noqa: E402

G0 = 9.80665


def window(df, t0, t1, trim=0.4):
    """The log between t0 and t1 without the first and last ``trim`` s (the speed is smoothed over 0.9 s)."""
    return df[(df["t"] >= t0 + trim) & (df["t"] <= t1 - trim)]


def heading(d):
    """Unit vector (east, north) from the first to the last GPS position."""
    lat, lon = d["lat"].to_numpy(), d["lon"].to_numpy()
    h = np.array([(lon[-1] - lon[0]) * np.cos(np.radians(lat[0])), lat[-1] - lat[0]])
    return h / np.linalg.norm(h)


def directions(windows):
    """+1 for windows driven the way of the first one, -1 for the other way."""
    h0 = heading(windows[0])
    return [1.0 if heading(d) @ h0 > 0 else -1.0 for d in windows]


def fit_coastdown(windows, signs, veh, m):
    """CdA, Crr and grade from clutch-in coast-downs. Without both directions the grade cannot be told from rolling
    resistance: it is then taken as zero."""
    from scipy.optimize import least_squares
    if any((d["tps"] > 3.0).any() for d in windows):
        raise ValueError("a coast-down window has throttle in it: check its times")
    both = min(signs) < 0 < max(signs)
    m_eq = veh.dt.equivalent_mass(1, m, clutch_slipping=True) - m      # wheels, sprocket, output shaft (not the crank)
    rows = []
    for d, sg in zip(windows, signs):
        v = d["v_s"].to_numpy()
        q = 0.5 * veh.cfg.aero.rho * v ** 2
        rows.append(np.c_[q, m * G0 + (veh.claf + veh.clar) * q, np.full_like(v, sg * m * G0 if both else 0.0),
                          -(m + m_eq) * d["a"].to_numpy()])
    A = np.vstack(rows)
    r = least_squares(lambda x: A[:, :3] @ x - A[:, 3], [1.2, 0.02, 0.0], loss="soft_l1", f_scale=30.0, x_scale=[1, .01, .01])
    s2 = np.sum(r.fun ** 2) / max(len(A) - 3, 1)
    sd = np.sqrt(np.diag(np.linalg.pinv(r.jac.T @ r.jac)) * s2)
    return {"CdA": float(r.x[0]), "Crr": float(r.x[1]), "grade": float(r.x[2]), "CdA_sd": float(sd[0]),
            "Crr_sd": float(sd[1]), "both_directions": both, "n": len(A), "rms_N": float(np.sqrt(s2))}


def pull_torque(windows, signs, veh, ptc, m, road, gear=3):
    """Crank torque samples of the pulls with the measured resistance: DataFrame rpm, T_crank, ratio to the dyno curve."""
    from fsae_pt.identify import wot_points
    out = []
    for i, (d, sg) in enumerate(zip(windows, signs)):
        car = copy.copy(veh)
        car.m = m
        q = 0.5 * veh.cfg.aero.rho
        car.resist = lambda v, sg=sg: (q * v ** 2 * road["CdA"] + (m * G0 + (veh.claf + veh.clar) * q * v ** 2) * road["Crr"]
                                       + sg * m * G0 * road["grade"])
        p = wot_points({f"pull {i + 1}": d}, car, ptc, min_gear=gear)
        out.append(p[p["gear"] == gear])
    p = pd.concat(out, ignore_index=True)
    rpm = p["rpm"].to_numpy()
    dyno = veh.engine.torque_wot(rpm) / np.maximum(veh.engine.scale(rpm), 1e-9)
    return p.assign(ratio=p["T_crank"] / dyno)


def band_shape(p, torque_scale, bands=BANDS, min_n=15):
    """Per band: median torque ratio over torque_scale (the shape), the spread between pulls and the sample count.
    Bands without ``min_n`` samples from two pulls are held at the nearest measured one."""
    rows = []
    for b in bands:
        d = p[np.abs(p["rpm"] - b) < 500]
        per = d.groupby("log")["ratio"].median()
        ok = len(d) >= min_n and len(per) >= 2
        rows.append({"rpm": b, "shape": float(per.median()) / torque_scale if ok else np.nan,
                     "spread": float(per.std()) if ok else np.nan, "pulls": len(per), "n": len(d)})
    t = pd.DataFrame(rows)
    good = t["shape"].notna()
    if not good.any():
        raise ValueError("no band has enough clean third-gear samples: check the pull windows")
    t["fitted"] = good
    t["shape"] = np.interp(t["rpm"], t["rpm"][good], t["shape"][good])
    return t


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--coast", nargs=3, action="append", required=True, metavar=("FILE", "T0", "T1"))
    ap.add_argument("--pull", nargs=3, action="append", required=True, metavar=("FILE", "T0", "T1"))
    ap.add_argument("--mass", type=float, help="car + driver + fuel as it ran [kg] (default: the config's)")
    ap.add_argument("--write", action="store_true", help="store the shape in configs/ct17_powertrain.yaml")
    a = ap.parse_args(argv)
    from fsae_pt.identify import read_ecu
    _, ptc, model = build()
    veh, logs = model.veh, {}
    m = a.mass or veh.m

    def cut(items):
        for f, _, _ in items:
            if f not in logs:
                logs[f] = read_ecu(ROOT / "data" / "logs" / f)
        return [window(logs[f], float(t0), float(t1)) for f, t0, t1 in items]

    coast, pulls = cut(a.coast), cut(a.pull)
    signs = directions(coast + pulls)
    road = fit_coastdown(coast, signs[:len(coast)], veh, m)
    print(f"mass {m:.1f} kg\ncoast-down: CdA {road['CdA']:.3f} +- {road['CdA_sd']:.3f} m^2 (model {float(veh.cda):.3f}), "
          f"Crr {road['Crr']:.4f} +- {road['Crr_sd']:.4f}, grade {100 * road['grade']:+.2f} %, rms {road['rms_N']:.0f} N, "
          f"{road['n']} samples")
    if not road["both_directions"]:
        print("  one direction only: a grade or wind is still inside CdA and Crr")
    p = pull_torque(pulls, signs[len(coast):], veh, ptc, m, road)
    t = band_shape(p, float(ptc.engine.torque_scale))
    print(f"\ntorque shape (x engine.torque_scale {float(ptc.engine.torque_scale):.3f}):\n{t.round(3).to_string(index=False)}")
    if a.write:
        write_shape(t["shape"].to_numpy(), "third-gear pulls, tools/logs/fit_test_day.py")


if __name__ == "__main__":
    main()
