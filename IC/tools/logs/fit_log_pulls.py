"""Engine torque on track, drag and driveline inertia from every full-throttle second already logged.

The other fits (fsae_pt.identify.wot_points, tools/logs/fit_track_torque_shape.py) take the acceleration from the 10 Hz GPS
speed smoothed over 0.9 s, so a pull shorter than about a second is lost - and below 10 000 rpm nearly all are. Here
the acceleration is the slope of the 100 Hz engine speed inside one gear (road speed = rpm x gearing x (1 - tire slip)),
which gives samples from pulls of 0.4 s. It also opens the endurance logs: their GPS is missing 80 % of the time, but
the ECU channels are complete and the lateral accelerometer covers about 40 s of their full throttle. The accelerometer
only says whether the car goes straight: its fore/aft axis reads about 20 % more than the GPS speed gained whenever the
engine pulls (1-3 s windows of the acceleration runs), so it is not used as an acceleration. Third gear and up only:
in first and second the tires, not the engine, limit the car at full throttle.

One force balance per sample, solved for everything together (the same rpm in different gears is a different road
speed, which is what separates torque from drag):

    (m + I_wheels/r^2 + J_e (i_g/r)^2) a = shape(rpm) T_dyno(rpm) i_g eta / r - 0.5 rho CdA v^2 - Crr N - c_y (m ay)^2

unknown: the torque ratio per 1000 rpm band, CdA, J_e (crank, clutch and primary drive), the cornering-drag
coefficient c_y and one torque factor of the endurance runs (hot, other tune). CdA, J_e and c_y have priors (the
model's values with a stated spread): where the logs say nothing, they stay. Robust; the spread is a bootstrap over
whole pulls.

    python tools/logs/fit_log_pulls.py                # fit and print
    python tools/logs/fit_log_pulls.py --write        # store the torque shape in configs/ct17_powertrain.yaml

Status (2026-12-26): the high-rpm factor is solid (0.88 to 0.95 at 11 000 to 12 000 rpm with every filter), the bands below
9000 rpm are not (0.70 to 0.91, depending on the filter). Do not ``--write`` them; the test day of PLS-sim/docs/third_gear_pulls.md
measures them.
"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools" / "logs"))

G0 = 9.80665
FS = 100.0
BANDS = np.arange(6000.0, 12001.0, 1000.0)


def raw(path):
    """Native-rate channels of a log: name -> (t, x)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from libxrk import aim_xrk
        log = aim_xrk(str(path))
    out = {}
    for k, tb in log.channels.items():
        c = [c for c in tb.column_names if c != "timecodes"][0]
        t = np.asarray(tb.column("timecodes").to_numpy(), float) / 1000
        x = np.asarray(tb.column(c).to_numpy(zero_copy_only=False), float)
        ok = np.isfinite(t) & np.isfinite(x)
        t, i = np.unique(t[ok], return_index=True)
        out[k] = (t, x[ok][i])
    return out


def on_grid(ch, T, gap):
    """Channel on the time base T, NaN where the nearest real sample is more than ``gap`` s away (logger dropouts)."""
    t, x = ch
    j = np.clip(np.searchsorted(t, T), 1, t.size - 1)
    y = np.interp(T, t, x)
    y[np.maximum(T - t[j - 1], t[j] - T) > gap] = np.nan
    return y


def slope(y, half):
    """Centered least-squares slope over +-half samples (NaN if any is missing)."""
    k = np.arange(-half, half + 1) * FS / FS
    w = k / np.sum(k ** 2) * FS
    return np.convolve(y, w[::-1], "same")


def pulls(path, veh, ptc, tps_min=97.0, half=12, ay_max=0.4, gear_min=3, slip_c=25.0):
    """Full-throttle samples of one log, 25 per second, each with the number of the pull it belongs to."""
    ch = raw(path)
    dt = veh.dt
    T = np.arange(ch["S8_RPM"][0][0], ch["S8_RPM"][0][-1], 1 / FS)
    rpm = on_grid(ch["S8_RPM"], T, 0.06)
    tps = on_grid(ch["S8_tps1"], T, 0.10)
    tg, xg = ch["S8_gear"]
    gear = xg[np.clip(np.searchsorted(tg, T, side="right") - 1, 0, len(xg) - 1)] - ptc.gearbox.gear_channel_offset
    gear[np.isnan(on_grid(ch["S8_gear"], T, 0.40))] = np.nan
    # lateral axis of the logger (mounted turned 90 deg, identify._orient_imu), 0.15 s behind the ECU channels
    ay_i = on_grid(ch["InlineAcc"], T + 0.15, 0.06)
    box = np.ones(2 * half + 1) / (2 * half + 1)
    g = np.nan_to_num(gear, nan=0).astype(int).clip(1, dt.n_gears)
    v = rpm / np.array([dt.rpm(1.0, k) for k in range(1, dt.n_gears + 1)])[g - 1]
    # driven-tire slip at full throttle (model force, slip stiffness per load as in the driveline config)
    F1, _ = dt.transmit(veh.engine.torque_wot(np.nan_to_num(rpm, nan=8000.0)), np.nan_to_num(rpm, nan=8000.0), g)
    Fz = veh.m * G0 * 0.52 + 0.5 * veh.cfg.aero.rho * np.nan_to_num(v) ** 2 * veh.clar + F1 / dt.r * 0.19
    v = v * (1.0 - F1 / dt.r / (slip_c * Fz))
    a = slope(v, half)
    ay_s = np.convolve(ay_i, box, "same") * G0
    vg = on_grid(ch["GPS Speed"], T + 0.05, 0.12)
    on = (tps > tps_min) & (gear >= gear_min) & (rpm > 5000) & (rpm < ptc.engine.rev_limit - 150)
    for k in ("S8_gearCutState", "S8_revLimitActiv"):
        if k in ch:
            tt, x = ch[k]
            h = x[np.clip(np.searchsorted(tt, T, side="right") - 1, 0, len(x) - 1)]
            on &= (h <= 1) if k == "S8_gearCutState" else (h < 0.5)
    out, n = [], 0
    edge = np.flatnonzero(np.diff(np.r_[0, (on & np.r_[True, np.diff(g) == 0]).astype(int), 0]))
    settle = int(0.10 * FS)                                         # throttle just opened / clutch just closed
    for i, j in zip(edge[::2], edge[1::2]):
        k = np.arange(i + settle + half, j - half - 3, 4)
        if k.size < 2:
            continue
        n += 1
        out.append(pd.DataFrame({"log": Path(path).stem, "pull": n, "t": T[k], "rpm": rpm[k], "gear": g[k], "v": v[k],
                                 "a": a[k], "ay": ay_s[k], "v_gps": vg[k]}))
    if not out:
        return pd.DataFrame()
    d = pd.concat(out, ignore_index=True)
    d["n_all"] = len(d)
    ok = (np.abs(d["ay"]) < ay_max * G0) & np.isfinite(d["a"])
    ok &= ~(np.abs(d["v"] / d["v_gps"] - 1) > 0.06)                 # where there is GPS it must agree: else the tires spin
    return d[ok].reset_index(drop=True)


def design(d, veh, ptc, bands=BANDS):
    """Pieces of the force balance that do not depend on the unknowns."""
    dt, v, rpm = veh.dt, d["v"].to_numpy(), d["rpm"].to_numpy()
    g = d["gear"].to_numpy(int)
    i_g = np.array([dt.rpm(1.0, k) for k in range(1, dt.n_gears + 1)])[g - 1] * 2 * np.pi / 60          # rad/s per m/s
    T = veh.engine.torque_wot(rpm) / np.maximum(veh.engine.scale(rpm), 1e-9)                             # dyno engine
    z = np.zeros_like(v)
    F0, _ = dt.transmit(z, rpm, g)
    F1, _ = dt.transmit(z + 1.0, rpm, g)
    elec = veh.elec.drag_torque(rpm)
    W = np.array([np.interp(rpm, bands, np.eye(len(bands))[k]) for k in range(len(bands))]).T
    meq = np.array([dt.equivalent_mass(k, veh.m) for k in g])
    return dict(v=v, a=d["a"].to_numpy(), ay=d["ay"].to_numpy(), i_g=i_g, F1=(F1 - F0) / dt.r, F0=F0 / dt.r, T=T,
                elec=elec, W=W, meq=meq, end=d["log"].str.contains("Endurance").to_numpy())


def fit(D, veh, w, pri, sd):
    """Weighted robust fit. x = [torque ratios per band, CdA, J_e, c_y, endurance factor, Crr]."""
    from scipy.optimize import least_squares
    nb = D["W"].shape[1]
    q = 0.5 * veh.cfg.aero.rho * D["v"] ** 2
    N = veh.m * G0 + (veh.claf + veh.clar) * q

    def res(x):
        r = D["W"] @ x[:nb] * np.where(D["end"], x[nb + 3], 1.0)
        F = (r * D["T"] - D["elec"]) * D["F1"] + D["F0"]
        m = D["meq"] + (x[nb + 1] - pri[nb + 1]) * D["i_g"] ** 2
        return (F - q * x[nb] - N * x[nb + 4] - x[nb + 2] * (veh.m * D["ay"]) ** 2 - m * D["a"]) / m

    # 25 samples a second of a 0.25 s slope: about 5 independent ones a second
    k = np.sqrt(w / 5.0) / 0.5

    def f(x):
        rr = res(x)
        lo = np.sqrt(2 * (np.sqrt(1 + (rr / 0.8) ** 2) - 1)) * 0.8 * np.sign(rr)            # pseudo-Huber
        return np.r_[lo * k, (x - pri) / sd, 0.35 * np.diff(x[:nb], 2) / 0.05]

    r = least_squares(f, pri, x_scale=np.maximum(np.abs(pri), 1e-6))
    return r.x, res(r.x)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--boot", type=int, default=60)
    ap.add_argument("--exclude", nargs="*", default=[], help="logs to leave out (part of the name)")
    ap.add_argument("--ay-max", type=float, default=0.4)
    ap.add_argument("--gear-min", type=int, default=3)
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args(argv)
    from fit_track_torque_shape import build, write_shape
    _, ptc, model = build()
    veh = model.veh
    d = pd.concat([pulls(p, veh, ptc, ay_max=a.ay_max, gear_min=a.gear_min) for p in sorted((ROOT / "data/logs").glob("2026*.xrk"))
                   if not any(e in p.name for e in a.exclude)], ignore_index=True)
    d["pid"] = d["log"] + "#" + d["pull"].astype(str)
    print(f"mass {veh.m:.1f} kg, rolling radius {veh.dt.r:.4f} m, torque_scale {ptc.engine.torque_scale:.3f}")
    print(d.groupby("log").agg(n=("rpm", "size"), of=("n_all", "first"), pulls=("pull", "nunique"),
                               gps_ratio=("v_gps", lambda x: np.nanmedian(d.loc[x.index, "v"] / x))).round(3).to_string())
    cnt = pd.crosstab(pd.cut(d["rpm"], np.r_[BANDS - 500, 13000]).astype(str), d["gear"])
    print("samples by rpm band and gear\n" + cnt.to_string())
    D = design(d, veh, ptc)
    J = float(ptc.engine.crank_inertia + getattr(ptc.clutch, "inertia", 0.0))
    crr = float(veh.resist(1e-3) / (veh.m * G0))
    nb = len(BANDS)
    pri = np.r_[np.full(nb, ptc.engine.torque_scale), float(veh.cda), J, 0.0, 0.973, crr]
    sd = np.r_[np.full(nb, 0.3), 0.20, 0.006, 2e-5, 0.05, 0.004]
    x, r = fit(D, veh, np.ones(len(d)), pri, sd)
    ids, rng = d["pid"].to_numpy(), np.random.default_rng(1)
    u, inv = np.unique(ids, return_inverse=True)
    B = np.array([fit(D, veh, np.bincount(rng.integers(0, u.size, u.size), minlength=u.size)[inv].astype(float), pri, sd)[0]
                  for _ in range(a.boot)])
    s = B.std(axis=0) if a.boot else np.zeros_like(x)
    names = [f"T ratio {b:.0f} rpm" for b in BANDS] + ["CdA [m^2]", "J_e [kg m^2]", "c_y [1/N]", "endurance factor", "Crr"]
    print(pd.DataFrame({"prior": pri, "fit": x, "+-": s}, index=names).to_string(float_format=lambda q: f"{q:.5g}"))
    d["res"] = r
    print(f"rms residual {np.sqrt(np.mean(r ** 2)):.2f} m/s^2, median {np.median(r):+.3f}")
    print("median residual by gear", d.groupby("gear")["res"].median().round(2).to_dict(), " by log",
          {k[9:]: round(v, 2) for k, v in d.groupby("log")["res"].median().items()})
    if a.write:
        write_shape(x[:nb] / float(ptc.engine.torque_scale), "logged pulls, tools/logs/fit_log_pulls.py")
    return x, s, d


if __name__ == "__main__":
    main()
