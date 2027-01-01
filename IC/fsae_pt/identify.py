"""Identify powertrain parameters from the AiM / Syvecs S8 logs.

* ``read_ecu``          all powertrain channels of a .xrk on one time base
* ``identify_gearing``  gear-channel offset, overall ratio per gear, implied
                        front sprocket and effective rolling radius
* ``shift_events``      upshift / downshift torque-interruption times
* ``launch_info``       launch-control rpm and clutch lock-up speed
* ``launch_runs``       the logged standing starts (speed, rpm, throttle from the launch)
* ``fit_launch``        friction of the spinning tire against sliding speed, from those
* ``wot_points``        crank torque and MAP vs rpm from full-throttle running
                        (F = m_eq a + drag + rolling, back through the driveline)
* ``fit_engine``        VE table + indicated efficiency fitted to torque AND MAP
* ``fit_thermal``       cooling parameters fitted to the logged coolant trace
* ``fuel_check``        logged vs modeled fuel use
* ``logged_lap``        speed / rpm / gear / throttle vs distance for comparison plots
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize, signal

from .config import PTConfig
from .engine import Engine

ECU_CHANNELS = {
    "GPS Speed": "v", "S8_RPM": "rpm", "S8_gear": "gear_raw", "S8_tps1": "tps", "S8_map1": "map_bar",
    "S8_lam1_01": "lambda", "S8_ect1": "ect", "S8_act1": "act", "S8_eot": "eot", "S8_eop": "eop",
    "S8_fuelConsVolHR": "fuel_used_l", "S8_FuelConsVolRA": "fuel_rate_lps", "S8_vbat": "vbat",
    "S8_gearCutState": "gear_cut", "S8_gearUpOut": "up_out", "S8_gearDownOut": "down_out",
    "S8_ignFinal1": "ign", "S8_revLimitActiv": "rev_limit",
    # the logger's own IMU axes (deg/s, g): mapped to the car's axes by _orient_imu (the logger can be mounted turned)
    "InlineAcc": "imu_inline", "LateralAcc": "imu_lateral", "YawRate": "imu_yaw", "RollRate": "imu_roll",
    "PitchRate": "imu_pitch",
    "FBrakePressCorr": "brake_f", "GPS Latitude": "lat", "GPS Longitude": "lon", "S8_fp1": "fuel_press",
    "External Voltage": "v_ext",
}
_HOLD = {"gear_raw", "gear_cut", "up_out", "down_out", "rev_limit"}       # step channels: hold, don't interpolate


def read_ecu(path, fs=50.0) -> pd.DataFrame:
    """Every powertrain channel of an AiM .xrk/.xrz on one ``fs`` time base (SI where it matters)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from libxrk import aim_xrk
        log = aim_xrk(str(path))
    raw = {}
    for name, std in ECU_CHANNELS.items():
        if name not in log.channels:
            continue
        tb = log.channels[name]
        c = [c for c in tb.column_names if c != "timecodes"][0]
        t = np.asarray(tb.column("timecodes").to_numpy(), float) / 1000
        x = np.asarray(tb.column(c).to_numpy(zero_copy_only=False), float)
        ok = np.isfinite(x) & np.isfinite(t)
        if ok.sum() > 2:
            raw[std] = (t[ok], x[ok])
    t0 = max(min(r[0][0] for r in raw.values()), 0.0)
    t1 = min(r[0][-1] for k, r in raw.items() if k in ("rpm", "v"))
    t = np.arange(t0, t1, 1 / fs)
    d = {"t": t}
    for k, (tt, x) in raw.items():
        if k in _HOLD:
            d[k] = x[np.clip(np.searchsorted(tt, t, side="right") - 1, 0, len(x) - 1)]
        else:
            d[k] = np.interp(t, tt, x)
    df = pd.DataFrame(d)
    if "v" in df:
        v = df["v"].to_numpy()
        win = int(0.9 * fs) | 1
        df["v_s"] = signal.savgol_filter(v, win, 2)
        df["a"] = signal.savgol_filter(v, win, 2, deriv=1, delta=1 / fs)
        df["s"] = np.r_[0, np.cumsum(0.5 * (df["v_s"].to_numpy()[1:] + df["v_s"].to_numpy()[:-1]) / fs)]
    if "map_bar" in df:
        df["map_Pa"] = df["map_bar"] * 1e5
    df.attrs["source"] = Path(path).name
    _orient_imu(df, fs)
    return df


def _corr(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(a[m], b[m])[0, 1]) if m.sum() > 50 and np.std(a[m]) > 0 and np.std(b[m]) > 0 else 0.0


def _gps_yaw_rate(df, fs, smooth_s=0.5):
    """Heading rate [rad/s, + left] of the GPS path (lat / lon), or None."""
    if not {"lat", "lon"} <= set(df):
        return None
    lat, lon = df["lat"].to_numpy(), df["lon"].to_numpy()
    if not (np.isfinite(lat).mean() > 0.9 and np.nanstd(lat) > 1e-6):
        return None
    lat0 = np.nanmedian(lat)
    x = np.radians(lon - np.nanmedian(lon)) * 6378137.0 * np.cos(np.radians(lat0))
    y = np.radians(lat - lat0) * 6378137.0
    win = int(smooth_s * fs) | 1
    x, y = pd.Series(x).interpolate(limit_direction="both").to_numpy(), pd.Series(y).interpolate(limit_direction="both").to_numpy()
    vx, vy = signal.savgol_filter(x, win, 2, deriv=1, delta=1 / fs), signal.savgol_filter(y, win, 2, deriv=1, delta=1 / fs)
    hdg = np.unwrap(np.arctan2(vy, vx))
    return signal.savgol_filter(hdg, win, 2, deriv=1, delta=1 / fs)


def _orient_imu(df, fs):
    """Map the logger's IMU channels to the car's axes (ISO 8855: x forward, y left, z up) with the vehicle model's
    signs, from the data itself, and drop the raw ones:
        ax_imu, ay_imu [g]                      fore/aft = the accelerometer axis that follows d(GPS speed)/dt
        yaw_rate [rad/s, + left]                sign from yaw_rate * v ~ ay
        roll_rate [rad/s, + right side down]    the gyro axis of the accelerometer's lateral axis; + with d(ay)/dt
        pitch_rate [rad/s, + nose down]         the other one; + with -d(ax)/dt (nose dives as braking builds)
    The CT-16 and CT-17 loggers are mounted turned 90 deg: their 'LateralAcc' is the car's fore/aft axis and
    'InlineAcc' its lateral axis (reversed). ``df.attrs["imu_orientation"]`` says what was found."""
    if not {"imu_inline", "imu_lateral", "v"} <= set(df):
        return
    v = df["v_s"].to_numpy() if "v_s" in df else df["v"].to_numpy()
    moving = v > 5.0
    a = np.where(moving, df["a"].to_numpy(), np.nan) / 9.80665 if "a" in df else None
    raw = {k: df[k].to_numpy() for k in ("imu_inline", "imu_lateral", "imu_yaw", "imu_roll", "imu_pitch") if k in df}
    if a is None:
        return
    r_in, r_lat = _corr(raw["imu_inline"], a), _corr(raw["imu_lateral"], a)
    turned = abs(r_lat) > abs(r_in)
    r_x = r_lat if turned else r_in
    if abs(r_x) < 0.5:
        df.attrs["imu_orientation"] = f"not identified (|r| {abs(r_in):.2f} / {abs(r_lat):.2f} vs d(speed)/dt)"
        df.drop(columns=list(raw), inplace=True)
        return
    ax = np.sign(r_x) * (raw["imu_lateral"] if turned else raw["imu_inline"])
    ay_raw = raw["imu_inline"] if turned else raw["imu_lateral"]
    note = [f"fore/aft = '{'LateralAcc' if turned else 'InlineAcc'}' (r {r_x:+.2f} vs d(speed)/dt"
            f"{', reversed' if r_x < 0 else ''})" + (" - logger mounted turned 90 deg" if turned else "")]
    df["ax_imu"] = ax
    r_gps = _gps_yaw_rate(df, fs)                              # heading rate of the GPS path, + left (counter-clockwise)
    if r_gps is not None:
        r_gps = np.where(moving, r_gps, np.nan)
        r_a = _corr(ay_raw, r_gps * v)                         # lateral accel = yaw rate x speed
        s_ay = np.sign(r_a) or 1.0
        note.append(f"lateral = '{'InlineAcc' if turned else 'LateralAcc'}' x {s_ay:+.0f} (r {abs(r_a):.2f} with GPS "
                    f"yaw rate x speed)")
    else:
        s_ay = 1.0
        note.append("lateral sign NOT checked (no GPS position)")
    df["ay_imu"] = s_ay * ay_raw
    if "imu_yaw" in raw:                                       # yaw: the same axis whichever way the logger turns
        r_y = _corr(np.where(moving, raw["imu_yaw"], np.nan), r_gps) if r_gps is not None else 0.0
        s_yaw = np.sign(r_y) or 1.0
        df["yaw_rate"] = s_yaw * np.radians(raw["imu_yaw"])
        note.append(f"yaw rate x {s_yaw:+.0f} (r {abs(r_y):.2f} with GPS yaw rate)")
    win = int(0.5 * fs) | 1
    dax = np.gradient(signal.savgol_filter(df["ax_imu"].to_numpy(), win, 2), 1 / fs)
    day = np.gradient(signal.savgol_filter(df["ay_imu"].to_numpy(), win, 2), 1 / fs)
    roll_src, pitch_src = ("imu_pitch", "imu_roll") if turned else ("imu_roll", "imu_pitch")
    for out, src, ref in (("roll_rate", roll_src, day), ("pitch_rate", pitch_src, -dax)):
        if src in raw:
            r = _corr(np.where(moving, raw[src], np.nan), np.where(moving, ref, np.nan))
            df[out] = (np.sign(r) or 1.0) * np.radians(raw[src])
            note.append(f"{out} = '{'RollRate' if src == 'imu_roll' else 'PitchRate'}' x {np.sign(r) or 1:+.0f} (r {r:+.2f})")
    df.drop(columns=list(raw), inplace=True)
    df.attrs["imu_orientation"] = "; ".join(note)


def load_logs(log_dir, pattern="*.xrk", fs=50.0):
    return {p.stem: read_ecu(p, fs) for p in sorted(Path(log_dir).glob(pattern))}


# --------------------------------------------------------------------------- ambient
def ambient_from_logs(logs: dict):
    """Barometric pressure = MAP with the engine stopped (key on); intake air temperature."""
    p, t = [], []
    for d in logs.values():
        off = d[d["rpm"] < 50]
        if len(off) > 20 and "map_Pa" in d:
            p.append(float(off["map_Pa"].median()))
        if "act" in d:
            t.append(float(d["act"].median()))
    return {"pressure_Pa": float(np.median(p)) if p else None, "intake_air_C": float(np.median(t)) if t else None}


def apply_ambient(pt: PTConfig, amb: dict):
    if amb.get("pressure_Pa"):
        pt.ambient.pressure = amb["pressure_Pa"]
    if amb.get("intake_air_C"):
        pt.ambient.temperature = amb["intake_air_C"] - pt.ambient.intake_temp_rise
    return pt


# --------------------------------------------------------------------------- gearing
def _steady(df, min_v=6.0, hold_s=0.5, fs=50.0, ay_max=0.25):
    """Free-rolling samples: one gear held, little acceleration and (with an IMU) near straight, |ay| < ay_max [g].
    In a corner the driven tires slip and scrub: the 2026 logs read 0.182-0.190 m there against 0.200 m straight."""
    g = df["gear_raw"].to_numpy()
    w = int(hold_s * fs)
    from scipy.ndimage import maximum_filter1d, minimum_filter1d
    stable = minimum_filter1d(g, 2 * w + 1) == maximum_filter1d(g, 2 * w + 1)
    straight = np.abs(df["ay_imu"]) < ay_max if "ay_imu" in df else True
    return stable & straight & (df["v_s"] > min_v) & (np.abs(df["a"]) < 1.5) & (df["rpm"] > 4000) & (df["gear_cut"] <= 1)


def speed_checked_logs(logs: dict) -> dict:
    """The logs whose GPS speed the car's own accelerometer confirms (``_orient_imu`` found the fore/aft axis:
    d(GPS speed)/dt follows it, |r| >= 0.5). A log without that can carry a speed trace that is late or has gaps
    against the ECU channels (the 2026 endurance logs: 10 m/s^2 in 5th gear), which reads as a small rolling radius
    and a scattered engine torque. All logs when none passes."""
    good = {k: d for k, d in logs.items() if "ax_imu" in d}
    return good or logs


def identify_gearing(logs: dict, pt: PTConfig, tire_radius: float):
    """Gear-channel offset, overall ratio per gear, implied front sprocket and rolling radius.

    For every steady sample rpm / v = overall_ratio * 60 / (2 pi r_eff). The ratio steps between
    neighboring logged gears don't depend on r_eff or the sprockets, so they identify which
    real gear each logged number is (offset). The overall ratios then give the final drive
    * (r / r_eff); with the rear sprocket known the front sprocket is the nearest integer.
    Only logs with a confirmed speed (``speed_checked_logs``), and only near-steady, near-straight samples
    (``_steady``): under power, braking or cornering the driven tires slip and rpm / v is not the rolling radius."""
    rows = []
    for name, df in speed_checked_logs(logs).items():
        m = _steady(df)
        for g in np.unique(df["gear_raw"][m]):
            sel = m & (df["gear_raw"] == g)
            if sel.sum() > 30:
                rows.append({"log": name, "gear_raw": int(g), "n": int(sel.sum()),
                             "k": float(np.median(df["rpm"][sel] / df["v_s"][sel]))})
    tab = pd.DataFrame(rows)
    per = tab.groupby("gear_raw").apply(lambda x: np.average(x["k"], weights=x["n"]), include_groups=False)
    per_n = tab.groupby("gear_raw")["n"].sum()
    g = np.asarray(pt.gearbox.gear_ratios, float)
    raw = per.index.to_numpy()
    best = None
    for off in range(0, 4):
        real = raw - off
        ok = (real >= 1) & (real <= g.size)
        if ok.sum() < 2:
            continue
        # fit a single constant c: k = c * gear_ratio  (c = primary*FD*60/(2 pi r_eff))
        kk, gg, ww = per.to_numpy()[ok], g[real[ok] - 1], per_n.to_numpy()[ok]
        c = np.sum(ww * kk * gg) / np.sum(ww * gg * gg)
        err = np.sqrt(np.average((kk / (c * gg) - 1) ** 2, weights=ww))
        if best is None or err < best[1]:
            best = (off, err, c)
    off, err, c = best
    r_eff = tire_radius * pt.wheels.rolling_radius_factor
    fd_r = c * 2 * np.pi * r_eff / 60 / pt.gearbox.primary_ratio     # final drive at the configured r_eff
    rear = pt.final_drive.rear_sprocket
    front = rear / fd_r
    z1 = int(round(front))
    fd = rear / z1
    r_from = fd * pt.gearbox.primary_ratio * 60 / (2 * np.pi * c)
    table = pd.DataFrame({"gear_raw": raw, "real_gear": raw - off, "rpm_per_mps": per.to_numpy(), "samples": per_n.to_numpy()})
    table["overall_ratio_at_r_eff"] = table["rpm_per_mps"] * 2 * np.pi * r_eff / 60
    # every sprocket pair that reproduces the logged ratio, with the rolling radius it implies.
    # Only final_drive / r_eff is observable from rpm and speed, so the pair is chosen by the most
    # physical rolling radius (Hoosier 16 in: loaded/effective radius ~96-98 % of unloaded).
    cand = []
    for zr in sorted(set(pt.final_drive.rear_sprocket_options) | {rear}):
        for zf in range(9, 15):
            r_i = (zr / zf) * pt.gearbox.primary_ratio * 60 / (2 * np.pi * c)
            cand.append({"front": zf, "rear": zr, "final_drive": zr / zf, "rolling_radius_m": r_i,
                         "radius_factor": r_i / tire_radius})
    cand = pd.DataFrame(cand)
    cand = cand[(cand["radius_factor"] > 0.88) & (cand["radius_factor"] < 1.03)]
    cand["plausibility"] = -np.abs(cand["radius_factor"] - 0.97)
    cand = cand.sort_values("plausibility", ascending=False).reset_index(drop=True)
    return {"gear_channel_offset": int(off), "ratio_fit_rms_%": 100 * err, "final_drive_at_r_eff": fd_r,
            "rpm_per_mps_per_gear_ratio": c, "front_sprocket_exact": front, "front_sprocket": z1, "final_drive": fd,
            "rolling_radius_implied_m": r_from, "rolling_radius_factor_implied": r_from / tire_radius,
            "candidates": cand, "table": table}


def apply_gearing(pt: PTConfig, gid: dict, front=None, rear=None, tire_radius=0.2032):
    """Set gear offset, sprockets and the rolling radius that reproduces the logged rpm/speed.
    front/rear None -> the most plausible candidate pair."""
    pt.gearbox.gear_channel_offset = gid["gear_channel_offset"]
    cand = gid["candidates"]
    if front is None or rear is None:
        sel = cand.iloc[0] if rear is None else cand[cand["rear"] == rear].iloc[0]
        front, rear = int(sel["front"]), int(sel["rear"])
    pt.final_drive.front_sprocket, pt.final_drive.rear_sprocket = int(front), int(rear)
    r_i = (rear / front) * pt.gearbox.primary_ratio * 60 / (2 * np.pi * gid["rpm_per_mps_per_gear_ratio"])
    pt.wheels.rolling_radius_factor = float(r_i / tire_radius)
    return pt


def rolling_radius_factor(logs: dict, pt: PTConfig, tire_radius: float, m: float, resist):
    """Rolling radius / unloaded radius at zero tire force. ``identify_gearing`` takes the median of speed / rpm over
    steady running, where the tires still drive the car and slip: that slip reads as a smaller wheel (2026 logs: 0.997
    off throttle, 0.983 on a light throttle, 0.979 its median). Here the ratio is a straight line in the tire force
    F = m a + R(v) (robust slope), read at F = 0. Skidpad logs are left out (cornering scrub). None: too little data."""
    F, r = [], []
    gr = np.asarray(pt.gearbox.gear_ratios, float)
    fd = pt.final_drive.rear_sprocket / pt.final_drive.front_sprocket
    for name, d in speed_checked_logs(logs).items():
        if "skidpad" in name.lower():
            continue
        g = real_gear(d, pt)
        ok = np.asarray(_steady(d, min_v=8.0)) & (g >= 1) & (g <= gr.size)
        if "brake_f" in d:
            ok &= d["brake_f"].to_numpy() < 1.0
        w = d["rpm"].to_numpy() * 2 * np.pi / 60 / (pt.gearbox.primary_ratio * fd * gr[np.clip(g, 1, gr.size) - 1])
        q = d["v_s"].to_numpy() / np.maximum(w, 1e-6) / tire_radius
        ok &= (q > 0.93) & (q < 1.06)
        F.append((m * d["a"].to_numpy() + resist(d["v_s"].to_numpy()))[ok])
        r.append(q[ok])
    F, r = (np.concatenate(F), np.concatenate(r)) if F else (np.zeros(0), np.zeros(0))
    if F.size < 200 or np.ptp(np.percentile(F, [5, 95])) < 200.0:
        return None
    k = np.unique(np.linspace(0, F.size - 1, 2000).astype(int))
    from scipy.stats import theilslopes
    slope, at0, *_ = theilslopes(r[k], F[k])
    return {"factor": float(at0), "per_kN": float(1000 * slope), "n": int(F.size)}


def real_gear(df, pt):
    return np.rint(df["gear_raw"].to_numpy()).astype(int) - int(pt.gearbox.gear_channel_offset)


# --------------------------------------------------------------------------- shifts / launch
def _pulses(t, x):
    x = (np.asarray(x) > 0.5).astype(int)
    d = np.diff(x)
    on, off = np.flatnonzero(d > 0) + 1, np.flatnonzero(d < 0) + 1
    if off.size and on.size and off[0] < on[0]:
        off = off[1:]
    n = min(on.size, off.size)
    return t[on[:n]], t[off[:n]] - t[on[:n]]


def shift_events(logs: dict):
    rows = []
    for name, df in logs.items():
        t = df["t"].to_numpy()
        for kind, ch in (("up", "up_out"), ("down", "down_out")):
            if ch in df:
                ts, dur = _pulses(t, df[ch])
                for a, b in zip(ts, dur):
                    i = np.searchsorted(t, a)
                    rows.append({"log": name, "type": kind, "t": a, "duration_s": b,
                                 "rpm": float(df["rpm"].iloc[i]), "v": float(df["v_s"].iloc[i]),
                                 "tps": float(df["tps"].iloc[i]) if "tps" in df else np.nan})
    ev = pd.DataFrame(rows)
    up = ev[(ev["type"] == "up") & (ev["tps"] > 80)] if len(ev) else ev
    return ev, {"upshift_time_s": float(up["duration_s"].median()) if len(up) else None,
                "upshift_rpm_median": float(up["rpm"].median()) if len(up) else None,
                "downshift_time_s": float(ev[ev["type"] == "down"]["duration_s"].median()) if len(ev) else None,
                "n_up": int((ev["type"] == "up").sum()) if len(ev) else 0}


def launch_info(df, pt, tire_radius):
    """Launch rpm and clutch lock-up from a standing start at full throttle."""
    t = df["t"].to_numpy()
    wot = (df["tps"] > 90).to_numpy()
    start = np.flatnonzero(wot & (df["v_s"] < 1.0))
    if not start.size:
        return None
    i0 = start[0]
    seg = slice(i0, min(i0 + int(6 * 50), len(df)))
    d = df.iloc[seg]
    g = real_gear(d, pt).astype(int)
    r_eff = tire_radius * pt.wheels.rolling_radius_factor
    ov = pt.gearbox.primary_ratio * np.asarray(pt.gearbox.gear_ratios)[np.clip(g, 1, 6) - 1] * \
        pt.final_drive.rear_sprocket / pt.final_drive.front_sprocket
    rpm_road = d["v_s"] / r_eff * ov * 60 / (2 * np.pi)
    slip = (d["rpm"] - rpm_road) / d["rpm"]
    lock = np.flatnonzero(slip.to_numpy() < 0.05)
    return {"launch_rpm": float(d["rpm"][(d["v_s"] < 8)].median()),
            "lockup_speed_mps": float(d["v_s"].iloc[lock[0]]) if lock.size else None,
            "trace": d.assign(rpm_road=rpm_road, clutch_slip=slip, t_rel=d["t"] - t[i0])}


# --------------------------------------------------------------------------- torque from WOT
GPS_LAG = 0.09      # s the logger's GPS speed runs behind its accelerometer (2026 acceleration logs: 0.05-0.10 s)


def launch_runs(logs: dict, span=2.6, tps_full=95.0):
    """The standing starts in the acceleration logs: one row per run with its traces from the launch
    (``t`` [s, GPS lag taken out], ``v`` [m/s, the unsmoothed GPS speed], ``rpm``, ``tps``), the 0-20 m and
    0-75 m times, and ``full_throttle`` (the pedal flat from 0.3 s to the first upshift)."""
    from fsae_vd.validate_mb import log_accel_runs
    rows = []
    for name, df in logs.items():
        if "accel" not in name.lower() or not {"v", "v_s", "s", "rpm"} <= set(df):
            continue
        t, s = df["t"].to_numpy(), df["s"].to_numpy()
        for n, (k, e) in enumerate(log_accel_runs(df)):
            m = slice(max(k - 10, 0), int(np.searchsorted(t, t[k] + span + GPS_LAG)) + 1)
            tr = t[m] - t[k] - GPS_LAG
            tps = df["tps"].to_numpy()[m] if "tps" in df else np.full(tr.size, np.nan)
            w = (tr > 0.3) & (tr < 1.8)
            rows.append({"log": name, "run": n, "t": tr, "v": df["v"].to_numpy()[m], "rpm": df["rpm"].to_numpy()[m], "tps": tps,
                         "t_20m": float(np.interp(s[k] + 20.0, s, t) - t[k]), "t_75m": float(t[e] - t[k]),
                         "full_throttle": bool(np.nanmin(tps[w]) >= tps_full) if w.any() else False})
    return rows


def fit_launch(logs: dict, veh, shift=0.05, window=(0.1, 2.0), full_throttle_only=True, model=None):
    """``launch.sliding_speed_decay`` and ``launch.clutch_release_time`` from the logged standing starts: the
    as-driven launch of ``fsae_pt.dynamics.DrivelineModel`` against the logged speed over ``window`` seconds, each
    run free to slide up to ``shift`` s in time (the launch instant is known to a few samples). The decay sets
    the acceleration while the tires spin, the release time how softly the launch begins (the tires break loose
    at about a fifth of the clutch's capacity). Only the launches at full throttle count unless told otherwise
    (the model drives at full throttle). Returns a dict: the fitted values, the rms speed error, the model's and
    each run's 0-20 m and 0-75 m times. Does not change ``veh``.

    ``model``: "mbd" or "corner" fits the decay alone through the launch on that multibody chassis model
    (``fsae_vd.mb_launch``: the car's suspension moves the load), which is what the stored value is fitted through;
    the release time is kept (the speed traces do not pin it). About a minute per trial, some ten trials."""
    from scipy.optimize import minimize, minimize_scalar

    from .dynamics import DrivelineModel
    runs = launch_runs(logs)
    use = [r for r in runs if r["full_throttle"] or not full_throttle_only]
    if not use:
        return None
    la = veh.ptc.launch
    keep = (la.sliding_speed_decay, la.clutch_release_time)
    tt = np.arange(window[0], window[1] + 1e-9, 0.05)
    offs = np.linspace(-shift, shift, 11)

    def rms(t, v):
        e = [min(np.sqrt(np.mean((np.interp(tt + o, t, v) - np.interp(tt, q["t"], q["v"])) ** 2)) for o in offs) for q in use]
        return float(np.sqrt(np.mean(np.square(e))))

    def err(p):
        la.sliding_speed_decay, la.clutch_release_time = float(np.clip(abs(p[0]), 5.0, 500.0)), float(np.clip(abs(p[1]), 0.02, 4.0))
        r = DrivelineModel(veh).launch_and_shifts(window[1] + shift + 0.05, traction_control=False)
        return rms(r.t, r.ch["v"])

    if model is not None:
        from fsae_vd import mb_launch as ML
        from fsae_vd.vehicle import for_model
        if model == "mbd":
            from fsae_vd.ocp import mbd_ratio_key
            vm = for_model(veh, mbd_ratio_key(veh))
        else:
            vm = for_model(veh, model)

        def mb(decay, **kw):
            la.sliding_speed_decay = float(decay)
            return ML.MBLaunch(ML.chassis(vm, model), DrivelineModel(veh), model).run(**kw)

        def err_mb(decay):
            d = mb(decay, t_end=window[1] + shift + 0.1).trace
            return rms(d["t"].to_numpy(), d["v"].to_numpy())
        try:
            res = minimize_scalar(err_mb, bounds=(10.0, 80.0), method="bounded", options={"xatol": 0.5, "maxiter": 12})
            run = mb(res.x, t_end=8.0, distance=75.0)
            fit = {"sliding_speed_decay": float(res.x), "clutch_release_time": la.clutch_release_time}
            times = {20.0: run.time_to(20.0), 75.0: run.time_to(74.99)}
        finally:
            la.sliding_speed_decay, la.clutch_release_time = keep
        return {**fit, "rms_speed": float(res.fun), "runs_used": [(q["log"], q["run"]) for q in use], "through": model,
                "model": {"t_20m": times[20.0], "t_75m": times[75.0]},
                "logged": [{k: q[k] for k in ("log", "run", "t_20m", "t_75m", "full_throttle")} for q in runs]}
    try:
        res = minimize(err, [keep[0] or 40.0, max(keep[1], 0.5)], method="Nelder-Mead",
                       options={"xatol": 0.02, "fatol": 0.002, "maxfev": 60})
        err(res.x)
        fit = {"sliding_speed_decay": la.sliding_speed_decay, "clutch_release_time": la.clutch_release_time}
        times, _ = DrivelineModel(veh).launch_times()
    finally:
        la.sliding_speed_decay, la.clutch_release_time = keep
    return {**fit, "rms_speed": float(res.fun), "runs_used": [(q["log"], q["run"]) for q in use],
            "model": {"t_20m": times[20.0], "t_75m": times[75.0]},
            "logged": [{k: q[k] for k in ("log", "run", "t_20m", "t_75m", "full_throttle")} for q in runs]}


def wot_points(logs: dict, veh, pt: PTConfig, tps_min=95.0, min_gear=2, slip_tol=0.04, drive_slip=0.12, ay_max=0.4):
    """Crank torque (and MAP) at every clean full-throttle sample of the logs with a confirmed speed
    (``speed_checked_logs``). The engine may run up to ``drive_slip`` above the free-rolling rpm (the driven tires'
    slip under power) and ``slip_tol`` below it. Near straight only, |ay| < ``ay_max`` [g] (with an IMU): the force
    balance has no cornering drag, so a corner exit reads as missing engine torque.
    T_crank from F = m_eq(gear) * a + R(v), inverted through the driveline model."""
    dt = veh.dt
    out = []
    for name, df in speed_checked_logs(logs).items():
        g = real_gear(df, pt)
        ok = (df["tps"] > tps_min) & (df["gear_cut"] <= 1) & (df["v_s"] > 4) & (g >= min_gear) & (g <= dt.n_gears)
        if "rev_limit" in df:
            ok &= df["rev_limit"] < 0.5
        if "ay_imu" in df:
            ok &= np.abs(df["ay_imu"]) < ay_max
        ok = np.array(ok, dtype=bool)
        if ok.sum() < 10:
            continue
        gg = np.clip(g, 1, dt.n_gears)
        rpm_road = dt.rpm(df["v_s"].to_numpy(), gg)
        over = df["rpm"].to_numpy() / np.maximum(rpm_road, 1) - 1
        ok &= (over > -slip_tol) & (over < drive_slip)
        # keep only samples whose gear has been held >= 0.3 s (no shift transient)
        from scipy.ndimage import minimum_filter1d, maximum_filter1d
        st = minimum_filter1d(g, 31) == maximum_filter1d(g, 31)
        ok &= st
        if ok.sum() < 10:
            continue
        d = df[ok]
        gs = gg[ok]
        v, a, rpm = d["v_s"].to_numpy(), d["a"].to_numpy(), d["rpm"].to_numpy()
        meq = np.array([dt.equivalent_mass(k, veh.m) for k in gs])
        F = meq * a + veh.resist(v)
        T0, _ = dt.transmit(np.zeros_like(v), rpm, gs)
        T1, _ = dt.transmit(np.ones_like(v), rpm, gs)
        Tc = (F * dt.r - T0) / (T1 - T0) + veh.elec.drag_torque(rpm)
        out.append(pd.DataFrame({"log": name, "rpm": rpm, "gear": gs, "v": v, "a": a, "F": F, "T_crank": Tc,
                                 "map_Pa": d["map_Pa"].to_numpy() if "map_Pa" in d else np.nan,
                                 "lambda": d["lambda"].to_numpy() if "lambda" in d else np.nan,
                                 "fuel_rate_lps": d["fuel_rate_lps"].to_numpy() if "fuel_rate_lps" in d else np.nan}))
    pts = pd.concat(out, ignore_index=True)
    return pts


def bin_points(pts, col, width=250.0, q=0.5, min_n=8):
    b = (pts["rpm"] // width) * width + width / 2
    g = pts.groupby(b)[col]
    r = pd.DataFrame({"rpm": g.median().index, col: g.quantile(q).to_numpy(), "n": g.size().to_numpy(),
                      col + "_iqr": (g.quantile(0.75) - g.quantile(0.25)).to_numpy()})
    return r[r["n"] >= min_n].reset_index(drop=True)


def load_dyno(path):
    """Motor dyno csv: rpm + torque_ftlb or torque_Nm (comment lines start with #)."""
    d = pd.read_csv(path, comment="#")
    c = {k.lower().strip(): k for k in d.columns}
    T = d[c["torque_nm"]].to_numpy(float) if "torque_nm" in c else d[c["torque_ftlb"]].to_numpy(float) * 1.3558179
    return pd.DataFrame({"rpm": d[c["rpm"]].to_numpy(float), "T_crank": T})


def dyno_engine(pt: PTConfig):
    """The engine at the dyno's (correction) ambient conditions."""
    p = pt.copy()
    p.ambient.pressure, p.ambient.temperature = pt.engine.dyno_pressure, pt.engine.dyno_temperature
    p.engine.torque_scale = 1.0
    p.engine.track_shape_rpm, p.engine.track_shape = [], []           # the dyno engine has no track calibration
    return Engine(p)


def fit_engine(pt: PTConfig, pts: pd.DataFrame, w_map=1.0, smooth=0.6, prior_w=0.15, fit_eta=True,
               lambda_from_log=True, fuel_from_log=True, dyno=None, use_log_torque=None, w_fuel=1.0):
    """With a motor dyno curve (engine.dyno_file or ``dyno``) the torque comes from the dyno, fitted
    at the dyno's ambient, and the logged MAP sets VE / intake losses at the track ambient. The
    logged WOT torque is then used for drag identification (fit_resistance) instead.
    Without a dyno the logged WOT torque is fitted directly."""
    """Fit the VE table and indicated efficiency so the engine model reproduces the logged
    full-throttle crank torque AND plenum pressure (they constrain different things: when the
    restrictor is choked torque depends on eta and Cd only, MAP on VE)."""
    pt = pt.copy()
    if dyno is None and pt.engine.dyno_file:
        dyno = load_dyno(pt.engine.dyno_file)
    if use_log_torque is None:
        use_log_torque = dyno is None
    tq = bin_points(pts, "T_crank")
    mp = bin_points(pts.dropna(subset=["map_Pa"]), "map_Pa")
    if lambda_from_log and pts["lambda"].notna().sum() > 50:
        lam = float(np.nanmedian(pts["lambda"].clip(0.7, 1.3)))
        pt.engine.lambda_wot = lam
    ve0 = np.asarray(pt.engine.ve, float)
    rpm_n = np.asarray(pt.engine.ve_rpm, float)

    nv = len(pt.engine.ve)

    fa, fb, fc = pt.engine.fmep_a, pt.engine.fmep_b, pt.engine.fmep_c
    fu = bin_points(pts.dropna(subset=["fuel_rate_lps"]), "fuel_rate_lps") if w_fuel and \
        pts["fuel_rate_lps"].notna().sum() > 50 else None

    def model(x):
        p = pt.copy()
        p.engine.ve = list(x[:nv])
        p.engine.eta_indicated = x[nv]
        p.intake.loss_coef = x[nv + 1] * 1e6
        p.engine.fmep_a, p.engine.fmep_b, p.engine.fmep_c = fa * x[nv + 2], fb * x[nv + 2], fc * x[nv + 2]
        p.engine.fuel_scale = 1.0
        return Engine(p)

    dy = dyno[(dyno["rpm"] >= 5000) & (dyno["rpm"] <= pt.engine.rev_limit + 500)] if dyno is not None else None

    def res(x):
        e = model(x)
        r1 = (e.torque_wot(tq["rpm"]) - tq["T_crank"]) / 2.0 * np.sqrt(tq["n"] / tq["n"].max()) \
            if use_log_torque else np.zeros(0)
        if dy is not None:
            ed = dyno_engine(e.pt)
            ed_rl = ed.e.rev_limit
            ed.e.rev_limit = 1e9                         # dyno sweep goes past the race rev limit
            r0 = (ed.torque_wot(dy["rpm"]) - dy["T_crank"]) / 1.0
            ed.e.rev_limit = ed_rl
            r1 = np.r_[r0, r1]
        r2 = w_map * (e.wot(mp["rpm"])["map"] - mp["map_Pa"]) / 2000.0 * np.sqrt(mp["n"] / mp["n"].max()) \
            if len(mp) else np.zeros(0)
        r3 = smooth * np.diff(x[:nv], 2) / 0.02
        r4 = prior_w * (x[:nv] - ve0) / 0.05
        # logged fuel flow + logged lambda -> air flow at the track (constrains intake losses / choke)
        r5 = w_fuel * (e.wot(fu["rpm"])["m_fuel"] - fu["fuel_rate_lps"] * 1e-3 * e.fuel.rho) / 0.15e-3 \
            * np.sqrt(fu["n"] / fu["n"].max()) if fu is not None else np.zeros(0)
        r6 = np.r_[(x[nv + 2] - 1.0) / 0.3]                  # friction scale prior
        return np.r_[r1, r2, r3, r4, r5, r6]

    x0 = np.r_[ve0, min(max(pt.engine.eta_indicated, 0.3), 0.42), pt.intake.loss_coef / 1e6, 1.0]
    lo = np.r_[np.full(ve0.size, 0.3), 0.28 if fit_eta else pt.engine.eta_indicated - 1e-6, 0.0, 0.5]
    hi = np.r_[np.full(ve0.size, 1.5), 0.44 if fit_eta else pt.engine.eta_indicated + 1e-6, 5.0, 1.6]
    r = optimize.least_squares(res, x0, bounds=(lo, hi), x_scale=np.r_[np.full(ve0.size, 0.05), 0.02, 0.5, 0.1])
    pt.engine.ve = [float(v) for v in r.x[:nv]]
    pt.engine.eta_indicated = float(r.x[nv])
    pt.intake.loss_coef = float(r.x[nv + 1] * 1e6)
    pt.engine.fmep_a, pt.engine.fmep_b, pt.engine.fmep_c = fa * r.x[nv + 2], fb * r.x[nv + 2], fc * r.x[nv + 2]
    pt.engine.fuel_scale = 1.0
    e = Engine(pt)
    # injector flow correction: logged fuel flow (S8 l/s) vs modeled at the same WOT rpm
    if fuel_from_log and pts["fuel_rate_lps"].notna().sum() > 50:
        ff = pts.dropna(subset=["fuel_rate_lps"])
        model_f = e.wot(ff["rpm"].to_numpy())["m_fuel"] / pt.engine.fuel_scale
        logged_f = ff["fuel_rate_lps"].to_numpy() * 1e-3 * e.fuel.rho
        pt.engine.fuel_scale = float(np.clip(np.median(logged_f / model_f), 0.7, 1.5))
        e = Engine(pt)
    rep = {"eta_indicated": pt.engine.eta_indicated, "lambda_wot": pt.engine.lambda_wot,
           "friction_scale": float(r.x[nv + 2]),
           "intake_loss_coef": pt.intake.loss_coef, "fuel_scale": pt.engine.fuel_scale,
           "log_torque_rms_Nm": float(np.sqrt(np.mean((e.torque_wot(tq["rpm"]) - tq["T_crank"]) ** 2))),
           "log_torque_bias_%": float(100 * np.mean(tq["T_crank"] / e.torque_wot(tq["rpm"]) - 1)),
           "map_rms_kPa": float(np.sqrt(np.mean((e.wot(mp["rpm"])["map"] - mp["map_Pa"]) ** 2)) / 1e3) if len(mp) else None,
           "rpm_range_with_data": (float(tq["rpm"].min()), float(tq["rpm"].max())), **e.summary()}
    if dy is not None:
        ed = dyno_engine(pt); ed.e.rev_limit = 1e9
        rep["dyno_torque_rms_Nm"] = float(np.sqrt(np.mean((ed.torque_wot(dy["rpm"]) - dy["T_crank"]) ** 2)))
        rep["dyno_peak_power_kW"] = float(np.max(ed.wot(np.arange(5000, 14001, 50.0))["power"]) / 1e3)
    return pt, rep, tq, mp


def calibrate_driveline_to_hub(pt: PTConfig, tire_radius, gear=4):
    """Scale the gearbox mesh efficiency so crank -> hub efficiency at hub_dyno_rpm equals
    hub_dyno_power / motor-dyno power at that rpm (PT63 vs PT61)."""
    from .drivetrain import Drivetrain
    if not (pt.engine.hub_dyno_power and pt.engine.dyno_file):
        return pt, None
    dy = load_dyno(pt.engine.dyno_file)
    r = pt.engine.hub_dyno_rpm
    P_crank = float(np.interp(r, dy["rpm"], dy["T_crank"])) * r * np.pi / 30
    target = pt.engine.hub_dyno_power / P_crank
    T = float(np.interp(r, dy["rpm"], dy["T_crank"]))

    def eta(ls):
        p = pt.copy(); p.gearbox.loss_scale = ls
        dt = Drivetrain(p, tire_radius)
        _, L = dt.transmit(np.array([T]), np.array([r]), np.array([gear]))
        # hub dyno reads at the hubs: everything except the tire
        return float(L.power_out[0] / L.power_in[0])
    from scipy.optimize import brentq
    before = eta(pt.gearbox.loss_scale)
    ls = brentq(lambda m: eta(m) - target, 0.05, 3.0)
    pt = pt.copy(); pt.gearbox.loss_scale = float(ls)
    return pt, {"target_efficiency": target, "efficiency_before": before, "loss_scale": ls,
                "crank_power_kW": P_crank / 1e3, "hub_power_kW": pt.engine.hub_dyno_power / 1e3, "gear": gear}


def track_torque_factor(pts: pd.DataFrame, veh, rpm_min=8000):
    """Logged crank torque (from F = m_eq a + R with the configured drag) / modeled WOT torque at
    the track ambient: how much of the dyno engine the car delivered on track. Robust median."""
    d = pts[pts["rpm"] > rpm_min]
    model = veh.engine.torque_wot(d["rpm"].to_numpy()) / np.maximum(veh.engine.scale(d["rpm"].to_numpy()), 1e-9)
    ratio = d["T_crank"].to_numpy() / np.maximum(model, 1.0)
    q = np.quantile(ratio, [0.25, 0.5, 0.75])
    return {"factor": float(q[1]), "iqr": (float(q[0]), float(q[2])), "n": int(len(d))}


def fit_resistance(pts: pd.DataFrame, veh, v_min=8.0):
    """Drag (CdA) and rolling resistance (Crr) from full-throttle running once the engine is known
    from the dyno:  F_engine(v, gear) - m_eq a = 0.5 rho CdA v^2 + Crr (m g + downforce)."""
    d = pts[pts["v"] > v_min]
    dt = veh.dt
    v, a, g = d["v"].to_numpy(), d["a"].to_numpy(), d["gear"].to_numpy().astype(int)
    F = np.array([float(dt.wheel_force_wot(np.array([vv]), gg, launch=False)[0]) for vv, gg in zip(v, g)])
    meq = np.array([dt.equivalent_mass(k, veh.m) for k in g])
    R = F - meq * a
    rho = veh.cfg.aero.rho
    q = 0.5 * rho * v ** 2
    Nn = veh.m * 9.80665 + (veh.claf + veh.clar) * q
    A = np.column_stack([q, Nn])
    r = optimize.least_squares(lambda x: A @ x - R, [1.2, 0.02], loss="huber", f_scale=150.0,
                               bounds=([0.2, 0.0], [4.0, 0.08]))
    J = r.jac
    cov = np.linalg.pinv(J.T @ J) * np.sum(r.fun ** 2) / max(len(R) - 2, 1)
    return {"CdA": float(r.x[0]), "Crr": float(r.x[1]), "CdA_sd": float(np.sqrt(cov[0, 0])),
            "Crr_sd": float(np.sqrt(cov[1, 1])), "n": int(len(R)),
            "data": pd.DataFrame({"v": v, "R_obs": R, "R_fit": A @ r.x, "gear": g})}


# --------------------------------------------------------------------------- thermal
def fit_thermal(df, pt: PTConfig, params=("heat_to_coolant", "ua_ref", "thermal_mass_coolant"), stride=10):
    """Fit cooling parameters so the model, driven by the logged speed, rpm and fuel flow,
    reproduces the logged coolant temperature."""
    from .thermal import Thermal
    from .fuel import props
    d = df.iloc[::stride].reset_index(drop=True)
    lhv, rho = props(pt.fuel.type).lhv, props(pt.fuel.type).rho
    fuel_W = d["fuel_rate_lps"].clip(lower=0).to_numpy() * 1e-3 * rho * lhv
    t, v, rpm, ect = d["t"].to_numpy(), d["v_s"].clip(lower=0).to_numpy(), d["rpm"].to_numpy(), d["ect"].to_numpy()
    x0 = np.array([getattr(pt.cooling, p) for p in params], float)

    def sim(x):
        p = pt.copy()
        for k, val in zip(params, x):
            setattr(p.cooling, k, float(val))
        return Thermal(p).simulate(t, v, rpm, fuel_W, Tc0=float(ect[0]))

    def res(xs):
        return (sim(xs * x0)["Tc"] - ect)[::2]

    r = optimize.least_squares(res, np.ones_like(x0), bounds=(0.15, 6.0), diff_step=0.02)
    best = pt.copy()
    for k, val in zip(params, r.x * x0):
        setattr(best.cooling, k, float(val))
    out = sim(r.x * x0)
    return best, {k: float(v) for k, v in zip(params, r.x * x0)} | {"rms_C": float(np.sqrt(np.mean((out["Tc"] - ect) ** 2)))}, \
        pd.DataFrame({"t": t, "ect_log": ect, "ect_model": out["Tc"], "fan": out["fan"], "v": v, "rpm": rpm,
                      "fuel_kW": fuel_W / 1e3, "Q_rad_kW": out["Q_rad"] / 1e3})


def engine_speed_repair(d, pt: PTConfig, rolling_radius=0.187, tol=0.15):
    """Logged speed [m/s] with the GPS dropouts filled from the engine speed and the gear: in gear above 4000 rpm, where the
    two differ by more than ``tol``. The 2026 endurance logs need it (GPS good 28 % and 13 % of the driving; its mean
    reads 7-11 m/s where the engine says 15-16). The rolling radius is the free 0.200 m less 6.4 % average tire slip: GPS
    against engine distance in the four 2026 autocross runs is 0.929-0.944. Logs without a gear channel come back unchanged."""
    v = d["v_s"].clip(lower=0).to_numpy().copy()
    if "gear_raw" not in d:
        return v
    gr, g = np.asarray(pt.gearbox.gear_ratios, float), real_gear(d, pt)
    fd = pt.final_drive.rear_sprocket / pt.final_drive.front_sprocket
    ve = d["rpm"].to_numpy() * 2 * np.pi / 60 / (pt.gearbox.primary_ratio * fd * gr[np.clip(g, 1, gr.size) - 1]) * rolling_radius
    bad = (g >= 1) & (g <= gr.size) & (d["rpm"].to_numpy() > 4000) & (np.abs(v - ve) > tol * ve)
    v[bad] = ve[bad]
    return v


def fit_thermal_stints(logs, pt: PTConfig, params=("heat_to_coolant", "ua_ref", "thermal_mass_coolant"), stride=25):
    """One set of cooling parameters for several logged stints ({name: log}), driven by the logged speed, engine speed and
    fuel flow. Repairs the 2026 logs need: GPS dropouts are filled from engine speed and gear (engine_speed_repair); where the speed channel is dead while the engine is pulling (speed under
    1 m/s above 6000 rpm) the stint's own mean speed is used, and a stint that starts hot (> 100 C) starts with its oil
    at the steady offset above the coolant. The air is each log's own intake temperature.
    Returns (config, {parameter: value, "rms_C": {name: rms}}). The parameters trade against each other: use all three."""
    from .fuel import props
    from .thermal import Thermal, ThermalState
    fp = props(pt.fuel.type)
    data = {}
    for k, log in logs.items():
        d = log.iloc[::stride]
        v, rpm = engine_speed_repair(d, pt), d["rpm"].to_numpy()
        pull = rpm > 6000
        dead = pull & (v < 1.0)
        if dead.any() and (pull & ~dead).any():
            v[dead] = v[pull & ~dead].mean()
        data[k] = (d["t"].to_numpy(), v, rpm, d["fuel_rate_lps"].clip(lower=0).to_numpy() * 1e-3 * fp.rho * fp.lhv,
                   d["ect"].to_numpy(), float(d["act"].median()) if "act" in d else pt.ambient.temperature)
    x0 = np.array([getattr(pt.cooling, p) for p in params], float)

    def sim(x, k):
        t, v, rpm, P, ect, amb = data[k]
        p = pt.copy()
        for n, val in zip(params, x):
            setattr(p.cooling, n, float(val))
        p.ambient.temperature = amb
        th = Thermal(p)
        hot = p.cooling.heat_to_oil * float(P.mean()) / p.cooling.oil_to_coolant_ua if ect[0] > 100 else 0.0
        s, Tc = ThermalState(float(ect[0]), float(ect[0]) + hot), np.empty(t.size)
        for i in range(t.size):
            if i:
                s, _ = th.step(s, t[i] - t[i - 1], v[i], rpm[i], P[i])
            Tc[i] = s.Tc
        return Tc

    r = optimize.least_squares(lambda q: np.concatenate([(sim(q * x0, k) - data[k][4])[::4] for k in data]),
                               np.ones_like(x0), bounds=(0.1, 6.0), diff_step=0.02)
    best, info = pt.copy(), {p: float(v) for p, v in zip(params, r.x * x0)}
    for p, v in info.items():
        setattr(best.cooling, p, v)
    info["rms_C"] = {k: float(np.sqrt(np.mean((sim(r.x * x0, k) - data[k][4]) ** 2))) for k in data}
    return best, info


# --------------------------------------------------------------------------- fuel
def fuel_check(df, veh, pt):
    """Logged fuel flow vs the model's fuel flow at the same rpm and the logged throttle state."""
    eng = veh.engine
    m = (df["rpm"] > 3500).to_numpy()
    d = df[m]
    used = float(df["fuel_used_l"].iloc[-1] - df["fuel_used_l"].iloc[0]) if "fuel_used_l" in df else np.nan
    wot = d["tps"] > 95
    w = eng.wot(d["rpm"][wot].to_numpy())
    rho = eng.fuel.rho
    return {"logged_fuel_used_L": used, "logged_time_s": float(df["t"].iloc[-1] - df["t"].iloc[0]),
            "logged_distance_km": float(df["s"].iloc[-1] / 1e3),
            "wot_fuel_rate_log_g_s": float(np.median(d["fuel_rate_lps"][wot]) * rho) if wot.any() else np.nan,
            "wot_fuel_rate_model_g_s": float(np.median(w["m_fuel"]) * 1e3) if wot.any() else np.nan}


# --------------------------------------------------------------------------- comparison
def logged_lap(df, pt, t0=None, t1=None):
    """Speed, rpm, real gear, throttle vs distance (zero at t0) for overlay on the simulation."""
    d = df if t0 is None else df[(df["t"] >= t0) & (df["t"] <= (t1 if t1 is not None else df["t"].iloc[-1]))]
    s = d["s"].to_numpy() - d["s"].iloc[0]
    return pd.DataFrame({"s": s, "t": d["t"].to_numpy() - d["t"].iloc[0], "v": d["v_s"].to_numpy(),
                         "rpm": d["rpm"].to_numpy(), "gear": real_gear(d, pt), "tps": d["tps"].to_numpy(),
                         "map_kPa": d["map_Pa"].to_numpy() / 1e3 if "map_Pa" in d else np.nan,
                         "ect": d["ect"].to_numpy() if "ect" in d else np.nan,
                         "lambda": d["lambda"].to_numpy() if "lambda" in d else np.nan})


def find_runs(df, v_move=3.0, min_len_s=20.0):
    """(t_start, t_end) of each moving run (car rolling above v_move for > min_len_s)."""
    mv = (df["v_s"] > v_move).to_numpy()
    t = df["t"].to_numpy()
    d = np.diff(mv.astype(int))
    on, off = list(np.flatnonzero(d > 0) + 1), list(np.flatnonzero(d < 0) + 1)
    if mv[0]:
        on = [0] + on
    if mv[-1]:
        off = off + [len(mv) - 1]
    return [(t[a], t[b]) for a, b in zip(on, off) if t[b] - t[a] > min_len_s]
