"""Open, plot and analyze braking in an AiM .xrk / .xrz log.

What it does
  1. Loads every channel with libxrk and prints a channel summary (name, rate, units, range).
  2. Puts the channels needed for braking on one time base (default 50 Hz).
  3. Cleans the data:
       * zeroes the brake pressure sensors (they read about -1 bar front / -0.1 bar rear at rest)
       * finds which IMU axis is really longitudinal by matching it to d(speed)/dt.
         On CT-16IC the logger is mounted 90 deg rotated: 'LateralAcc' is the fore/aft axis.
  4. Finds braking events (front pressure above a threshold) and tabulates entry/exit speed,
     peak pressures, brake bias, peak deceleration and front-wheel lock-up.
  5. Fits brake gain (deceleration per bar of front pressure) and hydraulic bias (rear vs front).
  6. Saves plots and CSVs to results/brakes/<log name>/.

Usage (from the repository root):
  python tools/logs/brake_analysis.py "data/logs/other/CT-16IC_Autocross_Generic testing_a_1719.xrk"
  python tools/logs/brake_analysis.py data/logs/2026_MIS_AutoX_Finn_2539.xrk --threshold 5 --show
  python tools/logs/brake_analysis.py data/logs/*.xrk          (batch: also writes results/brakes/summary.csv)

Data problems it handles (and reports): logger dropouts are left empty instead of interpolated,
GPS 0-fixes and impossible speed jumps are removed, and a pressure sensor that doesn't read ~0 at
rest (CT-17's RBrakePressCorr sits at ~116 bar) is dropped.

With --config <car.yaml> it also runs the rotor temperature model (fsae_vd/brakes.py) on the logged
pressures: brake energy per event, model rotor temperatures, and - when the log has rotor IR
sensors - how the measured rotor heat compares (rotor_thermal.png / .csv).

Use it from a notebook:
  from tools.logs.brake_analysis import load_xrk, build_frame, find_events
  log, info = load_xrk(path);  df, notes = build_frame(log, info);  ev = find_events(df)
"""
from __future__ import annotations

import argparse
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal

ROOT = Path(__file__).resolve().parents[2]
G0 = 9.80665
_trapz = getattr(np, "trapezoid", None) or np.trapz      # numpy 1.x / 2.x

# standard name -> logger channel names to try, in order
CHANNELS = {
    "v_radar": ["S8_radarSpeed"],
    "v_gps": ["GPS Speed"],
    "v_fl": ["S8_lfSpeed", "lfSpeedCorr", "LFspeed"],
    "v_fr": ["S8_rfspeed", "rfSpeedCorr", "RFspeed"],
    "v_rl": ["S8_lrSpeed", "rlSpeedCorr"],
    "v_rr": ["S8_rrSpeed", "rrSpeedCorr"],
    "p_f": ["FBrakePressCorr", "FBrakePress", "FBrakePressure"],
    "p_r": ["RBrakePressCorr", "RBrakePressCh"],
    "tps": ["S8_tps1"],
    "rpm": ["S8_RPM", "RPM"],
    "gear": ["S8_gear"],
    "imu_inline": ["InlineAcc"],
    "imu_lateral": ["LateralAcc"],
    "imu_vertical": ["VerticalAcc"],
    "yaw_rate": ["YawRate"],
    "gps_ax": ["GPS_InlineAcc"],
    "lat": ["GPS Latitude"],
    "lon": ["GPS Longitude"],
}
HOLD = {"gear"}                       # step channels: hold last value, don't interpolate
TEMP_RE = re.compile(r"^(LF|RF|LR|RR)_BRKTempCH\d+$")   # rotor IR temperature channels

# colors (validated default categorical palette, fixed order)
C_BLUE, C_ORANGE, C_AQUA, C_YELLOW, C_MAGENTA = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"
C_INK, C_INK2, C_GRID = "#0b0b0b", "#52514e", "#e4e3df"


# ----------------------------------------------------------------------------- loading
def load_xrk(path):
    """Read a .xrk/.xrz. Returns (libxrk LogFile, summary DataFrame of every channel)."""
    try:
        from libxrk import aim_xrk
    except ImportError as e:
        raise SystemExit("Reading .xrk needs libxrk:  pip install libxrk") from e
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        log = aim_xrk(str(path))
    rows = []
    for name, tb in log.channels.items():
        t, x = _arrays(tb)
        unit = (tb.schema.field(1).metadata or {}).get(b"units", b"").decode(errors="ignore")
        span = t[-1] - t[0] if t.size > 1 else 0
        rows.append(dict(channel=name, units=unit, n=x.size,
                         hz=round((x.size - 1) / span, 1) if span > 0 else np.nan,
                         min=np.nanmin(x) if x.size else np.nan,
                         max=np.nanmax(x) if x.size else np.nan))
    return log, pd.DataFrame(rows)


def _arrays(tb):
    col = [c for c in tb.column_names if c != "timecodes"][0]
    t = np.asarray(tb.column("timecodes").to_numpy(), float) / 1000.0
    x = np.asarray(tb.column(col).to_numpy(zero_copy_only=False), float)
    ok = np.isfinite(t) & np.isfinite(x)
    t, x = t[ok], x[ok]
    t, i = np.unique(t, return_index=True)      # damaged files can have out-of-order / repeated stamps
    return t, x[i]


def _despike_speed(t, v, max_acc=2.5 * G0, tol=0.5):
    """Keep a speed sample only if reaching it from the last kept one needs < max_acc (drops GPS 0-dropouts)."""
    keep = np.zeros(v.size, bool)
    keep[0] = True
    last = 0
    for i in range(1, v.size):
        if abs(v[i] - v[last]) <= max_acc * (t[i] - t[last]) + tol:
            keep[i] = True
            last = i
    return keep


def _gap_mask(t_src, T, max_gap):
    """True where the nearest real sample is further than max_gap away (logger dropout)."""
    j = np.clip(np.searchsorted(t_src, T), 1, t_src.size - 1)
    d = np.minimum(np.abs(T - t_src[j - 1]), np.abs(t_src[j] - T))
    return d > max_gap


def _unit(tb):
    return (tb.schema.field(1).metadata or {}).get(b"units", b"").decode(errors="ignore").lower()


def _to_si_speed(x, unit):
    return x / 3.6 if unit in ("km/h", "kph") else x * 0.44704 if unit == "mph" else x


# ----------------------------------------------------------------------------- one time base
def build_frame(log, info=None, fs=50.0, zero_pressure=True):
    """All braking channels on one ``fs`` grid. Speeds in m/s, pressures in bar, accel in g."""
    notes = []
    raw = {}
    for std, names in CHANNELS.items():
        name = next((n for n in names if n in log.channels), None)
        if name is None:
            continue
        t, x = _arrays(log.channels[name])
        if x.size < 3:
            continue
        if std.startswith("v_"):
            x = _to_si_speed(x, _unit(log.channels[name]))
            if std in ("v_gps", "v_radar"):
                good = _despike_speed(t, x)
                if (~good).sum() > 0:
                    notes.append(f"{name}: {(~good).sum()} impossible speed jumps removed")
                t, x = t[good], x[good]
        if std in ("lat", "lon", "v_gps"):              # drop impossible GPS fixes (0,0 or wild jumps)
            good = (x != 0) & (np.abs(x - np.median(x[x != 0])) < 0.05) if std != "v_gps" else (x < 60)
            if std == "v_gps" and "lat" in raw:
                tl, xl, _ = raw["lat"]
                good &= np.interp(t, tl, xl, left=0, right=0) != 0
            if (~good).any():
                notes.append(f"{name}: {(~good).sum()} bad GPS samples removed")
            t, x = t[good], x[good]
        raw[std] = (t, x, name)
    for name in log.channels:
        m = TEMP_RE.match(name)
        if m:
            t, x = _arrays(log.channels[name])
            raw[f"T_{m.group(1)}_{name[-1]}"] = (t, x, name)

    if "p_f" not in raw:
        raise SystemExit("No front brake pressure channel found (looked for FBrakePressCorr/FBrakePress/FBrakePressure).")
    # GPS stamped on a different clock (seen on the CT16-EV logger): no overlap with the logger
    # channels -> shift every GPS channel so the logs end together
    t_end = raw["p_f"][0][-1]
    gps = [k for k in ("v_gps", "lat", "lon", "gps_ax") if k in raw]
    if gps and (raw[gps[0]][0][0] > t_end or raw[gps[0]][0][-1] < raw["p_f"][0][0]):
        off = raw[gps[0]][0][-1] - t_end
        for k in gps:
            t, x, n = raw[k]
            raw[k] = (t - off, x, n)
        notes.append(f"GPS time stamps were {off:.1f} s off the logger clock - shifted to line up the ends")

    if "v_radar" in raw and np.nanmax(raw["v_radar"][1]) > 1:
        vkey = "v_radar"
    elif "v_gps" in raw:
        vkey = "v_gps"
    elif "v_fl" in raw:
        vkey = "v_fl"
    else:
        raise SystemExit("No speed channel found (looked for S8_radarSpeed, GPS Speed, front wheel speed).")

    t0 = max(raw[vkey][0][0], raw["p_f"][0][0])
    t1 = min(raw[vkey][0][-1], raw["p_f"][0][-1])
    T = np.arange(np.ceil(t0 * fs) / fs, t1, 1 / fs)
    df = pd.DataFrame({"t": T})
    for k, (t, x, _) in raw.items():
        if k in HOLD:
            y = x[np.clip(np.searchsorted(t, T, side="right") - 1, 0, x.size - 1)].astype(float)
        else:
            y = np.interp(T, t, x, left=np.nan, right=np.nan)
        dt = np.median(np.diff(t)) if t.size > 1 else 1.0
        y[_gap_mask(t, T, max(0.5, 4 * dt))] = np.nan      # never draw lines across dropouts
        df[k] = y
    df.attrs["sources"] = {k: v[2] for k, v in raw.items()}
    df["v"] = df[vkey]
    notes.append(f"speed source: {raw[vkey][2]}")

    # wheel speed channels that never move (sensor not fitted) are dropped
    for k in ("v_fl", "v_fr", "v_rl", "v_rr"):
        if k in df and np.nanmax(df[k]) < 0.5:
            df = df.drop(columns=k)
            notes.append(f"{raw[k][2]} is always 0 - not fitted, ignored")

    # data coverage (logger dropouts)
    cover = df["v"].notna() & df["p_f"].notna()
    if cover.mean() < 0.98:
        notes.append(f"WARNING: speed + front pressure only present for {100 * cover.mean():.0f} % of the "
                     f"run (logger dropouts); gaps are left empty, not interpolated")

    # brake pressure zero offset: median of the resting (lowest 40 %) readings
    for k in ("p_f", "p_r"):
        if k not in df or df[k].notna().sum() < 10:
            df = df.drop(columns=k, errors="ignore")
            continue
        p = df[k].to_numpy()
        off = float(np.nanmedian(p[p <= np.nanpercentile(p, 40)])) if zero_pressure else 0.0
        if abs(off) > 5.0:          # a real sensor reads ~0 at rest; this one is unplugged / wrong cal
            df = df.drop(columns=k)
            notes.append(f"WARNING: {raw[k][2]} reads {off:+.1f} bar at rest - sensor fault, ignored")
            continue
        df[k] = p - off
        notes.append(f"{raw[k][2]}: zero offset {off:+.2f} bar removed")
    if "p_f" not in df:
        raise SystemExit("Front brake pressure channel is empty or faulty.")
    if "p_r" in df:
        tot = df["p_f"] + df["p_r"]
        df["bias_f"] = np.where(tot > 2.0, 100 * df["p_f"] / tot.where(tot > 0, np.nan), np.nan)

    # longitudinal acceleration from speed (robust, ~0.9 s Savitzky-Golay)
    vmiss = df["v"].isna().to_numpy()
    v = df["v"].interpolate(limit_direction="both").to_numpy()
    win = int(0.9 * fs) | 1
    df["v_s"] = signal.savgol_filter(v, win, 2)
    df["ax_speed"] = signal.savgol_filter(v, win, 2, deriv=1, delta=1 / fs) / G0
    near_gap = np.convolve(vmiss, np.ones(win), "same") > 0       # filter edges next to a dropout
    df.loc[vmiss, "v_s"] = np.nan
    df.loc[near_gap, "ax_speed"] = np.nan
    wild = df["ax_speed"].abs() > 2.0           # > 2 g fore/aft is not physical for an FSAE car: speed glitch
    if wild.any():
        df.loc[wild, "ax_speed"] = np.nan
        notes.append(f"{wild.sum()} samples of speed-derived accel > 2 g removed (speed glitches)")
    vs = df["v_s"].fillna(0).to_numpy()
    df["dist"] = np.r_[0, np.cumsum(0.5 * (vs[1:] + vs[:-1]) / fs)]

    # which IMU axis is really fore/aft? match each to d(speed)/dt
    b, a = signal.butter(2, 3.0 / (fs / 2))

    def lp(x):
        x = pd.Series(x)
        y = signal.filtfilt(b, a, x.interpolate(limit_direction="both").to_numpy())
        y[x.isna().to_numpy()] = np.nan
        return y

    best = None
    ok = df["ax_speed"].notna()
    for k in ("imu_inline", "imu_lateral"):
        if k in df:
            y = lp(df[k])
            m = ok & np.isfinite(y)
            r = np.corrcoef(y[m], df.loc[m, "ax_speed"])[0, 1]
            if best is None or abs(r) > abs(best[1]):
                best = (k, r)
    if best and abs(best[1]) > 0.6:
        k, r = best
        other = "imu_lateral" if k == "imu_inline" else "imu_inline"
        df["ax_imu"] = np.sign(r) * lp(df[k])
        if other in df:
            df["ay_imu"] = lp(df[other])
        notes.append(f"IMU fore/aft axis = '{raw[k][2]}' (r = {r:+.2f} vs d(speed)/dt"
                     f"{', sign flipped' if r < 0 else ''})"
                     + ("  <-- logger is mounted rotated 90 deg" if k != "imu_inline" else ""))
    elif best:
        notes.append(f"WARNING: no IMU axis matches d(speed)/dt (best r = {best[1]:+.2f}); IMU ax not used")
    return df, notes


# ----------------------------------------------------------------------------- events
def find_events(df, threshold=3.0, min_dur=0.25, merge_gap=0.3, min_speed=3.0):
    """Braking events: front pressure > threshold [bar]. Returns one row per event."""
    fs = 1 / np.median(np.diff(df["t"]))
    on = (df["p_f"] > threshold).to_numpy()
    edges = np.flatnonzero(np.diff(np.r_[0, on.astype(int), 0]))
    spans = list(zip(edges[::2], edges[1::2]))
    merged = []
    for s, e in spans:                                 # merge short gaps (pedal modulation)
        if merged and (s - merged[-1][1]) / fs < merge_gap:
            merged[-1] = (merged[-1][0], e)
        else:
            merged.append((s, e))
    rows = []
    for s, e in merged:
        seg = df.iloc[s:e]
        if (e - s) / fs < min_dur or not seg["v_s"].iloc[0] >= min_speed:   # NaN speed -> skip
            continue
        r = dict(event=len(rows) + 1, t_start=seg["t"].iloc[0], t_end=seg["t"].iloc[-1],
                 duration_s=(e - s) / fs,
                 v_entry_kph=3.6 * seg["v_s"].iloc[0], v_exit_kph=3.6 * seg["v_s"].iloc[-1],
                 distance_m=seg["dist"].iloc[-1] - seg["dist"].iloc[0],
                 p_f_peak_bar=seg["p_f"].max(),
                 p_f_rate_peak_bar_s=np.nanmax(np.gradient(seg["p_f"], 1 / fs)) if len(seg) > 2 else np.nan,
                 decel_peak_g=-seg["ax_speed"].min(), decel_mean_g=-seg["ax_speed"].mean())
        if "p_r" in seg:
            r["p_r_peak_bar"] = seg["p_r"].max()
            r["bias_front_pct"] = np.nanmedian(seg["bias_f"]) if seg["bias_f"].notna().any() else np.nan
        if "ax_imu" in seg:
            r["decel_peak_imu_g"] = -seg["ax_imu"].min()
        fronts = [k for k in ("v_fl", "v_fr") if k in seg]
        if fronts:                                     # wheel slower than 80 % of car speed = lock-up
            moving = seg["v"] > 5
            slip = pd.concat([seg[k] / seg["v"] for k in fronts], axis=1).min(axis=1)
            r["front_lock_pct"] = 100 * float((slip[moving] < 0.8).mean()) if moving.any() else 0.0
        for c in ("LF", "RF", "LR", "RR"):
            cols = [k for k in seg if k.startswith(f"T_{c}_")]
            if cols:
                r[f"T_{c}_max_C"] = seg[cols].max().max()
        rows.append(r)
    return pd.DataFrame(rows)


def fit_brake_gain(df, threshold=3.0):
    """decel [g] = gain * p_f [bar] + c   and   p_r = slope * p_f + c (steady braking samples)."""
    m = (df["p_f"] > threshold) & (df["v_s"] > 5) & df["ax_speed"].notna()
    if "p_r" in df:
        m &= df["p_r"].notna()
    out = {"n_samples": int(m.sum())}
    if m.sum() > 20:
        out["gain_g_per_bar"], out["gain_offset_g"] = np.polyfit(df.loc[m, "p_f"], -df.loc[m, "ax_speed"], 1)
        if "p_r" in df:
            out["rear_per_front"], out["rear_offset_bar"] = np.polyfit(df.loc[m, "p_f"], df.loc[m, "p_r"], 1)
    return out


# ----------------------------------------------------------------------------- plots
def _style(ax):
    ax.grid(True, color=C_GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(C_INK2)
    ax.tick_params(colors=C_INK2, labelsize=8)
    ax.yaxis.label.set_color(C_INK2)
    ax.xaxis.label.set_color(C_INK2)


def plot_overview(df, ev, title, path):
    import matplotlib.pyplot as plt
    temps = {c: [k for k in df if k.startswith(f"T_{c}_")] for c in ("LF", "RF", "LR", "RR")}
    temps = {c: v for c, v in temps.items() if v}
    rows = 4 + bool(temps)
    fig, axs = plt.subplots(rows, 1, figsize=(14, 2.3 * rows), sharex=True, constrained_layout=True)
    t = df["t"]

    ax = axs[0]
    ax.plot(t, 3.6 * df["v"], color=C_BLUE, lw=1.4, label="car (radar)" if "v_radar" in df else "car")
    for k, c, lab in (("v_fl", C_ORANGE, "front left wheel"), ("v_fr", C_AQUA, "front right wheel")):
        if k in df:
            ax.plot(t, 3.6 * df[k], color=c, lw=0.9, alpha=0.8, label=lab)
    ax.set_ylabel("speed [km/h]")
    ax.legend(loc="upper right", fontsize=8, frameon=False, ncol=3)

    ax = axs[1]
    ax.plot(t, df["p_f"], color=C_BLUE, lw=1.2, label="front")
    if "p_r" in df:
        ax.plot(t, df["p_r"], color=C_ORANGE, lw=1.2, label="rear")
    ax.set_ylabel("brake pressure [bar]")
    ax.legend(loc="upper right", fontsize=8, frameon=False, ncol=2)

    ax = axs[2]
    if "tps" in df:
        ax.plot(t, df["tps"], color=C_AQUA, lw=1.0)
    ax.set_ylabel("throttle [%]")

    ax = axs[3]
    ax.plot(t, df["ax_speed"], color=C_BLUE, lw=1.3, label="from speed")
    if "ax_imu" in df:
        ax.plot(t, df["ax_imu"], color=C_ORANGE, lw=0.9, alpha=0.8, label="IMU (axis-corrected)")
    ax.axhline(0, color=C_INK2, lw=0.6)
    ax.set_ylabel("long. accel [g]")
    ax.legend(loc="upper right", fontsize=8, frameon=False, ncol=2)

    if temps:
        ax = axs[4]
        for (c, cols), col in zip(temps.items(), (C_BLUE, C_ORANGE, C_AQUA, C_YELLOW)):
            ax.plot(t, df[cols].max(axis=1), color=col, lw=1.2, label=f"{c} rotor (hottest of {len(cols)})")
        ax.set_ylabel("rotor temp [°C]")
        ax.legend(loc="upper left", fontsize=8, frameon=False, ncol=4)

    for ax in axs:
        _style(ax)
        for _, r in ev.iterrows():
            ax.axvspan(r.t_start, r.t_end, color="#d9d8d3", alpha=0.45, lw=0)
    for _, r in ev.iterrows():
        axs[1].text(0.5 * (r.t_start + r.t_end), axs[1].get_ylim()[1], str(int(r.event)),
                    ha="center", va="top", fontsize=7, color=C_INK2)
    axs[-1].set_xlabel("time [s]")
    fig.suptitle(f"{title}  -  shaded = braking events", fontsize=11, color=C_INK, x=0.01, ha="left")
    fig.savefig(path, dpi=140)
    return fig


def plot_analysis(df, ev, fit, title, path, threshold):
    import matplotlib.pyplot as plt
    m = (df["p_f"] > threshold) & (df["v_s"] > 5)
    fig, axs = plt.subplots(2, 2, figsize=(12, 9), constrained_layout=True)

    ax = axs[0, 0]
    sc = ax.scatter(df.loc[m, "p_f"], -df.loc[m, "ax_speed"], c=3.6 * df.loc[m, "v_s"], cmap="Blues",
                    vmin=0, s=9, lw=0)
    fig.colorbar(sc, ax=ax, label="speed [km/h]")
    if "gain_g_per_bar" in fit:
        x = np.linspace(threshold, df.loc[m, "p_f"].max(), 10)
        ax.plot(x, fit["gain_g_per_bar"] * x + fit["gain_offset_g"], color=C_ORANGE, lw=2)
        ax.text(0.03, 0.95, f"gain {fit['gain_g_per_bar']:.3f} g/bar", transform=ax.transAxes,
                va="top", fontsize=9, color=C_INK)
    ax.set_xlabel("front pressure [bar]"); ax.set_ylabel("deceleration [g]")
    ax.set_title("Brake gain (decel from speed)", fontsize=10, loc="left")

    ax = axs[0, 1]
    if "p_r" in df:
        ax.scatter(df.loc[m, "p_f"], df.loc[m, "p_r"], s=9, lw=0, color=C_BLUE, alpha=0.5)
        if "rear_per_front" in fit:
            x = np.linspace(0, df.loc[m, "p_f"].max(), 10)
            ax.plot(x, fit["rear_per_front"] * x + fit["rear_offset_bar"], color=C_ORANGE, lw=2)
            ax.text(0.03, 0.95, f"rear = {fit['rear_per_front']:.2f} x front {fit['rear_offset_bar']:+.2f} bar",
                    transform=ax.transAxes, va="top", fontsize=9, color=C_INK)
        ax.set_xlabel("front pressure [bar]"); ax.set_ylabel("rear pressure [bar]")
    ax.set_title("Hydraulic bias", fontsize=10, loc="left")

    ax = axs[1, 0]
    if "ay_imu" in df:
        ax.scatter(df["ay_imu"], df["ax_imu"], s=4, lw=0, color="#c9c8c2")
        sc = ax.scatter(df.loc[m, "ay_imu"], df.loc[m, "ax_imu"], c=df.loc[m, "p_f"], cmap="Blues",
                        vmin=0, s=9, lw=0)
        fig.colorbar(sc, ax=ax, label="front pressure [bar]")
        ax.set_aspect("equal", "datalim")
        ax.set_xlabel("lateral [g] (IMU, sign as logged)"); ax.set_ylabel("longitudinal [g]")
    ax.set_title("g-g diagram (gray = not braking)", fontsize=10, loc="left")

    ax = axs[1, 1]
    if len(ev):
        x = ev["event"].to_numpy()
        ax.bar(x - 0.2, ev["decel_peak_g"], width=0.4, color=C_BLUE, label="peak decel [g]")
        ax.bar(x + 0.2, ev["v_entry_kph"] / 100, width=0.4, color=C_ORANGE, label="entry speed [100 km/h]")
        ax.set_xticks(x)
        ax.set_xlabel("braking event"); ax.legend(fontsize=8, frameon=False)
    ax.set_title("Per-event peak deceleration", fontsize=10, loc="left")

    for ax in axs.flat:
        _style(ax)
    fig.suptitle(title, fontsize=11, color=C_INK, x=0.01, ha="left")
    fig.savefig(path, dpi=140)
    return fig


def plot_map(df, ev, title, path):
    import matplotlib.pyplot as plt
    if not {"lat", "lon"} <= set(df):
        return None
    lat0 = np.nanmean(df["lat"])
    x = (df["lon"] - np.nanmean(df["lon"])) * 111320 * np.cos(np.deg2rad(lat0))
    y = (df["lat"] - lat0) * 110540
    fig, ax = plt.subplots(figsize=(9, 8), constrained_layout=True)
    ax.plot(x, y, color="#c9c8c2", lw=1.2)
    b = df["p_f"] > 1.0
    sc = ax.scatter(x[b], y[b], c=df.loc[b, "p_f"], cmap="Blues", vmin=0, s=10, lw=0)
    fig.colorbar(sc, ax=ax, label="front brake pressure [bar]", shrink=0.8)
    for _, r in ev.iterrows():
        i = int(np.searchsorted(df["t"], r.t_start))
        ax.annotate(str(int(r.event)), (x.iloc[i], y.iloc[i]), fontsize=8, color=C_INK,
                    xytext=(4, 4), textcoords="offset points")
    ax.set_aspect("equal")
    ax.set_xlabel("east [m]"); ax.set_ylabel("north [m]")
    _style(ax)
    ax.set_title(f"{title}  -  where the brakes are used (numbers = event start)",
                 fontsize=10, loc="left", color=C_INK)
    fig.savefig(path, dpi=140)
    return fig


def plot_rotor_thermal(chk, title, path):
    import matplotlib.pyplot as plt
    m = chk["model"]
    axles = [a for a in ("front", "rear") if a in chk]
    fig, axs = plt.subplots(len(axles) + 1, 1, figsize=(14, 3.0 * (len(axles) + 1)), sharex=True, constrained_layout=True)
    ax = axs[0]
    ax.plot(m["t"], m["P_front_W"] / 1e3, color=C_BLUE, lw=1.1, label="one front brake")
    ax.plot(m["t"], m["P_rear_W"] / 1e3, color=C_ORANGE, lw=1.1, label="one rear brake")
    ax.set_ylabel("friction power [kW]")
    ax.legend(loc="upper left", fontsize=8, frameon=False, ncol=2)
    for ax, a in zip(axs[1:], axles):
        r = chk[a]
        ax.plot(m["t"], m[f"T_{a}_meas_C"], color=C_INK, lw=1.6, label="measured (mean of the IR channels)")
        ax.plot(m["t"], m[f"T_{a}_model_C"], color=C_BLUE, lw=1.2, label=f"model as configured (rms {r['rms_as_modeled_C']:.0f} C)")
        ax.plot(m["t"], m[f"T_{a}_scaled_C"], color=C_ORANGE, lw=1.2, ls="--",
                label=f"model with {r['heat_scale']:.2f} x the heat (rms {r['rms_scaled_C']:.1f} C)")
        ax.set_ylabel(f"{a} rotor [°C]")
        ax.legend(loc="upper left", fontsize=8, frameon=False)
    for ax in axs:
        _style(ax)
    axs[-1].set_xlabel("time [s]")
    extra = (f"  -  rotor heat says {100 * chk['front_share_from_heat']:.0f} % front, the brake model "
             f"{100 * chk['front_share_model']:.0f} %" if "front_share_from_heat" in chk else "")
    fig.suptitle(f"{title}  -  rotor temperature{extra}", fontsize=11, color=C_INK, x=0.01, ha="left")
    fig.savefig(path, dpi=140)
    return fig


def rotor_thermal(df, ev, cfg_path, title, out):
    """Rotor model on the logged pressures. Returns extra summary columns; adds energy to ``ev``."""
    sys.path.insert(0, str(ROOT))
    from fsae_vd import MissingDataError, Vehicle, load_config
    from fsae_vd import brakes as B
    veh = Vehicle(load_config(cfg_path))
    row = {}
    try:
        m = B.rotor_temps_from_log(df, veh)
    except MissingDataError as e:
        print(f"  rotor model skipped: {e}")
        return row
    for k in ("E_front_brake_kJ", "E_rear_brake_kJ"):
        ev[k] = np.nan
    for i, r in ev.iterrows():
        w = (m["t"] >= r.t_start) & (m["t"] <= r.t_end)
        ev.loc[i, "E_front_brake_kJ"] = _trapz(m.loc[w, "P_front_W"], m.loc[w, "t"]) / 1e3
        ev.loc[i, "E_rear_brake_kJ"] = _trapz(m.loc[w, "P_rear_W"], m.loc[w, "t"]) / 1e3
    row.update(E_front_brake_kJ=_trapz(m["P_front_W"], m["t"]) / 1e3,
               E_rear_brake_kJ=_trapz(m["P_rear_W"], m["t"]) / 1e3,
               T_front_model_peak_C=m["T_front_C"].max(), T_rear_model_peak_C=m["T_rear_C"].max())
    print(f"\nRotor model ({Path(cfg_path).name}): {row['E_front_brake_kJ']:.0f} kJ into each front brake, "
          f"{row['E_rear_brake_kJ']:.0f} kJ into each rear; from 25 C the rotors would peak at "
          f"{row['T_front_model_peak_C']:.0f} C front / {row['T_rear_model_peak_C']:.0f} C rear")
    try:
        chk = B.rotor_heat_check(df, veh)
    except MissingDataError:
        m.to_csv(out / "rotor_thermal.csv", index=False)
        return row
    for a in ("front", "rear"):
        if a in chk:
            r = chk[a]
            row[f"heat_scale_{a}"] = r["heat_scale"]
            print(f"  {a} rotor measured peak {r['peak_meas_C']:.0f} C, model {r['peak_model_C']:.0f} C; "
                  f"the measurement fits with {r['heat_scale']:.2f} x the modeled heat (rms {r['rms_scaled_C']:.1f} C)")
    if "front_share_from_heat" in chk:
        row["front_share_from_heat_pct"] = 100 * chk["front_share_from_heat"]
        print(f"  front brake share: {100 * chk['front_share_from_heat']:.0f} % by rotor heat (equal rotors front and rear "
              f"assumed) vs {100 * chk['front_share_model']:.0f} % in the brake model")
    chk["model"].to_csv(out / "rotor_thermal.csv", index=False)
    plot_rotor_thermal(chk, title, out / "rotor_thermal.png")
    return row


# ----------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("xrk", type=Path, nargs="+", help="one or more .xrk/.xrz files")
    ap.add_argument("--fs", type=float, default=50.0, help="resample rate [Hz]")
    ap.add_argument("--threshold", type=float, default=3.0, help="front pressure that counts as braking [bar]")
    ap.add_argument("--out", type=Path, default=None, help="output folder (default results/brakes/<log>)")
    ap.add_argument("--config", type=Path, default=None, help="car config: adds brake energy and rotor temperatures")
    ap.add_argument("--no-zero", action="store_true", help="don't remove the brake pressure zero offset")
    ap.add_argument("--show", action="store_true", help="open the plot windows")
    ap.add_argument("--all-channels", action="store_true", help="print every channel, not just the count")
    a = ap.parse_args(argv)

    import matplotlib
    if not a.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = []
    for path in a.xrk:
        df, ev, fit, row = analyze(path, a)
        rows.append(row)
        if not a.show:
            plt.close("all")
    if len(rows) > 1:
        summ = pd.DataFrame(rows)
        dest = (a.out or ROOT / "results" / "brakes") / "summary.csv"
        dest.parent.mkdir(parents=True, exist_ok=True)
        summ.to_csv(dest, index=False)
        print("\n================ SUMMARY ================")
        with pd.option_context("display.width", 200, "display.max_columns", None):
            print(summ.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
        print(f"\nSaved {dest}")
    if a.show:
        plt.show()


def analyze(path, a):
    """Run the full analysis on one file. Returns (frame, events, fit, summary row)."""
    log, info = load_xrk(path)
    a_out = a.out / path.stem if (a.out and len(a.xrk) > 1) else a.out
    md = getattr(log, "metadata", {}) or {}
    title = f"{md.get('Vehicle', '')} {md.get('Session', '')} {md.get('Log Date', '')} {md.get('Log Time', '')}".strip()
    title = title or path.stem
    out = a_out or ROOT / "results" / "brakes" / re.sub(r"[^\w.-]+", "_", path.stem)
    out.mkdir(parents=True, exist_ok=True)

    print(f"\n{path.name}\n  {title}  |  series: {md.get('Series', '')}  |  {len(info)} channels")
    if a.all_channels:
        with pd.option_context("display.max_rows", None, "display.width", 140):
            print(info.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    info.to_csv(out / "channels.csv", index=False)

    df, notes = build_frame(log, info, fs=a.fs, zero_pressure=not a.no_zero)
    print(f"  {df['t'].iloc[0]:.1f}-{df['t'].iloc[-1]:.1f} s at {a.fs:g} Hz, "
          f"{df['dist'].iloc[-1]:.0f} m driven, top speed {3.6 * df['v'].max():.1f} km/h")
    for n in notes:
        print("  -", n)

    ev = find_events(df, a.threshold)
    fit = fit_brake_gain(df, a.threshold)
    braking_s = (df["p_f"] > a.threshold).mean() * (df["t"].iloc[-1] - df["t"].iloc[0])
    print(f"\nBraking: {len(ev)} events, {braking_s:.1f} s on the brakes, "
          f"peak front {df['p_f'].max():.1f} bar"
          + (f", peak rear {df['p_r'].max():.1f} bar" if "p_r" in df else "")
          + f", peak decel {-df['ax_speed'].min():.2f} g (speed) "
          + (f"/ {-df['ax_imu'].min():.2f} g (IMU)" if "ax_imu" in df else ""))
    if "gain_g_per_bar" in fit:
        print(f"  brake gain     {fit['gain_g_per_bar']:.4f} g/bar front  (offset {fit['gain_offset_g']:+.2f} g)")
    if "rear_per_front" in fit:
        bias = 100 / (1 + fit["rear_per_front"])
        print(f"  hydraulic bias rear = {fit['rear_per_front']:.2f} x front  ->  ~{bias:.0f} % front pressure")
    if len(ev):
        cols = [c for c in ("event", "t_start", "duration_s", "v_entry_kph", "v_exit_kph", "p_f_peak_bar",
                            "p_r_peak_bar", "bias_front_pct", "decel_peak_g", "front_lock_pct") if c in ev]
        print()
        print(ev[cols].to_string(index=False, float_format=lambda v: f"{v:.2f}"))

    thermal = rotor_thermal(df, ev, a.config, title, out) if getattr(a, "config", None) and len(ev) else {}
    df.to_csv(out / "resampled.csv", index=False)
    ev.to_csv(out / "braking_events.csv", index=False)
    pd.Series(fit).to_csv(out / "brake_fit.csv", header=["value"])
    plot_overview(df, ev, title, out / "overview.png")
    plot_analysis(df, ev, fit, title, out / "brake_analysis.png", a.threshold)
    plot_map(df, ev, title, out / "track_map.png")
    print(f"\nSaved plots + CSVs to {out.relative_to(ROOT) if out.is_relative_to(ROOT) else out}")
    valid = df["v"].notna() & df["p_f"].notna()
    row = dict(log=path.stem, vehicle=md.get("Vehicle", ""), date=md.get("Log Date", ""),
               duration_s=df["t"].iloc[-1] - df["t"].iloc[0], valid_pct=100 * valid.mean(),
               events=len(ev), braking_s=braking_s, p_f_peak=df["p_f"].max(),
               p_r_peak=df["p_r"].max() if "p_r" in df else np.nan,
               front_bias_pct=100 / (1 + fit["rear_per_front"]) if "rear_per_front" in fit else np.nan,
               decel_peak_speed_g=-df["ax_speed"].min(),
               decel_peak_imu_g=-df["ax_imu"].min() if "ax_imu" in df else np.nan,
               gain_g_per_bar=fit.get("gain_g_per_bar", np.nan),
               imu_axis_fixed="ax_imu" in df, **thermal)
    return df, ev, fit, row


if __name__ == "__main__":
    main()
