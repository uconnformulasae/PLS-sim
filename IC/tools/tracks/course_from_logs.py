"""A closed course (endurance or any lapped test track) from the GPS of logged laps, named by the test date.

Test-day courses are all different, so each one is its own file in its own test-day folder (the convention in
configs/tracks/README.md):

    data/tracks/testday_<YYYY-MM-DD>/<event>_test_<YYYY-MM-DD>.csv

and runs with  TRACK_SET = "data/tracks/testday_<YYYY-MM-DD>"  (the event is found from the file name).

    python tools/tracks/course_from_logs.py data/logs/2026_MIS_Endurance_Finn_2567.xrk data/logs/2026_MIS_Endurance_Jack_Part1_2569.xrk
    python tools/tracks/course_from_logs.py <logs...> --event endurance --date 2026-05-16 --plot

How (built for logs whose GPS has gaps: the 2026 endurance logs hold a fix for only 6-13 % of the time):
  1. every log's own GPS fixes, without no-fix samples (0 or far-off values) and position jumps faster than
     45 m/s, in one local frame;
  2. laps from an automatic start/finish gate (fsae_vd.processing.auto_gate_laps); each fix inside a lap gets a
     lap phase (time into the lap / lap time) - the laps fill one another's GPS gaps;
  3. a first center line: the median fix in each phase bin, a closed smoothing spline through it;
  4. refined: every running fix of every log (out / in laps and logs without a full lap too) near the line is
     projected onto it, and each station of the line is moved by the median lateral offset of the fixes in its
     SEG meters (interpolated between); five passes, the capture radius shrinking from 30 to 8 m;
  5. where no log has a fix for more than GAP_WARN meters the line is a straight chord there: reported, so a
     course with big holes is not taken for the real thing.
The width is the rules' minimum endurance corridor (4.5 m) unless --width is given: GPS alone does not see cones.
"""
from __future__ import annotations

import argparse
import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

DS = 0.5            # m, output resolution
SEG = 2.5           # m, refit bin along the line
REFIT_SIGMA = 0.3   # m, smoothing of each refit (its points are medians of the fixes in a bin)
PROJ_MAX = 8.0      # m, fixes farther than this from the line (pit lane, paddock) are not part of the course
GAP_WARN = 40.0     # m, stretch with no fix from any log
V_JUMP = 45.0       # m/s, faster position jumps are GPS glitches
V_RUN = 5.0         # m/s, slower fixes are the pits / grid, not the course
PROJ_STEPS = (30.0, 20.0, 12.0, 8.0, 8.0)   # m, capture radius of each refit pass (the first line cuts corners)
POS_SIGMA = 2.0     # m, smoothing of the pooled fixes (their rms scatter about the line)


def gps_fixes(log):
    """(t, lat, lon) of the good fixes of one log taken while the car runs (> V_RUN: not the pits or the grid)."""
    la, lo = log.channels["lat"], log.channels["lon"]
    t = la.t
    lat, lon = la.x, np.interp(t, lo.t, lo.x) if lo.t.size != t.size else lo.x
    ok = np.isfinite(lat) & np.isfinite(lon) & (np.abs(lat) > 1) & (np.abs(lon) > 1)
    if "speed_gps" in log.channels:
        sp = log.channels["speed_gps"]
        ok &= np.interp(t, sp.t, np.nan_to_num(sp.x)) > V_RUN
    if ok.sum() < 10:
        return t[:0], lat[:0], lon[:0]
    ok &= (np.abs(lat - np.median(lat[ok])) < 0.02) & (np.abs(lon - np.median(lon[ok])) < 0.02)
    return t[ok], lat[ok], lon[ok]


def drop_jumps(t, x, y):
    keep = np.ones(t.size, bool)
    last = 0
    for i in range(1, t.size):
        if np.hypot(x[i] - x[last], y[i] - y[last]) > V_JUMP * max(t[i] - t[last], 0.05):
            keep[i] = False
        else:
            last = i
    return keep


def log_date(log, path):
    d = (log.meta or {}).get("Log Date") or (log.meta or {}).get("Date") or ""
    for fmt in ("%m/%d/%Y", "%d/%m/%Y", "%Y-%m-%d"):
        try:
            return datetime.strptime(str(d).strip(), fmt).strftime("%Y-%m-%d")
        except ValueError:
            pass
    return datetime.fromtimestamp(Path(path).stat().st_mtime).strftime("%Y-%m-%d")


def closed_line(px, py, pos_sigma=POS_SIGMA):
    from fsae_vd.track import from_xy
    return from_xy(px, py, DS, pos_sigma, "course", closed=True)


def project(tr, x, y, window=None):
    """Nearest station of the line for each point: (s, signed lateral offset)."""
    X, Y, S = np.asarray(tr.x), np.asarray(tr.y), np.asarray(tr.s)
    s_out, n_out = np.empty(x.size), np.empty(x.size)
    h = tr.heading()
    for i in range(x.size):
        d2 = (X - x[i]) ** 2 + (Y - y[i]) ** 2
        j = int(np.argmin(d2))
        s_out[i] = S[j]
        n_out[i] = -(x[i] - X[j]) * np.sin(h[j]) + (y[i] - Y[j]) * np.cos(h[j])
    return s_out, n_out


def ecu_lap_lengths(path, laps, powertrain=ROOT / "configs/ct17_powertrain.yaml", vehicle=ROOT / "configs/ct17_baseline.yaml"):
    """Each lap's distance from the engine ECU (logged without gaps, unlike the GPS and IMU of the 2026 endurance
    logs): v = rpm / (primary * gear * final) * 2 pi r_roll / 60 with the car's gearing. An independent check of
    the course length. [] if the log has no rpm / gear channels."""
    import contextlib
    import io
    import yaml
    try:
        from libxrk import aim_xrk
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            X = aim_xrk(str(path))
        ch = lambda n: (np.asarray(X.channels[n].column("timecodes")) / 1000, np.asarray(X.channels[n].column(n), float))
        tr, rpm = ch("S8_RPM")
        tg, gr = ch("S8_gear")
    except Exception:  # noqa: BLE001  (not an AiM log, or no ECU channels)
        return []
    P = yaml.safe_load(open(powertrain))
    V = yaml.safe_load(open(vehicle))
    gb, fd = P["gearbox"], P["final_drive"]
    r_in = float(str(V["tires"]["tire_radius"]).split()[0]) if "tires" in V else 8.0
    r = r_in * 0.0254 * float((P.get("wheels") or {}).get("rolling_radius_factor", 0.975))
    G = np.asarray(gb["gear_ratios"], float)
    gear = np.interp(tr, tg, gr) - float(gb.get("gear_channel_offset", 0))
    gi = np.clip(np.round(gear).astype(int), 1, G.size)
    v = rpm / (float(gb["primary_ratio"]) * G[gi - 1] * fd["rear_sprocket"] / fd["front_sprocket"]) * 2 * np.pi * r / 60
    v[gear < 0.5] = 0.0                                  # neutral
    s = np.r_[0, np.cumsum(0.5 * (v[1:] + v[:-1]) * np.diff(tr))]
    return [float(np.interp(b, tr, s) - np.interp(a, tr, s)) for a, b in laps]


def build(paths):
    import fsae_vd as vd
    from fsae_vd import processing as prc
    logs = []
    for p in paths:
        log = vd.load_log(p)
        t, lat, lon = gps_fixes(log)
        pl = vd.process_log(log)
        laps = pl.laps
        if not laps:
            laps, _ = prc.reject_outlier_laps(prc.auto_gate_laps(pl.df))
        logs.append({"path": Path(p), "log": log, "t": t, "lat": lat, "lon": lon, "laps": laps})
    lat0 = np.median(np.concatenate([L["lat"] for L in logs]))
    lon0 = np.median(np.concatenate([L["lon"] for L in logs]))
    R = 6378137.0
    for L in logs:
        L["x"] = np.radians(L["lon"] - lon0) * R * np.cos(np.radians(lat0))
        L["y"] = np.radians(L["lat"] - lat0) * R
        k = drop_jumps(L["t"], L["x"], L["y"])
        for c in ("t", "x", "y"):
            L[c] = L[c][k]
    # 2-3: first line from lap phase
    ph, px, py = [], [], []
    for L in logs:
        for a, b in L["laps"]:
            m = (L["t"] >= a) & (L["t"] < b)
            ph.append((L["t"][m] - a) / (b - a)); px.append(L["x"][m]); py.append(L["y"][m])
    if not ph:
        raise SystemExit("no full lap in any log: a closed course needs at least one lap through an automatic gate")
    ph, px, py = map(np.concatenate, (ph, px, py))
    nb = int(np.clip(ph.size / max(sum(len(L["laps"]) for L in logs), 1) / 3, 300, 2000))   # ~3 fixes per bin
    cx, cy = [], []
    for k in range(nb):
        m = (ph >= k / nb) & (ph < (k + 1) / nb)
        if m.sum():
            cx.append(np.median(px[m])); cy.append(np.median(py[m]))
    tr = closed_line(np.array(cx), np.array(cy), POS_SIGMA)
    # 4: refine on every fix near the line
    allx = np.concatenate([L["x"] for L in logs]); ally = np.concatenate([L["y"] for L in logs])
    in_lap = np.concatenate([np.any([(L["t"] >= a) & (L["t"] < b) for a, b in L["laps"]], axis=0) if L["laps"]
                             else np.zeros(L["t"].size, bool) for L in logs])
    for cap in PROJ_STEPS:
        s, n = project(tr, allx, ally)
        # fixes outside timed laps (out / in laps past the pit lane, logs with no full lap) join only once the
        # capture radius is narrow: in the wide first passes a pit-exit streak beside the course would pull a knot in
        near = (np.abs(n) < cap) & (in_lap | (cap <= 12.0))
        # move every station of the (smooth) line by the median lateral offset of the fixes near it, interpolated
        # round the loop between bins with fixes: the line stays smooth where no log has a fix
        Lt = tr.length
        edges = np.arange(0, Lt + SEG, SEG)
        idx = np.digitize(s[near], edges) - 1
        bc, bo = [], []
        for k in range(edges.size - 1):
            m = idx == k
            if m.any():
                bc.append(edges[k] + SEG / 2); bo.append(np.median(n[near][m]))
        bc, bo = np.array(bc), np.array(bo)
        S = np.asarray(tr.s)
        off = np.interp(S, np.r_[bc - Lt, bc, bc + Lt], np.r_[bo, bo, bo])
        h = tr.heading()
        # light smoothing only: the offsets are medians of many fixes, and smoothing the dense line again with the
        # raw-fix noise every pass would shave the slaloms and hairpins off (the course would come out short)
        tr = closed_line(np.asarray(tr.x) - off * np.sin(h), np.asarray(tr.y) + off * np.cos(h), REFIT_SIGMA)
    s, n = project(tr, allx, ally)
    near = np.abs(n) < PROJ_MAX
    ss = np.sort(s[near])
    gaps = np.diff(np.r_[ss, ss[0] + tr.length])
    holes = [(float(ss[i]), float(g)) for i, g in enumerate(gaps) if g > GAP_WARN]
    return tr, logs, {"n_fixes": int(near.sum()), "n_far": int((~near).sum()), "rms_offset_m": float(np.sqrt(np.mean(n[near] ** 2))),
                      "holes": holes, "lat0": float(lat0), "lon0": float(lon0)}


def write(path, tr, width, min_radius=4.5):
    """The track file. Curvature is capped at 1 / min_radius: where two GPS streaks (e.g. the pit exit at speed
    next to the course) meet, the fitted line can kink tighter than any corner the car drove."""
    from fsae_vd.track import from_xy
    tr = from_xy(tr.x, tr.y, DS, 0.02, Path(path).stem, closed=True, w_left=width / 2, w_right=width / 2)
    k = np.asarray(tr.kappa, float)
    capped = np.abs(k) > 1 / min_radius
    if capped.any():
        print(f"  curvature capped to radius {min_radius} m over {capped.sum() * DS:.0f} m (at s = "
              + ", ".join(f"{x:.0f}" for x in np.unique(np.round(np.asarray(tr.s)[capped], -1))) + " m)")
        k = np.clip(k, -1 / min_radius, 1 / min_radius)
        tr.kappa = k
    with np.errstate(divide="ignore"):
        rad = np.where(np.abs(k) > 1e-9, 1.0 / k, np.inf)
    pd.DataFrame({"s_m": np.round(tr.s, 3), "x_m": np.round(tr.x, 3), "y_m": np.round(tr.y, 3),
                  "heading_rad": np.round(tr.heading(), 5), "curvature_1pm": np.round(k, 6), "radius_m": np.round(rad, 2),
                  "w_left_m": np.round(tr.w_left, 3), "w_right_m": np.round(tr.w_right, 3)}).to_csv(path, index=False)
    return tr


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("logs", nargs="+", help="logged runs on the same course (.xrk, .xrz or .csv)")
    ap.add_argument("--event", default="endurance", help="event the course is for (file name prefix); default endurance")
    ap.add_argument("--date", help="test date YYYY-MM-DD (default: the first log's date)")
    ap.add_argument("--width", type=float, default=4.5, help="corridor width [m] (default 4.5, the rules' minimum)")
    ap.add_argument("--min-radius", type=float, default=4.5, help="smallest corner radius kept [m] (default 4.5)")
    ap.add_argument("--out", help="output .csv (default data/tracks/testday_<date>/<event>_test_<date>.csv)")
    ap.add_argument("--plot", action="store_true", help="also a check figure next to the .csv")
    a = ap.parse_args(argv)
    import fsae_vd as vd
    date = a.date or log_date(vd.load_log(a.logs[0]), a.logs[0])
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", date):
        raise SystemExit(f"--date must be YYYY-MM-DD, got {date!r}")
    out = Path(a.out) if a.out else ROOT / f"data/tracks/testday_{date}/{a.event}_test_{date}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    tr, logs, info = build(a.logs)
    tr = write(out, tr, a.width, a.min_radius)
    turn = np.degrees(np.sum(np.abs(tr.kappa[:-1]) * np.diff(tr.s)))
    net = np.degrees(np.sum(tr.kappa[:-1] * np.diff(tr.s)))
    print(f"{out.relative_to(ROOT) if out.is_relative_to(ROOT) else out}: {tr.length:.0f} m closed, width {a.width} m, "
          f"turning {turn:.0f} deg (net {net:+.0f}), tightest radius {1 / np.max(np.abs(tr.kappa)):.1f} m")
    for L in logs:
        print(f"  {L['path'].name}: {L['t'].size} GPS fixes, laps {[round(b - x, 2) for x, b in L['laps']]}")
    print(f"  {info['n_fixes']} fixes on the course (rms {info['rms_offset_m']:.2f} m from the line), {info['n_far']} more than {PROJ_MAX:.0f} m off it")
    ecu = [d for L in logs for d in ecu_lap_lengths(L["path"], L["laps"])]
    if ecu:
        med = float(np.median(ecu))
        print(f"  lap distance from the ECU (rpm x gearing): {', '.join(f'{d:.0f}' for d in ecu)} m -> this course is "
              f"{100 * (tr.length / med - 1):+.1f} % of it" + ("" if abs(tr.length / med - 1) < 0.03 else
              ": the GPS holes hide part of the lap (the straight chords are shorter than the road); treat lap times on "
              "this course as optimistic"))
    for s0, g in info["holes"]:
        print(f"  WARNING: no GPS fix from any log for {g:.0f} m from s = {s0:.0f} m: the line is a straight chord there")
    if a.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        xl, yl, xr, yr = tr.edges()
        fig, ax = plt.subplots(figsize=(10, 10))
        for L in logs:
            ax.plot(L["x"], L["y"], ".", ms=2, alpha=0.5, label=L["path"].stem)
        ax.plot(tr.x, tr.y, "k--", lw=0.8)
        ax.plot(xl, yl, "k", lw=0.8); ax.plot(xr, yr, "k", lw=0.8)
        ax.plot(tr.x[0], tr.y[0], "r^", ms=10, label="s = 0")
        ax.set_aspect("equal"); ax.legend(fontsize=8); ax.set_title(out.stem)
        fig.savefig(out.with_suffix(".png"), dpi=110, bbox_inches="tight")
    return out


if __name__ == "__main__":
    main()
