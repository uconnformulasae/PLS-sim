"""Autocross track (center line + cone corridor) from the logged Michigan 2026 runs.

The map-digitized autocross track was drawn from the pre-event course map ("subject to change"): about the right
length, but its line sits 4-6 m (up to 40 m) off where the cones were set out, and it had no cone corridor, so the
optimal lap used a constant width instead of the cones. This rebuilds the track from the AiM GPS of every full
autocross run (the logged runs are ~800 m from launch to rest: ~695 m of course, then ~100 m of run-out):

  1. each run's GPS (10 Hz) in one local frame, from launch to the finish line (where every driver is flat out
     and then starts the stop, the same spot on every run to a few meters);
  2. per-run GPS offsets removed: a rigid fit of each run to the fastest one, then each run's slowly wandering
     GPS bias (a run 1-2 m to one side corner after corner is the GPS, not the driver);
  3. center line = the fastest run (smoothed for GPS noise): a line that threads every cone;
  4. corridor = the envelope of all runs about that center line, widened by half the car's overall width
     (the whole car was inside the cones on every run, and every run passed each cone on the same side), except
     in the slalom, where the runs' weaves are a few meters out of phase in the 10 Hz GPS and their envelope would
     be a straight lane: there the car is held to the fastest run's own weaving line (+-0.5 m); each half width
     is at least MIN_HALF (half the car + 0.6 m) on the straights and the outside of a corner, but only half the
     car + 0.1 m on the inside of a corner (radius under 40 m), where the apex cone is - the slalom's weave apexes
     included, where this overrides the +-0.5 m hold;
  5. checked against the gyro: the line's curvature follows the reference run's yaw rate / speed, slalom included. - a stand-in for the cone map that is never wider than
     the drivers used (``fsae_vd.track.boundaries_from_lines`` does the same for a ready-made reference line).

    python tools/tracks/track_from_logs.py            # writes data/tracks/ic_tracks2026/autocross_2026.csv
    python tools/tracks/track_from_logs.py --plot     # and a check figure next to it
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d, maximum_filter1d, minimum_filter1d

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/tracks/ic_tracks2026/autocross_2026.csv"

# (log, t_start, t_end) of every full autocross run [s, logger time]; the moving part is found inside
RUNS = [("2026_MIS_AutoX_Jack_2540.xrk", 40.0, 97.0),
        ("2026_MIS_AutoX_Jack_2540.xrk", 104.0, 160.0),
        # Finn 90-158 s left out: spun and stopped ~445 m in, off the line
        ("2026_MIS_AutoX_Finn_2539.xrk", 166.0, 224.0),
        ("2026_MIS_AutoX_Finn_2539.xrk", 249.0, 309.0)]
V_MOVING = 3.0          # m/s: start / finish of a run
DS = 0.5                # m
GPS_SIGMA = 1.0         # m: smoothing of the center line (GPS noise, 10 Hz)
EDGE_WINDOW = 3.0       # m: the envelope is held this far either side (a cone gate, not a single GPS sample)
MIN_HALF = 1.3          # m: floor of each half width: car half width (0.69) + cone margin (0.1) + 0.5 m of line choice
BIAS_SIGMA = 7.0        # m: slow GPS offset of each run removed above this (~45 m wavelength)
SLALOM_SPREAD = 1.5     # m: runs further apart than this once their GPS bias is removed (elsewhere median 0.3 m, 90 % < 0.9 m) = weaves out of phase
SLALOM_WINDOW = 20.0    # m: ... held over a cone pitch either side
SLALOM_HALF = 0.5       # m: car-center freedom about the fastest run's line there
APEX_KAPPA = 1.0 / 40.0  # 1/m: a corner (radius under 40 m, slalom weaves included): its inside edge is the apex cone
INSIDE_FREE = 0.1       # m: floor of the inside half width beyond half the car (GPS tolerance only, no line choice):
                        #   the fastest run already took the apex, so MIN_HALF's 0.5 m there would cut the cone


def car_half_width(cfg) -> float:
    """Half the car's overall width: the wider track plus one tire width."""
    g = cfg.geometry
    return 0.5 * (max(g.track_front, g.track_rear) + float(cfg.tires.width or 0.19))


def _xy(lat, lon, lat0, lon0):
    R = 6378137.0
    return np.radians(lon - lon0) * R * np.cos(np.radians(lat0)), np.radians(lat - lat0) * R


def load_runs(logs_dir: Path):
    from fsae_vd.io_data import load_log
    cache, runs, ref0 = {}, [], None
    for name, a, b in RUNS:
        if name not in cache:
            L = load_log(logs_dir / name)
            t = L["lat"].t
            lat, lon = L["lat"].x, np.interp(t, L["lon"].t, L["lon"].x)
            v = np.interp(t, L["speed_gps"].t, L["speed_gps"].x)
            ok = np.isfinite(lat) & (np.abs(lat) > 1)
            cache[name] = (t[ok], lat[ok], lon[ok], v[ok], L["yaw_rate"].t, L["yaw_rate"].x,
                           L["speed_gps"].t, L["speed_gps"].x)
        t, lat, lon, v, ty, yaw, tv, vg = cache[name]
        if ref0 is None:
            ref0 = (float(np.median(lat)), float(np.median(lon)))
        m = (t >= a) & (t <= b)
        mov = np.flatnonzero(v[m] > V_MOVING)
        i0, i1 = mov[0], mov[-1] + 1
        x, y = _xy(lat[m][i0:i1], lon[m][i0:i1], *ref0)
        step = np.r_[0.0, np.hypot(np.diff(x), np.diff(y))]
        keep = step < 6.0                                  # drop GPS jumps (> 60 m/s)
        vv = gaussian_filter1d(v[m][i0:i1], 3)[keep]
        k = vv.size - 1                       # the last speed peak: flat out over the finish line, then the stop
        while k > 0 and vv[k - 1] >= vv[k] - 0.02:
            k -= 1
        my = (ty >= t[m][i0]) & (ty <= t[m][i1 - 1])
        runs.append({"name": f"{name.split('_')[3]} {t[m][i0]:.0f}-{t[m][i1 - 1]:.0f} s",
                     "x": x[keep], "y": y[keep], "t": t[m][i0:i1][keep], "peak": (x[keep][k], y[keep][k], vv[k]),
                     # gyro path curvature, + left (the AiM yaw rate is + clockwise): kappa = -r / v
                     "t_imu": ty[my], "kappa_imu": -yaw[my] / np.maximum(np.interp(ty[my], tv, vg), V_MOVING)})
    # finish line: where the drivers start the stop (median of the last speed peaks of the runs that crossed it at
    # speed); every run is cut at its closest pass in its last third - the ~100 m run-out is not part of the course
    peaks = np.array([r["peak"] for r in runs])
    fast = peaks[:, 2] > 15.0
    fin = np.median(peaks[fast, :2], axis=0)
    ends = peaks[fast, :2]
    starts = np.array([[r["x"][0], r["y"][0]] for r in runs])
    for r in runs:
        n = r["x"].size
        k = int(2 * n / 3) + int(np.argmin(np.hypot(r["x"][2 * n // 3:] - fin[0], r["y"][2 * n // 3:] - fin[1])))
        r["x"], r["y"], r["t"] = r["x"][:k + 1], r["y"][:k + 1], r["t"][:k + 1]
        r["time"] = float(r["t"][-1] - r["t"][0])
    print(f"start spread {np.ptp(starts, axis=0).round(1)} m, finish at {fin.round(1)} (last speed peaks of "
          f"{int(fast.sum())} runs, spread {np.ptp(ends, axis=0).round(1)} m); start to finish "
          + ", ".join(f"{r['time']:.2f} s" for r in runs))
    return runs


def resample(x, y, ds=DS):
    s = np.r_[0.0, np.cumsum(np.hypot(np.diff(x), np.diff(y)))]
    u = np.arange(0.0, s[-1], ds)
    return u, np.interp(u, s, x), np.interp(u, s, y)


def project(cx, cy, cs, x, y, window=40.0):
    """(s, n) of the ordered points x, y on the polyline cx, cy (arc length cs), searching only near the point's
    expected distance so the out and back legs, which pass close to each other, are never confused."""
    hx, hy = np.gradient(cx), np.gradient(cy)
    hn = np.hypot(hx, hy)
    hx, hy = hx / hn, hy / hn
    d = np.r_[0.0, np.cumsum(np.hypot(np.diff(x), np.diff(y)))]
    expect = d / d[-1] * cs[-1]
    s_out, n_out = np.empty(x.size), np.empty(x.size)
    for k in range(x.size):
        j0, j1 = np.searchsorted(cs, expect[k] - window), np.searchsorted(cs, expect[k] + window)
        j = j0 + int(np.argmin((cx[j0:j1] - x[k]) ** 2 + (cy[j0:j1] - y[k]) ** 2))
        dx, dy = x[k] - cx[j], y[k] - cy[j]
        s_out[k] = cs[j] + dx * hx[j] + dy * hy[j]
        n_out[k] = -dx * hy[j] + dy * hx[j]
    return s_out, n_out


def rigid_fit(src, dst):
    """Rotation + translation taking the points src onto their partners dst (least squares)."""
    ma, mb = src.mean(0), dst.mean(0)
    U, _, Vt = np.linalg.svd((src - ma).T @ (dst - mb))
    D = np.diag([1.0, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    return R, mb - ma @ R.T


def gyro_check(ref, cs, cx, cy):
    """rms difference [1/m] between the line's curvature and the reference run's gyro curvature (yaw rate / speed),
    away from the far hairpin's low-speed part where the yaw-rate sensor reads low: a check that the line keeps the
    slalom weaves (the GPS line does; a heavily smoothed one would not)."""
    hd = np.unwrap(np.arctan2(np.gradient(cy), np.gradient(cx)))
    k_line = np.gradient(hd, cs)
    d_ref = np.r_[0.0, np.cumsum(np.hypot(np.diff(ref["x"]), np.diff(ref["y"])))]
    d_ref *= cs[-1] / d_ref[-1]
    m = (ref["t_imu"] >= ref["t"][0]) & (ref["t_imu"] <= ref["t"][-1])
    s_imu = np.interp(ref["t_imu"][m], ref["t"], d_ref)
    o = np.argsort(s_imu, kind="stable")
    k_imu = gaussian_filter1d(np.interp(cs, s_imu[o], ref["kappa_imu"][m][o]), 1.0 / DS, mode="nearest")
    k_line = gaussian_filter1d(k_line, 1.0 / DS, mode="nearest")
    ok = np.abs(k_line) < 0.12
    return float(np.sqrt(np.mean((k_line - k_imu)[ok] ** 2))), float(np.std(k_imu[ok]))


def build(runs, half_car):
    """Center line = the fastest run (a line that threads every cone); corridor = the envelope of all runs about it.
    Every run passes each cone on the same side, so at any distance the band between the runs holds no cone: the
    envelope (widened by half the car) is inside the cones - never wider than the drivers used, so it is a
    conservative stand-in for the cone map (where the runs differ most, ~520-640 m, Jack's fastest run took a
    nearly straight line that the others weaved across, so the width there is real)."""
    ref = min(runs, key=lambda r: r["time"])
    cs, cx, cy = resample(ref["x"], ref["y"])
    cx, cy = gaussian_filter1d(cx, GPS_SIGMA / DS, mode="nearest"), gaussian_filter1d(cy, GPS_SIGMA / DS, mode="nearest")
    cs, cx, cy = resample(cx, cy)
    offs = []
    for r in runs:
        for _k in range(5):                                        # remove each run's GPS offset (ICP)
            s, n = project(cx, cy, cs, r["x"], r["y"])
            if r is ref:
                break
            px, py = np.interp(s, cs, cx), np.interp(s, cs, cy)
            R, t = rigid_fit(np.c_[r["x"], r["y"]], np.c_[px, py])
            P = np.c_[r["x"], r["y"]] @ R.T + t
            r["x"], r["y"] = P[:, 0], P[:, 1]
        o = np.argsort(s, kind="stable")
        n_r = np.interp(cs, s[o], n[o])
        # GPS bias: a run's position error wanders slowly (1-2 m over tens of seconds), so a run sitting off the
        # reference by the same amount corner after corner is the GPS, not the driver; line choices change corner
        # to corner. Remove each run's slow offset (wavelengths above ~BIAS_SIGMA * 2 pi)
        if r is not ref:
            n_r = n_r - gaussian_filter1d(n_r, BIAS_SIGMA / DS, mode="nearest")
        offs.append(n_r)
    offs = np.array(offs)
    w = int(round(EDGE_WINDOW / DS))
    hi = maximum_filter1d(offs.max(0), 2 * w + 1, mode="nearest")
    lo = minimum_filter1d(offs.min(0), 2 * w + 1, mode="nearest")
    # slalom: the runs' weaves are a few meters out of phase in the GPS (10 Hz, a 1.5 s weave), so their envelope
    # overlaps into a straight lane the cones do not allow (every driver was at ~16 m/s there): hold the car to the
    # fastest run's own weaving line where the runs spread wider than GPS noise + line choice
    spread = maximum_filter1d(offs.max(0) - offs.min(0), int(round(SLALOM_WINDOW / DS)) | 1, mode="nearest")
    slalom = spread > SLALOM_SPREAD
    hi = np.where(slalom, SLALOM_HALF, hi)
    lo = np.where(slalom, -SLALOM_HALF, lo)
    # MIN_HALF (0.5 m of line choice) only on the outside of a corner and on the straights: on the inside the apex
    # cone is at the drivers' line, so the floor there is half the car + GPS tolerance (else the optimal lap cuts
    # every apex and flattens the slalom by ~0.6 m)
    hd = np.unwrap(np.arctan2(np.gradient(cy), np.gradient(cx)))
    kap = gaussian_filter1d(np.gradient(hd, cs), GPS_SIGMA / DS, mode="nearest")
    corner = np.abs(kap) > APEX_KAPPA
    inside_floor = half_car + INSIDE_FREE
    wl = np.maximum(hi + half_car, np.where(corner & (kap > 0), inside_floor, MIN_HALF))
    wr = np.maximum(-lo + half_car, np.where(corner & (kap < 0), inside_floor, MIN_HALF))
    # in the slalom the +-SLALOM_HALF hold would otherwise win on the inside too (max above): the optimal lap then
    # sat on that +0.5 m at every weave apex and took the slalom at ~16 m/s against ~12 m/s on the fastest line,
    # 0.8 s of the full-width lap's 2.5 s gain on the center line; the apex cone is at the line there as anywhere
    wl = np.where(slalom & corner & (kap > 0), inside_floor, wl)
    wr = np.where(slalom & corner & (kap < 0), inside_floor, wr)
    return cs, cx, cy, wl, wr, offs, slalom


def write(path, cs, cx, cy, wl, wr):
    from fsae_vd.track import from_xy
    tr = from_xy(cx, cy, DS, 0.02, "autocross_2026", closed=False, w_left=wl, w_right=wr)   # already smooth
    h = tr.heading()
    k = np.asarray(tr.kappa, float)
    with np.errstate(divide="ignore"):
        rad = np.where(np.abs(k) > 1e-9, 1.0 / k, np.inf)
    df = pd.DataFrame({"s_m": np.round(tr.s, 3), "x_m": np.round(tr.x, 3), "y_m": np.round(tr.y, 3),
                       "heading_rad": np.round(h, 5), "curvature_1pm": np.round(k, 6), "radius_m": np.round(rad, 2),
                       "w_left_m": np.round(tr.w_left, 3), "w_right_m": np.round(tr.w_right, 3)})
    df.to_csv(path, index=False)
    return tr


def main(argv=None):
    import sys
    sys.path.insert(0, str(ROOT))
    from fsae_vd import load_config
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--plot", action="store_true")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args(argv)
    cfg = load_config(ROOT / "configs/ct17_baseline.yaml")
    half_car = car_half_width(cfg)
    runs = load_runs(ROOT / "data/logs")
    cs, cx, cy, wl, wr, offs, slalom = build(runs, half_car)
    tr = write(a.out, cs, cx, cy, wl, wr)
    spread = offs.max(0) - offs.min(0)
    ref = min(runs, key=lambda r: r["time"])
    rms, k_std = gyro_check(ref, tr.s, np.asarray(tr.x), np.asarray(tr.y))
    held = np.flatnonzero(np.diff(np.r_[0, slalom.astype(int), 0]))
    print(f"curvature against the gyro: rms {rms:.4f} 1/m (gyro curvature itself: std {k_std:.4f} 1/m); slalom "
          f"(held to the fastest line +-{SLALOM_HALF} m) at s = "
          + ", ".join(f"{cs[a]:.0f}-{cs[b - 1]:.0f}" for a, b in zip(held[::2], held[1::2])) + " m")
    print(f"{len(runs)} runs ({', '.join(r['name'] for r in runs)})")
    print(f"center line {tr.length:.0f} m; corridor width median {np.median(wl + wr):.2f} m "
          f"(5-95 %: {np.percentile(wl + wr, 5):.2f}-{np.percentile(wl + wr, 95):.2f} m); runs spread median "
          f"{np.median(spread):.2f} m; car half width {half_car:.3f} m -> {a.out}")
    if a.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        xl, yl, xr, yr = tr.edges()
        th = -np.arctan2(tr.y[len(tr.y) // 2] - tr.y[0], tr.x[len(tr.x) // 2] - tr.x[0])   # course laid flat
        rot = lambda x, y: (x * np.cos(th) - y * np.sin(th), x * np.sin(th) + y * np.cos(th))
        fig, ax = plt.subplots(figsize=(22, 6))
        for r in runs:
            ax.plot(*rot(r["x"], r["y"]), lw=0.7, alpha=0.8, label=r["name"])
        ax.plot(*rot(tr.x, tr.y), "k--", lw=0.8)
        ax.plot(*rot(xl, yl), "k", lw=1.0)
        ax.plot(*rot(xr, yr), "k", lw=1.0)
        ax.set_aspect("equal")
        ax.legend(fontsize=8)
        fig.savefig(Path(a.out).with_suffix(".png"), dpi=110, bbox_inches="tight")


if __name__ == "__main__":
    main()
