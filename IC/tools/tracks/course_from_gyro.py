"""Correct the 2026 endurance course where the logged gyro says the cones stood elsewhere than on the organizers' map.

    python tools/tracks/course_from_gyro.py             # rewrite data/tracks/endurance26_gyro.csv, then run course_from_map.py
    python tools/tracks/course_from_gyro.py --check     # the fit and its held-out checks, write nothing

Needs the two endurance logs (data/logs, not in the repository). Its result is a small file, the map's line and how far to move
it sideways, which course_from_map.py applies: the course itself can be rebuilt without the logs.

1. where the car was: the ECU's distance (engine speed x gearing, no gaps) placed on the course so that every lap has the same
   speed at the same place, and all laps' GPS fixes together lie on it. One lap's own fixes are not enough: they are missing for
   up to 80 s at a time, and a lap placed on them alone was 60 m off
2. what it drove: curvature = yaw rate / speed, from the stretches where the gyro works and agrees with the accelerometer
   (46 % of the course, 20 % of it more than once)
3. the correction: the smallest smooth sideways move of the map's line that has that curvature, held to the map (MAP_SIGMA) and to
   the GPS fixes (GPS_SIGMA). A pass may sit a few meters further along than step 1 says, and drift. Without gyro nothing moves
   beyond what a smooth join needs
   Held to the map like this it finds the curvature, which sets the speed, but moves the line only half to two thirds of the way
   (tests/test_course_from_map.py). Do not read cone positions from it

What it gives is the line the cars drove there, not the middle of the cones; the 4.5 m corridor is drawn round it.
Checks printed: every pass against a fit without it, every lap's GPS against a fit without it, and the logged speed, which the
sideways fit never sees: it should be low where the course curves.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import yaml
from scipy.ndimage import gaussian_filter1d as smooth1
from scipy.optimize import least_squares
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "tools" / "tracks")]
import course_from_map as M  # noqa: E402

LOGS = ("2026_MIS_Endurance_Finn_2567", "2026_MIS_Endurance_Jack_Part1_2569")
DS = 2.0                  # m, spacing of the correction
MAP_SIGMA = 0.5           # m, how far the course may lie from the map: 1 to 1.5 m fits the gyro no better and moves twice as far
GPS_SIGMA = 2.5           # m, a lap's fixes over 8 m
K_SIGMA = 0.008           # 1/m, gyro curvature
STIFF = 30.0              # smoothness of the move
WARP = np.arange(-12, 12.1, 0.5)    # m along the course, how far a gyro pass may sit from its placement
SHIFT = np.arange(-90, 91, 1.0)     # m along the course, how far a lap may sit from its own GPS fixes


def path(C, move, shifts):
    """The cheapest course through a table of costs (rows: along the lap, columns: shifts), ``move`` for each change by one column."""
    c, J = C[0].copy(), np.zeros(C.shape, int)
    for i in range(1, len(C)):
        z = np.stack([np.r_[1e9, c[:-1]] + move, c, np.r_[c[1:], 1e9] + move])
        w = z.argmin(0)
        J[i] = np.arange(c.size) + w - 1
        c = z[w, np.arange(c.size)] + C[i]
    p = np.zeros(len(C), int)
    p[-1] = c.argmin()
    for i in range(len(C) - 1, 0, -1):
        p[i - 1] = J[i, p[i]]
    return shifts[p]


class Line:
    """The map's course at DS and sideways moves of it."""

    def __init__(self, df):
        self.L = float(df["s_m"].iloc[-1])
        self.n = int(round(self.L / DS))
        self.h = self.L / self.n
        self.s = np.arange(self.n) * self.h
        self.X = np.c_[np.interp(self.s, df["s_m"], df["x_m"]), np.interp(self.s, df["s_m"], df["y_m"])]
        self.N = M.normals(self.X)

    def curvature(self, move):
        return M.curvature(self.X + self.N * np.asarray(move)[:, None])[2]

    def seen(self, move):                                              # as the gyro sees it, itself smoothed over 2 m
        return smooth1(self.curvature(move), 1.0, mode="wrap")

    def at(self, f, s):
        return np.interp(np.asarray(s) % self.L, np.r_[self.s, self.L], np.r_[f, f[0]])

    def wrap(self, d):
        return (np.asarray(d) + self.L / 2) % self.L - self.L / 2


# ============================================================================================ 1. where the car was
def read(name):
    """One log: time, speed and distance from the engine, and the raw gyro and lateral acceleration."""
    from libxrk import aim_xrk
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        X = aim_xrk(str(ROOT / f"data/logs/{name}.xrk"))
    ch = lambda c: (np.asarray(X.channels[c].column("timecodes")) / 1000, np.asarray(X.channels[c].column(c), float))
    P = yaml.safe_load((ROOT / "configs/ct17_powertrain.yaml").read_text())
    gb, fd = P["gearbox"], P["final_drive"]
    ratio = np.asarray(gb["gear_ratios"], float) * float(gb["primary_ratio"]) * fd["rear_sprocket"] / fd["front_sprocket"]
    (t, rpm), (tg, g) = ch("S8_RPM"), ch("S8_gear")
    u = np.arange(t[0], t[-1], 0.02)
    g = np.interp(u, tg, g) - float(gb.get("gear_channel_offset", 0))
    v = np.interp(u, t, rpm) / ratio[np.clip(np.round(g).astype(int), 1, ratio.size) - 1] * 2 * np.pi * 0.187 / 60   # m, tire slip taken off
    v[g < 0.5] = np.nan                                                # neutral
    ok = np.isfinite(v)
    v = smooth1(np.minimum(np.interp(u, u[ok], v[ok]), 32.0), 5)
    return {"u": u, "v": v, "D": np.r_[0, np.cumsum(v[1:] * 0.02)], "yaw": ch("YawRate"), "lat": ch("InlineAcc")}


def gps_on_map(ln):
    """Every log's GPS fixes in the course's frame: one rotation and shift for all."""
    import course_from_logs as CL
    _, logs, _ = CL.build([ROOT / f"data/logs/{n}.xrk" for n in LOGS])
    P, T = np.concatenate([np.c_[L["x"], L["y"]] for L in logs]), cKDTree(M.respace(ln.X, 0.5))
    turn = lambda a, p: p @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
    far = lambda q: T.query(turn(q[0], P) + q[1:])[0]
    best = min((least_squares(far, [a, *(ln.X.mean(0) - turn(a, P).mean(0))], loss="soft_l1", f_scale=10.0, x_scale=[0.02, 5, 5], max_nfev=40)
                for a in np.radians(np.arange(0, 360, 15))), key=lambda r: r.cost)
    q = least_squares(far, best.x, loss="cauchy", f_scale=2.0, x_scale=[0.02, 5, 5]).x
    return [(L["t"], turn(q[0], np.c_[L["x"], L["y"]]) + q[1:]) for L in logs]


def place(ln, logs, gps, passes=8, step=4.0):
    """Adds to every log ``at``: the station of every distance (counting on over the laps). Returns the usual speed at each station."""
    T = cKDTree(ln.X)
    for F, (t, xy) in zip(logs, gps):
        d, j = T.query(xy)
        ok = (d < 6) & (np.interp(t, F["u"], F["v"]) > 5)
        F["fix_D"], F["fix_s"], F["fix_xy"] = np.interp(t, F["u"], F["D"])[ok], ln.s[j][ok], xy[ok]
        near = d < 4
        e = np.unwrap(ln.wrap(ln.s[j] - np.interp(t, F["u"], F["D"]))[near] * 2 * np.pi / ln.L) * ln.L / 2 / np.pi
        e = np.array([np.median(e[max(0, i - 15):i + 16]) for i in range(e.size)])
        F["g"] = np.arange(0, F["D"][-1], step)
        F["st"] = F["g"] + np.interp(F["g"], np.interp(t, F["u"], F["D"])[near], e)
        F["vg"] = np.interp(F["g"], F["D"], F["v"])
        F["run"] = smooth1(F["vg"], 3) > 4

    def usual():
        V = []
        for F in logs:
            lap = np.floor(F["st"] / ln.L)
            for k in np.unique(lap[F["run"]]):
                m = (lap == k) & F["run"]
                if m.sum() * step >= 100:
                    V.append(np.interp(ln.s, np.maximum.accumulate(F["st"][m] % ln.L), F["vg"][m], left=np.nan, right=np.nan))
        med = np.nanmedian(np.array(V), 0)
        ok = np.isfinite(med)
        return np.interp(ln.s, ln.s[ok], med[ok], period=ln.L), float(np.nanmean(np.nanstd(V, 0)))
    for it in range(passes):
        med, _ = usual()
        for F in logs:
            C = np.stack([np.minimum(((ln.at(med, F["st"] + x) - F["vg"]) / 1.5) ** 2, 6) * F["run"] for x in SHIFT], 1)
            k = np.clip(np.round(F["fix_D"] / step).astype(int), 0, len(C) - 1)
            for i, b, s in zip(k, np.interp(F["fix_D"], F["g"], F["st"]), F["fix_s"]):
                C[i] += 0.5 * np.minimum((ln.wrap(b + SHIFT - s) / 3) ** 2, 4)
            F["st"] = F["st"] + smooth1(path(C, 2.0, SHIFT), 3)
        s = np.concatenate([F["fix_s"] for F in logs])
        e = ln.wrap(np.concatenate([np.interp(F["fix_D"], F["g"], F["st"]) for F in logs]) - s)
        if it < passes - 1:                                            # laps agree with one another: now all of them with all the fixes
            near = np.abs(ln.wrap(s[None] - ln.s[:, None])) < 30
            near &= np.abs(e) < 40
            c = np.array([np.median(e[m]) if m.sum() >= 4 else np.nan for m in near])
            ok = np.isfinite(c)
            c = smooth1(np.interp(ln.s, ln.s[ok], c[ok], period=ln.L), 10, mode="wrap")
            for F in logs:
                F["st"] = F["st"] - ln.at(c, F["st"])
    med, spread = usual()
    print(f"placement: the laps' speeds at one place differ by {spread:.2f} m/s, GPS fixes {np.median(np.abs(e)):.1f} m along the course (90 % within {np.percentile(np.abs(e), 90):.1f})")
    return med


# ============================================================================================ 2. what it drove
def gyro_passes(logs):
    """[(stations, curvature)] at 1 m of the stretches where the gyro works and the accelerometer agrees."""
    out = []
    for F in logs:
        t, y = F["yaw"]
        cut = np.r_[0, np.flatnonzero(np.diff(t) > 0.15) + 1, t.size]
        for a, b in zip(cut[:-1], cut[1:]):
            if t[b - 1] - t[a] < 1.5:
                continue
            tt = np.arange(t[a], t[b - 1], 0.05)
            v = np.interp(tt, F["u"], F["v"])
            if v.min() < 6:
                continue
            r = smooth1(-np.radians(np.interp(tt, t[a:b], y[a:b])), 2)
            lat = smooth1(np.interp(tt, *F["lat"]), 2) * 9.81
            if np.std(r * v) > 1:
                good = np.corrcoef(r * v, lat)[0, 1] >= 0.85
            else:                                                      # nearly straight: the two must be equally small (1.17: body roll)
                good = np.sqrt(np.mean((lat / 1.17 - r * v) ** 2)) < 1.5
            s = np.interp(np.interp(tt, F["u"], F["D"]), F["g"], F["st"])
            if good and np.all(np.diff(s) > 0):
                g = np.arange(s[0], s[-1], 1.0)
                out.append((g, np.interp(g, s, r / v)))
    return out


# ============================================================================================ 3. the correction
def gps_offsets(ln, logs):
    """[lap, station, meters left of the map's line], one row per lap and 8 m; their median, the antenna's and the frame's, taken off."""
    T, out = cKDTree(ln.X), []
    for i, F in enumerate(logs):
        d, j = T.query(F["fix_xy"])
        st = np.interp(F["fix_D"], F["g"], F["st"])
        ok = np.abs(ln.wrap(st - ln.s[j])) < 25
        off = np.sum((F["fix_xy"] - ln.X[j]) * ln.N[j], 1)
        key = np.c_[np.floor(st / ln.L) + 100 * i, ln.s[j] // 8]
        for k in np.unique(key[ok], axis=0):
            m = ok & np.all(key == k, 1)
            out.append((k[0], np.median(ln.s[j][m]), np.median(off[m])))
    out = np.array(out)
    out[:, 2] -= np.median(out[:, 2])
    return out


def drift(ln, seen, p):
    """How far along its placement a gyro pass has to sit to match the curvature ``seen``."""
    s, k = p
    return path(np.stack([((ln.at(seen, s + x) - k) / 0.01) ** 2 / 8 + (x / 4) ** 2 / 25 for x in WARP], 1), 1.5, WARP)


def fit(ln, passes, fixes, iterations=8):
    """Sideways move [m, left] at ln.s."""
    n, h = ln.n, ln.h
    eye = sp.identity(n, format="csr")
    F = sp.csr_matrix((np.ones(n), (np.arange(n), (np.arange(n) + 1) % n)), shape=(n, n))
    bend = (F - 2 * eye + F.T) / h ** 2                                 # curvature of a small sideways move
    jerk = (F - eye) / h @ bend * STIFF
    hold = np.sqrt(h / 10) / MAP_SIGMA
    at = np.round(fixes[:, 1] / h).astype(int) % n
    d = np.zeros(n)
    for _ in range(iterations):
        k, seen = ln.curvature(d), ln.seen(d)
        r, J = [-d * hold, -(jerk @ d)], [eye * hold, jerk]
        for p in passes:
            u = ((p[0] + drift(ln, seen, p)) % ln.L) / h
            i, w, m = np.floor(u).astype(int) % n, u % 1, np.arange(u.size)
            A = sp.csr_matrix((np.r_[1 - w, w], (np.r_[m, m], np.r_[i, (i + 1) % n])), shape=(m.size, n)) / (2 * K_SIGMA)   # 2: 4 m are one reading
            r.append(p[1] / (2 * K_SIGMA) - A @ seen)
            J.append(A @ (bend + sp.diags(k ** 2)))
        e = fixes[:, 2] - d[at]
        w = 1 / np.sqrt(1 + (e / GPS_SIGMA) ** 2) / GPS_SIGMA
        r.append(e * w)
        J.append(sp.csr_matrix((w, (np.arange(at.size), at)), shape=(at.size, n)))
        J, r = sp.vstack(J).tocsr(), np.concatenate(r)
        d = d + 0.7 * spsolve((J.T @ J).tocsc(), J.T @ r)
    return d


def misfit(ln, d, p):
    seen = ln.seen(d)
    return ln.at(seen, p[0] + drift(ln, seen, p)) - p[1]


def checks(ln, d, passes, fixes, speed):
    rms = lambda e: float(np.sqrt(np.mean(np.concatenate(e) ** 2)))
    zero, n = np.zeros(ln.n), np.zeros(ln.n, int)
    idx = [(p[0] / ln.h).astype(int) % ln.n for p in passes]
    for i in idx:
        n[np.unique(i)] += 1
    before, after = [], []
    for g, (p, i) in enumerate(zip(passes, idx)):
        twice = n[i] > 1
        if twice.sum() >= 15:
            f = fit(ln, passes[:g] + passes[g + 1:], fixes)
            before.append(misfit(ln, zero, p)[twice])
            after.append(misfit(ln, f, p)[twice])
    print(f"gyro on {100 * np.mean(n > 0):.0f} % of the course, twice or more on {100 * np.mean(n > 1):.0f} %; curvature of a pass left out of the fit, rms error: "
          f"map {rms(before):.4f}, corrected {rms(after):.4f} 1/m")
    at, laps, a, b = np.round(fixes[:, 1] / ln.h).astype(int) % ln.n, np.unique(fixes[:, 0]), [], []
    for some in (laps[::2], laps[1::2]):
        f = fit(ln, passes, fixes[np.isin(fixes[:, 0], some)])
        m = ~np.isin(fixes[:, 0], some) & (np.abs(d[at]) > 0.8)
        a.append(np.abs(fixes[m, 2]))
        b.append(np.abs(fixes[m, 2] - f[at[m]]))
    print(f"GPS of laps left out, where the course moves: map {np.median(np.concatenate(a)):.2f} m off, corrected {np.median(np.concatenate(b)):.2f} m")
    corr = lambda f, m: np.corrcoef(speed[m], smooth1(np.abs(ln.curvature(f)), 2, mode="wrap")[m])[0, 1]
    for nm, m in (("two or more passes", n > 1), ("one pass", n == 1), ("no gyro", n == 0)):
        print(f"logged speed against curvature, {nm}: map {corr(zero, m):.2f}, corrected {corr(d, m):.2f}")
    print(f"move: rms {np.sqrt(np.mean(d ** 2)):.2f} m, largest {np.abs(d).max():.2f} m, over 1 m on {100 * np.mean(np.abs(d) > 1):.0f} % of the course")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true", help="print the numbers, write nothing")
    a = ap.parse_args()
    df, _ = M.course(moves=None)
    ln, logs = Line(df), [read(n) for n in LOGS]
    speed = place(ln, logs, gps_on_map(ln))
    passes, fixes = gyro_passes(logs), gps_offsets(ln, logs)
    d = fit(ln, passes, fixes)
    checks(ln, d, passes, fixes, speed)
    if not a.check:
        pd.DataFrame({"s_m": ln.s.round(3), "x_m": ln.X[:, 0].round(3), "y_m": ln.X[:, 1].round(3), "move_left_m": d.round(3)}).to_csv(M.MOVES, index=False)
        print("wrote", M.MOVES.relative_to(ROOT))


if __name__ == "__main__":
    main()
