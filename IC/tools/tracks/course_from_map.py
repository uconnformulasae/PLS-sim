"""The 2026 endurance course from the organizers' map (data/tracks/trackpdfs/endurance26.png).

    python tools/tracks/course_from_map.py              # rewrite data/tracks/ic_tracks2026/endurance_2026_full_site.csv
    python tools/tracks/course_from_map.py --check      # print the numbers, write nothing

1. scale: the map's own grid, one heavy line every 100 ft, fitted over the whole sheet in both directions
2. the red course line, followed to a fraction of a pixel: the center of the red across the line at every 0.5 m. The present
   file is the guide that says which way the line goes, and keeps the origin, the heading and s = 0 where they were
3. smoothing: the least change of curvature that moves the points by no more (rms) than a pixel's own rounding error,
   pixel / sqrt(12) = 0.22 m. More than that shaves the slaloms and the lap comes out short: the file before 2026-12-27
   was 2151 m for that reason, on a map scale that was right
4. straightening: the least curved line within STRAIGHTEN = 0.25 m of that, a third of a pixel. The drawing cannot tell the two
   apart, but a car can: kinks smaller than a pixel cost a lap 10 s. This is the one number taken from the logs. The logged
   drivers' speed plan (driver_guess.LOGGED_DRIVER) laps in 153 s with 0, 143.6 with 0.25 and 138 with 0.5 m; Finn's timed
   endurance laps are 142.3, 144.0 and 143.0 s. Lap times on this course are therefore not a test of the car model
5. the gyro's correction (MOVES, from course_from_gyro.py): up to 2.3 m sideways where the logged yaw rate shows that the cones
   stood elsewhere. Half of the course has no usable gyro data and stays as drawn
6. curvature capped at 1 / 4.5 m, as in course_from_logs.py

Checks that do not use the lap time: the logs' GPS fixes lie on the line all the way round (median 1.9 m off, scale within
0.5 %), and their engine speed gives 2180-2215 m a lap once tire slip is taken off. The drawn line is 2176 m, 2162 straightened.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.ndimage import gaussian_filter1d, map_coordinates
from scipy.optimize import least_squares, lsq_linear
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
MAP = ROOT / "data/tracks/trackpdfs/endurance26.png"
OUT = ROOT / "data/tracks/ic_tracks2026/endurance_2026_full_site.csv"
MOVES = ROOT / "data/tracks/endurance26_gyro.csv"   # course_from_gyro.py: the map's line and how far to move it sideways
HUNDRED_FT = 30.48
DS, WIDTH, MIN_RADIUS = 0.5, 4.5, 4.5
STRAIGHTEN = 0.25   # m
# first heavy grid line [px], rough spacing [px], number of lines used
GRID_X, GRID_Y = (131, 39.7, 23), (17, 39.75, 11)


def grid_scale(profile, first, pitch, n):
    """m per pixel from n evenly spaced heavy grid lines."""
    at = []
    for k in range(n):
        lo = int(round(first + k * pitch)) - 2
        v = np.clip(profile[lo:lo + 5] - np.median(profile[max(0, lo - 6):lo + 11]), 0, None)
        at.append(np.arange(lo, lo + 5) @ v / v.sum())
    return HUNDRED_FT / np.polyfit(np.arange(n), at, 1)[0]


def respace(P, ds=DS):
    D = np.r_[P, P[:1]]
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(D, axis=0).T))]
    u = np.arange(int(round(s[-1] / ds))) * s[-1] / int(round(s[-1] / ds))
    return np.c_[np.interp(u, s, D[:, 0]), np.interp(u, s, D[:, 1])]


def smooth(P, rms):
    """Closed line of evenly spaced points with the least change of curvature that moves them by ``rms`` meters."""
    n = len(P)
    h = np.hypot(*(np.roll(P, -1, 0) - P).T).mean()
    eye = sp.identity(n, format="csc")
    D = (sp.csc_matrix((np.ones(n), (np.arange(n), (np.arange(n) + 1) % n)), shape=(n, n)) - eye) / h
    D3 = D @ D @ D
    A, lo, hi = (D3.T @ D3).tocsc(), -4.0, 8.0
    for _ in range(25):
        m = (lo + hi) / 2
        X = splu((eye + 10 ** m * A).tocsc()).solve(P)
        lo, hi = (m, hi) if np.sqrt(np.mean(np.sum((X - P) ** 2, 1))) < rms else (lo, m)
    return X


def straighten(P, freedom, ds=2.0, passes=3):
    """The closed line with the least integral of curvature squared that stays within ``freedom`` meters of P (sideways)."""
    C = respace(P, ds)
    n = len(C)
    d = np.roll(C, -1, 0) - np.roll(C, 1, 0)
    N = np.c_[-d[:, 1], d[:, 0]] / np.hypot(*d.T)[:, None]
    eye = sp.identity(n, format="csr")
    F = sp.csr_matrix((np.ones(n), (np.arange(n), (np.arange(n) + 1) % n)), shape=(n, n))
    off = np.zeros(n)
    for _ in range(passes):                                  # the spacing of the moved points changes a little each pass
        X = C + N * off[:, None]
        a = np.hypot(*(np.roll(X, -1, 0) - X).T)
        b = np.roll(a, 1)
        D = sp.diags(np.sqrt(2 / (a + b))) @ (sp.diags(1 / a) @ (F - eye) - sp.diags(1 / b) @ (eye - F.T))
        A = sp.vstack([D @ sp.diags(N[:, 0]), D @ sp.diags(N[:, 1]), 1e-4 * eye]).tocsr()
        off = lsq_linear(A, -np.r_[D @ C[:, 0], D @ C[:, 1], np.zeros(n)], (-freedom, freedom), lsmr_tol="auto", max_iter=60).x
    return C + N * off[:, None]


def normals(X):
    """Unit vectors to the left of a closed line."""
    t = np.roll(X, -1, 0) - np.roll(X, 1, 0)
    return np.c_[-t[:, 1], t[:, 0]] / np.hypot(*t.T)[:, None]


def trace(png=MAP, guide=None):
    """(points of the drawn line [m] in the guide's frame, m per pixel)"""
    from PIL import Image
    guide = guide or (MOVES if MOVES.exists() else OUT)      # the map's own line, not the corrected one
    im = np.asarray(Image.open(png).convert("RGB")).astype(float)
    r, g, b = im[..., 0], im[..., 1], im[..., 2]
    red = np.clip(np.minimum(r - g, r - b), 0, None) * (np.abs(g - b) < 45)
    dark = (255 - im.mean(2)) * ((im.max(2) - im.min(2)) < 25)
    mx, my = grid_scale(dark[20:410].sum(0), *GRID_X), grid_scale(dark[:, 20:995].sum(1), *GRID_Y)
    G = pd.read_csv(guide)[["x_m", "y_m"]].to_numpy()
    yy, xx = np.nonzero(red > 60)
    R = np.c_[xx * mx, -yy * my]
    tree = cKDTree(R)

    def place(p, P):                                         # rotation and shift only: the scale is the grid's
        c, s = np.cos(p[0]), np.sin(p[0])
        return P @ np.array([[c, s], [-s, c]]) + p[1:3]
    q = least_squares(lambda p: tree.query(place(p, G))[0], [0, R[:, 0].min() - G[:, 0].min(), R[:, 1].max() - G[:, 1].max()],
                      loss="soft_l1", x_scale=[0.01, 1, 1]).x
    C = respace(place(q, G))
    for half in (6.0, 4.0, 2.5, 2.5):
        t = np.roll(C, -2, 0) - np.roll(C, 2, 0)
        t /= np.linalg.norm(t, axis=1)[:, None]
        n, o = np.c_[-t[:, 1], t[:, 0]], np.arange(-half, half + 0.01, 0.1)
        W = map_coordinates(red, [-(C[:, None, 1] + n[:, None, 1] * o) / my, (C[:, None, 0] + n[:, None, 0] * o) / mx], order=1)
        W[W < 25] = 0
        m = W.sum(1)
        i = np.arange(m.size)
        off = np.interp(i, i[m > 0], (W @ o)[m > 0] / m[m > 0], period=m.size)
        C = respace(C + n * gaussian_filter1d(off, 1.0, mode="wrap")[:, None])
    c, s = np.cos(q[0]), np.sin(q[0])
    return (C - q[1:3]) @ np.array([[c, -s], [s, c]]), (mx, my)


def curvature(X):
    """(spacing, heading, curvature) at the points of a closed line."""
    d = np.roll(X, -1, 0) - X
    h = np.hypot(*d.T)
    a = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
    turn = np.r_[a[0] - (a[-1] - 2 * np.pi * round((a[-1] - a[0]) / (2 * np.pi))), np.diff(a)]
    return h, a - turn / 2, 2 * turn / (h + np.roll(h, 1))


def course(png=MAP, guide=None, freedom=STRAIGHTEN, moves=MOVES):
    """(the course file, its numbers); moves=None: the map alone, without the gyro's correction"""
    P, scale = trace(png, guide)
    X = respace(smooth(P, np.mean(scale) / np.sqrt(12)))
    drawn = float(np.hypot(*(np.roll(X, -1, 0) - X).T).sum())
    X = straighten(X, freedom)
    X = np.roll(X, -int(np.argmin(np.hypot(*X.T))), axis=0)    # s = 0 at the old origin
    if moves is not None:                                      # a missing file is an error, not an uncorrected course
        m = pd.read_csv(moves)
        u = np.arange(len(X)) / len(X) * (m["s_m"].iloc[-1] + m["s_m"].iloc[1])
        X = X + normals(X) * np.interp(u, m["s_m"], m["move_left_m"], period=m["s_m"].iloc[-1] + m["s_m"].iloc[1])[:, None]
    h, heading, k = curvature(X)                               # at 2 m; between them the curvature is linear
    s, close = np.r_[0, np.cumsum(h)], lambda f, end: np.r_[f, end]
    u = np.linspace(0, s[-1], int(round(s[-1] / DS)) + 1)
    capped = float(np.sum(np.abs(np.interp(u, s, close(k, k[0]))) * MIN_RADIUS > 1) * DS)
    kc = np.interp(u, s, np.clip(close(k, k[0]), -1 / MIN_RADIUS, 1 / MIN_RADIUS))
    wind = 2 * np.pi * round((heading[-1] - heading[0]) / (2 * np.pi))
    with np.errstate(divide="ignore"):
        radius = np.where(np.abs(kc) > 1e-9, 1 / kc, np.inf)
    df = pd.DataFrame({"s_m": u.round(3), "x_m": np.interp(u, s, close(X[:, 0], X[0, 0])).round(3),
                       "y_m": np.interp(u, s, close(X[:, 1], X[0, 1])).round(3),
                       "heading_rad": np.interp(u, s, close(heading, heading[0] + wind)).round(5), "curvature_1pm": kc.round(6),
                       "radius_m": radius.round(2), "w_left_m": WIDTH / 2, "w_right_m": WIDTH / 2})
    return df, {"scale": scale, "drawn": drawn, "length": float(s[-1]), "turning_deg": float(np.degrees(np.sum(np.abs(k) * h))),
                "capped_m": capped}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true", help="print the numbers, write nothing")
    a = ap.parse_args()
    df, info = course()
    print(f"drawn line {info['drawn']:.1f} m, course {info['length']:.1f} m, turning {info['turning_deg']:.0f} deg, capped to {MIN_RADIUS} m radius over {info['capped_m']:.0f} m, "
          f"map {info['scale'][0]:.4f} x {info['scale'][1]:.4f} m per pixel")
    if not a.check:
        df.to_csv(OUT, index=False)
        print("wrote", OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
