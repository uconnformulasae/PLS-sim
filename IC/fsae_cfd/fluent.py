"""Compare a local run with the team's ANSYS Fluent (PyFluent, HPC) results.

1. ``write_probe_points(res, path)`` writes sample points (planes through the car) as CSV.
2. On the HPC, ``tools/cfd/cfd_pyfluent_export.py`` interpolates the Fluent solution at those points and
   writes the drag / downforce per zone (adapt the zone names and the coordinate transform).
3. ``compare_fields`` / ``compare_forces`` give the differences, ``plot_field_comparison`` the scatter.

Fluent models are often built in other axes (x forward, origin at the nose, mm). ``FluentFrame``
maps Fluent coordinates and velocities into this package's car axes (x rearward from the front
axle, y right, z up from the ground).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator

from .post import derived


@dataclass
class FluentFrame:
    axes: tuple = ("x", "y", "z")          # car-axis name of Fluent's +x, +y, +z, with sign, e.g. ("-x", "-y", "z")
    origin: tuple = (0.0, 0.0, 0.0)        # Fluent coordinates (in Fluent units) of the front-axle ground point
    scale: float = 1.0                     # Fluent length unit in meters (0.001 for mm)

    def _matrix(self):
        Mx = np.zeros((3, 3))
        for i, a in enumerate(self.axes):
            s = -1.0 if a.startswith("-") else 1.0
            Mx["xyz".index(a[-1]), i] = s
        return Mx

    def to_car(self, P):
        return (np.asarray(P, float) - np.asarray(self.origin)) * self.scale @ self._matrix().T

    def vec_to_car(self, V):
        return np.asarray(V, float) @ self._matrix().T

    def to_fluent(self, P):
        return np.asarray(P, float) @ self._matrix() / self.scale + np.asarray(self.origin)


def probe_points(res, planes=(("y", 0.0), ("y", 0.3), ("z", 0.05), ("x", 2.3)), spacing=0.02,
                 box=((-1.2, 3.0), (-0.9, 0.9), (0.005, 1.4))):
    """Points on planes through the car, outside the body (car axes)."""
    pts = []
    for ax, v in planes:
        a = "xyz".index(ax)
        rng = [np.arange(lo, hi + 1e-9, spacing) for lo, hi in box]
        rng[a] = np.array([v])
        P = np.stack(np.meshgrid(*rng, indexing="ij"), -1).reshape(-1, 3)
        pts.append(P)
    P = np.vstack(pts)
    if res.sdf is not None:
        g = res.grid
        d = RegularGridInterpolator((g.xc, g.yc, g.zc), res.sdf, bounds_error=False, fill_value=1.0)(P)
        P = P[d > 0.5 * res.meta["h"]]
    return P


def write_probe_points(res, path, frame: FluentFrame | None = None, **kw):
    P = probe_points(res, **kw)
    Pf = frame.to_fluent(P) if frame else P
    pd.DataFrame(Pf, columns=["x", "y", "z"]).to_csv(path, index=False)
    return path


def sample(res, P):
    g = res.grid
    out = {}
    for name in ("u", "v", "w", "cp"):
        f = RegularGridInterpolator((g.xc, g.yc, g.zc), derived(res, name), bounds_error=False, fill_value=np.nan)
        out[name] = f(P)
    return pd.DataFrame({"x": P[:, 0], "y": P[:, 1], "z": P[:, 2], **out})


def load_fluent_points(path, frame: FluentFrame | None = None, rho=None, speed=None, p_inf=0.0):
    """CSV with x, y, z, x-velocity, y-velocity, z-velocity, pressure (Fluent column names or
    u, v, w, p). Converts to car axes and Cp (needs rho and speed when pressure is in Pa)."""
    df = pd.read_csv(path)
    df.columns = [c.strip().lower().replace(" ", "-") for c in df.columns]
    pick = lambda *names: next(df[n].to_numpy() for n in names if n in df.columns)
    P = np.stack([pick("x", "x-coordinate"), pick("y", "y-coordinate"), pick("z", "z-coordinate")], 1)
    V = np.stack([pick("u", "x-velocity"), pick("v", "y-velocity"), pick("w", "z-velocity")], 1)
    if frame:
        P, V = frame.to_car(P), frame.vec_to_car(V)
    out = pd.DataFrame({"x": P[:, 0], "y": P[:, 1], "z": P[:, 2], "u": V[:, 0], "v": V[:, 1], "w": V[:, 2]})
    if "cp" in df.columns or "pressure-coefficient" in df.columns:
        out["cp"] = pick("cp", "pressure-coefficient")
    elif rho is not None and speed is not None:
        out["cp"] = (pick("p", "pressure") - p_inf) / (0.5 * rho * speed ** 2)
    return out


def compare_fields(res, fluent_df):
    """Differences local - Fluent at Fluent's points, normalized by the airspeed / q."""
    P = fluent_df[["x", "y", "z"]].to_numpy()
    loc = sample(res, P)
    V = res.meta["airspeed"]
    rows = []
    for c in ("u", "v", "w", "cp"):
        if c not in fluent_df:
            continue
        d = loc[c].to_numpy() - fluent_df[c].to_numpy()
        m = np.isfinite(d)
        scale = 1.0 if c == "cp" else V
        rows.append({"quantity": c, "rms difference": np.sqrt(np.mean((d[m] / scale) ** 2)),
                     "mean difference": np.mean(d[m] / scale), "correlation": np.corrcoef(loc[c][m], fluent_df[c][m])[0, 1],
                     "points": int(m.sum()), "units": "Cp" if c == "cp" else "fraction of V"})
    return pd.DataFrame(rows), loc


def compare_forces(res, fluent: dict):
    """fluent: {"total": {"drag": N, "downforce": N}, "front_wing": {...}, ...} at the same speed
    and density as the local run (or give coefficients x area with keys CdA / ClA)."""
    q = res.loads.q
    gt = res.group_table().set_index("group")
    rows = []
    for grp, vals in fluent.items():
        key = "TOTAL" if grp == "total" else grp
        if key not in gt.index:
            continue
        loc_d, loc_l = float(gt.loc[key, "CdA [m^2]"]), float(gt.loc[key, "ClA [m^2]"])
        fd = vals.get("CdA", vals.get("drag", np.nan) / q)
        fl = vals.get("ClA", vals.get("downforce", np.nan) / q)
        rows.append({"group": grp, "CdA local": loc_d, "CdA Fluent": fd, "CdA diff %": 100 * (loc_d / fd - 1),
                     "ClA local": loc_l, "ClA Fluent": fl, "ClA diff %": 100 * (loc_l / fl - 1)})
    return pd.DataFrame(rows)


def plot_field_comparison(loc, fluent_df):
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, c in zip(axs, ("u", "cp")):
        ax.plot(fluent_df[c], loc[c], ",", alpha=0.4)
        lo = np.nanmin([fluent_df[c].min(), loc[c].min()])
        hi = np.nanmax([fluent_df[c].max(), loc[c].max()])
        ax.plot([lo, hi], [lo, hi], "k--", lw=0.8)
        ax.set_xlabel(f"Fluent {c}")
        ax.set_ylabel(f"local {c}")
        ax.set_title(f"{c}: local vs Fluent")
    return fig
