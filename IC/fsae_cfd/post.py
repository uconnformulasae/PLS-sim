"""Post-processing of a CarResult: flow-field slices, streamlines, surface pressure, wing
sections, force histories.

Pressure is referenced to the far field upstream (mean over the inlet plane), so
    Cp  = (p - p_inf) / q
    Cp0 = (p - p_inf + 0.5 rho |w|^2) / q     total-pressure coefficient (1 = no loss; wakes < 1)
with q = 0.5 rho V^2 at the reference airspeed.
"""
from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import RegularGridInterpolator

from .solver.grid import Grid

AXES = {"x": 0, "y": 1, "z": 2}


def _q(res):
    return 0.5 * res.meta["rho"] * res.meta["airspeed"] ** 2


def p_inf(res):
    return float(res.fields["p"][0].mean())


def derived(res, name):
    """Cell field by name: u, v, w, speed, cp, cp0, k, nut, chi, vort_x/y/z, vort."""
    f = res.fields
    g = res.grid
    if name in f:
        return f[name]
    q = _q(res)
    sp2 = f["u"] ** 2 + f["v"] ** 2 + f["w"] ** 2
    if name == "speed":
        return np.sqrt(sp2)
    if name == "cp":
        return (f["p"] - p_inf(res)) / q
    if name == "cp0":
        return (f["p"] - p_inf(res) + 0.5 * res.meta["rho"] * sp2) / q
    if name.startswith("vort"):
        d = lambda q_, a: np.gradient(q_, (g.xc, g.yc, g.zc)[a], axis=a) if q_.shape[a] > 1 else np.zeros_like(q_)
        wx = d(f["w"], 1) - d(f["v"], 2)
        wy = d(f["u"], 2) - d(f["w"], 0)
        wz = d(f["v"], 0) - d(f["u"], 1)
        return {"vort_x": wx, "vort_y": wy, "vort_z": wz}.get(name, np.sqrt(wx ** 2 + wy ** 2 + wz ** 2))
    raise KeyError(name)


def _slice(g: Grid, q, axis, value):
    c = (g.xc, g.yc, g.zc)[axis]
    i = int(np.clip(np.searchsorted(c, value), 1, len(c) - 1))
    t = (value - c[i - 1]) / (c[i] - c[i - 1])
    a = np.take(q, i - 1, axis=axis)
    b = np.take(q, i, axis=axis)
    return (1 - t) * a + t * b


def plot_slice(res, quantity="speed", plane="y", value=0.0, ax=None, lim=None, cmap=None, vmin=None, vmax=None,
               body=True, title=None):
    """Contour of a field on a plane x/y/z = value, with the body outline. lim: ((lo, hi), (lo, hi))."""
    g = res.grid
    a = AXES[plane]
    other = [b for b in range(3) if b != a]
    q = _slice(g, derived(res, quantity), a, value)
    cf = [(g.xf, g.yf, g.zf)[b] for b in other]
    if ax is None:
        fig, ax = plt.subplots(figsize=(11, 4.2))
    defaults = {"speed": ("viridis", 0, 1.6 * res.meta["airspeed"]), "cp": ("RdBu_r", -2.5, 1.0),
                "cp0": ("magma", 0.0, 1.0), "k": ("inferno", 0, None), "vort_y": ("RdBu_r", None, None)}
    c0, lo, hi = defaults.get(quantity, ("viridis", None, None))
    if quantity == "vort_y" or quantity.startswith("vort_"):
        m = np.nanpercentile(np.abs(q), 99)
        lo, hi = -m, m
    pc = ax.pcolormesh(cf[0], cf[1], q.T, cmap=cmap or c0, vmin=vmin if vmin is not None else lo,
                       vmax=vmax if vmax is not None else hi, shading="flat", rasterized=True)
    if body and "chi" in res.fields:
        ch = _slice(g, res.fields["chi"], a, value)
        cc = [(g.xc, g.yc, g.zc)[b] for b in other]
        ax.contour(cc[0], cc[1], ch.T, levels=[0.5], colors="k", linewidths=0.8)
        ax.contourf(cc[0], cc[1], ch.T, levels=[0.5, 1.01], colors="0.35")
    names = ["x", "y", "z"]
    ax.set_xlabel(f"{names[other[0]]} [m]")
    ax.set_ylabel(f"{names[other[1]]} [m]")
    ax.set_aspect("equal")
    if lim:
        ax.set_xlim(*lim[0])
        ax.set_ylim(*lim[1])
    plt.colorbar(pc, ax=ax, shrink=0.8, label=quantity)
    ax.set_title(title or f"{quantity} on {plane} = {value:.3f} m")
    return ax


def plot_streamlines(res, plane="y", value=0.0, lim=((-1.2, 3.5), (0.0, 1.4)), ax=None, n=240, density=2.0,
                     background="speed"):
    """In-plane streamlines over a field (resampled onto a uniform grid for matplotlib)."""
    g = res.grid
    a = AXES[plane]
    other = [b for b in range(3) if b != a]
    comps = ["u", "v", "w"]
    cc = [(g.xc, g.yc, g.zc)[b] for b in other]
    U = _slice(g, res.fields[comps[other[0]]], a, value)
    V = _slice(g, res.fields[comps[other[1]]], a, value)
    s1 = np.linspace(*lim[0], n)
    s2 = np.linspace(*lim[1], max(int(n * (lim[1][1] - lim[1][0]) / (lim[0][1] - lim[0][0])), 20))
    P = np.stack(np.meshgrid(s1, s2, indexing="ij"), -1)
    Ui = RegularGridInterpolator(cc, U, bounds_error=False, fill_value=0)(P)
    Vi = RegularGridInterpolator(cc, V, bounds_error=False, fill_value=0)(P)
    ax = plot_slice(res, background, plane, value, ax=ax, lim=lim)
    ax.streamplot(s1, s2, Ui.T, Vi.T, density=density, color="w", linewidth=0.5, arrowsize=0.6)
    return ax


def plot_force_history(res, ax=None):
    l = res.loads
    t = l.t / res.meta["t_char"]
    F, M, _ = l.series()
    if ax is None:
        fig, ax = plt.subplots(1, 2, figsize=(12, 3.6))
    ax[0].plot(t, F[:, 0] / l.q, lw=0.6, label="CdA")
    ax[0].plot(t, -F[:, 2] / l.q, lw=0.6, label="ClA")
    ax[0].plot(t, F[:, 1] / l.q, lw=0.6, label="CsA")
    ax[0].axvline(l.t_avg_start / res.meta["t_char"], color="k", ls="--", lw=0.8)
    ax[0].set_ylim(-1, 4)
    ax[0].set_xlabel("t V / L_car (car lengths traveled)")
    ax[0].set_ylabel("coefficient x area [m^2]")
    ax[0].legend()
    ax[0].set_title("instantaneous loads (averaging starts at the dashed line)")
    tw, d, lft = l.running_mean()
    ax[1].plot(tw / res.meta["t_char"], d / l.q, label="CdA running mean")
    ax[1].plot(tw / res.meta["t_char"], lft / l.q, label="ClA running mean")
    ax[1].set_xlabel("t V / L_car")
    ax[1].legend()
    ax[1].set_title("statistical convergence")
    return ax


def surface_pressure(res, offset_cells=1.0):
    """Cp sampled on every part's mesh vertices, a small distance outside the surface."""
    if res.geom is None:
        raise ValueError("geometry not available (results loaded from disk): rebuild with build_car")
    g = res.grid
    cp = derived(res, "cp")
    f = RegularGridInterpolator((g.xc, g.yc, g.zc), cp, bounds_error=False, fill_value=np.nan)
    out = []
    h = res.meta["h"]
    for p in res.geom.parts:
        m = p.mesh
        n = np.zeros_like(m.vertices)
        fn = m.face_normals(unit=False)
        for c in range(3):
            np.add.at(n, m.faces[:, c], fn)
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-300
        out.append((p, f(m.vertices + offset_cells * h * n)))
    return out


def plot_surface_cp(res, groups=None, vmin=-2.5, vmax=1.0, height=650):
    """Interactive 3D surface Cp (plotly)."""
    import plotly.graph_objects as go
    data = []
    for p, cp in surface_pressure(res):
        if groups and p.group not in groups:
            continue
        v, f = p.mesh.vertices, p.mesh.faces
        data.append(go.Mesh3d(x=v[:, 0], y=v[:, 1], z=v[:, 2], i=f[:, 0], j=f[:, 1], k=f[:, 2],
                              intensity=np.nan_to_num(cp, nan=0.0), cmin=vmin, cmax=vmax, colorscale="RdBu_r",
                              name=p.name, showscale=len(data) == 0, colorbar={"title": "Cp"}))
    fig = go.Figure(data)
    fig.update_layout(scene={"aspectmode": "data", "camera": {"eye": {"x": -1.4, "y": -1.6, "z": 0.9}}},
                      height=height, margin={"l": 0, "r": 0, "t": 30, "b": 0}, title="surface pressure coefficient")
    return fig


def plot_wing_sections(res, wing="front_wing", y=None, ax=None):
    """Cp around each element of a wing at a span station (default: 1/4 span from the centerline)."""
    if res.geom is None:
        raise ValueError("geometry not available")
    polys = res.geom.wing_sections[wing]
    cfg = res.geom.config[wing]
    if y is None:
        y = 0.25 * float(cfg["span"])
    g = res.grid
    cp = derived(res, "cp")
    f = RegularGridInterpolator((g.xc, g.yc, g.zc), cp, bounds_error=False, fill_value=np.nan)
    if ax is None:
        fig, ax = plt.subplots(figsize=(9, 4))
    h = res.meta["h"]
    for i, poly in enumerate(polys):
        c = poly.mean(axis=0)
        d = poly - c
        nrm = d / (np.linalg.norm(d, axis=1, keepdims=True) + 1e-12)
        pts = np.column_stack([poly[:, 0] + 0.7 * h * nrm[:, 0], np.full(len(poly), y), poly[:, 1] + 0.7 * h * nrm[:, 1]])
        ax.plot(poly[:, 0], f(pts), ".-", ms=2, lw=0.8, label=f"element {i}")
    ax.invert_yaxis()
    ax.set_xlabel("x [m]")
    ax.set_ylabel("Cp (sampled 0.7 h off the surface)")
    ax.set_title(f"{wing}: Cp around the elements at y = {y:.2f} m")
    ax.legend()
    return ax


def plot_group_bars(res, ax=None):
    df = res.group_table()
    df = df[df.group != "TOTAL"]
    if ax is None:
        fig, ax = plt.subplots(figsize=(9, 3.5))
    x = np.arange(len(df))
    ax.bar(x - 0.2, df["ClA [m^2]"].astype(float), 0.4, label="ClA (downforce)")
    ax.bar(x + 0.2, df["CdA [m^2]"].astype(float), 0.4, label="CdA (drag)")
    ax.set_xticks(x)
    ax.set_xticklabels(df["group"], rotation=30)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_ylabel("m^2")
    ax.legend()
    ax.set_title("load by component")
    return ax


def wake_survey(res, x, quantity="cp0", ax=None, lim=((-1.0, 1.0), (0.0, 1.3))):
    """Cross-flow plane behind the car (total-pressure loss shows the wakes and wing-tip vortices)."""
    return plot_slice(res, quantity, "x", x, ax=ax, lim=lim)


GROUP_COLORS = {"front_wing": "#2b2b2b", "rear_wing": "#2b2b2b", "body": "#f2f2f2", "sidepods": "#e8e8e8",
                 "driver": "#3b5ba5", "roll_hoop": "#9a9a9a", "frame": "#8a8f98", "wheels": "#151515", "suspension": "#7a7a7a"}
PART_COLORS = {"fw_fence": "#f26b1d", "fw_endplate": "#f4f4f4", "radiator": "#b08d57"}   # by name prefix


def render_car(geom, ax=None, elev=12.0, azim=-30.0, colors=None, title=None, light=(0.4, -0.3, 0.85)):
    """Shaded 3D view of a CarGeometry (matplotlib), for comparing the model with photos.
    View angles are matplotlib's (azim measured in the x-y plane of the car axes: x rearward, y right)."""
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    cols = dict(GROUP_COLORS, **(colors or {}))
    if ax is None:
        fig = plt.figure(figsize=(8, 6))
        ax = fig.add_subplot(111, projection="3d")
    lv = np.asarray(light, float) / np.linalg.norm(light)
    for p in geom.parts:
        m = p.mesh
        tri = m.vertices[m.faces]
        n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        col = next((v for k, v in PART_COLORS.items() if p.name.startswith(k)), cols.get(p.group, "#bbbbbb"))
        base = np.array(plt.matplotlib.colors.to_rgb(col))
        shade = 0.45 + 0.55 * np.clip(np.abs(n @ lv), 0, 1)
        fc = np.clip(base[None, :] * shade[:, None] + 0.08 * (1 - shade[:, None]), 0, 1)
        pc = Poly3DCollection(tri, facecolors=fc, edgecolors="none", linewidths=0)
        ax.add_collection3d(pc)
    lo, hi = geom.bounds()
    ext = (hi - lo) * 1.02
    c = 0.5 * (lo + hi)
    ax.set_xlim(c[0] - ext[0] / 2, c[0] + ext[0] / 2); ax.set_ylim(c[1] - ext[1] / 2, c[1] + ext[1] / 2)
    ax.set_zlim(0, ext[2])
    ax.set_box_aspect(tuple(ext), zoom=1.25)
    ax.view_init(elev=elev, azim=azim)
    ax.set_axis_off()
    if title:
        ax.set_title(title)
    return ax
