"""Drawings for the suspension notebooks (matplotlib). Colors as in the frame notebook."""
from __future__ import annotations

import numpy as np

from .design import LINKS

BLUE, ORANGE, AQUA, YELLOW, INK2, GRID = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#52514e", "#e4e3df"
SERIES = [BLUE, ORANGE, AQUA, YELLOW, "#7a5cc7", "#e87ba4"]
_DRAW = [(a, b) for a, b, _ in LINKS.values()] + [
    ("UPRI_LowPnt", "UPRI_UppPnt"), ("ROCK_RodPnt", "CHAS_RocPiv"), ("CHAS_RocPiv", "ROCK_CoiPnt"), ("ROCK_CoiPnt", "ROCK_RodPnt"),
    ("ROCK_CoiPnt", "CHAS_AttPnt"), ("NSMA_UBarAttPnt", "UBAR_AttPnt"), ("UBAR_AttPnt", "CHAS_PivPnt")]


def _style(ax, equal=False):
    if equal:
        ax.set_aspect("equal")
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def views(design, reference=None, title=None):
    """Hard points to scale (mm), left corner: rear view, side view and top view of each axle.
    ``reference`` (another design) is drawn in gray underneath, so a moved point shows."""
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(2, 3, figsize=(17, 9.5), constrained_layout=True)
    planes = ((1, 2, "y, outboard [mm]", "z, up [mm]", "rear view (looking forward)"),
              (0, 2, "x, forward [mm]", "z, up [mm]", "side view"), (0, 1, "x, forward [mm]", "y, outboard [mm]", "top view"))
    for row, which in enumerate(("front", "rear")):
        for d, col, lw, lab in ((reference, "#b5b4ae", 2.4, getattr(reference, "name", None)), (design, BLUE if row == 0 else ORANGE, 1.5, design.name)):
            if d is None:
                continue
            ax_ = d.axle(which)
            P = {k: v * 1e3 for k, v in ax_.points.items()}
            R, W = ax_.wheel["tire_diameter"] * 500, ax_.wheel["tire_width"] * 1e3
            y0, x0 = ax_.wheel["half_track"] * 1e3, ax_.wheel["x_offset"] * 1e3
            for a, (i, j, *_r) in zip(axs[row], planes):
                for n, (p, q) in enumerate(_DRAW):
                    if p in P and q in P:
                        a.plot([P[p][i], P[q][i]], [P[p][j], P[q][j]], color=col, lw=lw, solid_capstyle="round",
                               label=lab if n == 0 else None)
                a.plot([v[i] for v in P.values()], [v[j] for v in P.values()], "o", ms=3, color=col)
            if d is design:
                axs[row][0].add_patch(plt.Rectangle((y0 - W / 2, 0), W, 2 * R, fill=False, color=INK2, lw=0.8))
                axs[row][1].add_patch(plt.Circle((x0, R), R, fill=False, color=INK2, lw=0.8))
                axs[row][2].add_patch(plt.Rectangle((x0 - R, y0 - W / 2), 2 * R, W, fill=False, color=INK2, lw=0.8))
                for k in ("UPRI_LowPnt", "UPRI_UppPnt", "CHAS_RocPiv", "NSMA_PPAttPnt"):
                    axs[row][0].annotate({"UPRI_LowPnt": "lower ball joint", "UPRI_UppPnt": "upper ball joint",
                                          "CHAS_RocPiv": "rocker pivot", "NSMA_PPAttPnt": "rod"}[k], (P[k][1], P[k][2]),
                                         xytext=(5, 5), textcoords="offset points", fontsize=7.5, color=INK2)
        for a, (i, j, xl, yl, t) in zip(axs[row], planes):
            a.set(xlabel=xl, ylabel=yl, title=f"{which}: {t}")
            _style(a, equal=True)
        axs[row][0].axhline(0, color="k", lw=0.8)
        axs[row][1].axhline(0, color="k", lw=0.8)
        axs[row][0].legend(fontsize=8, frameon=False, loc="upper left")
    fig.suptitle(title or f"Suspension hard points, left corner: {design.name}", fontsize=11, x=0.01, ha="left")
    return fig


def kinematic_curves(results: dict, title="Wheel motion over travel"):
    """Camber, toe, roll-center height and damper length against wheel travel for one or more runs
    ({name: Result}); solid = front, dashed = rear."""
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 4, figsize=(17, 4.2), constrained_layout=True)
    for n, (name, r) in enumerate(results.items()):
        col = SERIES[n % len(SERIES)]
        for A, ls, nm in ((r.veh.Af, "-", "front"), (r.veh.Ar, "--", "rear")):
            if A.k is None:
                continue
            z = A.k.travel * 1e3
            axs[0].plot(z, A.k.camber, ls, color=col, label=f"{name}, {nm}")
            axs[1].plot(z, A.k.toe - np.interp(0.0, A.k.travel, A.k.toe), ls, color=col)
            axs[2].plot(z, A.k.rc_height * 1e3, ls, color=col)
            axs[3].plot(z, (A.k.damper_len - np.interp(0.0, A.k.travel, A.k.damper_len)) * 1e3, ls, color=col)
    for a, t, yl in zip(axs, ("camber change", "bump steer (toe change)", "roll-center height", "damper length change"),
                        ("deg (+ = top out)", "deg (+ = toe in)", "mm", "mm (slope = damper / wheel)")):
        a.set(title=t, xlabel="wheel travel [mm] (+ = bump)", ylabel=yl)
        _style(a)
    axs[0].legend(fontsize=8, frameon=False)
    fig.suptitle(title, fontsize=11, x=0.01, ha="left")
    return fig


def event_deltas(cmp, reference):
    """Bars: each design's event-time change from the reference [s], and its points change."""
    import matplotlib.pyplot as plt
    cols = [c for c in cmp.columns if c.endswith(f" - {reference}")]
    rows_t = [r for r in ("acceleration [s]", "skidpad [s]", "autocross [s]", "endurance lap [s]") if r in cmp.index]
    rows_p = [r for r in cmp.index if r.endswith("[pts]")]
    fig, axs = plt.subplots(1, 2, figsize=(15, 4.2), constrained_layout=True)
    for a, rows, unit in ((axs[0], rows_t, "time change [s] (- = faster)"), (axs[1], rows_p, "points change (+ = more)")):
        w = 0.8 / max(len(cols), 1)
        for n, c in enumerate(cols):
            v = cmp.loc[rows, c].astype(float).to_numpy()
            a.bar(np.arange(len(rows)) + n * w - 0.4 + w / 2, v, w * 0.92, color=SERIES[(n + 1) % len(SERIES)], label=c.split(" - ")[0])
        a.axhline(0, color="k", lw=0.8)
        a.set_xticks(np.arange(len(rows)))
        a.set_xticklabels([r.replace(" [s]", "").replace(" [pts]", "") for r in rows], rotation=20, ha="right")
        a.set_ylabel(unit)
        _style(a)
        a.legend(fontsize=8, frameon=False)
    fig.suptitle(f"Change from '{reference}'", fontsize=11, x=0.01, ha="left")
    return fig


def link_loads(check_df, title="Peak link forces over the simulated events"):
    """Peak tension (right) and compression (left) of every link, front and rear, with the lowest safety factor."""
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(15, 4.2), constrained_layout=True, sharex=True)
    for a, axle in zip(axs, ("front", "rear")):
        d = check_df.loc[axle]
        y = np.arange(len(d))[::-1]
        a.barh(y, d["tension_N"], color=BLUE, height=0.6, label="tension")
        a.barh(y, -d["compression_N"], color=ORANGE, height=0.6, label="compression")
        for yy, (_, r) in zip(y, d.iterrows()):
            a.text(max(r["tension_N"], 0) + 0.02 * check_df[["tension_N", "compression_N"]].to_numpy().max(), yy,
                   f"SF {r['lowest_SF']:.1f}" if np.isfinite(r["lowest_SF"]) else "", va="center", fontsize=8, color=INK2)
        a.set_yticks(y)
        a.set_yticklabels(d.index)
        a.axvline(0, color="k", lw=0.8)
        a.set(title=axle, xlabel="axial force [N]")
        _style(a)
    axs[0].legend(fontsize=8, frameon=False)
    fig.suptitle(title, fontsize=11, x=0.01, ha="left")
    return fig


def lap_links(result, event="autocross", wheel="fo"):
    """Link forces of one wheel along a lap."""
    import matplotlib.pyplot as plt
    from . import loads as SL
    lap = result.res.laps[event]
    infl = {w: SL.Influence(result.design.axle(w).corner()) for w in ("front", "rear")}
    T = SL.lap_link_loads(result.veh, lap, infl)[wheel]
    fig, ax = plt.subplots(figsize=(15, 4.0), constrained_layout=True)
    for j, n in enumerate(SL.LINK_NAMES):
        ax.plot(lap.s, T[:, j], lw=1.1, color=SERIES[j % len(SERIES)], label=n)
    ax.axhline(0, color="k", lw=0.8)
    names = {"fo": "front outside", "fi": "front inside", "ro": "rear outside", "ri": "rear inside"}
    ax.set(xlabel="distance [m]", ylabel="axial force [N] (+ = tension)", title=f"{event}: link forces, {names[wheel]} wheel")
    _style(ax)
    ax.legend(fontsize=8, frameon=False, ncol=6, loc="upper left")
    return fig


def sweep_plot(sw, cols=("autocross [s]", "skidpad [s]", "dynamic events total [pts]"), mark=None):
    """A sweep table against its swept value: one panel per column. ``mark``: the as-built value."""
    import matplotlib.pyplot as plt
    cols = [c for c in cols if c in sw.columns]
    fig, axs = plt.subplots(1, len(cols), figsize=(5.2 * len(cols), 3.9), constrained_layout=True, squeeze=False)
    ok = sw[~sw["checks"].astype(str).str.startswith("FAILED")] if "checks" in sw else sw
    for a, c in zip(axs[0], cols):
        a.plot(ok.index, ok[c].astype(float), "-o", color=BLUE, ms=4)
        if mark is not None:
            a.axvline(mark, color=INK2, lw=0.8, ls=":")
        a.set(xlabel=sw.index.name, ylabel=c)
        _style(a)
    return fig


def motion_ratio(results: dict):
    """Motion ratio (wheel travel / damper travel) and wheel rate against wheel travel; solid = front, dashed = rear."""
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.0), constrained_layout=True)
    for n, (name, r) in enumerate(results.items()):
        col = SERIES[n % len(SERIES)]
        for A, cax, ls, nm in ((r.veh.Af, r.cfg.front, "-", "front"), (r.veh.Ar, r.cfg.rear, "--", "rear")):
            if A.k is None:
                continue
            z = A.k.travel
            mrd = -np.gradient(A.k.damper_len, z)                 # damper travel per wheel travel
            keep = np.abs(z) <= 0.035
            axs[0].plot(z[keep] * 1e3, 1 / mrd[keep], ls, color=col, label=f"{name}, {nm}")
            axs[1].plot(z[keep] * 1e3, cax.spring_rate * mrd[keep] ** 2 / 1e3, ls, color=col)
    axs[0].set(title="motion ratio", xlabel="wheel travel [mm] (+ = bump)", ylabel="wheel travel / damper travel")
    axs[1].set(title="wheel rate from the spring", xlabel="wheel travel [mm] (+ = bump)", ylabel="N/mm")
    for a in axs:
        _style(a)
    axs[0].legend(fontsize=8, frameon=False)
    return fig
