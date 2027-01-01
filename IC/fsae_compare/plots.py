"""Figures of a Comparison: one color per run, the reference (car as built) always gray and dashed."""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from fsae_vd.units import G0

REF_COLOR = "#8a8a8a"
PALETTE = ["#2a78d6", "#eb6834", "#2e9e5b", "#9b51c9", "#d4a017", "#c2185b", "#00897b", "#5d4037", "#3949ab", "#7cb342",
           "#e53935", "#00acc1"]
TIME_EVENTS = ("acceleration", "skidpad", "autocross", "endurance")


def colors(cmp):
    out, i = {}, 0
    for n in cmp.results:
        if n == cmp.reference:
            out[n] = REF_COLOR
        else:
            out[n] = PALETTE[i % len(PALETTE)]
            i += 1
    return out


def _style(ax, grid_axis="both"):
    ax.grid(True, axis=grid_axis, color="#e4e3df", lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(labelsize=8)


def deltas(cmp, objective_row="dynamic events total [pts]"):
    """Left: change of every event time from the reference (bar per run; below zero = faster).
    Right: change of the points total (above zero = better). The best run is starred."""
    d = cmp.delta()
    names = [n for n in cmp.results if n != cmp.reference]
    col = colors(cmp)
    ev = [e for e in TIME_EVENTS if f"{e} [s]" in d.index]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, max(3.2, 0.32 * len(names) * len(ev) / 2 + 2.5)),
                                 gridspec_kw={"width_ratios": [2.2, 1]}, constrained_layout=True)
    w = 0.8 / max(len(names), 1)
    for i, n in enumerate(names):
        if n not in d:
            continue
        y = np.arange(len(ev)) + i * w - 0.4 + w / 2
        vals = [d.loc[f"{e} [s]", n] for e in ev]
        a1.barh(y, vals, height=w * 0.92, color=col[n], label=n)
        for yy, v in zip(y, vals):
            if np.isfinite(v):
                a1.text(v, yy, f" {v:+.3f}", va="center", ha="left" if v >= 0 else "right", fontsize=7)
    a1.set_yticks(np.arange(len(ev)))
    a1.set_yticklabels([f"{e} [s]" for e in ev])
    a1.invert_yaxis()
    a1.axvline(0, color="k", lw=0.8)
    a1.set_xlabel(f"time change from '{cmp.reference}' [s]   (negative = faster)", fontsize=8)
    _style(a1, "x")
    best = cmp.best(objective_row) if objective_row in d.index else None
    if objective_row in d.index:
        vals = [d.loc[objective_row, n] if n in d else np.nan for n in names]
        a2.barh(range(len(names)), vals, color=[col[n] for n in names])
        for i, (n, v) in enumerate(zip(names, vals)):
            if np.isfinite(v):
                a2.text(v, i, f" {v:+.2f}" + ("  ★ best" if n == best else ""), va="center",
                        ha="left" if v >= 0 else "right", fontsize=8, fontweight="bold" if n == best else None)
        a2.set_yticks(range(len(names)))
        a2.set_yticklabels(names, fontsize=8)
        a2.invert_yaxis()
        a2.axvline(0, color="k", lw=0.8)
        a2.set_xlabel("points change (positive = better)", fontsize=8)
        _style(a2, "x")
    a1.legend(fontsize=7, loc="best", frameon=False)
    fig.suptitle(f"Every run against '{cmp.reference}'", fontsize=10, x=0.01, ha="left")
    return fig


def points(cmp):
    """Stacked points per event, one bar per run, total written on top."""
    t = cmp.numeric()
    ev = [e for e in list(TIME_EVENTS) + ["efficiency"] if f"{e} [pts]" in t.index]
    names = list(cmp.results)
    fig, ax = plt.subplots(figsize=(max(6, 1.1 * len(names) + 2), 4), constrained_layout=True)
    bottom = np.zeros(len(names))
    cm = plt.get_cmap("tab10")
    for i, e in enumerate(ev):
        v = np.nan_to_num(t.loc[f"{e} [pts]", names].to_numpy(float))
        ax.bar(names, v, bottom=bottom, color=cm(i), label=e, width=0.7)
        bottom += v
    for i, b in enumerate(bottom):
        ax.text(i, b, f"{b:.1f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax.set_ylabel("points", fontsize=8)
    ax.legend(fontsize=7, ncol=len(ev), loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
    ax.tick_params(axis="x", rotation=20)
    for lab in ax.get_xticklabels():
        lab.set_ha("right")
    _style(ax, "y")
    return fig


def _lap(r, event):
    lap = r.res.laps.get(event)
    if lap is None:
        return None
    return lap


def laps(cmp, event="autocross", channels=("speed", "time gained")):
    """Speed along the lap for every run, and the time each run gains / loses on the reference along the lap."""
    col = colors(cmp)
    ref = cmp.results.get(cmp.reference)
    rl = _lap(ref, event) if ref is not None else None
    n_ch = len(channels)
    fig, axs = plt.subplots(n_ch, 1, figsize=(13, 2.9 * n_ch), sharex=True, constrained_layout=True, squeeze=False)
    axs = axs[:, 0]
    for n, r in cmp.results.items():
        lap = _lap(r, event)
        if lap is None:
            continue
        s = np.asarray(lap.s) - lap.s[0]
        ls = "--" if n == cmp.reference else "-"
        lw = 1.0 if n == cmp.reference else 1.2
        for ax, ch in zip(axs, channels):
            if ch == "speed":
                ax.plot(s, 3.6 * np.asarray(lap.v), ls, color=col[n], lw=lw, label=f"{n}: {lap.time:.3f} s")
            elif ch == "time gained" and rl is not None:
                sr = np.asarray(rl.s) - rl.s[0]
                t_on_ref = np.interp(sr, s, np.asarray(lap.t) - lap.t[0])
                ax.plot(sr, (np.asarray(rl.t) - rl.t[0]) - t_on_ref, ls, color=col[n], lw=lw)
            elif ch == "lateral g":
                ax.plot(s, np.asarray(lap.ay) / G0, ls, color=col[n], lw=lw)
            elif ch == "longitudinal g":
                ax.plot(s, np.asarray(lap.ax) / G0, ls, color=col[n], lw=lw)
            elif ch in ("rpm", "gear") and getattr(lap, "pt", None):
                ax.plot(s, lap.pt[ch], ls, color=col[n], lw=lw)
            elif ch == "roll" and lap.state is not None:
                ax.plot(s, lap.state["roll_deg"], ls, color=col[n], lw=lw)
    lab = {"speed": "speed [km/h]", "time gained": f"time gained on\n'{cmp.reference}' [s]", "lateral g": "lateral [g]",
           "longitudinal g": "longitudinal [g]", "rpm": "engine rpm", "gear": "gear", "roll": "roll [deg]"}
    for ax, ch in zip(axs, channels):
        ax.set_ylabel(lab.get(ch, ch), fontsize=8)
        _style(ax)
    axs[0].legend(fontsize=7, ncol=3, frameon=False)
    axs[-1].set_xlabel("distance [m]", fontsize=8)
    axs[0].set_title(f"{event}: lap of every run", fontsize=10, loc="left")
    return fig


def gg(cmp, event="autocross"):
    """g-g points of the lap for every run (what the car used), one panel per run plus the reference in gray."""
    col = colors(cmp)
    names = list(cmp.results)
    n = len(names)
    nc = min(n, 4)
    nr = int(np.ceil(n / nc))
    fig, axs = plt.subplots(nr, nc, figsize=(3.4 * nc, 3.4 * nr), squeeze=False, constrained_layout=True, sharex=True, sharey=True)
    ref = cmp.results.get(cmp.reference)
    rl = _lap(ref, event) if ref is not None else None
    for ax, nme in zip(axs.ravel(), names):
        lap = _lap(cmp.results[nme], event)
        if rl is not None and nme != cmp.reference:
            ax.scatter(np.asarray(rl.ay) / G0, np.asarray(rl.ax) / G0, s=2, color=REF_COLOR, alpha=0.4)
        if lap is not None:
            ax.scatter(np.asarray(lap.ay) / G0, np.asarray(lap.ax) / G0, s=2, color=col[nme])
            ax.set_title(f"{nme}\n{lap.time:.3f} s", fontsize=8, loc="left")
        ax.set_aspect("equal", adjustable="box")
        _style(ax)
    for ax in axs.ravel()[n:]:
        ax.axis("off")
    for ax in axs[-1]:
        ax.set_xlabel("lateral [g]", fontsize=8)
    for ax in axs[:, 0]:
        ax.set_ylabel("longitudinal [g]", fontsize=8)
    fig.suptitle(f"{event}: g-g used on the lap (gray = '{cmp.reference}')", fontsize=10, x=0.01, ha="left")
    return fig


def metric_bars(cmp, metric, ax=None):
    """One metric, one bar per run (best starred)."""
    t = cmp.numeric()
    if metric not in t.index:
        raise KeyError(metric)
    col = colors(cmp)
    v = t.loc[metric]
    fig = None
    if ax is None:
        fig, ax = plt.subplots(figsize=(max(5, 0.9 * len(v) + 2), 3.2), constrained_layout=True)
    ax.bar(v.index, v.values, color=[col.get(n, "k") for n in v.index])
    try:
        b = cmp.best(metric, include_reference=True)
    except Exception:
        b = None
    for i, (n, x) in enumerate(v.items()):
        if np.isfinite(x):
            ax.text(i, x, f"{x:.4g}" + (" ★" if n == b else ""), ha="center", va="bottom", fontsize=7)
    ax.set_title(metric, fontsize=9, loc="left")
    ax.tick_params(axis="x", rotation=20)
    for lab in ax.get_xticklabels():
        lab.set_ha("right")
    lo, hi = np.nanmin(v.values), np.nanmax(v.values)
    if np.isfinite(lo) and hi > lo and lo > 0:
        pad = 0.25 * (hi - lo)
        ax.set_ylim(max(0, lo - 3 * pad), hi + pad)
    _style(ax, "y")
    return fig or ax.figure


def sweep(cmp, cols=("autocross [s]", "skidpad [s]", "acceleration [s]", "endurance lap [s]", "dynamic events total [pts]")):
    """A one-parameter sweep: each metric against the swept value, the reference value as a dashed line."""
    df = cmp.sweep_table()
    cols = [c for c in cols if c in df]
    ref = cmp.numeric().get(cmp.reference)
    fig, axs = plt.subplots(1, len(cols), figsize=(3.3 * len(cols), 3.0), constrained_layout=True, squeeze=False)
    x = pd.to_numeric(pd.Series(df.index), errors="coerce")
    numeric_x = x.notna().all()
    for ax, c in zip(axs[0], cols):
        xx = x.to_numpy() if numeric_x else np.arange(len(df))
        ax.plot(xx, df[c].to_numpy(float), "o-", color=PALETTE[0], ms=4)
        if ref is not None and c in ref:
            ax.axhline(ref[c], ls="--", color=REF_COLOR, lw=1)
        y = df[c].to_numpy(float)
        if np.isfinite(y).any():
            best = np.nanargmax(y) if "pts" in c else np.nanargmin(y)
            ax.plot(xx[best], y[best], "*", color="#eb6834", ms=12)
        else:                                              # multibody: a change that has to be solved (see the checks)
            ax.text(0.5, 0.5, "not solved yet", transform=ax.transAxes, ha="center", va="center", fontsize=8)
        if not numeric_x:
            ax.set_xticks(xx)
            ax.set_xticklabels(df.index, rotation=30, fontsize=7, ha="right")
        ax.set_title(c, fontsize=9, loc="left")
        ax.set_xlabel(cmp.sweep_key, fontsize=7)
        _style(ax)
    return fig


def grid(cmp, metric="dynamic events total [pts]"):
    """A two-parameter grid as a heat map (best cell boxed)."""
    tab = cmp.grid_table(metric)
    fig, ax = plt.subplots(figsize=(1.0 * tab.shape[1] + 3, 0.6 * tab.shape[0] + 2), constrained_layout=True)
    hi = "pts" in metric
    im = ax.imshow(tab.to_numpy(float), cmap="viridis" if hi else "viridis_r", aspect="auto")
    ax.set_xticks(range(tab.shape[1]))
    ax.set_xticklabels([f"{c:g}" if isinstance(c, (int, float)) else c for c in tab.columns], fontsize=8)
    ax.set_yticks(range(tab.shape[0]))
    ax.set_yticklabels([f"{c:g}" if isinstance(c, (int, float)) else c for c in tab.index], fontsize=8)
    ax.set_xlabel(tab.columns.name, fontsize=8)
    ax.set_ylabel(tab.index.name, fontsize=8)
    a = tab.to_numpy(float)
    for i in range(a.shape[0]):
        for j in range(a.shape[1]):
            if np.isfinite(a[i, j]):
                ax.text(j, i, f"{a[i, j]:.4g}", ha="center", va="center", fontsize=7, color="w")
    if np.isfinite(a).any():
        k = np.nanargmax(a) if hi else np.nanargmin(a)
        i, j = np.unravel_index(k, a.shape)
        ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec="#eb6834", lw=2.5))
    fig.colorbar(im, ax=ax, label=metric)
    return fig


def endurance(cmp, cols=("lap_time_s", "coolant_end_C", "fuel_L", "derate_%")):
    """Lap-by-lap endurance of every run."""
    col = colors(cmp)
    ok = {n: r.res.endurance for n, r in cmp.results.items() if getattr(r.res, "endurance", None) is not None}
    if not ok:
        raise ValueError("no endurance in these runs")
    cols = [c for c in cols if c in next(iter(ok.values()))]
    fig, axs = plt.subplots(1, len(cols), figsize=(3.4 * len(cols), 3.0), constrained_layout=True, squeeze=False)
    for ax, c in zip(axs[0], cols):
        for n, df in ok.items():
            ax.plot(df.index, df[c], "--" if n == cmp.reference else "-", color=col[n], lw=1.1, label=n)
        ax.set_title(c, fontsize=9, loc="left")
        ax.set_xlabel("lap", fontsize=8)
        _style(ax)
    axs[0, 0].legend(fontsize=7, frameon=False)
    return fig
