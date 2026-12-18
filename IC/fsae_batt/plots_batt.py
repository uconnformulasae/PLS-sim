"""Battery figures. Every function returns a matplotlib Figure.

Same visual system as ``fsae_pt.plots_pt``: categorical slots in fixed order,
a one-hue ramp for magnitudes, red/blue diverging with a gray midpoint for
signed deviations, one y-scale per axes (two measures = two panels).
"""
from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

from fsae_pt.plots_pt import CAT, INK, INK2, GRID  # noqa: F401  (also applies the shared rcParams)

GRAY = "#8a8985"
CRIT = "#e34948"


def _band(ax, t, y, s, color, k=2.0, label=None):
    ax.fill_between(t, y - k * s, y + k * s, color=color, alpha=0.18, lw=0, label=label)


def overview(res, title=None):
    """Current, pack voltage, SOC (+/- 2 sigma, weakest/strongest cell), power."""
    t = res.t
    fig, ax = plt.subplots(4, 1, figsize=(14, 11), sharex=True, gridspec_kw={"hspace": 0.32})
    ax[0].plot(t, res.i_meas, color=GRAY, lw=0.8, label="logged" if res.data.current_source == "sensor" else "model")
    ax[0].plot(t, res.i_est, color=CAT[0], lw=1.3, label=f"offset-corrected ({res.metrics['current_offset_a']:+.2f} A)")
    ax[0].axhline(0, color=INK2, lw=0.6)
    ax[0].set(title="Pack current (+ = discharge)", ylabel="A")
    ax[0].legend(loc="upper right", ncol=2)
    ns = res.cfg.pack.series
    ax[1].plot(t, res.v_pack, color=GRAY, lw=0.8, label="measured")
    vm = np.nansum(res.v_model, axis=1) if res.mode == "cells" else res.v_model[:, 0] * ns
    if res.mode == "pack":
        vm = vm - res.i_est * res.cfg.pack.interconnect_resistance
    ax[1].plot(t, vm, color=CAT[1], lw=1.2, label="model on the estimated state")
    ax[1].set(title="Pack voltage", ylabel="V")
    ax[1].legend(loc="upper right", ncol=2)
    soc, sd = 100 * res.soc_pack, 100 * res.soc_pack_std
    _band(ax[2], t, soc, sd, CAT[2], label="2 sigma")
    ax[2].plot(t, soc, color=CAT[2], lw=1.8, label="pack (smoothed)")
    ax[2].plot(t, 100 * res.soc_pack_f, color=CAT[2], lw=1.0, ls="--", label="live filter")
    if res.mode == "cells":
        ax[2].plot(t, 100 * res.soc.min(1), color=CAT[4], lw=1.0, label="weakest cell")
        ax[2].plot(t, 100 * res.soc.max(1), color=CAT[5], lw=1.0, label="strongest cell")
    ax[2].set(title="State of charge", ylabel="%")
    ax[2].legend(loc="upper right", ncol=5)
    p_kw = res.v_pack * res.i_est / 1e3
    ax[3].plot(t, p_kw, color=CAT[3], lw=1.0)
    ax[3].axhline(0, color=INK2, lw=0.6)
    ax[3].set(title=f"Pack power  (energy {res.metrics['energy_wh']:.1f} Wh, peak {res.metrics['p_peak_kw']:.2f} kW)",
              ylabel="kW", xlabel="time [s]")
    fig.suptitle(title or f"{res.cfg.name} - SOC {100 * res.metrics['soc_start']:.1f} -> "
                          f"{100 * res.metrics['soc_end']:.1f} %", fontweight="bold")
    return fig


def cells(res):
    """Per-cell picture: voltage deviation map, final SOC, R0 and capacity per cell."""
    if res.mode != "cells":
        raise ValueError("per-cell figure needs cell-voltage channels")
    t, V = res.t, res.v_meas.copy()
    V[np.isfinite(res.nis) & ~res.accepted] = np.nan          # samples the filter rejected as glitches
    dev = 1e3 * (V - np.nanmean(V, axis=1, keepdims=True))
    ns = V.shape[1]
    idx = np.arange(1, ns + 1)
    fig = plt.figure(figsize=(14, 10))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.3, 1, 1], hspace=0.45, wspace=0.22)
    a0 = fig.add_subplot(gs[0, :])
    lim = max(float(np.nanpercentile(np.abs(dev), 99.5)), 1.0)
    im = a0.imshow(dev.T, aspect="auto", origin="lower", cmap="RdBu_r", norm=TwoSlopeNorm(0, -lim, lim),
                   extent=[t[0], t[-1], 0.5, ns + 0.5], interpolation="nearest")
    fig.colorbar(im, ax=a0, label="mV from pack mean", pad=0.01)
    a0.set(title="Cell voltage minus pack mean", xlabel="time [s]", ylabel="cell")
    a0.grid(False)
    a1 = fig.add_subplot(gs[1, 0])
    a1.bar(idx, 100 * res.soc[-1], yerr=200 * res.soc_std[-1], color=CAT[2], capsize=2, ecolor=INK2)
    lo = 100 * (res.soc[-1] - 2 * res.soc_std[-1]).min()
    a1.set(title="SOC at the end (+/- 2 sigma)", xlabel="cell", ylabel="%", ylim=(max(lo - 2, 0), None))
    a2 = fig.add_subplot(gs[1, 1])
    a2.plot(t, 1e3 * (np.nanmax(V, 1) - np.nanmin(V, 1)), color=CAT[1], lw=1.0)
    a2.set(title="Imbalance (max - min cell)", xlabel="time [s]", ylabel="mV")
    a3 = fig.add_subplot(gs[2, 0])
    r0 = res.cfg.params().r0 * res.r0_mult[-1] * 1e3
    a3.bar(idx, r0, color=CAT[0])
    a3.axhline(float(np.median(r0)), color=INK2, lw=1, ls="--")
    a3.set(title="R0 per group at 25 degC (estimated)", xlabel="cell", ylabel="mOhm")
    a4 = fig.add_subplot(gs[2, 1])
    cap = res.capacity if res.capacity else None
    if cap:
        a4.bar(idx, cap["ah"], yerr=2 * cap["std_ah"], color=CAT[6], capsize=2, ecolor=INK2)
        a4.set(title="Capacity per group (+/- 2 sigma)", xlabel="cell", ylabel="Ah")
        a4.set_ylim(0.9 * np.min(cap["ah"]), None)
    else:
        a4.text(0.5, 0.5, "capacity not estimated for this chemistry\n(filter.estimate_capacity)", ha="center",
                va="center", transform=a4.transAxes, color=INK2)
        a4.set(title="Capacity per group")
    return fig


def diagnostics(res):
    """Is the filter consistent? Normalized innovations (should be white, unit variance)."""
    z = res.innov / np.sqrt(res.S)
    acc = res.accepted
    fig, ax = plt.subplots(2, 2, figsize=(14, 8), gridspec_kw={"hspace": 0.4, "wspace": 0.22})
    zz = np.where(acc, z, np.nan)
    ax[0, 0].plot(res.t, zz, ".", ms=1.5, color=CAT[0], alpha=0.4)
    rej = np.isfinite(z) & ~acc
    if rej.any():
        r, c = np.nonzero(rej)
        ax[0, 0].plot(res.t[r], np.clip(z[r, c], -8, 8), "x", color=CRIT, ms=6, label=f"rejected ({rej.sum()})")
        ax[0, 0].legend(loc="upper right")
    for k in (-3, 3):
        ax[0, 0].axhline(k, color=INK2, lw=0.8, ls="--")
    ax[0, 0].set(title="Normalized innovation e / sqrt(S)", xlabel="time [s]", ylim=(-8, 8))
    v = zz[np.isfinite(zz)]
    x = np.linspace(-5, 5, 200)
    ax[0, 1].hist(np.clip(v, -5, 5), bins=80, density=True, color=CAT[0], alpha=0.6)
    ax[0, 1].plot(x, np.exp(-x ** 2 / 2) / np.sqrt(2 * np.pi), color=INK, lw=1.5, label="N(0, 1)")
    ax[0, 1].set(title=f"Distribution (mean NIS {res.metrics['nis_mean']:.2f}, ideal 1)", xlabel="e / sqrt(S)")
    ax[0, 1].legend()
    ok = np.isfinite(zz).any(axis=1)
    col = np.nanmean(zz[ok], axis=1)
    col = col - np.mean(col)
    lags = np.arange(0, min(200, len(col) // 4))
    ac = np.array([np.sum(col[: len(col) - L] * col[L:]) for L in lags]) / np.sum(col * col)
    ax[1, 0].bar(lags, ac, color=CAT[1], width=1.0)
    ax[1, 0].axhspan(-2 / np.sqrt(len(col)), 2 / np.sqrt(len(col)), color=GRID, alpha=0.6)
    ax[1, 0].set(title="Autocorrelation (white = inside the gray band)", xlabel="lag [samples]")
    _band(ax[1, 1], res.t, res.bias, res.bias_std, CAT[3])
    ax[1, 1].plot(res.t, res.bias, color=CAT[3], lw=1.5)
    ax[1, 1].set(title="Current-sensor offset (smoothed, 2 sigma band)", xlabel="time [s]", ylabel="A")
    return fig


def ocv(cfg, res=None):
    """OCV curve with the hysteresis band and its slope (how much SOC information a mV carries)."""
    p = cfg.params()
    s = np.linspace(0, 1, 501)
    v = p.ocv(s)
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.6))
    ax[0].fill_between(100 * s, v - p.m, v + p.m, color=CAT[0], alpha=0.2, lw=0, label="+/- hysteresis M")
    ax[0].plot(100 * s, v, color=CAT[0], label="OCV (mean of charge/discharge)")
    ax[0].plot(100 * p.ocv.soc_tab, p.ocv.v_tab, "o", color=INK2, ms=4, label="table points")
    if res is not None:
        ax[0].axvspan(100 * res.soc_pack.min(), 100 * res.soc_pack.max(), color=CAT[3], alpha=0.12, label="this run")
    ax[0].set(title=f"Open-circuit voltage ({cfg.cell.chemistry.upper()})", xlabel="SOC [%]", ylabel="V per cell")
    ax[0].legend(loc="lower right")
    ax[1].plot(100 * s, 1e3 * p.ocv.slope(s) / 100, color=CAT[1])
    ax[1].set(title="OCV slope", xlabel="SOC [%]", ylabel="mV per % SOC", yscale="log")
    return fig


