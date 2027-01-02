"""Figures for the dynamic tire model (deformation, braking, temperature).

  1. braking_sweep.png      stopping distance and lock-up vs pedal pressure, with and without ABS
  2. braking_deformation.png  one hard stop: loads, slip, wheel speed, vertical / carcass / tread
                            deformation, contact patch length and temperature of each tire
  3. contact_patch.png      tread deflection along the front contact patch at light, peak and
                            locked braking (adhesion vs sliding zone)
  4. lap_tire.png           deformation and temperature along a quasi-steady lap (3 laps)

Usage (repository root):  python tools/studies/tire_dynamics_demo.py [--config configs/ct17_baseline.yaml]
                                                            [--track some_track.csv | log.xrk]
"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools" / "logs"))

import matplotlib.pyplot as plt                                     # noqa: E402

from brake_analysis import C_AQUA, C_BLUE, C_INK, C_INK2, C_MAGENTA, C_ORANGE, C_YELLOW, _style  # noqa: E402
from fsae_vd import Vehicle, load_config, run_events                # noqa: E402
from fsae_vd import tire_dynamic as td                              # noqa: E402
from fsae_vd.track import from_xy, load_track                       # noqa: E402

WC = {"fo": C_BLUE, "fi": C_AQUA, "ro": C_ORANGE, "ri": C_YELLOW}
WN = {"fo": "front outside", "fi": "front inside", "ro": "rear outside", "ri": "rear inside"}


def braking_sweep(veh, out, v0=22.0):
    rows = []
    for p in np.arange(15, 121, 7.5):
        for abs_ in (False, True):
            s = td.simulate_braking(veh, v0, p_max=p * 1e5, ideal_abs=abs_, tire_temp_C=55).summary
            rows.append({"p_bar": p, "abs": abs_, **s})
    d = pd.DataFrame(rows)
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    for abs_, col, lab in ((False, C_BLUE, "no ABS (real car)"), (True, C_ORANGE, "ideal ABS / perfect modulation")):
        q = d[d["abs"] == abs_]
        axs[0].plot(q.p_bar, q.stop_distance_m, color=col, lw=2, marker="o", ms=4, label=lab)
    q = d[~d["abs"]]
    axs[1].plot(q.p_bar, q.front_locked_s, color=C_BLUE, lw=2, marker="o", ms=4, label="front locked")
    axs[1].plot(q.p_bar, q.rear_locked_s, color=C_ORANGE, lw=2, marker="o", ms=4, label="rear locked")
    axs[0].set(xlabel="front line pressure [bar]", ylabel=f"stopping distance from {3.6 * v0:.0f} km/h [m]")
    axs[1].set(xlabel="front line pressure [bar]", ylabel="time with a wheel locked [s]")
    for a in axs:
        _style(a)
        a.legend(fontsize=8, frameon=False)
    fig.suptitle(f"{veh.cfg.name}: pedal pressure sweep (tires at 55 C)", fontsize=11, color=C_INK, x=0.01, ha="left")
    fig.savefig(out / "braking_sweep.png", dpi=140)
    return d, fig


def braking_deformation(veh, out, v0=22.0, p=60e5, ay=0.6 * 9.81, ideal_abs=False, name="braking_deformation"):
    r = td.simulate_braking(veh, v0, p_max=p, ay=ay, tire_temp_C=55, record_every=2, ideal_abs=ideal_abs)
    d = r.df
    panels = [("Fz_{}", "wheel load [N]"), ("kappa_{}", "slip ratio [-]"), ("wheel_v_{}", "wheel speed [m/s]"),
              ("dz_mm_{}", "vertical deflection [mm]"), ("carcass_x_mm_{}", "carcass fore-aft [mm]"),
              ("carcass_y_mm_{}", "carcass lateral [mm]"), ("tread_mm_{}", "max tread deflection [mm]"),
              ("patch_len_mm_{}", "contact patch length [mm]"), ("slide_pct_{}", "patch sliding [%]"),
              ("T_surf_{}", "tread surface temp [C]")]
    fig, axs = plt.subplots(4, 3, figsize=(14, 12), sharex=True, constrained_layout=True)
    axs = axs.ravel()
    axs[0].plot(d.t, d.p_f_bar, color=C_BLUE, lw=1.6, label="front")
    axs[0].plot(d.t, d.p_r_bar, color=C_ORANGE, lw=1.6, label="rear")
    axs[0].set_ylabel("line pressure [bar]")
    axs[0].legend(fontsize=8, frameon=False)
    axs[1].plot(d.t, -d.ax_g, color=C_INK2, lw=1.8)
    axs[1].set_ylabel("deceleration [g]")
    for ax, (key, lab) in zip(axs[2:], panels):
        for k in td.WHEELS:
            ax.plot(d.t, d[key.format(k)], color=WC[k], lw=1.4, label=WN[k])
        ax.set_ylabel(lab)
    axs[2].legend(fontsize=7, frameon=False)
    for a in axs:
        _style(a)
    for a in axs[-3:]:
        a.set_xlabel("time [s]")
    s = r.summary
    fig.suptitle(f"Trail-braking stop from {3.6 * v0:.0f} km/h at {ay / 9.81:.1f} g lateral, {p / 1e5:.0f} bar, {'ideal ABS' if ideal_abs else 'no ABS'} - "
                 f"{s['stop_distance_m']:.1f} m, front locked {s['front_locked_s']:.2f} s, rear locked {s['rear_locked_s']:.2f} s",
                 fontsize=11, color=C_INK, x=0.01, ha="left")
    fig.savefig(out / f"{name}.png", dpi=130)
    return r, fig


def contact_patch(veh, out, fz=1100.0):
    corners, S = td.make_corners(veh)
    ct = corners[0]
    dz = S.deflection(fz, ct.p)
    a = float(S.patch(dz)[0])
    Ck, Ca = ct.F.stiffness(fz)
    Dx, Dy = ct.F.peaks(fz, 0.0, ct.p)
    k_pk = 2.29 * Dx / Ck
    fig, ax = plt.subplots(figsize=(10, 4.5), constrained_layout=True)
    for kap, col, lab in ((-0.3 * k_pk, C_AQUA, "light braking"), (-0.8 * k_pk, C_BLUE, "near peak"),
                          (-k_pk, C_ORANGE, "peak"), (-1.0, C_MAGENTA, "locked")):
        x, ex, ey, sl = S.brush_profile(kap, 0.0, fz, a, Dx, Dy, Ck, Ca)
        ax.plot(1e3 * x, 1e3 * ex, color=col, lw=2, label=f"{lab} (slip {kap:.3f})")
        if sl.any():
            ax.plot(1e3 * x[sl], 1e3 * ex[sl], color=col, lw=5, alpha=0.25)
    ax.axhline(0, color=C_INK2, lw=0.6)
    ax.invert_xaxis()
    ax.set(xlabel="position in contact patch [mm]  (leading edge on the left)",
           ylabel="tread deflection, fore-aft [mm]")
    ax.text(0.01, 0.03, "thick shading = sliding zone; thin line = tread stuck to the road (adhesion)",
            transform=ax.transAxes, fontsize=8, color=C_INK2)
    _style(ax)
    ax.legend(fontsize=8, frameon=False)
    ax.set_title(f"Front tire contact patch under braking (brush model), Fz = {fz:.0f} N, patch {2e3 * a:.0f} mm",
                 fontsize=11, loc="left", color=C_INK)
    fig.savefig(out / "contact_patch.png", dpi=140)
    return fig


def lap_tire(veh_cfg, out, track=None, veh=None, lap=None, name="lap_tire", n_laps=3):
    """Pass (veh, lap) to use an existing lap, or a config + track to solve one."""
    if lap is None:
        res = run_events(veh_cfg, tracks={"autocross": track}, events=("autocross",))
        lap, veh = res.laps["autocross"], res.vehicle
    ch = td.lap_tire_channels(veh, lap, n_laps=n_laps)
    panels = [("Fz_{}", "wheel load [N]"), ("dz_mm_{}", "vertical deflection [mm]"),
              ("carcass_y_mm_{}", "carcass lateral [mm]"), ("carcass_x_mm_{}", "carcass fore-aft [mm]"),
              ("slide_pct_{}", "patch sliding [%]"), ("T_surf_{}", f"tread temp, lap {n_laps} [C]")]
    fig, axs = plt.subplots(len(panels) + 1, 1, figsize=(13, 15), sharex=True, constrained_layout=True)
    axs[0].plot(ch.s, 3.6 * ch.v, color=C_INK2, lw=1.6)
    axs[0].set_ylabel("speed [km/h]")
    for ax, (key, lab) in zip(axs[1:], panels):
        for k in td.WHEELS:
            ax.plot(ch.s, ch[key.format(k)], color=WC[k], lw=1.2, label=WN[k])
        ax.set_ylabel(lab)
    axs[1].legend(fontsize=8, frameon=False, ncol=4)
    for a in axs:
        _style(a)
    axs[-1].set_xlabel("distance [m]")
    fig.suptitle(f"Tire deformation and temperature along the quasi-steady lap ({lap.time:.2f} s)",
                 fontsize=11, color=C_INK, x=0.01, ha="left")
    fig.savefig(out / f"{name}.png", dpi=130)
    return ch, fig


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "ct17_baseline.yaml")
    ap.add_argument("--track", type=Path, default=None, help="track .csv or logged run; default: a test circuit")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "tire")
    a = ap.parse_args(argv)
    warnings.simplefilter("ignore")
    plt.switch_backend("Agg")
    a.out.mkdir(parents=True, exist_ok=True)
    cfg = load_config(a.config)
    veh = Vehicle(cfg)
    d, _ = braking_sweep(veh, a.out)
    q = d[~d["abs"]]
    lock = q[(q.front_locked_s > 0) | (q.rear_locked_s > 0)]
    print(f"braking sweep: first lock at {lock.p_bar.iloc[0]:.1f} bar front "
          f"({'rear' if lock.rear_locked_s.iloc[0] > 0 else 'front'} first)" if len(lock) else "no lock-up in the sweep")
    r, _ = braking_deformation(veh, a.out)
    print("trail-braking stop:", {k: round(v, 2) if isinstance(v, float) else v for k, v in r.summary.items()})
    contact_patch(veh, a.out)
    if a.track:
        track = load_track(a.track, cfg.sim.ds)
    else:
        th = np.linspace(0, 2 * np.pi, 400)
        rr = 60 + 25 * np.sin(3 * th)
        track = from_xy(rr * np.cos(th), rr * np.sin(th))
        if cfg.powertrain.max_power is None and cfg.powertrain.torque_curve_file is None:
            cfg.powertrain.max_power = 60e3
    ch, _ = lap_tire(cfg, a.out, track)
    print("lap: peak vertical deflection {:.1f} mm, peak lateral carcass {:.1f} mm, tread temp after 3 laps {:.0f}-{:.0f} C"
          .format(ch[[f"dz_mm_{k}" for k in td.WHEELS]].max().max(),
                  ch[[f"carcass_y_mm_{k}" for k in td.WHEELS]].abs().max().max(),
                  ch[[f"T_surf_{k}" for k in td.WHEELS]].iloc[-1].min(), ch[[f"T_surf_{k}" for k in td.WHEELS]].iloc[-1].max()))
    plt.close("all")
    print(f"saved figures to {a.out}")


if __name__ == "__main__":
    main()
