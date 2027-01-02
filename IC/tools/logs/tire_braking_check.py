"""Check the dynamic tire / braking simulator against logged braking events.

Each braking event found in the log (tools/logs/brake_analysis.py) is replayed: the logged front and
rear line pressures drive tire_dynamic.simulate_braking from the logged entry speed, and the
simulated speed, deceleration and front wheel speed are compared with the log. Front wheel speed
is the direct check of the slip / lock-up dynamics.

Usage (repository root):
  python tools/logs/tire_braking_check.py "data/logs/other/CT-16IC_Autocross_Generic testing_a_1719.xrk"
  python tools/logs/tire_braking_check.py <log.xrk> --fit          # re-fit brake torque from this log first
  python tools/logs/tire_braking_check.py <log.xrk> --events 3 7 17 --config configs/ct17_baseline.yaml

Note: the vehicle is whatever --config describes. Replaying a CT-16 log with the CT-17 config
compares two different cars (mass, tires, brakes), so expect offsets.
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

from brake_analysis import (C_AQUA, C_BLUE, C_INK, C_INK2, C_ORANGE, C_YELLOW, _style, build_frame,  # noqa: E402
                            find_events, load_xrk)
from fsae_vd import Vehicle, load_config                                                          # noqa: E402
from fsae_vd import tire_dynamic as td                                                            # noqa: E402
from fsae_vd.units import G0                                                                      # noqa: E402


def replay(veh, df, ev, pre=0.3, post=0.1, engine_brake=0.0, lateral=True, tire_temp_C=55.0):
    """Simulate one logged event: logged pressures, and (lateral=True) the logged lateral
    acceleration so trail braking is included. Returns (log window, simulation result)."""
    # start where the pedal is first pressed (the model has no throttle, so it must not see the
    # driver still accelerating before the stop)
    lead = df[(df["t"] >= ev.t_start - pre) & (df["t"] <= ev.t_start)]
    pressed = lead[lead["p_f"] > 1.0]
    t0 = float(pressed["t"].iloc[0]) if len(pressed) else float(ev.t_start)
    t1 = ev.t_end + post
    w = df[(df["t"] >= t0) & (df["t"] <= t1)].copy()
    w["tr"] = w["t"] - t0
    pf = np.clip(w["p_f"].interpolate(limit_direction="both").to_numpy(), 0, None) * 1e5
    pr = (np.clip(w["p_r"].interpolate(limit_direction="both").to_numpy(), 0, None) * 1e5 if "p_r" in w else None)
    v0 = float(w["v_s"].iloc[0])
    ay = None
    if lateral and "ay_imu" in w:
        ay = (w["tr"].to_numpy(), np.abs(w["ay_imu"].interpolate(limit_direction="both").to_numpy()) * G0)
    r = td.simulate_braking(veh, v0, pressure=(w["tr"].to_numpy(), pf, pr), ay=ay, t_end=float(w["tr"].iloc[-1]),
                            engine_brake=engine_brake, stop_speed=0.3, tire_temp_C=tire_temp_C)
    return w, r


def metrics(w, r):
    s = r.df
    v_sim = np.interp(w["tr"], s["t"], s["v"], right=np.nan)
    m = np.isfinite(v_sim)
    out = {"v0_kph": 3.6 * w["v_s"].iloc[0],
           "dv_log_kph": 3.6 * (w["v_s"].iloc[0] - w["v_s"].iloc[-1]),
           "dv_sim_kph": 3.6 * (s["v"].iloc[0] - np.interp(w["tr"].iloc[-1], s["t"], s["v"])),
           "v_rms_err_kph": 3.6 * float(np.sqrt(np.nanmean((v_sim[m] - w["v_s"].to_numpy()[m]) ** 2))),
           "peak_decel_log_g": float(-np.nanmin(w["ax_imu"] if "ax_imu" in w else w["ax_speed"])),
           "peak_decel_sim_g": float(-s["ax_g"].min()),
           "sim_front_lock_s": r.summary["front_locked_s"], "sim_rear_lock_s": r.summary["rear_locked_s"]}
    fronts = [k for k in ("v_fl", "v_fr") if k in w]
    if fronts:
        slip = (w[fronts].min(axis=1) / w["v"]).where(w["v"] > 5)
        out["log_front_min_wheel_ratio"] = float(slip.min())
        sim_ratio = (s[["wheel_v_fo", "wheel_v_fi"]].min(axis=1) / s["v"]).where(s["v"] > 5)
        out["sim_front_min_wheel_ratio"] = float(sim_ratio.min())
    out["peak_ay_log_g"] = float(s["ay_g"].max())
    out["sim_peak_dz_front_mm"] = float(s[["dz_mm_fo", "dz_mm_fi"]].max().max())
    out["sim_peak_carcass_x_front_mm"] = float(s[["carcass_x_mm_fo", "carcass_x_mm_fi"]].abs().max().max())
    out["sim_peak_slide_front_pct"] = float(s[["slide_pct_fo", "slide_pct_fi"]].max().max())
    return out


def plot(cases, path, title):
    import matplotlib.pyplot as plt
    n = len(cases)
    fig, axs = plt.subplots(4, n, figsize=(4.2 * n, 11), squeeze=False, constrained_layout=True)
    for j, (ev, w, r) in enumerate(cases):
        s = r.df
        ax = axs[0, j]
        ax.plot(w["tr"], w["p_f"], color=C_BLUE, lw=1.4, label="front")
        if "p_r" in w:
            ax.plot(w["tr"], w["p_r"], color=C_ORANGE, lw=1.4, label="rear")
        ax.set_title(f"event {int(ev.event)}  ({ev.v_entry_kph:.0f} km/h entry)", fontsize=10, loc="left")
        ax = axs[1, j]
        ax.plot(w["tr"], 3.6 * w["v_s"], color=C_INK2, lw=2.2, label="car, log")
        ax.plot(s["t"], 3.6 * s["v"], color=C_BLUE, lw=1.4, ls="--", label="car, sim")
        for k, lab in (("v_fl", "FL wheel, log"), ("v_fr", "FR wheel, log")):
            if k in w:
                ax.plot(w["tr"], 3.6 * w[k], color=C_AQUA, lw=0.9, alpha=0.9, label=lab if k == "v_fl" else None)
        ax.plot(s["t"], 3.6 * s["wheel_v_fi"], color=C_ORANGE, lw=1.2, label="inside front wheel, sim")
        ax = axs[2, j]
        axl = w["ax_imu"] if "ax_imu" in w else w["ax_speed"]
        ax.plot(w["tr"], -axl, color=C_INK2, lw=2.2, label="log")
        ax.plot(s["t"], -s["ax_g"], color=C_BLUE, lw=1.4, ls="--", label="sim")
        ax = axs[3, j]
        ax.plot(s["t"], s["dz_mm_fo"], color=C_BLUE, lw=1.3, label="front-outside vertical")
        ax.plot(s["t"], s["dz_mm_ri"], color=C_ORANGE, lw=1.3, label="rear-inside vertical")
        ax.plot(s["t"], -s["carcass_x_mm_fo"], color=C_AQUA, lw=1.3, label="front-outside carcass fore-aft")
        ax.plot(s["t"], s["carcass_y_mm_fo"], color=C_YELLOW, lw=1.3, label="front-outside carcass lateral")
        for a in axs[:, j]:
            _style(a)
        axs[3, j].set_xlabel("time from window start [s]")
    for i, lab in enumerate(("line pressure [bar]", "speed [km/h]", "deceleration [g]", "deformation, sim [mm]")):
        axs[i, 0].set_ylabel(lab)
        axs[i, 0].legend(fontsize=7, frameon=False, loc="best")
    fig.suptitle(title, fontsize=11, color=C_INK, x=0.01, ha="left")
    fig.savefig(path, dpi=130)
    return fig


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("xrk", type=Path, nargs="?", default=ROOT / "data" / "logs" / "other" / "CT-16IC_Autocross_Generic testing_a_1719.xrk")
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "ct17_baseline.yaml")
    ap.add_argument("--events", type=int, nargs="*", help="event numbers (default: the 4 hardest stops)")
    ap.add_argument("--fit", action="store_true", help="fit brake torque per bar from this log first")
    ap.add_argument("--straight", action="store_true", help="ignore the logged lateral acceleration")
    ap.add_argument("--tire-temp", type=float, default=55.0, help="tire temperature at the start of each stop [C]")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "tire")
    a = ap.parse_args(argv)

    warnings.simplefilter("ignore")
    import matplotlib.pyplot as plt
    plt.switch_backend("Agg")
    cfg = load_config(a.config)
    veh = Vehicle(cfg)
    log, info = load_xrk(a.xrk)
    df, notes = build_frame(log, info)
    ev = find_events(df)
    if not len(ev):
        raise SystemExit("no braking events in this log")
    eb = 0.0
    if a.fit:
        fit = td.fit_brake_torque(df, veh)
        for k, v in fit.items():
            if k != "fit":
                cfg.set(k, v)
        veh = Vehicle(cfg)
        eb = max(fit["fit"]["c0_N"], 0.0)
        f = fit["fit"]
        print(f"brake torque fit: front {f['kf_Nm_per_bar']:.2f}, rear {f['kr_Nm_per_bar']:.2f} N*m/bar per wheel, "
              f"lag {f['lag_s']:.2f} s, constant drag {f['c0_N']:.0f} N (engine braking), r2 {f['r2']:.2f}")
    pick = ev[ev["event"].isin(a.events)] if a.events else ev.nlargest(4, "p_f_peak_bar").sort_values("event")
    cases, rows = [], []
    for _, e in pick.iterrows():
        w, r = replay(veh, df, e, engine_brake=eb, lateral=not a.straight, tire_temp_C=a.tire_temp)
        cases.append((e, w, r))
        rows.append({"event": int(e.event), **metrics(w, r)})
    tab = pd.DataFrame(rows)
    a.out.mkdir(parents=True, exist_ok=True)
    stem = a.xrk.stem.replace(" ", "_")
    tab.to_csv(a.out / f"braking_validation_{stem}.csv", index=False)
    plot(cases, a.out / f"braking_validation_{stem}.png",
         f"Braking replay: logged pressures -> dynamic tire model ({cfg.name}) vs {a.xrk.name}")
    with pd.option_context("display.width", 200, "display.max_columns", None):
        print(tab.round(2).to_string(index=False))
    print(f"\nSaved {a.out / f'braking_validation_{stem}.png'}")


if __name__ == "__main__":
    main()
