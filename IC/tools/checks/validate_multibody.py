"""Validate the multibody minimum-time lap simulation against the quasi-steady model and the logs.

    python tools/checks/validate_multibody.py                      # accel + skidpad + autocross, corner model
    python tools/checks/validate_multibody.py --model axle         # faster: the lumped-axle model
    python tools/checks/validate_multibody.py --events accel skidpad --ds 1.5

Car: the CT17 calibrated from the 2026 Michigan logs (fsae_pt.calibrate.build_car: gearing, engine
fit to the WOT log points, grip scaled to the 5.092 s skidpad). For each event it reports

    logged     from data/logs (*.xrk): 75 m accel times from launch, full autocross run times
    qss        fsae_pt quasi-steady gear-by-gear solver
    ocp        multibody minimum-time optimal control (this branch)
    replay     the OCP inputs integrated forward in time (discretization check)
    chassis    the independent numpy transient model driving the OCP speed profile (center line)

and writes summary.csv, summary.md and the autocross speed trace (speed_autocross.csv / .png) to
results/multibody_validation/<timestamp>/.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import fsae_vd as vd  # noqa: E402
from fsae_pt.calibrate import build_car  # noqa: E402
from fsae_pt.identify import logged_lap  # noqa: E402
from fsae_pt.lapsim_pt import run_events_pt  # noqa: E402
from fsae_pt.vehicle_pt import PTVehicle  # noqa: E402
from fsae_vd.ocp import OCPOptions, min_time_lap  # noqa: E402
from fsae_vd.track import circle, load_track, straight  # noqa: E402
from fsae_vd.validate_mb import (chassis_check, log_accel_time, log_run_times, replay,  # noqa: E402
                                 speed_trace_error)

def _max_ay_g(df, m):
    """Largest lateral acceleration from the tire forces (body frame, front steer rotated) [g]."""
    if "ay" in df:
        return float(np.max(np.abs(df["ay"])) / 9.81)
    cd, sd = np.cos(df["delta"]), np.sin(df["delta"])
    fy = (df["Fx_fl"] + df["Fx_fr"]) * sd + (df["Fy_fl"] + df["Fy_fr"]) * cd + df["Fy_rl"] + df["Fy_rr"]
    return float(np.max(np.abs(fy)) / (m * 9.81))


SKIDPAD_LOGGED = 5.092       # s, best CT-17 Michigan 2026 skidpad (R/L mean) the grip is calibrated to (build_car default)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--events", nargs="+", default=["accel", "skidpad", "autocross"])
    ap.add_argument("--model", default="corner", choices=["corner", "axle"])
    ap.add_argument("--ds", type=float, default=2.0, help="OCP interval length [m]")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    warnings.filterwarnings("ignore")
    out = Path(a.out) if a.out else ROOT / "results" / "multibody_validation" / _dt.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    out.mkdir(parents=True, exist_ok=True)

    cfg, pt, logs, info = build_car(ROOT, verbose=False)
    veh = PTVehicle(cfg, pt)
    ev_names = {"accel": "acceleration", "skidpad": "skidpad", "autocross": "autocross"}
    qss = run_events_pt(cfg, pt, events=tuple(ev_names[e] for e in a.events), veh=veh)
    rows, notes = [], []

    def ocp_row(event, track, opts, qss_lap, logged, log_note, check=True):
        t0 = time.time()
        res, ocp = min_time_lap(veh, track, a.model, opts, qss=qss_lap)
        res.df.to_csv(out / f"ocp_{event}.csv", index=False)
        df_ = res.df
        kap_path = np.asarray(track.kappa)
        k_c = np.interp(df_["s"], track.s, kap_path)
        path_len = float(np.sum(np.diff(np.r_[0.0, df_["s"]]) * (1 - df_["n"] * k_c) / np.cos(df_["xi"])))
        row = {"event": event, "logged_s": logged, "logged_from": log_note,
               "qss_s": float(qss.times[ev_names[event]]) if event != "accel" else
               float(qss.laps["acceleration"].summary["time_0_75m_s"]),
               "ocp_s": res.time, "ocp_status": res.status, "ocp_success": res.success, "ocp_optimal": res.optimal,
               "ocp_constr_viol": getattr(res, "constr_viol", np.nan), "ocp_iter": res.iterations,
               "ocp_wall_s": round(time.time() - t0, 1), "ocp_path_length_m": path_len,
               "ocp_max_ay_g": _max_ay_g(df_, veh.m)}
        if check:
            rp = replay(ocp.model, track, res, dt=0.005)
            row.update(replay_s=rp.time, replay_max_offset_m=rp.max_offset_error, replay_max_speed_err=rp.max_speed_error)
        print(row, flush=True)
        return row, res, ocp

    if "accel" in a.events:
        times = [t for k, d in logs.items() if "accel" in k.lower() for t in log_accel_time(d)]
        row, res, ocp = ocp_row("accel", straight(cfg.events.accel_length, 0.5),
                                OCPOptions(ds=min(a.ds, 1.5), v0=1.0), None,
                                float(np.min(times)) if times else np.nan,
                                f"best of {len(times)} logged runs (median {np.median(times):.3f} s), from launch < 1 m/s")
        rows.append(row)
        notes.append("accel: OCP starts at 1 m/s (s_dot > 0); QSS and logs from rest / launch")
    if "skidpad" in a.events:
        tr = circle(cfg.events.skidpad_radius, 0.25)
        row, res, ocp = ocp_row("skidpad", tr, OCPOptions(ds=min(a.ds, 1.0), half_width=1.5),
                                qss.laps["skidpad"], SKIDPAD_LOGGED, "team skidpad time used to calibrate grip")
        cen, _ = min_time_lap(veh, tr, a.model, OCPOptions(ds=min(a.ds, 1.0), half_width=0.2), qss=qss.laps["skidpad"])
        cc = chassis_check(veh, tr, cen)
        row.update(ocp_centerline_s=cen.time, chassis_on_ocp_profile_s=cc.summary["time_s"],
                   chassis_completed=cc.summary["completed"], chassis_grip_scale_min=cc.summary["min_adaptive_grip_scale"])
        rows.append(row)
    if "autocross" in a.events and cfg.events.autocross_track:
        tr = load_track(cfg.events.autocross_track, 0.5)
        runs = [(k, s0, s1, dur) for k, d in logs.items() if "autox" in k.lower()
                for s0, s1, dur in log_run_times(d)]
        full = []
        for k, s0, s1, dur in runs:
            d = logs[k]
            seg = d[(d["t"] >= s0) & (d["t"] <= s1)]
            dist = float(seg["s"].iloc[-1] - seg["s"].iloc[0])
            if dist > 0.9 * tr.length:
                full.append((dur, k, s0, s1, dist))
        full.sort()
        best = full[0] if full else None
        row, res, ocp = ocp_row("autocross", tr, OCPOptions(ds=a.ds, v0=1.0), qss.laps["autocross"],
                                best[0] if best else np.nan,
                                f"fastest of {len(full)} full logged runs ({best[1]}, {best[4]:.0f} m logged vs "
                                f"{tr.length:.0f} m track)" if best else "no full run in the logs",
                                check=False)
        cen, _ = min_time_lap(veh, tr, a.model, OCPOptions(ds=a.ds, v0=1.0, half_width=0.6), qss=qss.laps["autocross"])
        row["ocp_centerline_s"] = cen.time
        cen.df.to_csv(out / "ocp_autocross_centerline.csv", index=False)
        if best:
            lg = logged_lap(logs[best[1]], pt, best[2], best[3])
            lg["s"] = lg["s"] * tr.length / max(lg["s"].iloc[-1], 1.0)          # logged distance onto the track length
            q = qss.laps["autocross"]
            row["qss_speed_rms_vs_log"] = speed_trace_error(np.asarray(q.s), np.asarray(q.v), lg["s"].to_numpy(),
                                                            lg["v"].to_numpy())["rms"]
            row["ocp_speed_rms_vs_log"] = speed_trace_error(res.df["s"].to_numpy(), res.df["speed"].to_numpy(),
                                                            lg["s"].to_numpy(), lg["v"].to_numpy())["rms"]
            tr_df = pd.DataFrame({"s": lg["s"], "v_log": lg["v"],
                                  "v_qss": np.interp(lg["s"], q.s, q.v),
                                  "v_ocp": np.interp(lg["s"], res.df["s"], res.df["speed"])})
            tr_df.to_csv(out / "speed_autocross.csv", index=False)
            try:
                import matplotlib
                matplotlib.use("Agg")
                import matplotlib.pyplot as plt
                fig, ax = plt.subplots(figsize=(11, 4))
                ax.plot(tr_df["s"], tr_df["v_log"] * 3.6, color="#a3a29b", lw=1.2, label=f"logged ({best[1]})")
                ax.plot(tr_df["s"], tr_df["v_qss"] * 3.6, color="#2a78d6", lw=1.2, label="quasi-steady")
                ax.plot(tr_df["s"], tr_df["v_ocp"] * 3.6, color="#e34948", lw=1.2, label=f"multibody OCP ({a.model})")
                ax.set_xlabel("distance [m]"); ax.set_ylabel("speed [km/h]"); ax.legend(frameon=False)
                ax.spines[["top", "right"]].set_visible(False)
                fig.tight_layout(); fig.savefig(out / "speed_autocross.png", dpi=130)
            except Exception as e:                          # plotting is optional
                notes.append(f"plot skipped: {e}")
        rows.append(row)
        notes.append("autocross: the logged distance is rescaled onto the track file's length for the speed trace")
    df = pd.DataFrame(rows)
    df.to_csv(out / "summary.csv", index=False)
    lines = [f"# Multibody validation ({a.model} model, ds {a.ds} m)", "",
             f"Car: CT17 calibrated to the 2026 Michigan logs (lambda_mu {info.get('lambda_mu', float('nan')):.3f}).", "",
             df.to_markdown(index=False, floatfmt=".3f"), "", "Notes:"] + [f"- {n}" for n in notes]
    (out / "summary.md").write_text("\n".join(lines))
    print(f"\nwritten to {out}")
    return df, out


if __name__ == "__main__":
    main()
