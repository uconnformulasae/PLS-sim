"""Fit the engine's track torque shape (engine.track_shape vs rpm) from pedals-mode log replays.

The track torque factor (engine.torque_scale, fsae_pt.identify.track_torque_factor) is one number from the logged
full-throttle points above 8000 rpm, where the acceleration runs sit. Below that the engine is only used on corner
exits, where a straight-line force balance reads the cornering drag as missing torque. Here the corner model drives
each logged autocross run with the logged throttle in the gear the driver had in (``replay_log.replay(mode="pedals",
gear="log")``: its engine speed follows the logged rpm), so cornering, tire slip and weight transfer are the model's
and what is left between the model's and the car's acceleration at full throttle is engine torque:

    dT = (a_car - a_model) * m_eq(gear) * r            per clean full-throttle sample
    shape(rpm) -> the smooth curve through shape(rpm_i) (1 + dT_i / T_available_i)   (robust least squares,
                                                       curvature penalty; damped)

repeated until the bands stop moving. Clean: full throttle, near straight (|ay| < ``--ay-max``: at a corner exit the car is grip-limited and the
model's grip would read as engine torque), no traction-control easing, no brake, the model within 10 % of the car's speed (after a reset the speeds restart from the log). Bands with fewer than ``--min-n`` samples
keep their value. The shape multiplies engine.torque_scale (which stays the logged high-rpm factor, a reference);
beyond the end bands it is held flat.

Status (2026-12-25, the four 2026 autocross runs): the corner model and the fsae_pt force balance now agree (3.89 and
3.87 m/s^2 on the same samples; the rolling radius had been fitted 6 % small and the torque factor read cornering drag
as missing torque: it is 0.92 now, 0.90-0.97 in every log). Still no shape stored: only 2-11 clean samples per band
below 10000 rpm, and the excess left above 10500 rpm is mostly on one straight (610-690 m), not at one engine speed
(the launch at the same rpm is within 3 %), so it is drag, wind or grade rather than torque. Both need the test day in
PLS-sim/docs/third_gear_pulls.md (fitted by tools/logs/fit_test_day.py).

    python tools/logs/fit_track_torque_shape.py                # fit, print the result and the replays' time errors
    python tools/logs/fit_track_torque_shape.py --write        # and store it in configs/ct17_powertrain.yaml
"""
from __future__ import annotations

import argparse
import contextlib
import io
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools" / "logs"))

BANDS = np.arange(6000.0, 12001.0, 1000.0)     # band centres [rpm]


def samples(model, runs, ptc, ay_max=4.0):
    """Clean full-throttle samples of every run: rpm, gear, dT / T_available; and the replays' time errors."""
    from fsae_vd import replay_log as RL
    veh = model.veh
    out, info = [], []
    for run in runs:
        r = RL.replay(model, run, mode="pedals", gear="log")
        d = r.df
        a_car = np.gradient(d["v_log"].to_numpy(), d["t_log"].to_numpy())
        a_mod = np.gradient(d["v_model"].to_numpy(), d["t_model"].to_numpy())
        g = np.nan_to_num(d["gear_used"].to_numpy(), nan=1.0).round().astype(int).clip(1, veh.dt.n_gears)
        m_eq = np.array([veh.dt.equivalent_mass(k, veh.m) for k in g])
        rel = (a_car - a_mod) * m_eq * veh.dt.r / np.maximum(d["T_hi"].to_numpy(), 1.0)
        ok = ((d["throttle_log"] > 0.95) & (d["d_scale"] > 0.99) & (d["T_brake"] < 1.0)
              & (np.abs(d["ay_log"]) < ay_max)
              & np.isfinite(d["rpm_model"]) & (np.abs(d["v_model"] / d["v_log"] - 1) < 0.10)).to_numpy()
        out.append(np.c_[d["rpm_log"].to_numpy()[ok], g[ok], rel[ok]])
        info.append({"run": run.name, "time_err_pct": r.metrics.get("time_err_pct"), "resets": r.metrics.get("resets"),
                     "samples": int(ok.sum())})
    return np.vstack(out), info


def build(ptc_shape=None):
    import fsae_pt as fp
    from fsae_pt.vehicle_pt import PTVehicle
    from fsae_vd.chassis_corner_sym import CornerChassisModel
    from fsae_vd.track_sets import load_track_set
    from fsae_vd.vehicle import for_model
    ts = load_track_set("ic_2026")
    with contextlib.redirect_stdout(io.StringIO()):
        cfg, ptc, _, _ = fp.calibrate.build_car(ROOT, verbose=False, **ts.build_car_kwargs())
    if ptc_shape is not None:
        ptc.engine.track_shape_rpm, ptc.engine.track_shape = [float(x) for x in BANDS], [float(x) for x in ptc_shape]
    model = CornerChassisModel(for_model(PTVehicle(cfg, ptc), "corner"), driveline="halfshafts", saturate_drive=False)
    return cfg, ptc, model


def write_shape(shape, source):
    """Store engine.track_shape (at BANDS) in configs/ct17_powertrain.yaml, under torque_scale."""
    p = ROOT / "configs" / "ct17_powertrain.yaml"
    s = re.sub(r"  track_shape_rpm:.*\n  track_shape:.*\n", "", p.read_text())
    block = (f"  track_shape_rpm: {[int(b) for b in BANDS]}   # track torque shape\n"
             f"  track_shape: {np.round(shape, 3).tolist()}   #   from {source}\n")
    s, n = re.subn(r"(  torque_scale:.*\n)", lambda k: k.group(1) + block, s, count=1)
    if not n:
        raise ValueError(f"no engine.torque_scale line in {p}")
    p.write_text(s)
    print(f"wrote {p}")


def main(argv=None):
    from fsae_vd import replay_log as RL
    from replay_logs import RUNS_2026
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--iterations", type=int, default=4)
    ap.add_argument("--damping", type=float, default=0.8)
    ap.add_argument("--min-n", type=int, default=15)
    ap.add_argument("--ay-max", type=float, default=4.0, help="m/s^2: near-straight samples only (no traction limit)")
    ap.add_argument("--smooth", type=float, default=0.3, help="curvature penalty on the shape")
    ap.add_argument("--write", action="store_true", help="store the shape in configs/ct17_powertrain.yaml")
    a = ap.parse_args(argv)
    shape = np.ones(BANDS.size)
    cfg, ptc, model = build(shape)
    runs = [RL.load_run(ROOT / "data" / "logs" / f, t0, t1, cfg, ptc) for f, t0, t1 in RUNS_2026]
    first = None
    for it in range(a.iterations + 1):
        cfg, ptc, model = build(shape)
        pts, info = samples(model, runs, ptc, a.ay_max)
        if first is None:
            first = info
        # one smooth curve: shape_new(rpm_i) = shape(rpm_i) (1 + rel_i) in the least-squares sense (robust),
        # through the band nodes by linear interpolation, with a curvature penalty (no band-to-band zig-zag)
        B = np.array([np.interp(r, BANDS, np.eye(BANDS.size)[j]) for j in range(BANDS.size) for r in [pts[:, 0]]]).T
        tgt = (B @ shape) * (1.0 + pts[:, 2])
        counts = np.array([int(np.sum(np.abs(pts[:, 0] - b) < 500)) for b in BANDS])
        D2 = np.diff(np.eye(BANDS.size), 2, axis=0)
        sw = np.sqrt(np.maximum(counts, 1))
        prior = np.diag(np.where(counts >= a.min_n, 0.0, 10.0))         # bands without data stay where they are
        from scipy.optimize import least_squares
        fit = least_squares(lambda x: np.r_[B @ x - tgt, a.smooth * np.sqrt(len(tgt)) * (D2 @ x),
                                            prior @ (x - shape) * np.sqrt(len(tgt))],
                            shape, loss="huber", f_scale=0.1)
        step = fit.x / shape - 1.0
        terr = [x["time_err_pct"] for x in info]
        print(f"iteration {it}: shape {np.round(shape, 3).tolist()}  samples {counts.tolist()}  "
              f"step {np.round(step, 3).tolist()}  time errors {np.round(terr, 1).tolist()} %", flush=True)
        if it == a.iterations or np.max(np.abs(step)) < 0.01:
            break
        shape = np.clip(shape * (1.0 + a.damping * step), 0.5, 1.3)
    print("\nbefore (shape 1):", [(x["run"], x["time_err_pct"], x["resets"]) for x in first])
    print("after:           ", [(x["run"], x["time_err_pct"], x["resets"]) for x in info])
    print(f"\ntrack_shape_rpm: {[int(b) for b in BANDS]}\ntrack_shape: {np.round(shape, 3).tolist()}")
    if a.write:
        write_shape(shape, "pedals-mode replays of the 2026 autocross, logged gear")


if __name__ == "__main__":
    main()
