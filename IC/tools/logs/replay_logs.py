"""V01 log replay: drive logged runs with the corner model and report how closely it follows the car.

    python tools/logs/replay_logs.py                                   # the 2026 autocross runs, both modes
    python tools/logs/replay_logs.py --run 2026_MIS_AutoX_Jack_2540.xrk 104 160 --mode speed
    python tools/logs/replay_logs.py --driveline rigid --out results/replay

Writes to --out (default results/replay): summary.csv (one row per run and mode: completed, resets, rms errors
and correlations of speed, ax, ay, yaw / roll / pitch rate, time error, driver interventions), resets.csv (every
place the model could not follow the car, with why) and one <run>_<mode>.csv per replay on a 1 m grid.
The logs (data/logs/*.xrk) are not in git; see fsae_vd/replay_log.py for what the replay can and cannot test.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

# (log file, start, end [s logger time]): one timed run each
RUNS_2026 = [("2026_MIS_AutoX_Jack_2540.xrk", 40, 97), ("2026_MIS_AutoX_Jack_2540.xrk", 104, 160),
             ("2026_MIS_AutoX_Finn_2539.xrk", 166, 224), ("2026_MIS_AutoX_Finn_2539.xrk", 249, 309)]


def main(argv=None):
    import pandas as pd
    import fsae_pt as fp
    from fsae_pt.vehicle_pt import PTVehicle
    from fsae_vd import replay_log as RL
    from fsae_vd.chassis_corner_sym import CornerChassisModel
    from fsae_vd.track_sets import load_track_set
    from fsae_vd.vehicle import for_model

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", nargs=3, action="append", metavar=("LOG", "T0", "T1"),
                    help="a run: log file in data/logs, start and end time [s] (repeatable)")
    ap.add_argument("--mode", choices=("pedals", "speed", "both"), default="both")
    ap.add_argument("--driveline", choices=("halfshafts", "rigid"), default="halfshafts")
    ap.add_argument("--track-set", default="ic_2026")
    ap.add_argument("--out", default=str(ROOT / "results" / "replay"))
    a = ap.parse_args(argv)
    runs = [(f, float(t0), float(t1)) for f, t0, t1 in a.run] if a.run else RUNS_2026
    modes = ("pedals", "speed") if a.mode == "both" else (a.mode,)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    ts = load_track_set(a.track_set)
    with contextlib.redirect_stdout(io.StringIO()):
        cfg, ptc, _, _ = fp.calibrate.build_car(ROOT, verbose=False, **ts.build_car_kwargs())
    model = CornerChassisModel(for_model(PTVehicle(cfg, ptc), "corner"), driveline=a.driveline)
    print(f"car built ({time.time() - t0:.0f} s), corner model, driveline {a.driveline}")

    rows, resets = [], []
    for f, r0, r1 in runs:
        run = RL.load_run(ROOT / "data" / "logs" / f, r0, r1, cfg, ptc)
        tag = f"{Path(f).stem} {r0:.0f}-{r1:.0f}"
        for mode in modes:
            t1 = time.time()
            r = RL.replay(model, run, mode=mode)
            m = r.metrics
            rows.append({"run": tag, "mode": mode, "error": r.error, **m, "wall_s": round(time.time() - t1, 1)})
            if len(r.events):
                resets.append(r.events.assign(run=tag, mode=mode))
            r.df.to_csv(out / f"{Path(f).stem}_{r0:.0f}_{mode}.csv", index=False)
            print(f"  {tag:32s} {mode:6s} {'done' if r.completed else 'FAILED':6s} resets {m.get('resets', 0):2d}  "
                  f"time {m.get('time_err_pct', float('nan')):+5.1f}%  ay corr {m.get('ay_corr', float('nan')):.2f}  "
                  f"yaw corr {m.get('yaw_rate_corr', float('nan')):.2f}  {r.error}")
    pd.DataFrame(rows).to_csv(out / "summary.csv", index=False)
    if resets:
        pd.concat(resets).to_csv(out / "resets.csv", index=False)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
