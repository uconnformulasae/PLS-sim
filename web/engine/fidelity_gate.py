"""The accuracy gate of the preview fidelity: every event time and score of every car in a sample, at a faster
setting of the grip envelope, against the full run.

    python web/engine/fidelity_gate.py                      the preview as it is set (web/bridge FIDELITY), all cars
    python web/engine/fidelity_gate.py --candidates         a ladder of settings, to choose the preview from
    python web/engine/fidelity_gate.py --set holdout        only the cars the preview was not chosen on

It passes when the worst difference is inside lapsim_web.FIDELITY_GATE. web/tests/test_fidelity.py runs a part of
the same sample on every test run; run this in full after changing the envelope, the lap solver or FIDELITY.
Envelopes are built cold here (LAPSIM_GGV_CACHE=0) so that the times compare.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

WEB = Path(__file__).resolve().parents[1]
os.environ.setdefault("LAPSIM_HOME", str(WEB.parent))
sys.path.insert(0, str(WEB / "bridge"))

EVENTS = ("acceleration", "skidpad", "autocross")
# Each car: the baseline with these inputs multiplied by a factor. "chosen": the cars the preview's settings were
# picked on (2026-12-29); "holdout": cars they were not, which the gate must pass all the same.
CARS = {
    "chosen": {
        "ic": [{}, {"vehicle:mass.mass_no_driver": 1.10}, {"vehicle:mass.cg_height": 1.15}, {"vehicle:mass.front_weight_fraction": 0.94},
               {"vehicle:tires.lambda_mu": 0.92}, {"vehicle:geometry.track_front": 0.93}, {"pt:final_drive.rear_sprocket": 1.125},
               {"vehicle:tires.pressure_front": 1.2},
               {"vehicle:mass.mass_no_driver": 0.92, "vehicle:mass.cg_height": 0.9, "vehicle:geometry.wheelbase": 1.05}],
        "ev": [{}, {"vehicle:mass.mass_no_driver": 0.9}, {"vehicle:mass.cg_height": 1.15}, {"ev:motor.peak_torque": 0.8},
               {"vehicle:tires.lambda_mu": 1.08}, {"ev:drivetrain.rear_sprocket": 0.9},
               {"vehicle:mass.front_weight_fraction": 1.06, "vehicle:geometry.track_rear": 1.05}],
    },
    "holdout": {
        "ic": [{"vehicle:mass.mass_no_driver": 0.85}, {"vehicle:mass.cg_height": 0.8}, {"vehicle:mass.front_weight_fraction": 1.08},
               {"vehicle:tires.lambda_mu": 1.12}, {"vehicle:geometry.wheelbase": 0.95, "vehicle:geometry.track_rear": 1.06},
               {"pt:final_drive.rear_sprocket": 0.875}, {"vehicle:brakes.front_bias": 1.12}, {"vehicle:tires.pressure_rear": 0.8},
               {"vehicle:mass.driver_mass": 1.3, "vehicle:tires.lambda_mu": 0.95, "vehicle:mass.cg_height": 1.1}],
        "ev": [{"vehicle:mass.mass_no_driver": 1.12}, {"vehicle:mass.cg_height": 0.85}, {"ev:motor.peak_power": 0.7},
               {"vehicle:tires.lambda_mu": 0.9}, {"ev:drivetrain.rear_sprocket": 1.12, "vehicle:mass.front_weight_fraction": 0.95},
               {"vehicle:geometry.track_front": 1.06, "vehicle:geometry.wheelbase": 1.04}],
    },
}
CANDIDATES = {"limit_tol 0.001": {"limit_tol": 0.001}, "limit_tol 0.01": {"limit_tol": 0.01},
              "30 x 15, 0.01": {"n_v": 30, "n_ay": 15, "limit_tol": 0.01}, "20 x 25, 0.01": {"n_v": 20, "n_ay": 25, "limit_tol": 0.01},
              "20 x 15, 0.01": {"n_v": 20, "n_ay": 15, "limit_tol": 0.01}, "16 x 11, 0.01": {"n_v": 16, "n_ay": 11, "limit_tol": 0.01},
              "12 x 9, 0.02": {"n_v": 12, "n_ay": 9, "limit_tol": 0.02}}
_BASE = {}


def overrides(car, factors):
    """{input: factor} -> {input: value} on this car's baseline (whole numbers stay whole)."""
    import lapsim_web
    if car not in _BASE:
        _BASE[car] = {i["key"]: i["value"] for i in lapsim_web.schema(car)["inputs"] if i.get("kind") == "number"}
    b = _BASE[car]
    return {k: (round(b[k] * f) if isinstance(b[k], int) else b[k] * f) for k, f in factors.items()}


def one(job):
    """(car, factors, fidelity) -> the run's event times and points, and its time."""
    import lapsim_web
    car, factors, fidelity = job
    t0 = time.perf_counter()
    r = lapsim_web.run(car, overrides(car, factors), list(EVENTS), False, False, fidelity)
    return {e: (d.get("time_s"), d.get("points")) for e, d in r["events"].items()}, time.perf_counter() - t0


def differences(fast, full):
    """Worst |t / t_full - 1| and |points - points_full| over the events of one car."""
    dt = max((abs(fast[e][0] / full[e][0] - 1) for e in full if fast[e][0] and full[e][0]), default=0.0)
    dp = max((abs(fast[e][1] - full[e][1]) for e in full if fast[e][1] is not None and full[e][1] is not None), default=0.0)
    return dt, dp


def measure(settings, sets=("chosen", "holdout"), workers=None, say=print):
    """{name: fidelity} over the cars of ``sets`` -> {name: {"time_rel", "points", "speed", "worst_car"}}."""
    import multiprocessing as mp
    os.environ["LAPSIM_GGV_CACHE"] = "0"
    cars = [(car, f) for s in sets for car, lst in CARS[s].items() for f in lst]
    jobs = [(car, f, fid) for car, f in cars for fid in ("full", *settings.values())]
    with mp.get_context("spawn").Pool(workers or min(4, max(1, (os.cpu_count() or 2) // 2))) as pool:
        res = pool.map(one, jobs, chunksize=1)
    n, out = 1 + len(settings), {}
    for j, name in enumerate(settings, start=1):
        row = {"time_rel": 0.0, "points": 0.0, "worst_car": None, "seconds": 0.0, "full_seconds": 0.0}
        for i, (car, f) in enumerate(cars):
            (full, t_full), (fast, t_fast) = res[i * n], res[i * n + j]
            dt, dp = differences(fast, full)
            if dt >= row["time_rel"]:
                row["worst_car"] = f"{car} {f or 'baseline'}"
            row["time_rel"], row["points"] = max(row["time_rel"], dt), max(row["points"], dp)
            row["seconds"] += t_fast
            row["full_seconds"] += t_full
        row["speed"] = row["seconds"] / row["full_seconds"]
        out[name] = row
        say(f"{name:18s} worst event time {100 * row['time_rel']:7.4f} %   worst points {row['points']:6.3f}   "
            f"{row['speed']:4.2f} x the full run's time   ({len(cars)} cars; worst: {row['worst_car']})")
    return out


def main():
    import lapsim_web
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--candidates", action="store_true", help="measure a ladder of settings instead of the preview")
    ap.add_argument("--set", choices=("chosen", "holdout", "all"), default="all")
    ap.add_argument("--workers", type=int, default=None)
    a = ap.parse_args()
    gate = lapsim_web.FIDELITY_GATE
    sets = ("chosen", "holdout") if a.set == "all" else (a.set,)
    out = measure(CANDIDATES if a.candidates else {"preview": lapsim_web.FIDELITY["preview"]}, sets, a.workers)
    print(f"gate: event time within {100 * gate['time_rel']:.2f} %, points within {gate['points']}")
    if not a.candidates:
        ok = out["preview"]["time_rel"] <= gate["time_rel"] and out["preview"]["points"] <= gate["points"]
        print("PASS" if ok else "FAIL: slow the preview down (web/bridge/lapsim_web.py FIDELITY) until it passes")
        sys.exit(0 if ok else 1)
    print(json.dumps({k: {"time_rel": round(v["time_rel"], 6), "points": round(v["points"], 3), "speed": round(v["speed"], 3)} for k, v in out.items()}))


if __name__ == "__main__":
    main()
