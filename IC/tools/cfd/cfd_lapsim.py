"""CFD-coupled lap simulation from the command line (the notebook notebooks/cfd_lapsim.ipynb does the
same with plots).

    python tools/cfd/cfd_lapsim.py --stage preflight      # geometry check + what has to run (no CFD); do this after a geometry change
    python tools/cfd/cfd_lapsim.py --stage cfd            # run the CFD states (cached; ~15-20 min each at quick)
    python tools/cfd/cfd_lapsim.py --stage report         # fit, check against CFD, run the events, write results
    python tools/cfd/cfd_lapsim.py --stage all

Results: results/cfd_lapsim/<date_time>/ (results/cfd_lapsim/latest -> newest; CFD runs cached in results/cfd/runs/).
"""
from __future__ import annotations

import argparse
import contextlib
import io
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

import pandas as pd  # noqa: E402

import fsae_pt as fp  # noqa: E402
from fsae_vd import aero_cfd as AC  # noqa: E402
from fsae_vd import aero_study as AS  # noqa: E402

AUTOX = "data/tracks/ic_tracks2026/autocross_2026.csv"
ENDURO = "data/tracks/ic_tracks2026/endurance_2026_backstretch.csv"


def build_car(args):
    kw = {}
    try:                                           # track sets, when this checkout has them
        from fsae_vd.track_sets import load_track_set
        kw = load_track_set(args.track_set).build_car_kwargs()
    except Exception:
        kw = {"autocross_track": args.autocross, "endurance_track": args.endurance}
    with contextlib.redirect_stdout(io.StringIO()):
        cfg, ptc, logs, info = fp.calibrate.build_car(ROOT, verbose=False, **kw)
    return cfg, ptc


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=["preflight", "cfd", "report", "all"], default="all")
    ap.add_argument("--resolution", default="quick")
    ap.add_argument("--speed", type=float, default=20.1, help="fit-state speed [m/s] (45 mph = coast-down)")
    ap.add_argument("--car-lengths", type=float, default=10.0)
    ap.add_argument("--average-from", type=float, default=4.0)
    ap.add_argument("--no-check", action="store_true", help="skip the hold-out CFD states from the lap")
    ap.add_argument("--only", default=None, help="comma-separated state names to run (cfd stage; for parallel jobs)")
    ap.add_argument("--cache", default=str(AC.CACHE))
    ap.add_argument("--out", default=None)
    ap.add_argument("--track-set", default="ic_2026")
    ap.add_argument("--autocross", default=AUTOX)
    ap.add_argument("--endurance", default=ENDURO)
    a = ap.parse_args()

    cfg, ptc = build_car(a)
    print(f"calibrated car: grip lambda_mu = {cfg.tires.lambda_mu:.3f}", flush=True)
    base = AS.run(cfg, ptc)
    veh = fp.PTVehicle(cfg, ptc)
    states = AC.fit_states(a.speed)
    if not a.no_check:
        states += AC.check_states(veh, base.laps)
    S = {s.name: s for s in states}
    for s in states:
        print(s.describe(), flush=True)
    kw = dict(resolution=a.resolution, cache=a.cache, car_lengths=a.car_lengths, average_from=a.average_from,
              log=lambda m: print(m, flush=True))
    if a.stage == "preflight":
        pf = AC.preflight(states, resolution=a.resolution, cache=a.cache, car_lengths=a.car_lengths,
                          average_from=a.average_from, log=lambda m: print(m, flush=True))
        print("\n" + pf["states"][["state", "role", "cached", "folder"]].to_string(index=False))
        todo = pf["states"].loc[~pf["states"]["cached"], "state"].tolist()
        print("\ngeometry OK: every part is a closed solid on this grid" if pf["ok"] else
              "\nGEOMETRY PROBLEM: see the parts with closed = False or open_columns > 3")
        if todo:
            res = f" --resolution {a.resolution}"
            print(f"\nto run them all:        python tools/cfd/cfd_lapsim.py --stage cfd{res}")
            print("or in parallel shells:  " + "   ".join(f"python tools/cfd/cfd_lapsim.py --stage cfd{res} --only {n}" for n in todo[:2]) + "   ...")
            print(f"then:                   python tools/cfd/cfd_lapsim.py --stage report{res}")
        return
    if a.stage in ("cfd", "all"):
        run = [s for s in states if a.only is None or s.name in a.only.split(",")]
        AC.run_states(run, **kw)
    if a.stage == "cfd":
        return
    results = AC.run_states(states, only_cached=True, **kw)
    fit_names = [s.name for s in states if s.role == "fit"]
    fit = AC.fit_components({n: results[n] for n in fit_names}, S, veh.L, veh.a,
                            ground_effect=cfg.aero.ground_effect)
    out = Path(a.out) if a.out else AC.new_run_folder(a.resolution)
    fit.save(out)
    print("\nCFD fit (lap-sim units):\n", fit.table().round(4).to_string(), flush=True)
    cfgs = {"baseline (binder + ASSUMED)": cfg}
    notes = {}
    for m in AC.MODES:
        cfgs[f"CFD {m}"], notes[m] = AC.apply_fit(cfg, fit, m)
        notes[m].to_csv(out / f"changes_{m}.csv", index=False)
    aero_tab = AC.aero_summary(cfgs, ptc)
    aero_tab.to_csv(out / "aero_summary.csv")
    print("\nwhole-car aero in the lap sim at 45 mph:\n", aero_tab.round(3).to_string(), flush=True)
    chk = []
    for name, c in cfgs.items():
        d = AC.compare_model(AC.model_for(c) if "absolute" in name else fp.PTVehicle(c, ptc), results, S)
        d.insert(0, "aero model", name)
        chk.append(d)
    chk = pd.concat(chk)
    chk.to_csv(out / "model_vs_cfd.csv", index=False)
    lap_tab, _ = AC.compare_laps(cfgs, ptc)
    lap_tab.to_csv(out / "events.csv")
    print("\nevents:\n", lap_tab.round(3).to_string(), flush=True)
    print(f"\nwritten to {out}")


if __name__ == "__main__":
    main()
