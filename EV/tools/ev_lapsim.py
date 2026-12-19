#!/usr/bin/env python
"""Run the CT-17EV lap simulation and write the results.

    python tools/ev_lapsim.py                         # all events + sweeps -> results/lapsim/<date_time>/
    python tools/ev_lapsim.py --status                # which inputs are still placeholders
    python tools/ev_lapsim.py --power-limit 55        # endurance (and every event) at 55 kW
    python tools/ev_lapsim.py --set drivetrain.rear_sprocket=40 --set mass.mass_no_driver="245 kg"
    python tools/ev_lapsim.py --no-sweeps --events acceleration autocross
    python tools/ev_lapsim.py --layout awd_hub        # hub motors on all four wheels (or rear_hub)
    python tools/ev_lapsim.py --compare-layouts       # single motor against rear and four hub motors
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")

import fsae_ev as ev  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--vehicle", default=str(ev.VEHICLE_FILE))
    ap.add_argument("--powertrain", default=str(ev.POWERTRAIN_FILE))
    ap.add_argument("--track-set", default=str(ev.TRACK_SET), help="track-set YAML, name in configs/tracks, or folder")
    ap.add_argument("--events", nargs="+", default=["acceleration", "skidpad", "autocross", "endurance"])
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="override a value (powertrain key first, else vehicle key)")
    ap.add_argument("--power-limit", type=float, help="accumulator power limit [kW] for every event")
    ap.add_argument("--endurance-power-limit", type=float, help="accumulator power limit [kW], endurance only")
    ap.add_argument("--sweep", nargs="+", type=float, default=[80, 70, 60, 50, 40, 30], metavar="KW",
                    help="power limits for the endurance energy sweep")
    ap.add_argument("--layout", choices=list(ev.LAYOUTS), help="drivetrain layout: one motor, or hub motors (rear / all four)")
    ap.add_argument("--compare-layouts", action="store_true",
                    help="run every layout on this car, print the comparison and write layout_study.csv, then stop")
    ap.add_argument("--no-sweeps", action="store_true")
    ap.add_argument("--no-figures", action="store_true")
    ap.add_argument("--status", action="store_true", help="print the input-status table and stop")
    ap.add_argument("--out", help="output folder (default results/lapsim/<date_time>)")
    a = ap.parse_args(argv)

    cfg, evc, bcfg, status = ev.load_car(a.vehicle, a.powertrain, a.track_set)
    for kv in a.set:
        k, _, v = kv.partition("=")
        try:
            evc.set(k, v)
        except AttributeError:
            cfg.set(k, v)
    if a.layout:
        evc.drivetrain.layout = a.layout
    if a.power_limit:
        evc.strategy.power_limit = a.power_limit * 1e3
    if a.endurance_power_limit:
        evc.strategy.endurance_power_limit = a.endurance_power_limit * 1e3
    if a.status:
        print(status[~status["status"].str.startswith("ASSUMED")].to_string(index=False))
        print("\n", ev.status_counts(status))
        return 0

    if a.compare_layouts:
        import datetime
        df, _ = ev.layout_study(cfg, evc, bcfg, events=tuple(a.events))
        out = Path(a.out) if a.out else ev.EV_ROOT / "results" / "lapsim" / datetime.datetime.now().strftime("%Y-%m-%d_%H%M%S_layouts")
        out.mkdir(parents=True, exist_ok=True)
        df.to_csv(out / "layout_study.csv")
        print(df.T.to_string(float_format=lambda x: f"{x:.3f}"))
        print(f"\n{ev.outputs.placeholder_note(status) or ''}\nhub.* values are placeholders unless confirmed\nresults: {out}")
        return 0

    res = ev.run_events_ev(cfg, evc, bcfg, events=tuple(a.events), verbose=True)
    sweep = gearing = None
    if not a.no_sweeps:
        tracks = ev.make_tracks(cfg, cfg.sim.ds)
        if "endurance" in tracks and "endurance" in a.events:
            print("endurance power-limit sweep ...")
            sweep = ev.energy_sweep(res.vehicle, res.tggv, tracks["endurance"], a.sweep, cfg.events.endurance_distance,
                                    cfg.events.tmin_endurance)
        print("reduction-ratio sweep ...")
        gearing = ev.gearing_sweep(cfg, evc, bcfg, res.tggv, tracks)
    out = ev.outputs.write_results(res, status, a.out, sweep, gearing, figures=not a.no_figures)
    print()
    print((out / "summary.txt").read_text())
    print(f"results: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
