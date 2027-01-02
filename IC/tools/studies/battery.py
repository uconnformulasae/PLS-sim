"""Battery state estimation from the command line.

After a run (post-processing, most accurate):
    python tools/studies/battery.py post data/logs/2026_MIS_Endurance_Finn_2567.xrk
    python tools/studies/battery.py post run.csv --config configs/ev_accumulator_example.yaml --method ukf

Live (during a run):
    python tools/studies/battery.py live --udp 5005 --record data/logs/live.csv
    python tools/studies/battery.py live --can can0 --config configs/ev_accumulator_example.yaml
    python tools/studies/battery.py live --replay data/logs/run.xrk --speed 5        # test the dashboard
    add --console for a text-only status line
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import fsae_batt as fb  # noqa: E402


def _cfg(path):
    return fb.load_battery_config(path)


def _ptc():
    try:
        import fsae_pt as fp
        return fp.load_pt_config(ROOT / "configs/ct17_powertrain.yaml")
    except Exception:
        return None


def post(a):
    import matplotlib
    matplotlib.use("Agg")
    cfg = _cfg(a.config)
    if a.initial_soc is not None:
        cfg.filter.initial_soc, cfg.filter.initial_soc_std = a.initial_soc, 0.01
    d = fb.load_battery_log(a.log, cfg, _ptc())
    res = fb.estimate(d, cfg, method=a.method)
    print(fb.summary(res))
    out = Path(a.out) / Path(a.log).stem
    out.mkdir(parents=True, exist_ok=True)
    res.frame().to_csv(out / "battery_estimate.csv", index=False)
    (out / "battery_metrics.json").write_text(json.dumps(res.metrics, indent=2, default=float))
    fb.plots_batt.overview(res).savefig(out / "battery_overview.png", bbox_inches="tight")
    fb.plots_batt.diagnostics(res).savefig(out / "battery_diagnostics.png", bbox_inches="tight")
    fb.plots_batt.ocv(cfg, res).savefig(out / "battery_ocv.png", bbox_inches="tight")
    if res.mode == "cells":
        fb.plots_batt.cells(res).savefig(out / "battery_cells.png", bbox_inches="tight")
    print(f"\nwritten to {out}/")


def live(a):
    cfg = _cfg(a.config)
    if a.replay:
        src = fb.live.ReplaySource(fb.load_battery_log(a.replay, cfg, _ptc()), speed=a.speed)
    elif a.can:
        src = fb.live.CANSource(fb.live.load_can_spec(a.config), channel=a.can, interface=a.can_interface,
                                bitrate=a.bitrate)
    else:
        src = fb.live.UDPSource(port=a.udp)
    if a.console:
        fb.live.run_console(cfg, src, record=a.record)
    else:
        fb.live.run_dashboard(cfg, src, record=a.record, window=a.window)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("post", help="estimate from a logged run")
    p.add_argument("log")
    p.add_argument("--config", default=str(ROOT / "configs/ct17_battery.yaml"))
    p.add_argument("--method", choices=["iekf", "ukf", "ekf"])
    p.add_argument("--initial-soc", type=float, help="known start SOC (e.g. 1.0 straight off the charger)")
    p.add_argument("--out", default=str(ROOT / "results/battery"))
    p.set_defaults(fn=post)
    p = sub.add_parser("live", help="live dashboard / console")
    p.add_argument("--config", default=str(ROOT / "configs/ct17_battery.yaml"))
    p.add_argument("--udp", type=int, default=5005)
    p.add_argument("--can")
    p.add_argument("--can-interface", default="socketcan")
    p.add_argument("--bitrate", type=int, default=500000)
    p.add_argument("--replay")
    p.add_argument("--speed", type=float, default=1.0)
    p.add_argument("--record")
    p.add_argument("--window", type=float, default=60.0)
    p.add_argument("--console", action="store_true")
    p.set_defaults(fn=live)
    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
