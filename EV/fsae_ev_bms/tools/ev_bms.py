"""FSAE EV accumulator analysis from the command line.

After a run (most accurate: cleaning + smoother + thermal + SOP + compliance + laps):
    python tools/ev_bms.py analyze data/logs/endurance.csv
    python tools/ev_bms.py analyze run.xrk --config configs/ev_accumulator.yaml --out results/endurance

Live (during a run):
    python tools/ev_bms.py live --can can0 --record data/logs/live.csv
    python tools/ev_bms.py live --udp 5005
    python tools/ev_bms.py live --replay data/logs/endurance.csv --speed 10    # try it on a log
    add --console for a text status line instead of the dashboard

Setup:
    python tools/ev_bms.py check-config                                # static rule / sanity checks
    python tools/ev_bms.py offset data/logs/keyoff.csv --from 0 --to 20  # zero the current sensor
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

import fsae_ev_bms as ev  # noqa: E402

DEFAULT_CFG = str(ROOT / "configs/ev_accumulator.yaml")


def _progress(t0):
    return lambda s: print(f"  [{time.time() - t0:6.1f} s] {s}", flush=True)


def analyze(a):
    import matplotlib
    matplotlib.use("Agg")
    cfg = ev.load_battery_config(a.config)
    if a.initial_soc is not None:
        cfg.filter.initial_soc, cfg.filter.initial_soc_std = a.initial_soc, 0.01
    t0 = time.time()
    d = ev.load_battery_log(a.log, cfg)
    res = ev.analyze(d, cfg, method=a.method, progress=_progress(t0))
    out = Path(a.out) if a.out else ROOT / "results" / Path(a.log).stem
    res.write(out)
    print()
    print(res.summary())
    print(f"\nwritten to {out}/  (open report.html)")


def live(a):
    cfg = ev.load_battery_config(a.config)
    if a.replay:
        src = ev.live.ReplaySource(ev.load_battery_log(a.replay, cfg), speed=a.speed)
    elif a.can:
        src = ev.live.CANSource(ev.live.load_can_spec(a.config), channel=a.can, interface=a.can_interface,
                                bitrate=a.bitrate)
    else:
        src = ev.live.UDPSource(port=a.udp)
    if a.console:
        ev.live.run_console(cfg, src, record=a.record)
    else:
        ev.live.run_dashboard(cfg, src, record=a.record, window=a.window)


def check_config(a):
    cfg = ev.load_battery_config(a.config)
    p = cfg.params()
    per = -(-cfg.pack.series // cfg.pack.segments)
    print(f"{cfg.name}: {cfg.pack.series}s{cfg.pack.parallel}p {cfg.cell.chemistry.upper()}, "
          f"{cfg.pack.segments} segments of {per}")
    print(f"  pack {cfg.pack.series * p.v_min:.0f}-{cfg.pack.series * p.v_max:.0f} V, "
          f"{p.q[0] / 3600:.1f} Ah, ~{cfg.pack.series * p.q[0] * float(np.mean(p.ocv(np.linspace(0, 1, 201)))) / 3.6e6:.2f} kWh")
    issues = ev.validate_config(cfg)
    for lvl, m in issues:
        print(f"  {lvl.upper()}: {m}")
    print("  no problems found" if not issues else "")
    return 1 if any(l == "error" for l, _ in issues) else 0


def offset(a):
    cfg = ev.load_battery_config(a.config)
    d = ev.load_battery_log(a.log, cfg)
    off, sd = ev.offset_from_window(d, a.t_from, a.t_to)
    print(f"current-sensor offset {off:+.3f} A (1-sigma {sd:.3f} A) over {a.t_from}-{a.t_to} s")
    print("put in the config:\n  sensors:\n    current_offset: %.3f A\n    current_bias_std: %.3f A" % (off, max(sd, 0.02)))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("analyze", help="full post-run analysis of a log")
    p.add_argument("log")
    p.add_argument("--config", default=DEFAULT_CFG)
    p.add_argument("--method", choices=["iekf", "ukf", "ekf"])
    p.add_argument("--initial-soc", type=float, help="known start SOC (e.g. 1.0 straight off the charger)")
    p.add_argument("--out")
    p.set_defaults(fn=analyze)
    p = sub.add_parser("live", help="live dashboard / console")
    p.add_argument("--config", default=DEFAULT_CFG)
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
    p = sub.add_parser("check-config", help="static checks of a configuration")
    p.add_argument("--config", default=DEFAULT_CFG)
    p.set_defaults(fn=check_config)
    p = sub.add_parser("offset", help="current-sensor offset from a zero-current window")
    p.add_argument("log")
    p.add_argument("--from", dest="t_from", type=float, required=True)
    p.add_argument("--to", dest="t_to", type=float, required=True)
    p.add_argument("--config", default=DEFAULT_CFG)
    p.set_defaults(fn=offset)
    a = ap.parse_args(argv)
    sys.exit(a.fn(a) or 0)


if __name__ == "__main__":
    main()
