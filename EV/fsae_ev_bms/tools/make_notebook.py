"""Regenerate notebooks/ev_bms.ipynb.

    python tools/make_notebook.py
    jupyter nbconvert --to notebook --execute --inplace notebooks/ev_bms.ipynb   # optional: run it
"""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
cells = []


def md(s):
    cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))


def code(s):
    cells.append(nbf.v4.new_code_cell(s.strip("\n")))


md("""
# FSAE EV accumulator — run analysis

Runs the whole `fsae_ev_bms` pipeline on one log: data cleaning → per-cell SOC (Kalman filter + smoother)
→ cell temperatures → state of power → FSAE rule checks → laps, energy and balancing.

**How to use**
1. Put a logged run of the pack (`.csv`, `.xrk/.xrz`, or a live recording) in `data/logs/` and *Run All*: the
   newest log there is used. To pick another one set `LOG` in the *Data* cell; `CONFIG` in the *Setup* cell is
   your pack's YAML.
2. **MISSING DATA: no accumulator log of the CT17 EV is in `data/logs/` yet.** Until one is added the notebook
   stops at the *Data* cell with that message (it never runs on made-up data).

Everything in `configs/ev_accumulator.yaml` is an assumed value until replaced by your pack's data
(cell fits from `fsae_ev_bms.identify`, limits from the current rulebook).
""")

md("## Setup")
code("""
import sys, time
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display, HTML
%matplotlib inline
pd.set_option("display.max_columns", 30, "display.width", 200)

import fsae_ev_bms as ev
from fsae_ev_bms import plots

CONFIG = ROOT / "configs/ev_accumulator.yaml"
cfg = ev.load_battery_config(CONFIG)
p = cfg.params()
per = -(-cfg.pack.series // cfg.pack.segments)
print(f"{cfg.name}: {cfg.pack.series}s{cfg.pack.parallel}p {cfg.cell.chemistry.upper()}, {cfg.pack.segments} segments of {per}")
print(f"pack {cfg.pack.series * p.v_min:.0f}-{cfg.pack.series * p.v_max:.0f} V, {p.q[0] / 3600:.1f} Ah")
problems = ev.validate_config(cfg)
print("config checks:", "OK" if not problems else "")
for level, msg in problems:
    print(f"  {level.upper()}: {msg}")
""")

md("""
## Data

`LOG = None` takes the newest log in `data/logs/`. There is no accumulator log yet (MISSING DATA), so until one
is added the cell stops and says so.
""")
code("""
LOG = None                    # None = the newest log in data/logs; or e.g. ROOT / "data/logs/endurance.csv"

if LOG is None:
    _logs = sorted((p for p in (ROOT / "data" / "logs").glob("*") if p.suffix.lower() in (".csv", ".xrk", ".xrz")),
                   key=lambda p: p.stat().st_mtime)
    LOG = _logs[-1] if _logs else None
if LOG is None:
    raise SystemExit("MISSING DATA: no accumulator log of the CT17 EV yet - put a logged run in data/logs/ "
                     "or set LOG to one. Nothing below this cell can run without it.")
data = ev.load_battery_log(LOG, cfg)
print(f"loaded {LOG}")

print(f"current samples  {len(data.t_i):7d}   ({np.nanmin(data.t_i):.1f} - {np.nanmax(data.t_i):.1f} s, raw, before cleaning)")
print(f"voltage samples  {len(data.t_v):7d}   mode: per {'cell' if data.mode == 'cells' else 'pack'}")
print(f"thermistors      {0 if data.temp_sensors is None else data.temp_sensors.shape[1]:7d}")
print(f"extra channels   {sorted(data.aux)}")
""")

md("""
### Optional: zero the current sensor

The current-sensor offset is the largest single SOC error source. If the log starts (or ends) with the
tractive system off, give that window here; the measured offset becomes the filter's prior.
Leave `ZERO_WINDOW = None` to let the filter estimate it (less accurate).
""")
code("""
ZERO_WINDOW = None            # e.g. (0.0, 15.0) seconds with the TS off
if ZERO_WINDOW:
    off, sd = ev.offset_from_window(data, *ZERO_WINDOW)
    cfg.sensors.current_offset, cfg.sensors.current_bias_std = off, max(sd, 0.02)
    print(f"current offset {off:+.3f} A (1-sigma {sd:.3f} A) from {ZERO_WINDOW}")
""")

md("## Run the analysis")
code("""
t0 = time.time()
res = ev.analyze(data, cfg, progress=lambda s: print(f"  [{time.time() - t0:5.1f} s] {s}"))
print(f"done in {time.time() - t0:.0f} s")
""")

md("## Summary")
code("""
print(res.summary())
""")

md("""
## Data quality

What the cleaning step found and changed. Removed samples become gaps the filter skips; current gaps are
bridged with an inflated uncertainty; the voltage-vs-current delay is measured from ohmic steps and corrected.
""")
code("""
print(res.quality.text())
if res.quality.delay.get("curve") is not None:
    plots.alignment(res.quality); plt.show()
""")

md("""
## Compliance

Limits come from the `limits:` section of the config — **check them against the current rulebook**.
`estimated core` covers every cell, including the ones without a thermistor.
""")
code("""
rules = pd.DataFrame(res.rules)[["check", "status", "limit", "observed", "margin", "detail"]]
color = {"PASS": "color:#1baf7a;font-weight:bold", "WARN": "color:#eda100;font-weight:bold",
          "FAIL": "color:#e34948;font-weight:bold"}
display(rules.style.map(lambda v: color.get(v, ""), subset=["status"]).hide(axis="index"))
""")

md("## Run overview: current, pack voltage, SOC, power")
code("""
plots.overview(res.elec); plt.show()
""")

md("""
## Power and state of power

Top: accumulator power against the limit (red bands = violations). Middle/bottom: the largest power the
pack could deliver / accept for 2, 10 and 30 s at each moment, from every cell's state (voltage window,
SOC, current rating, temperature derating). The table names the limiting cell and the reason.
""")
code("""
plots.power(res); plt.show()
h0 = cfg.sop.horizons[0]
s = res.sop[h0]
k = np.unique(np.linspace(0, len(res.sop["t"]) - 1, 8).round().astype(int))
display(pd.DataFrame({"t [s]": res.sop["t"][k].round(0),
                      f"discharge {h0:g} s [kW]": (s["p_dis"][k] / 1e3).round(1),
                      "limited by cell": s["limit_cell_dis"][k] + 1, "reason": s["reason_dis"][k],
                      f"regen {h0:g} s [kW]": (-s["p_chg"][k] / 1e3).round(1),
                      "regen limited by": s["limit_cell_chg"][k] + 1, "regen reason": s["reason_chg"][k]}))
""")

md("## Temperatures (estimated core of every cell)")
code("""
if res.thermal is not None:
    plots.thermal(res); plt.show()
else:
    print("no thermistor data in this log")
""")

md("""
## Cells

Per cell: SOC at the start and end (with 1-sigma), capacity and resistance (state of health), voltage
range, hottest core temperature, and flags for outliers.
""")
code("""
plots.cells(res.elec); plt.show()
fmt = {"soc_start": "{:.3f}", "soc_end": "{:.3f}", "soc_end_std": "{:.4f}", "capacity_ah": "{:.2f}",
       "capacity_std_ah": "{:.2f}", "r0_mohm_25c": "{:.2f}", "v_min": "{:.3f}", "v_max": "{:.3f}",
       "core_max_c": "{:.1f}", "core_max_std": "{:.1f}"}
display(res.cells.style.format(fmt).hide(axis="index"))
flagged = res.cells[res.cells["flag"] != ""]
print("flagged cells:", "none" if flagged.empty else "")
for _, r in flagged.iterrows():
    print(f"  cell {int(r['cell'])}: {r['flag']}")
""")

md("## Laps and energy")
code("""
if len(res.laps):
    display(res.laps.round(2))
e = res.energy
print(f"used {e['used_wh']:.0f} Wh; remaining {e['remaining_wh']:.0f} Wh to the weakest cell's floor "
      f"(imbalance costs {e['imbalance_wh']:.0f} Wh)")
if e.get("laps_remaining") is not None:
    print(f"about {e['laps_remaining']:.1f} more laps at {e['wh_per_lap']:.0f} Wh/lap")
""")

md("## Balancing plan (bleed every cell down to the lowest SOC)")
code("""
need = res.balance[res.balance["bleed_ah"] > 0].sort_values("bleed_ah", ascending=False)
print(f"{len(need)} of {len(res.balance)} cells above the lowest; bleed current {cfg.balance.balance_current:.2f} A")
display(need.head(15).round(4))
""")

md("""
## Estimator health

How much to trust the numbers above. Normalized innovations should look like N(0, 1) (mean NIS ≈ 1),
be white (autocorrelation inside the gray band), and the current-offset estimate should be steady.
""")
code("""
plots.diagnostics(res.elec); plt.show()
m = res.elec.metrics
print(f"NIS {m['nis_mean']:.2f} (≈1 good), voltage residual {m['voltage_residual_rms_mv']:.2f} mV rms, "
      f"{m['rejected_samples']} samples rejected as outliers")
""")

md("## Save everything (CSV, figures, report.html)")
code("""
OUT = ROOT / "results" / Path(LOG).stem
res.write(OUT)
print(f"written to {OUT}/ - open report.html")
""")

md("""
## Change something and re-run

Any config value can be changed with `cfg.set("section.key", value)` (units allowed). For example: what the
compliance check says with a 75 kW team limit, or how state of power changes with a lower temperature
derating point.
""")
code("""
c2 = cfg.copy()
c2.set("limits.max_power", 0.9 * cfg.limits.max_power)
c2.set("limits.cell_t_derate", 45)
rows, _ = ev.rules.check(res.data, res.elec, res.thermal, c2)
print(ev.rules.table(rows))
import dataclasses
sop2 = ev.sop.from_result(dataclasses.replace(res.elec, cfg=c2))
print(f"\\navailable discharge power ({h0:g} s) at the end: {sop2[h0]['p_dis'][-1] / 1e3:.1f} kW "
      f"(was {res.sop[h0]['p_dis'][-1] / 1e3:.1f} kW)")
""")

md("""
## Live mode (optional)

The same estimator runs live on CAN or telemetry. This replays the log through it (as fast as possible)
and prints the status line once at the end; on the car use `python tools/ev_bms.py live --can can0`.
""")
code("""
RUN_LIVE_REPLAY = False
if RUN_LIVE_REPLAY:
    ses = ev.live.LiveSession(cfg, ev.live.ReplaySource(data, speed=0)).start()
    while ses.poll():
        pass
    ses.close()
    print(ev.live.status_line(ses.status()))
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                  "language_info": {"name": "python"}}
out = ROOT / "notebooks" / "ev_bms.ipynb"
out.parent.mkdir(exist_ok=True)
nbf.write(nb, out)
print(f"wrote {out}")
