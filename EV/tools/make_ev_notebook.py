#!/usr/bin/env python
"""Build notebooks/ev_lapsim.ipynb (python tools/make_ev_notebook.py; add --run to execute it and keep the outputs)."""
import sys
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent / "IC" / "tools" / "notebooks"))
import nb_common as NC  # noqa: E402

C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))

md(NC.header(
    "Electric car: lap simulation",
    """
**Electric powertrain (motor, inverter, accumulator, reduction, regen) on the vehicle-dynamics model of the IC car
(`fsae_vd`).** Events, what the powertrain can deliver, the endurance lap by lap with charge and temperatures, the power
limit and the reduction ratio as studies, the three drivetrain layouts (one motor, two rear hub motors, four hub motors)
side by side, then the events on the multibody model.""",
    "5 min (2 min more per extra multibody event)", "results/lapsim/<date_time>/", laps="qss", more="""
**Most EV inputs are still placeholders**: the first table lists what is confirmed and what is not, and every figure is
stamped with the count. Enter real values in `configs/<car>_vehicle.yaml`, `configs/<car>_powertrain.yaml` and
`fsae_ev_bms/configs/ev_accumulator.yaml` and add their keys to the file's `confirmed:` list.
"""))
code("""
import sys, pathlib, warnings
EV_DIR = pathlib.Path.cwd().resolve()
while not (EV_DIR / "fsae_ev").exists() and EV_DIR != EV_DIR.parent:      # find the EV folder from wherever this runs
    EV_DIR = EV_DIR.parent
sys.path.insert(0, str(EV_DIR))
warnings.filterwarnings("ignore")
%matplotlib inline
import pandas as pd, numpy as np
import fsae_ev as ev
from fsae_ev import plots_ev as pe

# ============================ SETTINGS: everything meant to be changed is in this cell ====================
CAR = "ct17ev"                   # configs/<CAR>_vehicle.yaml + <CAR>_powertrain.yaml: "ct17ev", "ct18ev", "ct16ev", "ct15ev"
LAYOUT = None                    # None = as in the powertrain file; or "single", "rear_hub", "awd_hub"
POWER_LIMIT_KW = None            # accumulator power limit for every event (None = rules limit)
ENDURANCE_POWER_LIMIT_KW = None  # endurance only
OVERRIDES = {}                   # e.g. {"drivetrain.rear_sprocket": 40, "regen.enabled": False}
SWEEP_KW = [80, 70, 60, 50, 40, 30]   # section 7: endurance power limits to compare
COMPARE_LAYOUTS = True           # section 9: the three drivetrain layouts on this car (about 2 min)
MB_LEVEL = "quick"               # section 10, multibody: "quick" (axle model), "standard" (corner model) or
                                 # "predictive" (full multibody car: the numbers to quote; hours with a course)
MB_EVENTS = ("acceleration", "skidpad")   # add "autocross" (quick ~5 min, standard ~30 min, predictive ~2.5 h), "endurance"
# ============================================================================================================

cfg, evc, bcfg, status = ev.load_car(EV_DIR / "configs" / f"{CAR}_vehicle.yaml", EV_DIR / "configs" / f"{CAR}_powertrain.yaml")
for k, v in OVERRIDES.items():
    evc.set(k, v)
if LAYOUT: evc.drivetrain.layout = LAYOUT
if POWER_LIMIT_KW: evc.strategy.power_limit = POWER_LIMIT_KW * 1e3
if ENDURANCE_POWER_LIMIT_KW: evc.strategy.endurance_power_limit = ENDURANCE_POWER_LIMIT_KW * 1e3
note = ev.outputs.placeholder_note(status)
print(f"{CAR}: layout {evc.drivetrain.layout} ({ev.LAYOUT_NAMES[evc.drivetrain.layout]})")
print(note or "all EV inputs confirmed"); print(ev.status_counts(status))
""")
md("## 1. Inputs: confirmed or placeholder")
code("""
pd.set_option("display.max_rows", 200)
status[~status["status"].str.startswith("ASSUMED")]
""")
md("## 2. Events (quasi-steady)\nThe archived quasi-steady solver with the EV powertrain: every point of the lap is tagged with what limits it. It is what the studies of sections 7 to 9 run many times; the same events on the multibody model are in section 10.")
code("""
res = ev.run_events_ev(cfg, evc, bcfg)
veh = res.vehicle
print(ev.outputs.summary_text(res, status))
""")
md("## 3. What the powertrain can deliver")
code("pe.powertrain_envelope(veh, res.tggv, note=note);")
code("pe.motor_map(veh, res.laps['endurance'], note=note);")
md("## 4. Acceleration")
code("pe.accel_plot(res.laps['acceleration'], note=note);")
md("## 5. Autocross")
code("""
lr = res.laps["autocross"]
pe.lap_trace(lr, f"Autocross: {lr.time:.2f} s, {1e3 * lr.summary['energy_kWh']:.0f} Wh", note=note)
pe.track_maps(lr, note=note)
pe.energy_flow(lr, note=note);
""")
md("## 6. Endurance\nLap 2 (flying) in detail, then the whole run lap by lap.")
code("""
lr = res.laps["endurance"]
pe.lap_trace(lr, f"Endurance lap 2: {lr.time:.2f} s, {1e3 * lr.summary['energy_kWh']:.0f} Wh", note=note)
pe.track_maps(lr, note=note)
pe.energy_flow(lr, note=note);
""")
code("""
pe.endurance_summary(res.endurance, evc.accumulator.soc_min, veh.ep.pack.lim.cell_t_max, note=note)
pe.endurance_trace(res.laps["endurance_all"], note=note)
res.endurance[["lap_time_s", "energy_kWh", "regen_kWh", "soc_end", "min_pack_V", "cell_temp_end_C", "motor_temp_end_C"]].round(3)
""")
md("## 7. Endurance strategy: power limit against time and energy")
code("""
tracks = ev.make_tracks(cfg, cfg.sim.ds)
sweep = ev.energy_sweep(veh, res.tggv, tracks["endurance"], SWEEP_KW, cfg.events.endurance_distance, cfg.events.tmin_endurance)
pe.energy_sweep_plot(sweep, evc.accumulator.soc_min, note=note)
sweep.round(2)
""")
md("## 8. Reduction ratio")
code("""
gearing = ev.gearing_sweep(cfg, evc, bcfg, res.tggv, tracks)
pe.gearing_plot(gearing, veh.ep.G, note=note)
gearing.round(3)
""")
md("""
## 9. Drivetrain layouts: one motor, rear hub motors, four hub motors
`drivetrain.layout` picks the driveline; the accumulator, chassis, tires, aero, tracks and scoring stay the same car, so
the columns differ only by the layout (its mass change, drive split and traction envelope). The `hub.*` values are
placeholders until confirmed.
""")
code("""
layouts = None
if COMPARE_LAYOUTS:
    layouts, layout_runs = ev.layout_study(cfg, evc, bcfg)
    display(layouts.T.round(3))
""")
md("""
## 10. Predictive check: the events on the multibody model
The same transient multibody car as the IC (`fsae_ev.study_ev`), with the motor, inverter and accumulator limits; hub
layouts drive their own wheels. The optimizer drives the model as fast as it can, the predictive driver drives that lap
back in the time domain, and the run is graded (**A** drivable and optimal ... **F** do not use). `MB_LEVEL` picks the
model. With `"endurance"` in `MB_EVENTS` (not at `quick`) the whole distance is marched with charge, cell and motor
temperature carried from lap to lap, the flying lap solved at the endurance power limit and mid-run charge.
""")
code("""
from fsae_vd import mb_events as ME
MBS = ev.study_ev(cfg, evc, bcfg)
with ME.quiet():                                   # solver search warnings are not shown
    mb = ME.run_events_mb(MBS, events=MB_EVENTS, level=MB_LEVEL, stage=print)
for n in mb.notes: print("note:", n)
mb_table = mb.table()
mb_table["quasi-steady_s"] = pd.Series({e: float(t) for e, t in res.times.items() if e in mb_table.index})
display(mb_table.round(3))
for e, r in mb.laps.items():
    print(f"{e}: grade {r.grade}")
    for level, text in r.checks: print(f"   [{level}] {text}")
E = getattr(mb.laps.get("endurance"), "endurance", None)
if E is not None:
    print(f"endurance {E.time:.1f} s, {'finished' if E.finished else 'DID NOT FINISH'}; largest torque change {100 * E.torque_change:.1f} %")
    display(E.laps.round(3))
""")
md("## 11. Save this run\nCSV of every channel, summaries and figures in `results/lapsim/<date_time>/`.")
code("""
out = ev.outputs.write_results(res, status, sweep=sweep, gearing=gearing)
mb_table.to_csv(out / "multibody_events.csv")
if layouts is not None: layouts.to_csv(out / "layout_study.csv")
print(out)
""")

nb = nbf.v4.new_notebook(cells=C, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
path = ROOT / "notebooks" / "ev_lapsim.ipynb"
if "--run" in sys.argv:
    from nbclient import NotebookClient
    NotebookClient(nb, timeout=900, resources={"metadata": {"path": str(path.parent)}}).execute()
nbf.write(nb, path)
print(path)
