#!/usr/bin/env python
"""Build notebooks/ev_lapsim.ipynb (run it with:  python tools/make_ev_notebook.py --run)."""
import sys
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))

md("""
# CT-17EV lap simulation

Electric powertrain (motor, inverter, accumulator, reduction, regen) on the vehicle-dynamics model of the
IC car (`fsae_vd`). **Every EV input starts as a placeholder**: the first table lists what is confirmed and
what is not. Edit `configs/ct17ev_vehicle.yaml`, `configs/ct17ev_powertrain.yaml` and
`fsae_ev_bms/configs/ev_accumulator.yaml`, then re-run.
""")
code("""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path.cwd().parent))
%matplotlib inline
import pandas as pd, numpy as np
import fsae_ev as ev
from fsae_ev import plots_ev as pe

POWER_LIMIT_KW = None            # accumulator power limit for every event (None = rules limit)
ENDURANCE_POWER_LIMIT_KW = None  # endurance only
OVERRIDES = {}                   # e.g. {"drivetrain.rear_sprocket": 40, "regen.enabled": False}
SWEEP_KW = [80, 70, 60, 50, 40, 30]

cfg, evc, bcfg, status = ev.load_car()
for k, v in OVERRIDES.items():
    evc.set(k, v)
if POWER_LIMIT_KW: evc.strategy.power_limit = POWER_LIMIT_KW * 1e3
if ENDURANCE_POWER_LIMIT_KW: evc.strategy.endurance_power_limit = ENDURANCE_POWER_LIMIT_KW * 1e3
note = ev.outputs.placeholder_note(status)
print(note or "all EV inputs confirmed"); print(ev.status_counts(status))
""")
md("## 1. Inputs: confirmed or placeholder")
code("""
pd.set_option("display.max_rows", 200)
status[~status["status"].str.startswith("ASSUMED")]
""")
md("## 2. Events")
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
md("## 9. Save this run\nCSV of every channel, summaries and figures in `results/lapsim/<date_time>/`.")
code("""
out = ev.outputs.write_results(res, status, sweep=sweep, gearing=gearing)
print(out)
""")

nb = nbf.v4.new_notebook(cells=C, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
path = ROOT / "notebooks" / "ev_lapsim.ipynb"
if "--run" in sys.argv:
    from nbclient import NotebookClient
    NotebookClient(nb, timeout=900, resources={"metadata": {"path": str(path.parent)}}).execute()
nbf.write(nb, path)
print(path)
