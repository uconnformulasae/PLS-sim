# CT-17EV — electric car

Everything about the electric car lives in this folder. The lap simulation reuses the IC car's
vehicle-dynamics model (`../fsae_vd`: suspension, tires, aero) and differential model (`../fsae_pt`), and adds
the motor, inverter, accumulator, reduction and regen.

> **Every EV input is currently a placeholder.** The simulation runs and produces every profile and output,
> but the numbers are those of a generic single-motor FSAE EV, not the CT-17EV. Each result file and figure is
> stamped with how many inputs are still unconfirmed.

```
EV/
  configs/
    ct17ev_vehicle.yaml       chassis: an OVERLAY on ../configs/ct17_baseline.yaml (list only what differs)
    ct17ev_powertrain.yaml    motor, inverter, reduction, diff, regen, LV, strategy
    tracks/ev_2026.yaml       track set (points at the IC 2026 tracks until the EV tracks are surveyed)
  fsae_ev_bms/                accumulator state estimation / run analysis (its own project, moved here)
    configs/ev_accumulator.yaml   THE pack definition: cells, series/parallel, limits, thermal
  fsae_ev/                    EV powertrain + lap simulation (Python package)
  tools/ev_lapsim.py          run everything from the command line
  tools/make_ev_notebook.py   builds notebooks/ev_lapsim.ipynb
  notebooks/ev_lapsim.ipynb   the same run, step by step with every figure
  tests/                      physics-consistency checks
  data/                       motor curves, logs (empty)
  results/lapsim/<date_time>/ one folder per run (not in git)
```

## Run it

```bash
cd ev
python tools/ev_lapsim.py                      # all events + sweeps -> results/lapsim/<date_time>/
python tools/ev_lapsim.py --status             # which inputs are still placeholders
python tools/ev_lapsim.py --endurance-power-limit 40
python tools/ev_lapsim.py --set drivetrain.rear_sprocket=40 --set mass.mass_no_driver="245 kg"
python -m pytest tests -q
```

```python
import fsae_ev as ev
cfg, evc, bcfg, status = ev.load_car()
evc.set("strategy.endurance_power_limit", "45 kW")
res = ev.run_events_ev(cfg, evc, bcfg)
res.table(); res.endurance; res.laps["autocross"].frame()
ev.outputs.write_results(res, status)
```

## Entering the car's real values

1. Put the value in the YAML (units allowed: `"245 kg"`, `"12 mOhm"`, `"80 kW"`).
2. Add its dotted key to the `confirmed:` list at the top of that file, e.g.
   `confirmed: [motor.peak_torque, motor.max_rpm, drivetrain.front_sprocket]`.
3. `python tools/ev_lapsim.py --status` shows what is left.

| file | what goes in it |
|---|---|
| `configs/ct17ev_vehicle.yaml` | mass, weight distribution, CG height, brake bias, and any suspension / tire / aero value that differs from the IC car. Anything not listed is **inherited from the CT-17IC**. EV-class best times (`events.tmin_*`) for scoring. |
| `configs/ct17ev_powertrain.yaml` | motor torque / speed / loss data (or a torque-curve `.csv`), inverter current limits, sprockets or gearbox ratio, differential, regen settings, LV load, power-limit strategy. |
| `fsae_ev_bms/configs/ev_accumulator.yaml` | series / parallel count, cell capacity and resistances, current and temperature limits, thermal values. The lap simulation and the BMS tools read the same file. |

## What the simulation does

* **Drive limit at each speed** (`fsae_ev/powertrain.py`): the largest motor torque that stays inside the motor
  peak torque and power, the inverter phase and dc current, field weakening (the corner speed moves with pack
  voltage), the cells' discharge current (derated with temperature), the pack / inverter under-voltage limit,
  and the accumulator power limit (rules 80 kW or a lower strategy limit). Losses: copper `3 I²R`, iron,
  inverter, reduction efficiency, LV auxiliaries. The 80 kW limit is applied at the accumulator terminals.
* **Lap solver** (`fsae_ev/lapsim_ev.py`): same quasi-steady-state method as the IC car, on the same tire /
  suspension / aero envelope. Each point is tagged with what limits it: braking, cornering, traction, torque,
  power, voltage, battery, top speed.
* **Regen**: the motor supplies part of the rear axle's braking force, up to the regen torque and power
  settings and the cells' charge current; the friction brakes supply the rest (ideal blending, total braking
  force unchanged).
* **Accumulator along the lap**: pack current and voltage with the two RC branches of the cell model, SOC,
  cell temperature (lumped), from the `fsae_ev_bms` cell parameters.
* **Endurance**: lap by lap, with SOC, voltage sag, cell and motor temperature carried over and the drive
  limit recomputed each lap; driver change at half distance. Flags the lap where the SOC reserve is crossed,
  where the cells reach their limit, or where the accumulator is empty (does not finish).
* **Studies**: endurance time and energy against the accumulator power limit (which limit finishes), and
  acceleration / autocross / top speed against the reduction ratio.

## Outputs of a run (`results/lapsim/<date_time>/`)

| file | contents |
|---|---|
| `summary.txt`, `summary.json` | event times, energy, peak power / current / voltage, what limits the car, warnings |
| `inputs_status.csv` | every EV input: value, confirmed or PLACEHOLDER |
| `events.csv` | time and points per event (points need `events.tmin_*`) |
| `lap_<event>.csv` | every channel along the lap: speed, accelerations, wheel loads, motor torque / rpm, powers, losses, pack current / voltage, SOC, temperatures, limit |
| `endurance_laps.csv` | one row per endurance lap |
| `endurance_accumulator.csv` | predicted accumulator duty cycle over the whole endurance |
| `energy_sweep.csv`, `gearing_sweep.csv` | the two studies |
| `figures/01…13_*.png` | powertrain envelope, acceleration, lap traces, track maps, energy breakdown, motor efficiency map, endurance per lap and against time, the two sweeps |

## Not modelled yet

* One motor driving the rear axle through a differential. Hub motors, AWD or torque vectoring need a new
  drive-split model.
* Motor losses are an analytic model (copper + iron). A measured efficiency map is not read yet.
* The pack is the mean cell times the series count; cell-to-cell spread is in the BMS tools only.
* No lift-and-coast or driver model: the car is always at a limit, so the endurance energy is the upper bound
  for a given power limit.
* EV efficiency scoring constants are not set (`scoring.energy_min_per_lap`).
* No calibration against EV logs yet (grip scale, drag, motor data).
