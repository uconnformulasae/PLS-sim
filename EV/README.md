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
  notebooks/ev_lapsim.ipynb   the same run, step by step with every figure: pick the car and the layout in its
                              settings cell; ends with the layouts side by side and the events on the multibody model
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
* **Multibody laps** (`fsae_ev/study.py`, `study_ev`): the same transient multibody car as the IC, with the motor, inverter
  and power limits of the start-of-event state; charge and temperature are not states of it yet.
* **Lap solver** (`fsae_ev/lapsim_ev.py`, archived in `IC/legacy/qss`): same quasi-steady-state method as the IC car, on the same tire /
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

## Hub motors (the planned change of layout)

`drivetrain.layout` in the powertrain file picks the driveline. Everything else (accumulator, chassis, tires,
aero, tracks, scoring) is the same car, so two runs differ only by the layout.

| layout | what it is |
|---|---|
| `single` | one motor, chain, limited-slip differential, rear drive (the CT-17EV / CT-18EV as built) |
| `rear_hub` | a motor, inverter and planetary reduction at each rear wheel; no chain, no differential |
| `awd_hub` | the same at all four wheels |

```bash
python tools/ev_lapsim.py --compare-layouts            # the three layouts on this car, side by side
python tools/ev_lapsim.py --layout awd_hub             # a full run (results, figures, sweeps) with four hub motors
python tools/ev_lapsim.py --vehicle configs/ct18ev_vehicle.yaml --powertrain configs/ev_hub_awd_powertrain.yaml
```

```python
df, runs = ev.layout_study(cfg, evc, bcfg)             # times, points, mass, energy, regen, motor temperature
evc.set("drivetrain.layout", "rear_hub"); evc.set("hub.ratio", 14); evc.set("hub.torque_vectoring", 0.5)
```

The hub option's inputs are the `hub:` section (`configs/ev_hub_rear_powertrain.yaml` lists every one):
`hub.motor.*` and `hub.inverter.*` (per motor), `hub.ratio`, `hub.efficiency`, the controller
(`hub.torque_vectoring`, `hub.front_torque_share`, `hub.regen_max_torque`, `hub.front_regen_share`) and the mass
changes (`hub.removed_mass`, `hub.corner_mass`, `hub.inverter_mass` and where they sit). **All are placeholders**
(a 21 N m / 20 000 rpm class motor, 13 : 1 planetary) until a motor and gearbox are chosen.

What the model does with a hub layout:

* **Mass** (`config.apply_layout_mass`): the single-motor driveline comes out, a motor and planetary go in at each
  driven corner as unsprung mass, an inverter per motor as sprung mass. Total mass, front weight fraction, CG
  height, unsprung masses and yaw inertia follow, and with them load transfer and the tire loads.
* **Powertrain limits** (`EVTables`): all motors on one accumulator. The 80 kW rule, cell current and voltage sag
  limit the motors together; each motor also has its own torque, speed and field-weakening limit.
* **Drive at each wheel** (`EVVehicle._wheel_fx_hub`): front / rear by axle load (or a fixed share), left / right
  between equal torque and load-proportional. A wheel that would need more than its motor can give passes the
  excess to the others. The left-right difference is a yaw moment in the axle balance. Each tire's combined
  slip is checked with its own drive force, so all-wheel drive raises the traction limit and the corner-exit limit.
* **Regen**: each driven axle's motors take a share of that axle's braking force, so four motors also recover the
  front axle's braking energy. The cells' charge limit is still the ceiling.
* **Anti-squat**: the motor reacts on the upright, so the drive force acts along the outboard (brake) force line.
* **Channels**: per-motor torque and temperature (`motor_torque_ro`, ...), per-wheel drive force, front share,
  regen by axle. `motor_torque` is the motor working hardest (checked against the continuous rating).
* **Transient models** (the time-domain chassis `fsae_vd.multibody`, the corner model and the multibody car
  `fsae_mbd`): the same split (`hub_torques`), each driven wheel carries its own motor's reflected inertia,
  the powertrain envelope and accumulator power are those of all motors. So the optimal-control lap and the
  multibody car predict the layout change as well as the quasi-steady lap.
* **Website**: the e-drive studio has the layout as a setting, a Layout chapter that compares the three, the hub
  ratio and controller options, and the layout in its setup sweep. Its 3-D model is rebuilt for the layout: a motor
  and planetary in each driven wheel, an inverter per motor, no chain or differential. "Put into the car" carries it to every run.

First result, with placeholder inputs only (it shows the shape of the trade, not a decision):

| | single | rear hub | four hub |
|---|---|---|---|
| mass with driver [kg] | 308 | 297 | 315 |
| acceleration [s] | 3.83 | 4.25 | 3.60 |
| skidpad [s] | 5.26 | 5.19 | 5.20 |
| autocross [s] | 40.48 | 41.28 | 40.02 |
| endurance energy [kWh] | 6.60 | 6.44 | 6.01 |
| regen over endurance [kWh] | 1.11 | 1.07 | 1.60 |
| hottest motor [degC] | 67 | 103 | 69 |

Two motors of this size have less torque than the single motor, so the rear-hub car is slower in a straight line
and its motors run close to their thermal limit; four of them reach the 80 kW limit with all four tires driving.

Plan, in order (what turns the placeholder study into a prediction):

1. Choose candidate motors and enter each data sheet in `hub.motor` / `hub.inverter` (peak and continuous torque,
   speed, kt, phase resistance, a measured torque curve and loss map if the supplier gives one). One powertrain
   file per candidate.
2. Enter the mass budget from CAD: `hub.corner_mass`, `hub.inverter_mass`, `hub.removed_mass` and their positions.
   Re-run `--compare-layouts`.
3. Size the planetary with the gearing sweep (`hub.ratio_options`) against top speed and launch traction.
4. Check the accumulator: four inverters raise the peak dc current and the regen current; run the endurance power
   sweep for the hub layout and the BMS tools on its duty cycle.
5. Suspension: the upright and the hard points change with a motor in the wheel. Put the new hard points in the
   vehicle file; the unsprung mass already moves the ride and load-transfer numbers.
6. Controller: replace the static split with the team's torque-vectoring law (see below) and tune it on the
   multibody car.
7. Validate against the first hub-motor test data (the log pipeline is the same as the CT-17's).

Not modeled yet for hub motors:

* Torque vectoring is a static split by wheel load. A yaw-rate controller, per-wheel traction control with
  slip targets, and power-limited torque allocation are the next model step (the transient models have the wheel
  speeds and yaw rate it needs).
* The force tables hold the accumulator limit with every motor at the same torque; an uneven split costs slightly
  more copper loss, trimmed in the channels (`power_trim`, under 3 %).
* Motor loss is the analytic model; a measured efficiency map is not read yet.
* The heavier unsprung corner changes ride and tire-load variation on bumps. The multibody car carries the
  unsprung mass; the quasi-steady lap does not see road roughness.
* Front drive forces are not rotated by the steer angle in the quasi-steady lap.
* The split-axle (halfshaft) driveline option does not apply; hub layouts use the rigid driveline.

## Not modeled yet

* Hub motors: see the list at the end of "Hub motors" below (closed-loop torque vectoring, a measured hub
  motor, unsprung-mass ride effects on grip).
* Motor losses are an analytic model (copper + iron). A measured efficiency map is not read yet.
* The pack is the mean cell times the series count; cell-to-cell spread is in the BMS tools only.
* No lift-and-coast or driver model: the car is always at a limit, so the endurance energy is the upper bound
  for a given power limit.
* EV efficiency scoring constants are not set (`scoring.energy_min_per_lap`).
* No calibration against EV logs yet (grip scale, drag, motor data).
