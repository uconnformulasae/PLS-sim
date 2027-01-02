# Notebooks

Every notebook opens the same way: a title cell that says what it does, how long it runs and where the results go,
then **one settings cell** (the first code cell) that holds everything meant to be changed. *Run All* does the rest.
Results go to `results/<notebook>/<date_time>/` (`latest` is the newest run).

## Where to start

| I want to | open |
|---|---|
| a lap time, points and a grade for an event, with buttons | `multibody/0_multibody_panel` |
| the same as code, plus endurance, setup slopes, the logs | `multibody/1_multibody_scripted` |
| try a suspension change quickly | `suspension/0_quick_panel` |
| compare several variants of one subsystem | `compare/01` ... `compare/14` (the whole car: `compare/00_all_subsystems`) |
| see how the car was identified from the data | `vehicle_dynamics`, `powertrain` |
| the electric car | `../../EV/notebooks/ev_lapsim` |

## Two kinds of lap

* **Multibody** (`multibody/`, and the *Predictive check* section of the others): the optimizer drives the transient
  car as fast as it can, the predictive driver drives that lap back in the time domain, and the run is graded A to F.
  These are the times and points to quote. Three levels: *quick* (axle model, a minute or two per short event),
  *standard* (corner model), *predictive* (full multibody car with the split rear axle; an autocross takes hours).
  The two `multibody/` notebooks load the car exactly as the config files store it (`fsae_susp.stored_car`), the same
  car as the website, so their times agree with the site. The other notebooks refit the engine to the logs when they
  load (`fsae_susp.baseline_car`). Since 2026-12-28 the stored engine is that same log fit, so the two agree closely
  (predictive acceleration 4.360 s stored against 4.362 s refit on loading).
* **Archived quasi-steady** (`legacy/qss`): seconds per lap. The design-study notebooks use it to rank many variants
  against each other. Its times are not the ones to quote.

Tire grip is the stored `tires.lambda_mu` (0.6385) in every notebook; each lap model scales it by its own ratio so all
of them reproduce the logged 5.092 s skidpad.

## All notebooks

| notebook | what | laps | about |
|---|---|---|---|
| `multibody/0_multibody_panel` | event + level + Run; all events with points; setup, checks, sweeps, comparisons folded away | multibody | 1 min to open |
| `multibody/1_multibody_scripted` | one event with checks and figures, events with points, endurance with heat and fuel, setup slopes, a sweep, the figure-eight skidpad, a logged run replayed, golden laps | multibody | 15 min as set |
| `vehicle_dynamics` | data, log cleaning, identification, vehicle model, events, trackside adjustments, sensitivity, optimization | quasi-steady + multibody check | about 10 min (the adjuster search and the setup optimizer are off as set: hours each) |
| `powertrain` | gearing, shifts, launch, engine, driveline, cooling, fuel, gearing and diff studies | quasi-steady + multibody check | 10-15 min |
| `aerodynamics` | component aero model in the lap, variants, sweeps, transient chassis, crosswind | quasi-steady + multibody check | 8 min |
| `tire_dynamics` | logged braking, dynamic tire, braking simulator, lock-up, temperature | quasi-steady | 6 min |
| `frame` | tubes from the CAD, beam model, torsional stiffness and mass in the lap | quasi-steady | 3 min |
| `suspension/0_quick_panel` | boxes and buttons for hard points, geometry, rods, springs, tubes | quasi-steady | 1 min to open |
| `suspension/1` ... `4` | geometry, rods and rockers, members and loads, compare and sweep | quasi-steady | 2-3 min each |
| `compare/00` ... `14` | several variants of a subsystem side by side, ranked | quasi-steady | 3-6 min each |
| `cfd_full_car` | local 3D CFD of the car | none | 10-15 min (quick grid) |
| `cfd_verification` | verification and validation of the CFD solver | none | 10 min |
| `cfd_lapsim` | CFD attitude sensitivities into the lap sim's aero model | quasi-steady | 2 min with cached CFD runs; else it says what to run |

Times are for a machine doing nothing else; with other runs going they stretch several times over.

Data that is not in git (AiM logs, raw TTC data, CAD) is used when it is on the machine; a section that needs it says
so and is skipped, or the notebook stops there with a `MISSING DATA` message (`powertrain` needs the logs).

## Changing a notebook

The notebooks are written by `tools/notebooks/make_*_notebook.py` (shared cells: `tools/notebooks/nb_common.py`). Change the generator and
run it rather than editing a notebook, so the change survives the next regeneration:

```bash
cd IC
python tools/notebooks/make_multibody_notebooks.py
```
