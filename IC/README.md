# fsae_vd — CT17 vehicle-dynamics section of the predictive lap simulation

Quasi-steady-state four-wheel vehicle model, logged-data cleaning and fusion,
parameter identification, the four FSAE dynamic events, sensitivity analysis
and setup optimization. Baseline car: the Michigan 2026 car described in the
suspension white paper / CT-17IC design binder.

```
fsae_vd/
  config.py          every car variable, units, missing-value checks
  units.py           "350 lbf/in" -> SI
  io_data.py         .xrk / .xrz (libxrk) and .csv (RaceStudio export or plain) loaders, TTC loader
  processing.py      noise and error minimization pipeline (see below)
  identification.py  tire (TTC), grip calibration, coast-down, powertrain, damper fits
  tire.py            simple tire (peak mu + MF lateral) and the tire-model factory
  mf61.py            full Pacejka Magic Formula 6.1 tire + .tir read/write
  mf61_fit.py        staged MF 6.1 fit to TTC data (lateral, longitudinal, combined, aligning)
  kinematics.py      roll centers, instant centers, hardpoint linkage solver, anti, Ackermann, steering
  suspension.py      wheel/ride/roll rates, ARB, ride frequency, damping, rod/rocker forces, buckling
  vehicle.py         4-wheel quasi-static model, GGV envelope, limit balance, handling curve
  track.py           straight, skidpad circle, tracks from .csv or from logs
  lapsim.py          old name of the archived quasi-steady solver (legacy/qss/lapsim.py)
  scoring.py         FSAE points and Tmin back-calculation
  optimize.py        sensitivity, differential-evolution optimization, robustness, recommendation
  plots.py           all figures
  validate.py        reproduces the white-paper numbers; compares the CT17 hardpoints with the paper
  hardpoints.py      OptimumK export parser + 3-D linkage solver (camber, toe, RC, anti, MR, ARB)
  axlemodel.py       one interface: hardpoint kinematics, or summary values if no file
  adjust.py          trackside-adjustment optimization, best adaptation per event
  reports.py         per-event lap time + judged/engineering metrics, design summary, component loads
fsae_mbd/            full-car multibody core (roadmap B4-B6): 6-DOF sprung body, Kane's method, force elements
  spatial.py rigid_body.py kane.py forces.py
  car.py             MultibodyCar: 6-DOF body + 4 corners on hard-point paths, wheel spin, carcass slip, tires, aero
  multibody (minimum-lap-time optimal control, notebooks/multibody/):
    chassis_sym.py         15-state lumped-axle chassis as smooth CasADi equations in path coordinates
    chassis_corner_sym.py  31-state corner chassis: unsprung heave, wheel spin, carcass slip, hardpoint maps
    mf61_sym.py            smooth CasADi Magic Formula 6.1
    powertrain_sym.py      drive / engine-braking / regen limits, driveline inertia, fuel / accumulator power
    ocp.py                 Radau collocation in s + IPOPT, steady-state-trim warm start, progress / stop hook
    validate_mb.py         time-domain replay, numpy transient check, logged accel / autocross helpers
    mb_price.py            what any change of the car is worth on a solved multibody lap; the stored laps (data/mb/laps)
    predictive_driver.py   model-predictive replay driver (20 m look-ahead on the car's own model): the drivability check
    mb_study.py            runs with setup changes, caching, robustness checks and grades, sweeps
    mb_launch.py           the standing start on the multibody car itself (time domain): engine and clutch on the chassis
                           model's diff carrier, its own rear tires spinning (friction falling with sliding speed)
    mb_events.py           the four events on the multibody car with grades and FSAE points (IC and EV); the three
                           levels of detail (quick / standard / predictive)
    mb_panel.py            the multibody panel (ipywidgets + plotly)
    plots_mb.py            interactive figures of a multibody lap
configs/ct17_baseline.yaml    the car (edit this)
notebooks/vehicle_dynamics.ipynb
notebooks/compare/00_all_subsystems ... 14_events_tracks_scoring   change any subsystem in several distinct ways at
                              once: one panel column per variant, ranked against the car as built (fsae_compare/;
                              tools/notebooks/make_compare_notebooks.py writes them; notebooks/compare/README.md explains)
notebooks/README.md                              which notebook for what, and how every notebook is laid out
notebooks/multibody/0_multibody_panel.ipynb      multibody lap simulation: event + level (quick / standard / predictive) + Run,
                              all events with points; setup, checks, sweeps and comparisons folded under "All settings"
notebooks/multibody/1_multibody_scripted.ipynb   the same in code, plus points, the endurance with heat and fuel, setup slopes,
                              the figure-eight skidpad, a logged run replayed (tools/notebooks/make_multibody_notebooks.py writes both)
tools/checks/validate_multibody.py   multibody vs quasi-steady vs the 2026 Michigan logs
tests/                        unit tests (real data only; no synthetic data in the project)
data/{hardpoints,dyno,frame,tracks,ttc,logs,cad}   in git: hardpoints, dyno, frame tubes, tracks, fitted .tir; local only: raw TTC, logs, CAD
```

## Setup (Jupyter)

```bash
git clone https://github.com/uconnformulasae/PLS-sim.git && cd PLS-sim
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cd IC
python -m pytest -q tests                               # all tests should pass
jupyter notebook notebooks/vehicle_dynamics.ipynb
```
Run the notebook top to bottom. It uses only measured data (logs, TTC, dyno, hard points); what is not
measured yet is listed in `../docs/MISSING_DATA.md`.
On the UConn HPC, `optimize(..., workers=-1)` uses all cores.

## Changing the car

Edit `configs/ct17_baseline.yaml` (every line names its source: N = notes, B<n> = binder page,
derived), or in code:

```python
cfg = vd.load_config("configs/ct17_baseline.yaml")
cfg.set("front.rod_type", "push");  cfg.set("front.rod_angle_deg", "30 deg")
cfg.set("front.static_camber_deg", "-1.75 deg");  cfg.set("front.caster_deg", "5 deg")
cfg.set("rear.roll_center_height", "2.3 in");     cfg.set("front.fvsa_length", "85 in")
cfg.set("rear.spring_rate", "275 lbf/in");        cfg.set("anti.anti_squat", 0.45)
cfg.set("front.hardpoints", {"UBJ": [y, z], "LBJ": [y, z], "UI": [y, z], "LI": [y, z]})  # meters
```
If hardpoints are given, roll center, swing-arm length and the camber / roll-center curves are
solved from the linkage; otherwise the recorded roll-center heights (3.2 / 2.3 in) and swing-arm
lengths (85 / 80 in) are used. `cfg.missing_report()` lists every value not yet recorded.
A `null` value is never assumed: a step that needs it raises `MissingDataError` naming it.

## Choosing the tracks (track sets)
Which track file each event uses is set by a **track set**, a YAML file in `configs/tracks/`. The default is
`ic_2026.yaml`, which points to `data/tracks/ic_tracks2026/`. Every notebook selects one with
`TRACK_SET = "ic_2026"` at the top. You can swap single events with `TRACK_OVERRIDE`, or point `TRACK_SET` at a
folder of track .csv files for a test day. To set up a new year, copy the YAML. See `configs/tracks/README.md`.

## Data needed

All data may be `.xrk`, `.xrz` (read with `libxrk`) or `.csv` (RaceStudio export, or any CSV
with a `Time` column). Channel names are matched automatically (AiM defaults such as
`GPS Speed`, `InlineAcc`, `LateralAcc`, `YawRate`); map anything else with
`CHANNEL_MAP = {"Logger name": "standard_name"}` (names listed in `io_data.py`).

| Data | Where | Needed for | Status |
|---|---|---|---|
| GPS speed, latitude, longitude | `data/logs` | fusion, track, laps | **required** |
| Longitudinal + lateral accel, yaw rate | `data/logs` | fusion, curvature, g-g | **required** |
| Vertical accel; ~10 s stationary at log start | `data/logs` | IMU mounting correction | strongly recommended |
| Throttle, front/rear brake pressure | `data/logs` | coast-down (drag, Crr), power fit | strongly recommended |
| Front wheel speeds | `data/logs` | second speed reference in the Kalman filter | recommended |
| Steering, damper pots, beacon | `data/logs` | correlation, damper velocity histograms, laps | optional |
| Runs: skidpad, accel (full throttle), autocross, endurance laps, a coast-down (throttle and brakes off from ~25 m/s) | `data/logs` | grip calibration, power, CdA/Crr, tracks | required for prediction |
| TTC tire data (.csv: SA, FY, FZ, IA, P) for 16x7.5-10 LC0 | `data/ttc` | load sensitivity, camber, cornering stiffness | required for camber/caster/KPI effects |
| Autocross / endurance center-line (.csv x,y or lat,lon) — or the logged runs | `data/tracks/<set folder>` (IC 2026: `data/tracks/ic_tracks2026`), chosen by a track set in `configs/tracks/` | event tracks | required for those events |
| Damper dyno force-velocity (.csv) | `data/dampers` | damper model | optional |

Car values still missing (also printed by the notebook): suspension hardpoints, rear KPI/scrub,
rocker arm lengths and angles, rear rod angle and rear rocker results, unsprung masses, ARB
linkage (motion) ratio and which blade is "Normal", powertrain torque curve / ratio / efficiency
(or fit from an accel log), CdA and Crr (or fit from a coast-down), pneumatic trail, damper stroke,
the endurance winning time for scoring, and which Ackermann value was built (92% or 99%).

## Data processing: method and reasons

Raw logger data contains white sensor noise, chassis vibration, electrical spikes, dropouts,
GPS glitches, sensor bias and mounting misalignment. `process_log` removes each with the
method suited to it, and records every action in a QC report (`qc_table`).

| Step | Method | Why |
|---|---|---|
| 1 Sanitize | sort, de-duplicate time stamps, drop NaN/inf, record gaps | nothing is interpolated across a dropout |
| 2 Range check | physically impossible values masked, not clipped | clipping would bias averages and envelopes |
| 3 Spikes | Hampel filter: rolling median ± 4·1.4826·MAD | the median/MAD statistics are not pulled by the spikes they detect, unlike mean/std |
| 4 Stuck sensors | zero variance for > 1 s while moving | a frozen channel looks clean but is wrong |
| 5 Resampling | one time base; anti-alias low-pass before down-sampling, monotone PCHIP for up-sampling | naive interpolation aliases vibration into the signal band; PCHIP does not overshoot |
| 6 Cut-off | Winter's residual analysis per channel (noise floor from the high-frequency residual) | objective, repeatable cut-off: below it signal is removed, above it noise passes |
| 7 Filter | 4th-order Butterworth, forward-backward (zero phase) | no time lag, so steer, g and damper channels stay aligned |
| 8 Derivatives | Savitzky-Golay with window set from the cut-off | finite differences amplify noise in proportion to frequency squared |
| 9 IMU alignment | gyro bias at standstill; roll/pitch mounting from gravity; yaw mounting by least squares against GPS (dv/dt and v·r) | a few degrees of misalignment leak longitudinal g into lateral g |
| 10 Fusion | Kalman filter + Rauch-Tung-Striebel smoother, state [distance, speed, accel bias]; GPS gated at 5σ with re-acquisition | GPS is unbiased but noisy and slow, the accelerometer fast but drifting; smoothing over the whole log is optimal for offline data |
| 11 Path | smoothing splines with smoothing = N·σ²(GPS); curvature fused with r/v by inverse variance | curvature is a second derivative of position, the noisiest quantity, and it drives the lap simulation |
| 12 Laps | logger laps, beacon, or start/finish gate; reject laps > 1.07 × median or robust z > 3 | out-laps, cones and yellow flags are not representative |
| 13 Ensemble | laps on a distance grid, aligned by curvature cross-correlation, combined by median and MAD | random noise falls as 1/√N laps while the lap-to-lap spread is kept as a confidence band |

Parameter fits use robust losses (soft-L1/Huber) or upper-quantile envelopes, and report
uncertainty (bootstrap or Jacobian).

The cleaning pipeline has no measured ground truth to be scored against yet (MISSING: a run logged with a
reference system, e.g. a second GPS/IMU or a surveyed course, see `../docs/MISSING_DATA.md`).

## Model summary and limitations

Quasi-steady state: aero loads (ClA from the 35 mph binder point, CdA fitted), longitudinal
transfer; lateral transfer split into roll-center, roll-stiffness and unsprung paths; roll with
the gravity term; heave and pitch with anti-dive/lift/squat; per-wheel camber from static camber,
roll and FVSA gain, and from steer through caster, KPI and Ackermann; tire grip with load
sensitivity, camber and a friction ellipse; yaw-moment balance per axle. The GGV envelope feeds
a forward/backward lap solver.

Not modeled: transients (yaw inertia, damper rates affect only the reported damping values),
sidewall camber compliance, chassis torsion, differential behavior in this vehicle-only lap (equal rear split; the
powertrain lap `fsae_pt` and the multibody models drive the rear wheels through the Drexler model),
the endurance driver change, and the effect of tire pressure on grip. Inside-wheel lift is
treated as a limit, which is conservative. Without ARB data the springs are the only roll-stiffness
lever, so the optimizer will push spring rates toward their bounds; add the ARB motion ratio and
blade settings before trusting spring recommendations. Scoring constants follow the FSAE rules
and must be checked against the rules year being simulated.

## Validation

`validate.paper_checks(cfg)` reproduces the white-paper values: anti-geometry angles, swing-arm
lengths, braking load transfer, rod force 347.69 lbf, damper force 178.04 lbf, residual −13.04
lbf, wheel and ride rates, steering effort 24.34 lbf, U-joint phase, jacking ratios, instant-center
height, tire inertia, ARB stiffness (within 0.03%, from the binder's rounding of J), skidpad Tmin
and the 35 mph downforce.

## CT17 hardpoints

`data/hardpoints/CT17_front.csv` and `CT17_rear.csv` are the OptimumK exports (the rear file is
titled "CT-16IC Suspension Rear" internally; it is the CT17 rear). Coordinates: mm, origin on the
ground under the center of the front axle, x forward, y left, z up. For every wheel travel and
every pull-rod / tie-rod length the 3-D linkage is solved (`hardpoints.Corner.solve`): both arms
rotate about their chassis axes, the upright is held by |UBJ-LBJ| and the tie rod, the rocker
rotates about CHAS_RocPiv-CHAS_RocAxi with the pull rod at constant length, and the ARB blade
rotates about the lateral torsion axis with the drop link at constant length. The instant axis is
the intersection of the two arm planes; its front-view and side-view intersections give the
roll center, swing-arm lengths and anti geometry.

Results at static (`validate.hardpoint_checks`):

| quantity | hardpoints | paper |
|---|---|---|
| track F / R | 47.00 / 46.00 in | 47 / 46 in |
| KPI, scrub radius | 16.0°, 35.3 mm | 16.0°, 35.3 mm (notes: 1.55 in) |
| caster, mechanical trail | 4.30°, 15.2 mm | 4.0°, 14.3 mm |
| pull-rod angle F / R | 66.54° / 66.27° | 66.54° (derived) |
| damper static length F / R | 7.34 / 7.34 in | 7.34 in |
| FVSA F / R | 85.9 / 80.5 in | 85 / 80 in (derived) |
| anti-dive / anti-lift / anti-squat | 49.8 / 10.0 / 44.9 % | 50 / 10 / 45 % |
| roll-center height F / R | **3.50 / 2.50 in** | 3.2 / 2.3 in (notes, confirmed); 88.9 / 63.5 mm (binder) |
| motion ratio wheel/damper F / R | **1.275 / 1.200** | 1.18 / 1.12 (binder) |
| ARB blade length in the file | 2.33 in | settings 1.755 / 2.42 / 3.14 in |

Adjustment sensitivities from the linkage: lengthening a pull rod 1 mm lowers the car 2.49 mm
(front) / 2.64 mm (rear); lengthening a tie rod 1 mm changes toe by -0.79°/-0.87°; a 0.02 in shim
changes camber 0.137°, a 0.03 in shim 0.206°.

Flags: `use_hardpoint_rc`, `use_hardpoint_motion_ratio`, `use_hardpoint_anti` (per axle). With
`use_hardpoint_rc: false` the roll-center curve keeps its shape from the hardpoints but is shifted
to the configured static height.

## Best adaptation per event (`adjust.py`)

`adjust.build_space(cfg)` turns `cfg.adjustability` into the settings the car can reach:
springs (150-400 in 50 steps), ARB blades (1.755 / 2.42 / 3.14 in, optional disconnect), camber
shims (every pack of 0.02 / 0.03 in shims the upper bracket takes: `shims_installed` [3, 1] (3 x 0.020 + 1 x
0.030 in) are fitted at the -1.25° static camber and `shims_max` is 10, so the stack changes from -0.090 in, every
shim out, to +0.210 in), toe (tie-rod length range and
step), ride height (pull-rod range and step) and wing setting (needs ClA/CdA per setting).
Anything without a recorded range is listed as not optimized.

`adjust.optimize_all_events_mb(study)` searches each event on the full multibody car (`mb_study.Study`, e.g.
`golden.golden_study()`): the skidpad is solved for every setting tried (about 4 s each), the other events are priced from
the car's own solved lap (`mb_price`, below). The acceleration pick is then solved; an autocross or endurance pick is marked
"priced" until `confirm=True` solves it, which takes long. Points are at the driven pace.

`adjust.optimize_all_events(cfg)` is the archived quasi-steady search (the website's browser runs still use it). It searches
each event separately (exhaustive for small spaces, coordinate descent with restarts otherwise),
rejects setups that bottom out, keeps any adjustment at baseline if changing it gains < 1 ms, and
returns per event: baseline vs adapted time and points, the settings table, and the full results.
Best setups are written as YAML (`results/setup_<event>.yaml`).

## Per-event outputs (`reports.py`)

| event | reported |
|---|---|
| acceleration | time over 75 m, trap speed, time to 30 m, peak / mean g, % of run power-limited, energy, points |
| skidpad | time per timed circle, speed, lateral g, limiting axle (understeer/oversteer), roll, outside-wheel cambers, front load-transfer share, road-wheel and steering-wheel angles, points |
| autocross | lap time, average / max / min speed, peak lateral / accel / brake g, % time full throttle / braking / at the lateral limit, max roll and pitch, max damper travel, peak wheel loads, minimum ride clearance, energy, points |
| endurance | total time, laps, flying-lap time, all autocross metrics per lap, total energy and average power (efficiency inputs), points |
| design | RC heights, FVSA, camber gain, KPI, caster, scrub, trail, MR, rod angles, wheel/ride rates, ride frequency, roll stiffness split (springs/ARB), roll gradient, LLTD, anti %, lateral limit and limit balance at 10/20/30 m/s, peak rod and damper forces |

## Tire models

`tires.model` selects one of two models with the same interface (peak forces, combined-slip
capacity, Fy(alpha), cornering stiffness, aligning moment, rolling resistance):

| | `pacejka_simple` | `mf61` (full) |
|---|---|---|
| lateral force | MF curve, B from cornering stiffness, peak mu(Fz, camber) | MF 6.1 pure Fy0 incl. camber thrust, shifts, curvature asymmetry |
| longitudinal force | peak only (mux/muy ratio) | MF 6.1 pure Fx0 incl. slip stiffness, drive/brake asymmetry |
| combined slip | friction ellipse | MF 6.1 weighting functions Gxa, Gyk and kappa-induced Fy |
| aligning moment | pneumatic trail x Fy (if recorded) | MF 6.1 Mz: pneumatic trail, residual moment, s*Fx, combined |
| overturning / rolling resistance | - | Mx (main terms), My (QSY) |
| load sensitivity | linear mu(Fz) | dfz terms throughout |
| inflation pressure | stiffness only | MF 6.1 pressure terms (PPX, PPY, PPZ) |
| camber | quadratic grip window | PDY3, PKY3/5, PKY6/7, PVY3/4, PHY, QDZ terms |
| scaling | lambda_mu | all MF scaling factors + lambda_mu (track calibration) |

`mf61` reads a standard `.tir` property file (`tires.tir_file`). `identification.fit_mf61(load_ttc(f),
tir_out="tire.tir")` fits one from TTC data in four robust stages; sweep-start transients are
trimmed, each stage is thinned to an even sample spread, and pressure terms are fitted only for
stages whose data cover several pressures. Turn slip, transient relaxation and tire temperature
are not modeled (the lap sim is steady state).

The vehicle model pre-computes the MF peaks and the combined-slip envelope on a load x camber grid
per inflation pressure, so the lap time cost is unchanged. With `mf61` the skidpad report adds
steering effort: front slip angle, king-pin moment (Mz + Fy x mechanical trail), rack force,
steering-wheel torque and the driver's hand force (binder method). Tire pressure becomes an
adjustment the setup optimizer can use once `adjustability.pressure_range` and `pressure_step`
are set.

**Grip scaling per lap model.** `tires.lambda_mu` scales the rig tire to the track. It is the corner multibody
model's own fit to the logged skidpad (5.092 s, CT-17 Michigan 2026): `ocp.calibrate_lambda_skidpad(veh, 5.092, "corner")`,
the steady grip limit on the circle the drivers drove (8.77 m), with no quasi-steady input. It is 0.6385 and stored in the
config; `fsae_pt.calibrate.build_car` does not refit it unless given `skidpad_time`. Until 2026-12-26 it was 0.585, fitted
on a free minimum-time lap, which pumps throttle and steer to gain 4 % over the steady circle that nobody drives. Each
other model has its own factor, `tires.lambda_mu_model_ratio` (corner 1.0, full multibody 0.996, axle 0.894, quasi-steady
0.927), fitted to the same logged time. Laps apply it through `fsae_vd.for_model(veh, model)`; it is a ratio, so a
re-calibration of `lambda_mu` to new logs carries over. Re-fit the ratios when the tire data change.

Fit quality on the real TTC Round 8 data (43075 LC0, 8 in rim, the car's): lateral R^2 0.994, aligning moment R^2 0.87.
The lateral shape is bounded (PCY1 >= 1.4, PEY1 <= 0.3, |PEY3| <= 0.5) so Fy peaks at the edge of the +-12 deg sweep
instead of rising to 40 deg. `ct17_43075_LC0_rim7_mf61.tir` is the 7 in rim fit with the same bounds
(`tools/studies/compare_rim_width.py`); `ct17_43075_LC0_mf61.tir` is the original unbounded 7 in rim fit.
Braking/drive and combined slip use proxy drive/brake data from other tires (TTC project 1654), see
`../docs/MISSING_DATA.md`.

---

# Powertrain (`fsae_pt`) — Yamaha R6, 6-speed, chain, Drexler FSAE V3

Gear-by-gear powertrain for the lap simulation, coupled to the suspension model above:
`PTVehicle` *is* an `fsae_vd.Vehicle` (same hardpoint kinematics, load transfer, tires, aero),
with the differential split, the differential yaw moment and the engine/gearbox tractive force added.

```
fsae_pt/
  config.py       every powertrain variable (configs/ct17_powertrain.yaml), tags R6 / LOG / RULE / ASSUMED
  engine.py       20 mm restrictor (choked venturi + diffuser recovery), plenum balance, VE, lambda,
                  indicated efficiency, FMEP friction, pumping, part load, fuel/BSFC, derate, tuning what-ifs
  drivetrain.py   primary 85/41, wet clutch, 6-speed, 520 chain + sprockets, Drexler LSD (preload, ramps,
                  plates, TBR, locked-axle scrub), tripod CV halfshafts, hubs; losses per stage; inertia per gear
  electrical.py   alternator (drag at the crank), loads, battery
  thermal.py      coolant + oil nodes, thermostat, pump, eps-NTU radiator, duct + fan airflow
  vehicle_pt.py   PTVehicle (coupling to fsae_vd), traction GGV
  lapsim_pt.py    old name of legacy/qss/lapsim_pt.py, the archived gear-by-gear solver: shift dead time, launch clutch slip, rev limiter, limit flags;
                  per-point powertrain channels; events; lap-by-lap endurance (thermal, fuel, battery)
  dynamics.py     launch simulator: the standing start as driven (clutch dump, wheelspin on the limiter) and with the slip controlled,
                  on the car's MF 6.1 tire; shift shock, halfshaft wind-up;
  vdkernel.py     the EV team's launch simulation (a vdkernel checkout beside this repository, read only) as an independent check;
                  the multibody car runs the same launch on its own chassis (fsae_vd/mb_launch.py)
  identify.py     from the AiM/Syvecs logs: gear offset, final drive, rolling radius, shift times, launch rpm,
                  WOT torque + MAP -> engine fit, barometric pressure, cooling fit, fuel check
  sweep.py        sprocket / shift / diff / any-two-settings studies, sensitivity tornado, setup optimizer
  calibrate.py    build_car(): the whole identification chain in one call
  plots_pt.py     all powertrain figures
notebooks/powertrain.ipynb      run top to bottom (~2 min); figures also in results/powertrain/
tools/notebooks/make_powertrain_notebook.py   regenerates the notebook
tests/test_powertrain.py
```

```python
import fsae_vd as vd, fsae_pt as fp
cfg, ptc, logs, info = fp.calibrate.build_car(".")      # identified from data/logs, grip from skidpad
ptc.set("final_drive.rear_sprocket", 31); ptc.set("differential.preload", 30)
res = fp.run_events_pt(cfg, ptc)                         # acceleration, skidpad, autocross, endurance
res.laps["autocross"].frame()                            # suspension + powertrain channels side by side
```

## Car pictures from a full-car assembly (`tools/cad/sw_read.py --profile`)

A full-car `.SLDASM` saved with its display meshes holds every part's shape (`FaceTessellations`, often
spread over dozens of streams). `sw_read.py` places every part instance through its sub-assemblies
(`SwFile.instances()`) and draws the side view as a line drawing: outline, depth steps and creases from a
z-buffer of the triangles (numba makes a 17 M-triangle car take a few minutes). The output is the website
Garage's picture style: one color on a clear background, 1100 px wide, the same line weight as the others.

```
python tools/cad/sw_read.py "A0-17EV Full Car Model.SLDASM" --profile ct17-ev.png --color "#2dd4bf"   # EV teal
python tools/cad/sw_read.py "A0-15IC Full Car Model.SLDASM" --profile ct15-ic.png                     # IC orange
```

The view looks across the car with the length axis left to right (UConn assemblies: z, nose at -z, so the
nose is on the left as the Garage wants; `--flip` mirrors it) and y up. An assembly that only saved its
preview picture (no `FaceTessellations`) cannot be drawn: export a drawing sheet as PDF instead. Copy the PNG
to the site's `assets/data/catalog/img/` and point the car's `image.src` at it.

## Brakes: corner CAD, balance and rotor temperature (`fsae_vd/brakes.py`)

The front corner hardware comes from the team's SolidWorks assembly, read directly (no SolidWorks
needed, `tools/cad/sw_read.py`):

```
python tools/cad/sw_read.py data/cad/Rotor_Corner_Assembly.SLDASM              # parts, placements, sizes, volumes
python tools/cad/brake_corner.py data/cad/Rotor_Corner_Assembly.SLDASM --piston-diameter "1.12 in" --config configs/ct17_baseline.yaml
python tools/logs/brake_analysis.py "data/logs/other/CT-16IC_Autocross_Generic testing_a_1719.xrk" --config configs/ct17_baseline.yaml
```

| from `Rotor_Corner_Assembly.SLDASM` | value | config (`brakes.`) |
|---|---|---|
| rotor 542-01-17IC | 194.2 mm OD, 4.75 mm thick, 81.7 cm³ → 0.641 kg as steel, 429 cm² surface | `rotor_outer_radius_front`, `rotor_thickness_front`, `rotor_mass_front`, `rotor_area_front` |
| pads 542-03-16IC (x2) | 12.10 cm² friction face each, 4.19 mm lining, sweep r = 64.5–95.3 mm | `pad_area_front` |
| effective radius | caliper piston axis 82.2 mm from the wheel axis (pad area center 80.0 mm) | `rotor_radius_front` |
| caliper "Brake Calipers New" | bore not modeled; housing boss on the piston axis 36.83 mm | `piston_area_front` still MISSING |
| hub 221-04-16IC, 6 rotor buttons | 230.8 cm³ (0.65 kg as 7075), buttons on a 109.2 mm circle | – |

`brakes.py` then gives: torque per bar from the hardware next to the log fit and the pad friction the
fit implies (`hardware_summary`, `implied_pad_mu`); the front brake share the system makes against
the share that loads both axles equally (`balance_table`: which axle locks first at each
deceleration); line pressure for a deceleration; pedal force once the pedal box is in the config; and
a rotor temperature model (one lumped mass per rotor, convection `h0 + h1 v^0.8` plus radiation)
that runs on a log (`rotor_temps_from_log`), on the braking simulator's output
(`rotor_temps_from_sim`) or on repeated stops (`repeated_stops`).

**Check against logged rotor temperatures** (CT-16 log 1719, the only log with rotor IR sensors;
`rotor_heat_check`, plot `results/brakes/<log>/rotor_thermal.png`). With one factor on the heat
per axle the model follows both measured traces to 3–4 °C rms, so the rotor model itself is sound.
But the factors are 0.51 front and 1.61 rear: the front rotors took half and the rear rotors 1.6
times the heat that the 60 % front split puts into them (measured peaks 128 °C front, 224 °C rear;
modeled 198 / 147 °C). If the rear rotors were the same as this front rotor, the brake force
split in that run was about 32 % front, not 60 %. The other explanation is a much lighter rear
rotor. This cannot be settled without the rear corner (see below), and the log is CT-16 with the
CT-17 rotor CAD, so treat it as a flag, not a number.

**Brake data still needed** (largest effect first):
1. Rear corner CAD or measurements (rotor size / mass, pads, caliper): the rotor check and the
   front / rear torque split both hang on it.
2. Caliper piston diameter(s) front and rear and the pad compound (friction coefficient): replaces
   the log-fitted torque per bar. A 1.12 in piston would need pad µ 0.43 to match the fit.
3. Master cylinder bores, pedal ratio and balance-bar setting: pedal force and the designed bias.
4. Rotor material (mass assumes steel, 7850 kg/m³: weigh one) and which rotor is on the car: the
   assembly also holds "Recessed Slots Only" on top of 542-01-17IC, and a hidden original caliper.
5. A CT-17 log with a working rear pressure sensor and rotor temperatures: fits the rotor cooling
   (`fit_rotor_cooling`; until then `h = 10 + 9 v^0.8 W/m²K`, ASSUMED) and the real balance.

## Spaceframe (`fsae_frame/`, `notebooks/frame.ipynb`)

The frame on its own: tubes read from `A13-17IC Spaceframe.SLDPRT`, mass and torsional stiffness
from a beam model, and what both do to the four events.

```
python tools/cad/frame.py tubes "data/cad/A13-17IC Spaceframe.SLDPRT"    # CAD -> data/frame/ct17_spaceframe_tubes.csv
python tools/cad/frame.py register                               # suspension hard points against the frame
python tools/cad/frame.py report                                 # mass, CG, torsional stiffness, hardest-working tubes
python tools/notebooks/make_frame_notebook.py                          # (re)writes notebooks/frame.ipynb
```

* **Tubes** (`tubes.py`): a point on a tube's outer surface moved inward along its normal by the tube
  radius lies on the centerline, so every outer cylinder face gives a straight tube, every outer
  torus face a bend, and the coaxial bore the wall; square tubes come from their four corner fillets.
  128 pieces, 33.2 m: 1 in round in 0.049 / 0.065 / 0.095 in walls, 1 in square 0.049, and 1/2 and
  5/8 in 0.035 bracing. They cover 100 % of the CAD surface; 28.5 kg as steel (CAD solid 27.2 kg,
  the pieces overlap at the joints).
* **Datum check** (`model.register`): the 36 chassis pickups of the suspension hard points lie
  6–48 mm from a tube centerline with no shift (best shift 6 mm), so the frame CAD, the nose CAD and
  the hard points share the car's datum: front axle center on the ground.
* **Beam model** (`model.FrameModel`): 111 nodes, 154 three-dimensional beam elements, welded joints;
  each pickup hangs on its tube through a short stiff tab. Twist test between the front and rear
  A-arm pickups: **1,627 N·m/deg** (57 N·m/deg per kg), 2.4 times the car's roll stiffness
  (685 N·m/deg). The engine bay carries 41 % of the twist energy with 27 % of the mass.
* **Into the lap** (`lapsim.py`): the frame is a torsion spring between front and rear roll stiffness
  (`mass.chassis_torsional_stiffness`, `Vehicle.elastic_share_front`; unset = rigid, as before). On
  this frame a spring / bar change keeps about 90 % of its effect on the load-transfer split. In
  steady state that is worth under 0.1 dynamic point; frame mass is worth about 0.77 points and
  33 ms of autocross per kg.

Bare frame only (no engine, floor or panels as structure; welds and tabs carry no mass), so the
stiffness is a comparison between frames first. Still needed: a measured twist test, the weighed
frame, tube material, and body-panel CAD behind the front hoop.

## Predictive laps and the archived quasi-steady solver

The predictive lap is the transient full multibody car, solved by the optimizer and driven back in the time domain by
the predictive driver:

```python
from fsae_vd.mb_study import Study
from fsae_vd.mb_events import run_events_mb
res = run_events_mb(Study(cfg, ptc, track_set), events=("acceleration", "skidpad"))   # EV: fsae_ev.study_ev(...)
res.table()                                                                          # time, points, grade
```

The skidpad is the steady grip limit on the driven circle (8.77 m), not a free lap in the lane. A grade-F lap is not scored. 

Endurance (`mb_endurance`) solves one flying lap and marches the 22 km around it. The lap's own multipliers say what each
N m of drive torque is worth in seconds (`ocp.torque_price`), so every lap gets the time of its own coolant temperature and
fuel mass (IC) or charge, cell and motor temperature (EV), plus the time lost by the two starts from rest. Tire wear is not in it.
29 Dec 2026: IC 1243.9 s, 5.16 L of 5.2 L, coolant up to 114.8 °C (2159 m course, flying lap 123.934 s, grade A); 28 Dec: EV
1219.1 s, 6.31 kWh (placeholder motor values). The fuel and cooling values are fitted to logs that include the 2026
endurance, so matching them is not a prediction.

`mb_price` prices ANY change of the car from one solved lap (a spring, a suspension pickup, a wing, an engine map): one rebuild
of the problem, a few seconds, no quasi-steady lap. `fsae_compare` and `adjust` run on it. Checked on the acceleration run
against solving each variant: +5 kg +0.0265 s priced, +0.0269 s solved; torque +5 % -0.094 / -0.091 s; wings off -0.129 /
-0.128 s. Gearing cannot be priced (a ratio moves the speed at which the clutch locks: -0.142 s priced, +0.074 s solved), so it is
refused and has to be solved. On the autocross (seven variants solved in full): rear spring 250 to 300 lbf/in +0.0433 s priced,
+0.0430 s solved; front lower arm pickups down 10 mm +0.0420 / +0.0407 s; +5 kg +0.1163 / +0.1161 s; grip -5 % +0.675 /
+0.708 s; wings off +0.675 / +0.972 s; the four changes `adjust` picked together -0.224 / -0.084 s; sprocket 32 to 30 -0.036 / +0.096 s (refused). A price is a straight line, so one beyond
0.35 % of the lap (0.13 s of autocross) is marked "rough": solve it before choosing by it. On the endurance lap
(123.934 s, four variants solved in full): +5 kg +0.3340 / +0.3314 s; rear spring 250 to 300 lbf/in +0.0902 / +0.0811 s; front
lower arm pickups down 10 mm +0.0947 / +0.0805 s; grip -1 % +0.4438 / +0.4477 s. So endurance prices are good to about 0.015 s
a lap: solve cars that are closer together than that. The solved laps it starts from are in `data/mb/laps` (about 10 MB) and are used only while they
are still the best lap of the car as the code has it. Points in both tools are given at the pace the car was driven at, since
the solved laps beat the events' best times and would all score the maximum. `Study.baseline(..., model="quasi-steady")`
still runs the archived comparison.

`mb_sensitivity` uses the same multipliers for setup sweeps: the slope of the lap time with any setup value, dampers and
inertias included, for two rebuilds of the problem instead of two solves. Slopes are first order; solve again
(`Study.sweep`) to find where the best value lies. `mb_sensitivity.improve` does that search over the parts the car has: a
move along the slopes, one solved lap, kept only if the lap is quicker. `skidpad8` drives the whole skidpad event, entry and
change of direction included, with the predictive driver: 5.095 s (IC) and 5.231 s (EV) against steady limits of 5.091 and
5.227 s, so the steady circle is a fair stand-in for the event.

 The full autocross
takes about 1 h 40 min on a laptop; `MBSettings(model="axle")` takes minutes.

The quasi-steady solver lives in `legacy/qss` (tag `qss-final`, branch `archive/qss`: the last commit with it in place).
Nothing on the predictive path loads it (`tests/test_qss_free.py`). The old names (`fsae_vd.lapsim`,
`fsae_pt.lapsim_pt`, `fsae_ev.lapsim_ev`) forward to it for what still needs it: the website's live runs (the optimizer
cannot run in a browser), the setup optimizer and aero studies, and the quasi-steady modes of compare and adjust.
`MBSettings(qss_check=True)` adds it to a multibody run as a comparison.

## What the data gave (2026 Michigan logs + CT-17 IC Powertrain Design Binder)

| quantity | value | source |
|---|---|---|
| sprockets | 11T / MJ Corse 32T | binder p.55 (the p.45 force table uses 30T; the logs rule 11/30 out) |
| logged `S8_gear` | real gear + 2 | ratio steps match the R6 box (0.7 % rms) |
| effective rolling radius | 0.202 m (99.3 % of 8 in) with 11/32 | logged rpm / GPS speed read at zero tire force (`identify.rolling_radius_factor`; the median over a run holds drive slip and read 0.199 m) |
| engine torque on track | 0.932 of the dyno-fitted model above 9000 rpm | full-throttle pulls in the logs (`tools/logs/fit_log_pulls.py`); below 9000 rpm the logs do not settle it: `../docs/third_gear_pulls.md` |
| motor dyno | 40.16 ft-lb @ 9800, 79.2 hp @ 11 000 (normal tune) | binder p.61, digitized to `data/dyno/` - model fit rms 0.7 N m |
| hub dyno | 73.2 hp -> crank-to-hub efficiency 92.5 % | binder p.63 - every stage loss scaled x0.78 |
| spec sheet | 85 hp at the crank | CT-17 IC spec; `engine.spec_power`, met at the dyno correction air (101.325 kPa, 25 °C) by fitting `eta_indicated` = 0.4142 (`calibrate.fit_spec_power`) |
| Michigan ambient | 95.9 kPa (engine-off MAP), intake air ~30 °C | logs - the 85 hp engine makes 79.0 hp at the crank there (motor dyno 79.2 hp) |
| track torque factor | 0.92 of the dyno engine at Michigan (0.90-0.97 per log) | logged WOT acceleration, near straight, over 8000 rpm; `TRACK_CALIBRATE` in the notebook |
| fuel flow | model within 4 % of the logged injector flow at WOT | S8 fuel channel + lambda |
| Drexler V3 | 43 N m preload, 60° accel, 45° decel; lock-up 0.51 / tan(ramp) | binder p.45 (88 / 60 / 51 % at 30 / 40 / 45°) |
| launch / shifts | 12 200 rpm launch, lock-up 14.3 m/s, ~0.10 s upshift; optimal upshift ~11 400-11 900 rpm | logs / model |
| fuel system | 93 octane, 5.2 L tank, Bosch 210 cc/min | binder p.41 |
| cooling | EWP80 electric pump 40-60 L/min, Mishimoto radiator, 10 in fan 7 A | binder p.66-71; coolant model within 2.9 / 3.7 °C rms on the two 2026 endurance stints and 1.7 °C on an autocross log it was not fitted to (`identify.fit_thermal_stints`) |

`notebooks/powertrain.ipynb` section 8 compares the model with every binder number: dyno peaks, engine-shaft
torque 215 ft-lb, chain tension 2327 lbf (exact), diff torque, Drexler lock-up, radiator 19-28 kW (model 26 kW),
measured axle torques (273 ft-lb launch, 632 ft-lb stall), endurance fuel (binder 5.006 / 4.654 L), CT-17 targets.

## Powertrain data still needed (largest effect first)

1. Coast-down run (CdA, Crr): drag uses the binder's 41.2 lb (speed assumed 35 mph); the 8 % track torque
   factor cannot be split between drag, inertia and real engine output without it. Third-gear pulls on the same day give the torque below 10 000 rpm:
   `../docs/third_gear_pulls.md`, fitted by `tools/logs/fit_test_day.py`.
2. Rear wheel speeds on the logger (wheel slip, launch, TC) and a tire OD measurement.
3. IMU yaw-rate scale: on the 2026 skidpad the yaw-rate channel reads ~14 % below the GPS rotation rate. Grip is
   calibrated to the best run (5.092 s) on the GPS driven radius (8.77 m, `events.skidpad_driven_radius`).
4. Whether the axle-torque channels (Axleback / Axlefwd, binder p.80) are per shaft or total.
5. Rotating inertias (crank, clutch, wheels/tires); exhaust primary length and cam timing (ED) for the header what-if.
6. Fan / derate tables from the Syvecs calibration; an oil temperature sensor (EOT reads a constant 250).
7. Tmin_endurance and the efficiency-score constants of the rules year.

## Limitations

Quasi-steady state with a transient driveline model alongside (not yet inside the lap). Throttle is
"air-flow fraction", not throttle angle. The intake/exhaust length what-if is a simplified wave-tuning model.
The simulated driver is ideal (autocross ~6 % faster than logged). The cooling fit uses the two endurance stints of one day; radiator
airflow scales with speed, so a faster simulated car runs cooler than the log.

# Aerodynamics (`fsae_vd/aero.py`) — CT-17IC aero package, attitude-sensitive

Front wing, rear wing and body as separate aerodynamic components, inside every vehicle state:
aero loads change the ride height, pitch, roll and body slip, and those change the aero (fixed
point, `aero.aero_iterations`). Source: the CT-17IC Aero Binder (tags `AB<n>` in the config).

```
fsae_vd/
  aero.py         AeroModel: components, ground effect, pitch, roll, yaw, side force, DRS; binder reference data
  aero_study.py   aero variants (wings off / constant / full / DRS), ClA x CdA, balance and wing-height sweeps,
                  lap aero channels, wing loads, energy, logged body rates
  multibody.py    transient chassis (yaw, sideslip, heave, pitch, roll, tire lag) + driver: checks the
                  quasi-steady laps and runs crosswind cases
  plots_aero.py   all aero figures
notebooks/aerodynamics.ipynb    run top to bottom (~3 min); figures and tables in results/aero/
tools/notebooks/make_aero_notebook.py     regenerates the notebook
tests/test_aero.py
```

| effect | model |
|---|---|
| magnitude | 3D CFD split (AB22: front wing 42.7, rear wing 56.9, body −17.1 lbf; drag 10.3 / 17.2 / 39.3 lbf) scaled to the coast-down CL 1.81 / CD 1.10 on 1.098 m² (AB38) at 45 mph and the ride height the car has there → ClA 1.99, CdA 1.21 m² |
| balance | downforce CoP 56.2 % front (AB8); the body's CoP is solved to give it |
| drag moment | each component's drag acts at its height (rear wing ~0.9 m): front-axle share of the aero load ≈ 38 % although the CoP is 56 % |
| heave / pitch | front wing in ground effect, CL(h/c) (Zerihan & Zhang shape, peak at h/c ≈ 0.11); pitch changes wing incidence (dClA/dα, saturating) |
| roll | wing halves at ±span/4: different ground clearance (front wing) and, in a turn, different speed (outer half faster) → aero rolling moment, into the roll-stiffness split |
| yaw | local flow angle per component β + x·κ (body slip + curved flow); downforce loss / drag rise ∝ angle²; side force and aero yaw moment in the axle yaw balance |
| DRS | rear wing ClA ×0.54, CdA ×0.08 on power below 0.4 g (AB12/AB27; not fitted, what-if) |
| density | from the Michigan ambient (95.9 kPa, 25 °C → 1.12 kg/m³) |

`aero.model: constant` gives the original model (fixed ClA_front / ClA_rear / CdA, no drag moment).

### Changes to the vehicle model made with the aero work
* `Vehicle.state` iterates aero ↔ heave / pitch / roll / body slip; the axle lateral requirements include the
  aero side force and yaw moment (`axle_requirements`, also used by `PTVehicle`).
* Drag in the lap and the powertrain channels is the drag *at the solved attitude* (`resist_state`); the
  powertrain forward pass uses the on-power straight-line drag (`resist_drive`, DRS open if fitted).
* **Tire cornering drag** (`sim.cornering_drag`, default on): lateral force × sin(slip angle) per axle is a
  resistance the rear tires must overcome. Without it the transient model could not reach the quasi-steady
  skidpad speed. Grip is re-calibrated to the skidpad with it (λ 0.875 → 0.897 at C_α/Fz 25).
* Track files in any subfolder of `data/tracks/` are found by name (`track.resolve_track_path`).
* Config fixes (flagged in the YAML): `tires.k_gamma` 0.625 → 0.00625 per deg² (0.625 removed 62 % of grip per
  deg² and gave a 7.5 s acceleration run), rear `arb_blade_length` given the unit `in` (4.23 was read as meters).
  A warning now catches `k_gamma` > 0.05.

### Transient multibody check (`multibody.Chassis`)
Planar (u, v, r) + sprung heave / pitch / roll (springs, ARBs, dampers from the damping ratios, anti
geometry, roll centers) + tire slip lag (σ = 0.3 m), the vehicle's tires with a lateral-priority friction
ellipse (ideal TC/ABS), a locked-LSD drive split, the same aero (at the instantaneous attitude and crosswind),
RK4 at 2 ms, and a preview driver at 98 % of the quasi-steady speed profile. Inertias are estimated
(Iz 107, Ix 31, Iy 100 kg m², wings included) until `mass.yaw_inertia / roll_inertia / pitch_inertia` are set.
Result (C_α/Fz 25, transient vs quasi-steady): accel 4.54 vs 4.70 s (no shift time), skidpad 5.20 vs 5.18,
autocross 46.52 vs 46.43, endurance lap 57.98 vs 57.17 s. Logged autocross yaw rate p95 70.6 °/s vs model 63.2.
With the TTC value (12.9) the endurance lap has a rear slide (60.3 s); the notebook shows both.

### Aero data still needed (largest effect first)
1. Tire cornering stiffness: the baseline uses 25 /rad (typical FSAE). The TTC fit gave 12.9 /rad, which puts peak
   slip near 20° → 13° body slip, 15–20° wing yaw and a spin in the transient endurance lap. Re-check the TTC fit.
2. Front-wing ground clearance: measured 3.75 in (main plane 4.54 in with the CAD section). A CFD ride-height /
   pitch sweep now exists (`fsae_cfd`, section below); the rear wing needs the fine grid before its slopes are used.
3. Drag-center heights (`z`) and CFD at yaw (0 / 5 / 10°) per wing.
4. The AB8 / B65 35 mph axle loads (111 lbf) imply ClA 3.3 m², 65 % above the coast-down and CFD — used for balance only.
5. AB38 table: D = 303 N ≠ M·a − Frr (272 N) with M = 216.3 kg, and 216.3 kg is below car + driver — which mass?
6. Inertias from CAD; damper pots on the logger (ride height vs speed checks downforce on track).

# Fluid dynamics (`fsae_cfd`) — local full-car CFD, coupled to the lap simulation

Full-car CFD that runs on a laptop (8 cores / 8 GB, no HPC): incompressible large-eddy simulation on
a stretched Cartesian grid with immersed boundaries, the car moving through still air (straight,
cornering, yawed, at any ride height / pitch / roll). The wings come from the team's CAD
(`data/cad/Aerodynamic Elements/*.STL`); body, wheels, driver and cooling are parametric (photos + binder).
Method, verification and limits: `fsae_cfd/README.md`.

```
fsae_cfd/                    the CFD package: motion, case, forces, post, aero map, Fluent comparison
  solver/  geometry/  verification/
fsae_vd/aero_cfd.py          CFD states -> fit of the lap sim's aero components -> lap comparison
configs/ct17_cfd.yaml        CFD geometry (tags CAD / MEASURED / PHOTO / ASSUMED) and domain
data/cad/Aerodynamic Elements/   wing CAD (STL)
tools/cfd/cfd_run_case.py        one CFD run          tools/cfd/cfd_lapsim.py   CFD -> lap sim report
tools/notebooks/make_cfd_notebooks.py, tools/notebooks/make_cfd_lapsim_notebook.py, tools/cfd/cfd_pyfluent_export.py
notebooks/cfd_full_car.ipynb, cfd_verification.ipynb, cfd_lapsim.ipynb
tests/test_cfd_*.py, tests/test_aero_cfd.py     (pytest -m slow runs the minutes-long validation cases)
results/cfd/runs/            cached CFD runs      results/cfd/   single runs, verification table, logs
results/cfd_lapsim/<date_time>/   lap sim reports (latest -> newest)
```

```bash
python tools/cfd/cfd_lapsim.py --stage cfd --resolution medium     # the four fit states, about 1 h each, cached
python tools/cfd/cfd_lapsim.py --stage report --resolution medium  # fit, lap sim, tables in results/cfd_lapsim/
```

**How the lap sim uses it** (`MODE` in `notebooks/cfd_lapsim.ipynb`): `sensitivities` (default) keeps the
measured level and balance and takes only the changes with ride height, pitch and yaw from the CFD;
`calibrated` also takes the split between components; `absolute` takes everything from the CFD.

**Where it stands (medium grid, 32 mm, 45 mph):** ClA 1.68, CdA 1.26, 59 % of the aero load on the front
axle, against the coast-down 1.99 / 1.21 and the measured 53.4 % front axle-load split
(`aero.calib_front_axle_share`). The rear wing is still under-predicted and moves between states, so
use `sensitivities` for lap times. At the quick grid (60 mm) the rear wing stalls and only the
front-wing ground effect is usable.

**Geometry still assumed** (largest effect first): position of the wings on the car (front axle to
front-wing leading edge, ground to the top of the rear-wing endplate), body / nose / sidepod / floor
shape (parametric from photos; export them from the full-car assembly in one coordinate system),
and where the 3.75 in front-wing clearance was measured (endplate bottom is assumed).

# Battery state estimation (`fsae_batt`) — Kalman filtering, live and post-run

Current, voltage, power, energy, SOC per cell (with its uncertainty), cell imbalance, resistance and
capacity per cell, current-sensor offset. Works for the CT17 12 V LiFePO4 battery today (pack voltage
only, current from the electrical model) and for an EV accumulator with a BMS (per-cell voltages and
temperatures, pack current sensor).

```
fsae_batt/
  chemistry.py    OCV(SOC, T) presets (LFP, NMC), monotone PCHIP lookup + slope + inverse, Arrhenius
  config.py       configs/ct17_battery.yaml, configs/ev_accumulator_example.yaml (units like "6 mOhm", "4.6 Ah")
  cell.py         2-RC + hysteresis equivalent circuit, exact first-order-hold discretization, simulator
  filters.py      batched EKF / iterated EKF / UKF over all cells at once, RTS smoother
  estimator.py    PackEstimator (live) and estimate() (post-run), metrics, summary
  io.py           AiM .xrk/.xrz, CSV and live-recording loaders, channel mapping, model current, offset calibration
  live.py         replay / UDP / CAN sources, recorder, matplotlib dashboard, console
  identify.py     OCV from a C/20 test, ECM fit (HPPC or drive data), R0 from current steps
  plots_batt.py   overview, per-cell, filter diagnostics, OCV
tools/studies/battery.py  command line: post / live
tests/test_battery.py
```

```bash
python tools/studies/battery.py post data/logs/2026_MIS_Endurance_Finn_2567.xrk     # -> results/battery/<log>/
python tools/studies/battery.py live --udp 5005 --record data/logs/live.csv          # dashboard during the run
python tools/studies/battery.py live --replay data/logs/run.xrk --speed 5            # try the dashboard on a log
```

```python
import fsae_batt as fb
cfg = fb.load_battery_config("configs/ev_accumulator_example.yaml")
data = fb.load_battery_log("run.csv", cfg)
res = fb.estimate(data, cfg)          # forward filter + iterated smoother
print(fb.summary(res)); res.frame()   # per-sample table; res.metrics, res.capacity
fb.plots_batt.overview(res); fb.plots_batt.cells(res); fb.plots_batt.diagnostics(res)
```

## Method

* **Cell model**: OCV(SOC,T) + dynamic and instantaneous hysteresis − R0·i − two RC branches; resistances
  scale with temperature (Arrhenius). Discretized exactly for current that is linear between samples
  (first-order hold), so 100 Hz current with timestamp jitter loses nothing; charge is counted with the
  trapezoid rule. A series group of Np parallel cells carries the full pack current.
* **States**: SOC, two RC voltages, hysteresis, current-sensor offset, R0 multiplier, capacity multiplier
  (NMC), and a slowly varying voltage-model error (Gauss–Markov) so the filter does not mistake sub-mV
  model error for information.
* **Two stages**: a pack-level filter on the mean cell estimates the offset (it is common to all cells and
  √N better observed there); a batched per-cell filter then runs on the offset-corrected current.
* **Filter details**: iterated EKF (default) or UKF; Joseph-form update; the current-sample noise that
  enters both the prediction and the voltage (through R0) is carried as a cross-covariance; process noise
  from the actual input-noise propagation; χ² innovation gating (glitches, CAN errors) that reopens after
  repeated rejections; optional innovation-based noise adaptation.
* **Post-run**: forward filter + Rauch–Tung–Striebel smoother, re-linearized and re-run (iterated
  extended smoother), plus a likelihood-scored bank of initial-SOC/hysteresis hypotheses for
  flat-OCV starts. Between voltage samples all current samples are folded into one exact composite
  step, so a 140-cell, 30-minute log runs at the voltage rate.
* **Live**: `PackEstimator` takes samples as they arrive (out of order by up to `latency`), interpolates the
  current to each voltage timestamp exactly as post-run does, and reports SOC ± σ, current, power, Ah/Wh
  and warnings (cell under/over-voltage, temperature, imbalance). The recorder writes every raw event so
  the smoother can re-run on exactly what came in.

## Accuracy

Not verified against measured data yet (MISSING: a battery log with a measured current and a reference SOC,
see `../docs/MISSING_DATA.md`).

## Limitations and what to do about them

* **CT17 logs no battery current.** The current comes from the electrical model (rpm → alternator, loads);
  the offset state learns its slow error, but SOC from these logs is indicative only. Fit a Hall sensor or
  CAN shunt on the battery lead. In the 2026 endurance logs the battery voltage sits at ~13.1 V at
  8 000+ rpm after the first two minutes (13.4–13.5 V before) — for LiFePO4 that means the battery is not
  being charged while the car is driven hard. Worth checking with a clamp meter on the battery lead.
* **LiFePO4's OCV is flat** (≈1 mV per % SOC on the plateau, hysteresis ±15 mV), so voltage alone cannot
  pin SOC there and the reported ± is optimistic on the plateau. Start from a known SOC
  (`filter.initial_soc: 1.0` right off the charger, `--initial-soc 1.0`).
* **The model is only as good as its parameters**: every cell value in the configs is ASSUMED. Fit OCV
  (`identify.ocv_from_low_rate`, C/20 test) and the ECM (`identify.fit_ecm`, HPPC with
  `identify.hppc_profile`) for the team's cells first.
* **Zero the current sensor**: `fb.io.offset_from_window(data, t0, t1)` over a window with the tractive
  system off, into `sensors.current_offset` / `current_bias_std` — it is the largest single SOC-error source.
* Capacity is estimated as a state for NMC; for LiFePO4 it is carried as a "consider" (Schmidt) state —
  its uncertainty is in the covariance but it is never adjusted, because a flat OCV cannot separate it from SOC.
