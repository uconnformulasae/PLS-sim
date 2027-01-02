# Comparison notebooks

Change any part of the car in several distinct ways **at the same time** and see which is best: for example three
different A-arm layouts, four spring sets or five aero packages, side by side against the car as built, ranked.

| notebook | change | detail outputs |
|---|---|---|
| `00_all_subsystems` | every value below in one panel, to mix changes across subsystems; additivity check | all of them |
| `01_mass_cg` | Mass, CG, wheelbase and track | mass, CG, handling numbers, roll over the lap |
| `02_suspension_geometry_a_arms` | Suspension geometry: A-arms, hard points, upright | roll center, camber gain, bump steer, KPI, caster, scrub, trail, anti, motion ratio; curves over travel; drawing of the best vs as built; link loads; checks |
| `03_rods_rockers` | Pull / push rods and rockers | motion ratio and wheel rate over travel, damper travel, rod / damper forces; checks |
| `04_springs_dampers_arb` | Springs, dampers, anti-roll bars, anti geometry | wheel / ride rates, ride frequency, roll stiffness and split, roll gradient, understeer gradient |
| `05_suspension_tubes_materials` | Suspension tubes, materials, upright mass | link and unsprung masses, peak link forces, checks |
| `06_tires` | Tires | handling numbers, tire temperatures over a lap, g-g used |
| `07_aero` | Aerodynamics | ClA front / rear, CdA, downforce and drag at speed, lateral g along the lap |
| `08_engine_intake_fuel` | Engine, intake, fuel | trap and top speed, fuel, gears and shifts, what limits the car, rpm along the run |
| `09_gearing_drivetrain_diff` | Gearing, differential, driveline | as engine |
| `10_cooling_electrical` | Cooling and 12 V electrical | coolant, oil, fan, derate, fuel and battery lap by lap through endurance |
| `11_brakes` | Brakes | actual vs ideal brake balance, which axle locks first, rotor temperature over 10 stops |
| `12_frame` | Frame | load-transfer split with the frame's twist, roll authority |
| `13_steering_alignment` | Steering and alignment | handling numbers, lateral g along the lap |
| `14_events_tracks_scoring` | Events, tracks, scoring, solver | endurance lap by lap, autocross / endurance laps |

## How to use them
1. Open a notebook and run every cell (the first builds the calibrated car as built, about 10 s).
2. In the panel (section 1), each column is a variant: change boxes (they turn orange), name the column, **Add variant**
   for more, **Run comparison**. Each run takes about 4 s; an unchanged variant is not run again.
3. Read the **ranking** tab (rank 1 highlighted, green = better than as built) and **change from as built**.
   **Best by** chooses what best means.
4. Section 2 is the same comparison in code, to keep and re-run; sections 3-4 sweep one value and grid two.
5. **Save set** keeps a set of variants (`designs/compare/<name>.json`); **Load set** in any notebook brings it back.

Results of each run go to `results/compare_*/<date_time>/`.

## Keys and units
* `vd.<section>.<field>`: the car config (`configs/ct17_baseline.yaml`); `pt.<section>.<field>`: the powertrain config.
* `susp.<axle>.move.<POINT>.dz`: move a hard point (mm; x forward, y outboard, z up); `susp.<axle>.lower_arm_inboard.dz`:
  both frame pickups of an arm; `susp.<axle>.kpi` / `caster` / `camber` / `toe` / `half_track` / `rod_angle` /
  `rod_arm` / `damper_arm` / `rocker_angle` / `lower_arm_angle` / `member.<link>.od|wall|material` / `upright_mass_change`.
* `special.wings_off`, `special.added_mass.kg|x|z`, `special.frame_stiffness` (N*m/rad in code), `special.track_set`,
  `special.tir_file`.
* In the panels values are typed in the unit shown; in code, strings with units or SI numbers.
* `FC.find("camber")` lists every key that matches.

## Which values move the lap
`fsae_compare/lap_effect.csv` (made by `python tools/checks/audit_lap_effect.py`, ~40 min) records, for every value of both
configs, whether a 10 % nudge on the car as built changed any event time or score. The panels mark the ones that did not
with ⚠: dampers, brake hardware, tire temperature and carcass values, steering hardware, values the hard-point files
override (the rocker, motion ratio, roll center and anti values in the config), and cooling (until the coolant passes the
derate temperature). Re-run the audit when the model changes.

## Regenerating
`python tools/notebooks/make_compare_notebooks.py` writes these notebooks and this README. Code: `fsae_compare/`
(`catalog.py` what can be changed, `study.py` runs and comparisons, `panel.py` widgets, `details.py` per-subsystem
outputs, `plots.py`). Tests: `tests/test_compare.py`.
