# Track sets: choosing which tracks the simulations run on

Every notebook (vehicle_dynamics, powertrain, aerodynamics, tire_dynamics) has this block at the top of its
first cell:

```python
TRACK_SET = "ic_2026"      # which track set
TRACK_OVERRIDE = {}        # swap single events
EXTRA_TRACKS = []          # more tracks to lap
```

A **track set** is a YAML file in this folder that says which track file each event uses. `ic_2026.yaml` is the
CT-17 IC car at Michigan 2026, with its files in `data/tracks/ic_tracks2026/`. Change `TRACK_SET` and re-run the
notebook. The run's results go to a new folder in `results/<notebook>/<date_time>/`, and its `track_set.csv`
records which files were used.

## Run on other tracks

| You want to… | Do this |
|---|---|
| Run one event on a different file | `TRACK_OVERRIDE = {"autocross": "data/tracks/ic_tracks2026/autocross_2024.csv"}` |
| Run the full-site endurance instead | `TRACK_OVERRIDE = {"endurance": "data/tracks/ic_tracks2026/endurance_2026_full_site.csv"}` |
| Run a test day quickly | Put its track .csv files in a folder, e.g. `data/tracks/testday_2026-04-12/`, and set `TRACK_SET = "data/tracks/testday_2026-04-12"`. Each event's file is found by its name: `acceleration*`/`accel*`, `skidpad*`, `autocross*`/`autox*`, `endurance*`/`enduro*`, `brake*`. If several files match, the newest year in the name wins. |
| Build a test day's lapped course from its logs | `python tools/tracks/course_from_logs.py data/logs/<run1>.xrk data/logs/<run2>.xrk --plot` writes `data/tracks/testday_<date>/endurance_test_<date>.csv` (date from the log; `--event`, `--date`, `--width` to change). It prints the fit, the GPS holes (stretches drawn as straight chords) and, on CT-17 IC logs, the lap length from the ECU (rpm x gearing) as a check. Then `TRACK_SET = "data/tracks/testday_<date>"`. |
| Use a logged run as a track | `TRACK_OVERRIDE = {"autocross": "data/logs/<run>.xrk"}` or `EXTRA_TRACKS = ["data/logs/<run>.xrk"]`. The course is rebuilt from GPS and IMU. |
| Set up a new year or car to reuse | Copy `ic_2026.yaml` to e.g. `ic_2027.yaml` or `ev_2026.yaml`. Edit `folder` and the file names, then set `TRACK_SET = "ic_2027"`. |
| Run the scripts outside the notebooks | `fp.calibrate.build_car(root, **load_track_set("ic_2027").build_car_kwargs())`, or `load_track_set("ic_2027").apply(cfg)` before `run_events`. |

## Track-set file

```yaml
name: ic_2026
description: FSAE Michigan 2026 event tracks for the IC car
folder: data/tracks/ic_tracks2026          # relative to the project root
events:                                     # relative to `folder` (or to the project root)
  acceleration: acceleration_2026.csv
  skidpad: skidpad_fsae_rules.csv           # plotted; the skidpad itself is simulated on the rules circle
  autocross: autocross_2026.csv
  endurance: endurance_2026_backstretch.csv
  brake_test: brake_test_runup_2026.csv     # optional (tire notebook brake test)
lap_whole_folder: true                      # also lap every other .csv in `folder`
extra: []                                   # more tracks to lap, from the project root (.csv or .xrk)
images: [data/tracks/trackpdfs]             # layout images (vehicle_dynamics notebook)
notes: {autocross_2026: 2026 Michigan autocross}
```

The notebooks need an `autocross` and an `endurance` file. Every other event is optional.

## Track file format

A track is a `.csv` with columns `x_m, y_m` (the center-line in meters). It may also have `s_m`,
`curvature_1pm` and similar columns, which is what the files in `ic_tracks2026` contain. A file with a `lap`
column is split into one track per lap (the skidpad right and left). A file with an `event` column is split
into one track per event.

Optional columns, one value per row (`fsae_vd/track.py`):

| Column | Meaning |
|---|---|
| `w_left_m`, `w_right_m` | distance from the line to the left / right edge of the corridor (cones). Or `width_m` (total) or `half_width_m`. The multibody optimizer stays inside these instead of its constant half width. |
| `z_m` | elevation. Or `grade` (dz/ds; `grade_pct` for percent). |
| `bank_rad` or `bank_deg` | banking, + when the left edge is lower (banked for a left turn). |
| `grip` | surface friction multiplier (1.0 = the surface the tires were calibrated on). |

**Cone corridors of the 2026 events** (what the multibody optimizer's racing line is held in):

| Event | Corridor | From |
|---|---|---|
| acceleration | 4.9 m | FSAE rules, course at least 4.9 m between the edge cones (`mb_study.ACCEL_HALF_WIDTH`) |
| skidpad | 3.0 m lane | FSAE rules, 15.25 m inner / 21.25 m outer circles (`mb_study.SKIDPAD_HALF_WIDTH`) |
| autocross | 2.6 m (up to 4 m), per station | the logged Michigan runs (`tools/tracks/track_from_logs.py`): the driven line +- 0.5 m for the car's center, wider where the drivers' lines differed |
| endurance | 4.5 m | FSAE rules minimum track width (`w_left_m`, `w_right_m` = 2.25 m); the logged endurance GPS has too many dropouts to measure it |

`autocross_2026.csv` is the course as set out, rebuilt from the logged runs: the center line is the fastest run
(Jack, 41.5 s launch to finish), cut at the finish line (where every driver is flat out and then starts the stop -
the logs run on ~100 m past it to rest). The map-digitized line it replaces was about the right length but sat
4-6 m (up to 40 m) off the course that was driven, and had lost the slalom. Its curvature follows the gyro (yaw
rate / speed) of that run, slalom included, and the quasi-steady lap on it is 41.2 s with the logged speed trace
reproduced to ~1 m/s. The corridor: once each run's slowly wandering GPS bias is removed, the four runs agree to
0.3 m (median), so the logs show the drivers' line, not where the cones were; the car's center gets +- 0.5 m about
it (more where the lines differed), and is held to the line through the slalom (565-640 m), where the runs' 10 Hz
weaves are out of phase. The real cones were wider in places: a cone survey (`from_boundaries(left_cones,
right_cones)`) would replace this with the true corridor.

`endurance_2026_full_site.csv` is traced from the organizers' map by `tools/tracks/course_from_map.py`: scale from the map's 100 ft
grid, the drawn line (2176 m) straightened by up to 0.25 m, a third of a map pixel, to 2162 m. The file before 2026-12-27 was
2151 m: its smoothing had shaved the slaloms. The logged GPS fixes lie on the line all the way round. Where the logged gyro
works (45 % of the course) `tools/tracks/course_from_gyro.py` then moves the line by up to 2.3 m so that it curves as the cars turned:
curvature of a lap left out of the fit is off by 0.008 1/m, 0.025 on the map alone. There the line is what the cars drove, not the
middle of the cones. The other 55 % is as drawn. The correction is stored in `data/tracks/endurance26_gyro.csv`, so the
course can be rebuilt from the map without the logs. The 0.25 m was
set to the logged lap time (142-144 s), and so is the pace of the logged driver on it (`driver_guess.LOGGED_DRIVER`), so an endurance
lap time here does not test the car model. The simulated driver does not take the center line but `driver_guess.driven_line`,
which opens corners tighter than 9 m radius; the track file stays the center line.

A file with the two edges instead of a center line (`xl_m, yl_m, xr_m, yr_m`, in driving order) is also read.
The same from code:

```python
from fsae_vd.track import from_boundaries, boundaries_from_lines, load_track
tr = from_boundaries(left_cones_xy, right_cones_xy, name="testday")     # cone or edge lines -> line + widths
tr = boundaries_from_lines(load_track("autocross_2026.csv"), gps_laps, car_half_width=0.7)   # envelope of driven laps
tr = tr.with_surface(grip=0.92)                                          # numbers or one value per station
tr.to_csv("data/tracks/testday/autocross_testday.csv")
```

The multibody optimizer and its replay check use elevation, banking and grip: gravity along and across
the road, less load on the tires, scaled tire friction (the result's notes list the ranges used). The road
is treated as a plane tilted by the local grade and banking, so crests and dips are not modeled.

The quasi-steady lap simulations (`fsae_vd.solve`, `fsae_pt.solve_pt`, and so every notebook and the
multibody warm start) use them too: the tire envelope is scaled by grip and by the share of the weight
pressing the car on the road, gravity is added along and across the track, and the power limit is kept
separate (not scaled by grip). The lap's `road` record (`frame()` columns `grade, bank, grip, ax_tire,
ay_tire`) holds what the tires had to supply. The loads, roll and pitch of the quasi-steady state are
still computed with the flat-road weight. The independent numpy transient check (`multibody.Chassis`)
is still flat with grip 1.
