# Multibody notebooks

The multibody minimum-lap-time simulation: the car model is driven as fast as possible around the track by an optimizer, so
the speed, the line, the steering and the pedals come out together, and the car's transients (yaw, roll, pitch, slip
build-up, wheel spin, driveline inertia) cost time the way they do on track. The predictive driver then drives that lap
back in the time domain, and the run is graded A to F.

| notebook | what |
|---|---|
| `0_multibody_panel` | pick an event and a level (quick / standard / predictive), press Run or *All events + points*; every other setting, the car setup, checks, sweeps and comparisons are folded under *All settings* |
| `1_multibody_scripted` | the same in code, plus what is built on a solved lap: points, the endurance with heat and fuel, setup slopes, a sweep, the figure-eight skidpad, a logged run replayed, the golden laps |

Code: `fsae_vd/mb_study.py` (runs, checks, grades, sweeps), `fsae_vd/mb_panel.py` (the panel), `fsae_vd/plots_mb.py`
(figures), `fsae_vd/ocp.py` (the optimizer), `fsae_vd/chassis_corner_sym.py` / `chassis_sym.py` (the car models),
`fsae_vd/powertrain_sym.py`, `fsae_vd/mf61_sym.py`, `fsae_vd/validate_mb.py` and `fsae_vd/predictive_driver.py` (replay),
`fsae_vd/mb_events.py` (levels, events, points), `fsae_vd/mb_endurance.py`, `fsae_vd/mb_sensitivity.py`,
`fsae_vd/skidpad8.py`, `fsae_vd/replay_log.py` (logged runs), `fsae_vd/golden.py`; the full-car multibody core is `fsae_mbd/`.
`tools/checks/validate_multibody.py` compares the events with the 2026 Michigan logs from the command line.
`ROADMAP.md` (this folder): what would make the multibody results more robust, and the steps to a full multibody car.

The notebooks are written by `tools/notebooks/make_multibody_notebooks.py`: change that file and run it rather than editing a notebook.
