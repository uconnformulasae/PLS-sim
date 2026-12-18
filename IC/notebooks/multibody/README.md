# Multibody notebooks

The multibody minimum-lap-time simulation: the car model is driven as fast as possible around the track by an optimizer, so
the speed, the line, the steering and the pedals come out together, and the car's transients (yaw, roll, pitch, slip
build-up, wheel spin, driveline inertia) cost time the way they do on track.

| notebook | what |
|---|---|
| `0_multibody_panel` | boxes, sliders and buttons: event, model, mesh, corridor, car setup, checks, sweeps, comparisons, interactive figures |
| `1_multibody_scripted` | the same in code, to keep and re-run |

Code: `fsae_vd/mb_study.py` (runs, checks, grades, sweeps), `fsae_vd/mb_panel.py` (the panel), `fsae_vd/plots_mb.py`
(figures), `fsae_vd/ocp.py` (the optimizer), `fsae_vd/chassis_corner_sym.py` / `chassis_sym.py` (the car models),
`fsae_vd/powertrain_sym.py`, `fsae_vd/mf61_sym.py`, `fsae_vd/validate_mb.py` (replay, logs).
`tools/validate_multibody.py` compares the events with the 2026 Michigan logs from the command line.
`ROADMAP.md` (this folder): what would make the multibody results more robust, and the steps to a full multibody car.

The notebooks are written by `tools/make_multibody_notebooks.py`: change that file and run it rather than editing a notebook.
