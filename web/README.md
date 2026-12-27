# web/ - what the website runs, and the tools that export to it

The website lives in its own checkout, `FSAE/PLS` (its own repository, uconnformulasae/PLS, published by
GitHub Pages). It runs this lap simulation (`IC/`, `EV/`) through the bridge in this folder.

| file | what it is |
|---|---|
| `bridge/lapsim_web.py` | the JSON bridge between `fsae_vd` / `fsae_pt` / `fsae_ev` and the site (schema, run, sweep, geometry, transient, topology and the 3-D part loads, studies, import / export, logged runs: `log_import`, `log_sensitivity`, `log_optimize` for the real car). **Single source:** the site's build copies it to `PLS/assets/py/`. |
| `bridge/wing_sections.json` | wing sections cut from the CAD (`export_wings.py`) |
| `export_mb.py` | multibody laps of the IC car and the EV with grades and points (`--car ic ev`, full multibody by default; CasADi, native only) -> `PLS/assets/data/mb/<car>.json` |
| `export_cfd.py` | saved `fsae_cfd` runs for the 3-D flow replay -> `PLS/assets/data/cfd/` |
| `export_wings.py` | CAD wing sections -> `bridge/wing_sections.json` |
| `export_input_effects.py` | which inputs change the simulation -> `PLS/assets/data/input_effects.json` (the site hides the unused ones). Re-run after a model or config change; about an hour per car, `--jobs 4` to share it out |
| `drivers.json` | the team's drivers (mass, seating, personal grip / shift numbers) |

Rebuild the site after a change to the model, a config, a track or the bridge (from `FSAE/PLS`):

```bash
python .github/build.py --lapsim ../PLS-sim              # bundle (assets/py/lapsim.zip) + baseline results
python .github/build.py --lapsim ../PLS-sim --serve      # ... and serve it at http://localhost:8000
```

The baseline results are computed from the unzipped bundle, so a build that succeeds proves the bundle holds every file
the browser needs. Modules that need CasADi (`ocp.py`, `chassis_*sym.py`, ...) are left out: the browser cannot load
CasADi, so multibody optimal-control runs come pre-computed from `export_mb.py`. The exporters write to `../../PLS`
by default; set `LAPSIM_SITE=/path/to/website/checkout` if it is elsewhere.

Only code, configs, hard points, dyno and frame-tube tables, tracks and the fitted `.tir` file are bundled - no raw
TTC data, logs, CAD or results. The repository is public: the `.tir` holds TTC-fitted coefficients.
