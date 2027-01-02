# web/ - what the website runs, and the tools that export to it

The website lives in its own checkout, `FSAE/PLS` (its own repository, uconnformulasae/PLS, published by
GitHub Pages). It runs this lap simulation (`IC/`, `EV/`) through the bridge in this folder.

| file | what it is |
|---|---|
| `bridge/lapsim_web.py` | the JSON bridge between `fsae_vd` / `fsae_pt` / `fsae_ev` and the site (schema, run, sweep, geometry, transient, topology and the 3-D part loads, studies, import / export, logged runs: `log_import`, `log_sensitivity`, `log_optimize` for the real car). **Single source:** the site's build copies it to `PLS/assets/py/`. |
| `bridge/wing_sections.json` | wing sections cut from the CAD (`export_wings.py`) |
| `engine/server.py` | the local engine: the same bridge served by native Python at `http://127.0.0.1:8765` (FastAPI). A page opened from localhost uses it when it is running, else the browser's Python. See "The local engine" below |
| `engine/call.py` | one bridge call from the command line, for timing or a debugger |
| `tests/test_engine.py` | the engine answers with the same JSON as the bridge; jobs, stopping, split sweeps, kept answers (`python -m pytest web/tests -q`) |
| `tests/test_fidelity.py` | the preview fidelity stays inside its gate and the full run is unchanged |
| `engine/fidelity_gate.py` | the preview against its accuracy gate on 31 cars: PASS or FAIL |
| `engine/native.py` | what only native Python runs: multibody solves (CasADi / IPOPT) and CFD (Numba) for the page |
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

## The local engine

```bash
pip install fastapi uvicorn httpx               # once
python web/engine/server.py                     # the engine (a model or config change needs no restart)
python ../PLS/.github/build.py --serve          # the site at http://localhost:8000 (in another terminal)
```

Open the site from `localhost` and it uses the engine: the status line names it ("Local engine: Python ... on this
machine"). Stop the engine, or add `?engine=browser` to the address, and the page runs the Python in the browser as
the published site always does. In VS Code, open `web/pls.code-workspace` and run the task **Site + engine**, or press F5
(**Debug the engine**) to stop at breakpoints in the model during a run from the page.

What it changes:

* **No rebuild.** The engine runs this checkout as it is, so a model or config change shows on the next run. The
  browser runs `PLS/assets/py/lapsim.zip`, which is only as new as the last site build, so the two give different
  numbers until the site is rebuilt. Rebuild before publishing.
* **The same answers for the same code.** The engine returns the JSON text of the bridge call unchanged. Checked on
  2026-12-29: the bundle's code run natively and in the browser gave the same three event times to every digit.
* **Speed.** For an ordinary run the gain is small: 5.6 s natively against 7.1 s in the browser for acceleration,
  skidpad and autocross on the same code (M1). The engine is the way to CasADi / IPOPT, Numba and several cores, none
  of which a browser has; those are not wired to the page yet.

Only this machine can reach it: it listens on 127.0.0.1, answers only pages opened from localhost, and runs only the
bridge's public functions.

### Workers, jobs, sweeps on several cores, answers kept on disk (since 2026-12-29)

| file | what it is |
|---|---|
| `engine/pool.py` | the worker processes: each holds the bridge and runs one call at a time (4 on an M1; `--workers N`) |
| `engine/store.py` | answers kept on disk and the stamps that say when one may be reused |
| `engine/server.py` | the messages: `/call`, `/jobs`, `/health`, `/cache` |

* **Jobs.** The page starts each call as a job (`POST /jobs`), shows what the job says it is doing in its status line,
  and can stop it (`POST /jobs/<id>/cancel`; in the browser console: `PLS_ENGINE.stop()`, `PLS_ENGINE.jobs()`).
  Stopping ends the job's worker process at once; a new worker starts with the next call. Leaving or reloading the
  page stops its running job. The Stop button is in the Jobs drawer (below).
* **Sweeps on several cores.** `sweep`, `susp_sweep`, `studio_sweep` and `diff_sweep` run one value per worker and the
  rows are joined in order: the text is the bridge's own, checked by a test. Measured with the machine busy with
  other work: 8 masses x 3 events, 41 s on 4 workers against 97 s for the bridge on one core. The optimizer and the
  sensitivity study still run on one core.
* **Answers kept on disk** (`web/results/engine_cache/`, not versioned, 1 GB at most, oldest out first). A call asked
  before is answered at once (0.03 s) as long as nothing it could depend on has changed: its arguments, every `.py`,
  config, table and track file under `IC/`, `EV/` and `web/` (by size and time of last change) and the versions of
  Python, NumPy, SciPy and pandas. Each value of a sweep is kept on its own, so a sweep with two more values computes
  two. `"fresh": true` in the message computes again; `DELETE /cache` forgets everything; `PLS_ENGINE_CACHE=0` keeps
  nothing. Raw logs are not watched: the log functions get the log's text as an argument.
* **Model changes need no restart.** A worker started before a `.py` file last changed is replaced before its next
  call. `--reload` is only for work on the engine itself.
* The workers share grip envelopes through `web/results/engine_cache/ggv/<code stamp>/` (`LAPSIM_GGV_DIR`).

### Multibody and CFD live, the engine chip and the Jobs drawer (since 2026-12-29)

`engine/native.py` holds what only native Python runs. Each gives the page the JSON it otherwise reads from its
pre-computed files, made by the same code as those files (`export_mb.py`, `export_cfd.py`), and runs as a job.

| call | what it does | time (M1) |
|---|---|---|
| `mb_live(car, overrides, event, model)` | a minimum-lap-time solve (CasADi / IPOPT) of one event with the page's inputs. `model`: `axle`, `corner` or `mbd` (the full multibody car of the exported laps) | axle: acceleration and skidpad about a minute, autocross minutes; `mbd`: minutes, autocross hours |
| `cfd_live(state, resolution)` | one fsae_cfd run (Numba) of `base` / `heave` / `pitch` / `yaw` for the car geometry on this machine, with surface pressure and streamlines. Reads the run back when `IC/results/cfd/runs` already has it for this geometry | quick grid (0.68 M cells): 36 min measured on a busy machine, about 20 on a quiet one; 10 s when saved |
| `cfd_states()` | which states are already solved | |

On the site, with the engine running:

* **Multibody page**, first card: *Solve on the local engine* (event, model, **Solve live**). The solved event takes the
  place of the pre-computed one on every card of the page until the page is reloaded, marked "(live)". It has no
  logged-run comparison (that reads raw logs).
* **Aero page**, 3-D flow replay: **Solve live (quick grid)** under the run selector.
* **Chip** (bottom left of every page): "Local engine", idle or how many jobs are running. Click it for the **Jobs
  drawer**: every job from any page with what it is doing, how long it has run and a **Stop** button; how much the
  engine keeps on disk, *Forget kept answers*, and *Use the browser's Python*. `assets/js/runtime/enginepanel.js`.

Without the engine none of this shows: the published site is unchanged. `cfd_live` needs the CAD files
(`IC/data/cad`), which are not in the repository; its answers are not kept by the engine (the CFD keeps its own runs).

### Preview fidelity and its accuracy gate (since 2026-12-29)

`run(car, overrides, events, detail, traces, fidelity)` takes a fidelity, and its result says which one made it
(`result["fidelity"]`).

| fidelity | what it is | used by |
|---|---|---|
| `full` (default) | the car's own settings: grip envelope on 30 x 25 points, every limit found with all 40 halvings. The reference; unchanged | Run simulation, the sweeps, every stored and exported result |
| `preview` | the same grid; the limit search stops once its bracket is under 0.01 m/s^2 (`sim.limit_tol`), 14 halvings in place of 40 | lap times that follow the inputs on the site (local engine only) |

Measured on 31 cars (both car types; mass, CG, weight split, grip, track, wheelbase, gearing, tire pressure, brake
bias, motor torque and power changed by 5 to 30 %), acceleration + skidpad + autocross, envelopes built cold:

| setting | time against full | worst event time | worst points |
|---|---|---|---|
| limit search stops at 0.001 m/s^2 | 0.51 x | 0.004 % | 0.02 |
| **stops at 0.01 m/s^2 (preview)** | **0.42 x** | **0.023 %** | **0.08** |
| 30 x 15 grid, 0.01 | 0.37 x | 0.087 % | 0.28 |
| 20 x 25 grid, 0.01 | 0.30 x | 0.224 % | 0.74 |
| 12 x 9 grid, 0.02 | 0.18 x | 0.278 % | 1.01 |

**The gate** (`lapsim_web.FIDELITY_GATE`): every event time within 0.1 % of the full run and every score within 0.3
points, on every car of the sample. The 20 x 25 grid passed on the 16 cars it was first tried on and failed on the 15
hold-out cars (a car with 12 % more grip): a coarser speed grid breaks on cars it was not tuned on and buys little
more, so the preview keeps the grid. With all four events a faster envelope saves about a fifth: endurance is most of
that run and does not depend on it.

```bash
python web/engine/fidelity_gate.py                # the preview against the gate, all 31 cars: PASS or FAIL
python web/engine/fidelity_gate.py --candidates   # the table above, to choose a preview from
python -m pytest web/tests/test_fidelity.py -q    # six of the cars, on every test run
```

Run the first after changing the envelope, the lap solver or `FIDELITY`. Sweeps stay on `full`: a sweep compares
neighboring values, and 0.02 % would show as noise in its slopes.

### The multibody ladder and the screen (since 2026-12-29)

The same lap on each multibody model, quickest first. No rung uses the quasi-steady sim: a rung is compared with the
rung below it (`mb_live(..., qss=False)`; the archived quasi-steady lap is solved only when asked for).

| rung | model | what it adds | time (estimate, autocross) |
|---|---|---|---|
| 1 | `axle`, lumped axles | 15 states. A first answer; what a screen runs on | minutes |
| 2 | `corner`, four corners | each wheel its own body, hardpoint kinematics, wheel spin, combined slip | about half an hour |
| 3 | `mbd`, full multibody | split rear axle, 14 algebraic states: the lap times and points are taken from this one | hours |

| call | what it does |
|---|---|
| `mb_rungs(car, event)` | the rungs with the time each needs on this machine |
| `mb_live(car, overrides, event, model, qss)` | one rung |
| `mb_screen(car, key, values, event, overrides, model)` | one input over several values on one rung. The engine gives each value to a worker and keeps each answer, so adding a value solves only that value |

On the Multibody page: **Climb the ladder** (event, how far up) fills a table rung by rung, each with its change from
the rung below; **Screen on the lowest rung** ranks the values of one input, and **Climb the ladder with … = best**
sends the best one up without changing the page's inputs. Each model's grip scaling is fitted to the same logged
skidpad, so the rungs agree on skidpad by construction; the other events show what the extra detail is worth.
Not done: starting a rung from the solution of the rung below (the models have different states; each rung starts
from its own speed plan).

## What a run keeps (since 2026-12-29)

Most of a run is building the grip envelope (hundreds of full-car states on the speed x cornering grid), and the
envelope depends only on the car. So the model keeps each envelope it builds and hands it back for a car that holds
exactly the same numbers (`IC/fsae_vd/vehicle.py`, `fingerprint.py`); the bridge keeps the suspension, aero and brake
blocks the same way. In the browser and in the engine alike, for as long as the page or the engine stays open.

| call, CT-17 IC (M1, machine busy with other work) | nothing kept | kept |
|---|---|---|
| run, 3 events, inputs not seen before | 14.9 s | 16.6 s (no gain: the envelope has to be built) |
| the same run again | 12.2 s | 1.2 s |
| preview of the same inputs | 10.2 s | 0.2 s |
| all four events, same inputs | 30.7 s | 17.7 s (the endurance itself) |
| suspension loads, same inputs | 9.5 s | 1.0 s |

* **The answers do not change.** Eleven bridge calls (runs, previews, a sweep, both cars) gave the same JSON, number
  for number, before and after. A kept envelope is used only when the whole vehicle matches; every input of both
  cars was changed one at a time (792 inputs) and none moved the envelope without also being seen as a different car.
* **Any changed input builds a new envelope,** also one the envelope does not depend on. A run with new inputs is
  as slow as before. The preview fidelity cuts it to 0.42 x with a stopping tolerance for the limit search
  (`sim.limit_tol`, 0 for every full run; see "Preview fidelity and its accuracy gate").
* `LAPSIM_GGV_CACHE=0` turns the keeping off. `fsae_vd.vehicle.GGV_STATS` counts envelopes built and reused.
* Configs are parsed once and re-read when the file changes (`fsae_vd/yamlfile.py`); the sweeps no longer build the
  lap traces they never read (`run(..., traces=False)`).
