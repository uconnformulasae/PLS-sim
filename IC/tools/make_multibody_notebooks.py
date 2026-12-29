"""Writes the multibody notebooks, notebooks/multibody/*.ipynb (run: python tools/make_multibody_notebooks.py).

    0_multibody_panel     the panel: pick an event and a level, press Run (or All events + points); every other
                          setting, the car setup, checks, sweeps and comparisons are folded under "All settings"
    1_multibody_scripted  the same in code: one event with its checks and figures, all events with points, the
                          endurance with heat and fuel, what each setup value is worth, a sweep, the skidpad as
                          driven, a logged run replayed, the golden laps
"""
import sys
from pathlib import Path

import nbformat as nbf

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nb_common as NC  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "notebooks" / "multibody"


class NB:
    def __init__(self):
        self.cells = []

    def md(self, s):
        self.cells.append(nbf.v4.new_markdown_cell(s.strip()))

    def code(self, s):
        self.cells.append(nbf.v4.new_code_cell(s.strip()))

    def write(self, name):
        nb = nbf.v4.new_notebook()
        nb["cells"] = self.cells
        nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
        OUT.mkdir(parents=True, exist_ok=True)
        nbf.write(nb, OUT / f"{name}.ipynb")
        print("wrote", OUT / f"{name}.ipynb")


def setup(run_name, extra=""):
    return r'''
# --- 0. setup and SETTINGS: run this cell first ------------------------------------
import sys, pathlib, warnings
ROOT = pathlib.Path.cwd().resolve()
while not (ROOT / "fsae_vd").exists() and ROOT != ROOT.parent:      # find the project folder from wherever this runs
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools"))
warnings.filterwarnings("ignore")
%matplotlib inline
import numpy as np, pandas as pd, matplotlib.pyplot as plt
import fsae_susp as SU
from fsae_vd import mb_study as MB, mb_events as ME, plots_mb as PM
pd.set_option("display.width", 220, "display.max_columns", 40, "display.max_rows", 200, "display.precision", 4)

# ============================ SETTINGS: everything meant to be changed is in this cell ====================
START_FROM = "as built"     # "as built" or the name of a saved suspension design (designs/suspension/<name>)
''' + extra + NC.run_setup(run_name) + r'''
car = SU.stored_car(ROOT, TS)       # the car as its config files store it: the same car as the website.
                                    # SU.baseline_car(ROOT, TS) refits the engine to the logs on loading instead
DESIGN = None if START_FROM == "as built" else SU.SuspensionDesign.load(START_FROM)
print("saved suspension designs:", SU.list_designs() or "none yet")
'''


LIMITS = r"""
## What the multibody lap is, and how far to trust it
The optimizer drives the car model as fast as it can around the track: speed, line, steering, drive and brake all come
out of one optimization (direct collocation in distance, IPOPT). The car has to get from one state to the next: yaw, roll,
pitch, heave, tire slip build-up, wheel spin and the driveline's inertia all take time. No quasi-steady solver is involved.

| level | model | what it has | skidpad / acceleration | autocross (2 m mesh) |
|---|---|---|---|---|
| **quick** | axle, 15 states | lumped axle springs, roll stiffness and anti geometry, fixed-relaxation lateral slip, powertrain force limit | ~1 min each | ~5 min |
| **standard** | corner, 31 states | four unsprung masses, wheel spin, tire carcass slip, hardpoint kinematics (camber, bump steer, roll center, motion ratio vs travel), combined-slip MF 6.1 tires, powertrain torque limits, engine braking / regen, driveline inertia | ~1 / ~5 min | ~30 min |
| **predictive** | full multibody (`fsae_mbd`): 6-DOF body, Kane's method | the corner model's parts on a 6-DOF sprung body, the rear axle split into two halfshafts with the Drexler between them, the courses held on their center line. **The lap the event times and points are taken from** | ~1 / ~20 min | ~2.5 h |

**Grades.** Every run is checked and graded: **A** dynamically consistent, IPOPT-optimal, and the **predictive driver** (a
model-predictive driver that re-plans a 20 m look-ahead on the car's own model every 0.05 s) drives the lap back in the time
domain within 2 % and 0.3 m of the line (and the finer mesh within 0.5 % if run); **B** consistent with one warning; **C**
consistent with two or more warnings: read them; **F** not consistent: do not use the number.

**Grip.** `tires.lambda_mu` (0.6385) is the corner model's steady limit on the driven skidpad circle = the best logged run
(5.092 s). Each model has its own ratio on top (`tires.lambda_mu_model_ratio`), fitted to the same run, so all of them
reproduce that skidpad. The skidpad itself is solved as that steady limit: a free optimization pumps throttle and steer
for a time nobody drives.

**Known limits.**
* **The course files are the driven line.** The autocross and endurance files come from the site maps and the logs, so
  the predictive level holds the car on them (within 5 cm). With a free corridor the optimizer straightens a slalom more
  than the cones allow and the time can be 10-25 % low (the check says so).
* The endurance course of the track set is the mapped 2026 course; the logged endurance was driven on a different layout,
  so its time is a prediction for the map, not a replay of the logged laps.
* Rigid frame, fixed tire temperature, no gear-shift time (continuous best gear), no compliance steer, no track bumps,
  DRS closed, no wind. The endurance carries coolant, oil and fuel (IC) or charge and temperatures (EV) from lap to lap;
  tire wear and tire temperature are not in it.
* The car's parameters are compiled into the optimizer: a setup change rebuilds it (seconds for short events, about a minute
  for an autocross with the corner model).
"""

# =============================================================================================
# 0. panel
# =============================================================================================
nb = NB()
nb.md(NC.header(
    "Multibody 0: the panel",
    "**The multibody minimum-lap-time simulation with two choices and a button.** Run the two code cells, then:",
    "1 min to open. A run takes from a minute (quick skidpad) to hours (predictive autocross): the panel says how long before you press Run",
    "results/multibody_panel/<date_time>/",
    settings="`START_FROM`, `LEVEL` and the tracks in the first code cell; everything else is in the panel",
    laps="mb", more="""
1. **event**: acceleration, skidpad, autocross, endurance, brake test, or a track file.
2. **level**: *quick*, *standard* or *predictive* (table below). The lines under it say what the level is and how long the run takes on this machine.
3. **Run** solves that event in the background: the bar shows the iteration, the status line the lap time so far. **Stop** ends it cleanly. **All events + points** runs every event of the track set at this level and scores it (the endurance as the whole distance, with heat and fuel carried from lap to lap).

**Save results** (under the figures) writes the summary, the lap channels, the checks, the setup changes and every figure.

The answer is a **grade** with the checks behind it, a summary table, eight interactive figures (track map colored by speed, speed against the logged run, inputs, g-g, tires, chassis, powertrain, robustness) and a **distance** slider that marks one place on every figure and shows the car there.

Everything else is folded under **All settings** and can be left alone:

| tab | what is in it |
|---|---|
| event and model | model and driveline (set by the level; changing one switches the level to *custom*), mesh, track half width or *hold the center line*, margin to the cones, steer limits, start speed, tire temperature, iteration limit |
| car setup | springs, anti-roll bars, damping ratios, static camber, tire grip scale, mass, driver, weight distribution, CG height, yaw inertia, brake bias, whole-car ClA / CdA, engine torque scale; or a saved suspension design. A changed box turns amber; **Run** applies it |
| checks | which checks to run after the solve (replay and its driver, finer mesh, independent numpy model, logged runs) and the warm start |
| sweep | one setting over a range: lap time and grade of every value, in one plot |
| compare | any runs of this session side by side, with their speed traces |

If no panel appears, the notebook's widget support is not installed: `pip install -U ipywidgets jupyterlab_widgets plotly`, then restart Jupyter.
""") + "\n" + LIMITS)
nb.code(setup("multibody_panel", r"""
LEVEL = "standard"          # the level the panel opens on: "quick", "standard" or "predictive"
"""))
nb.code(r'''
from fsae_vd.mb_panel import MBPanel
panel = MBPanel(car, TS, design=DESIGN, level=LEVEL)
panel.show()
''')
nb.md("""
### The same runs in code
After using the panel, `panel.study` holds every run (`panel.study.history`), `panel.result` the last one and
`panel.events_result` the last *All events + points*; the commands of notebook 1 work on them.
""")
nb.code(r'''
if panel.study.history:
    display(panel.study.compare())
if panel.events_result is not None:
    display(panel.events_result.table())
# r = panel.result; r.checks; r.df          # the last run: its checks and every channel along the lap
''')
nb.write("0_multibody_panel")

# =============================================================================================
# 1. scripted
# =============================================================================================
nb = NB()
nb.md(NC.header(
    "Multibody 1: in code",
    "**Everything the panel does, and the studies built on a solved lap, as code to keep and re-run:** one event with its "
    "checks and figures, all events with points, the endurance with heat and fuel, what each setup value is worth, a "
    "sweep, the skidpad as the rules lay it out, a logged run replayed, the golden laps.",
    "15 min as set (quick level, acceleration + skidpad); the times of everything else are in the settings cell",
    "results/multibody_scripted/<date_time>/", laps="mb") + "\n" + LIMITS)
nb.code(setup("multibody_scripted", r"""
LEVEL = "quick"                       # "quick" (axle model), "standard" (corner model) or "predictive" (full multibody car,
                                      # split rear axle, courses on their center line): see the table above
EVENT = "skidpad"                     # sections 2, 3, 6, 7: "acceleration", "skidpad", "autocross", "endurance", "brake_test" or a track file
SETUP_CHANGES = {                     # the car of every section: any car-config value, "pt:" for the powertrain
    # "rear.spring_rate": "300 lbf/in",
    # "front.arb_blade_length": "3.5 in",
    # "tires.lambda_mu": 0.65,
    # "pt:engine.torque_scale": 0.95,
}
SCORE_EVENTS = ("acceleration", "skidpad")   # section 4, with points. Add "autocross" (quick ~5 min, standard ~30 min,
                                      # predictive ~2.5 h) and "endurance" (one flying lap + the lap-to-lap march: standard
                                      # ~1 h, predictive several hours; quick counts one lap x the number of laps)
RUN_SLOPES = True                     # section 6: what each setup value is worth at the solved lap of EVENT
SLOPE_PATHS = ["front.spring_rate", "rear.spring_rate", "front.arb_blade_length", "rear.arb_blade_length",
               "front.static_camber_deg", "rear.static_camber_deg", "mass.cg_height", "brakes.front_bias"]   # None = every setup value
RUN_SWEEP = True                      # section 7: EVENT solved again for each value
SWEEP_PATH, SWEEP_VALUES = "rear.spring_rate", ["200 lbf/in", "250 lbf/in", "300 lbf/in", "350 lbf/in"]
RUN_FIGURE_EIGHT = True               # section 8: the whole skidpad event driven in the time domain
RUN_LOG_REPLAY = True                 # section 9: a logged autocross run driven by the model (needs data/logs)
LOG_RUN = ("2026_MIS_AutoX_Jack_2540.xrk", 104.0, 160.0)   # log file in data/logs, start and end of the run [s logger time]
"""))
nb.md("""
## 1. The car and the settings of the level
""")
nb.code(r'''
S = MB.Study(DESIGN.to_config(car.cfg) if DESIGN else car.cfg, car.ptc, TS, ROOT)
for k, v in SETUP_CHANGES.items():
    S.set(k, v)
SETTINGS = ME.level_settings(LEVEL, EVENT,
                             mesh_check=False,           # True: solve again on a mesh twice as fine (about doubles the run)
                             independent_check=(EVENT == "skidpad"),   # numpy transient model on the same speed profile
                             compare_logs=True)          # the logged runs of the event, where data/logs has them
display(S.setup_table())
print(SETTINGS)
print(f"estimated run time of {EVENT}: {S.estimate_seconds(EVENT, SETTINGS) / 60:.1f} min")
''')
nb.md("""
## 2. Solve and check one event
""")
nb.code(r'''
with ME.quiet():                                   # solver search warnings are not shown
    r = S.run(EVENT, SETTINGS, stage=print)
print(f"\n{r.event}: {r.time:.3f} s  grade {r.grade}")
for level, text in r.checks:
    print(f"  [{level}] {text}")
display(save_table(r.summary().to_frame("value"), "summary"))
save_table(r.df, "lap_channels", index=False);
''')
nb.md("""
## 3. Figures
Interactive (hover, zoom). `S_MARK` marks one distance on each of them; the tables show the car there.
""")
nb.code(r'''
S_MARK = r.df["s"].iloc[len(r.df) // 3]
for fig in (PM.track_map(r, S_MARK), PM.speed(r, s_mark=S_MARK), PM.inputs(r, S_MARK), PM.gg(r, S_MARK),
            PM.loads(r, S_MARK), PM.attitude(r, S_MARK), PM.powertrain(r, S_MARK), PM.robustness(r, S_MARK)):
    fig.show()
    fig.write_html(OUT / f"{fig.layout.title.text.split(':')[0].replace(' ', '_')}.html", include_plotlyjs="cdn")
car_here, corners = PM.state_at(r, S_MARK)
display(car_here, corners)
''')
nb.md("""
## 4. The events, with points
`SCORE_EVENTS` solved at `LEVEL` and scored with the FSAE formulas against the best times in the car file (`events.tmin_*`).
A grade-F lap gets no points: its time is not a lap time. The endurance is the whole distance (section 5).
""")
nb.code(r'''
with ME.quiet():
    ev = ME.run_events_mb(S, events=SCORE_EVENTS, level=LEVEL, stage=print)
for n in ev.notes: print("note:", n)
ev_table = ev.table()
ev_table["logged_s"] = pd.Series({e: (x.log or {}).get("time") for e, x in ev.laps.items()})
display(save_table(ev_table.round(3), "events"))
tmin = S.configs()[0].events
display(pd.Series({e: getattr(tmin, f"tmin_{'accel' if e == 'acceleration' else e}", None) for e in ME.EVENTS},
                  name="best time used for points [s]").to_frame())
''')
nb.md("""
## 5. Endurance: heat, fuel and charge from lap to lap
One flying lap is solved. Its own multipliers say what a N m of axle torque and a kg of mass are worth in seconds at
every point of the track; the laps are then marched with the torque the engine makes at the present coolant
temperature and with the fuel left (EV: charge, cell and motor temperature). The first lap and the one after the driver
change start from rest. Runs when `"endurance"` is in `SCORE_EVENTS` and `LEVEL` is not `quick` (the axle model has
no torque limit to price, so quick counts one lap times the number of laps).
""")
nb.code(r'''
E = getattr(ev.laps.get("endurance"), "endurance", None)
if E is None:
    print('no endurance march in this run: add "endurance" to SCORE_EVENTS with LEVEL "standard" or "predictive"')
else:
    print(f"endurance {E.time:.1f} s, {'finished' if E.finished else 'DID NOT FINISH'}; a standing start costs {E.standing:.2f} s, "
          f"a kg costs {1e3 * E.mass_price:.1f} ms a lap; largest torque change {100 * E.torque_change:.1f} %")
    for n in E.notes: print("note:", n)
    display(save_table(E.laps.round(3), "endurance_laps"))
    num = [c for c in E.laps.columns if E.laps[c].dtype.kind == "f" and c != "elapsed_s"]
    fig, axs = plt.subplots(1, len(num), figsize=(3.4 * len(num), 3.0), constrained_layout=True, squeeze=False)
    for a, c in zip(axs[0], num):
        a.plot(E.laps.index, E.laps[c], "o-", color="#2a78d6", ms=3)
        a.set_title(c, fontsize=9, loc="left"); a.set_xlabel("lap", fontsize=8); a.grid(True, color="#e4e3df", lw=0.6)
    save(fig, "endurance_laps")
''')
nb.md("""
## 6. What each setup value is worth
At an optimal lap, the change of the problem's Lagrangian with a setup value is the change of the best lap time, with the
driver already re-optimized (`fsae_vd.mb_sensitivity`). That costs two rebuilds of the problem per value and no solve, and
it sees what a quasi-steady lap cannot: dampers, inertias, load transfer in time. `ms_per_step` is the lap-time change for
one step of the setup table (negative = quicker with more of it). A slope says which way to go, not where to stop:
section 7 solves again.

The first table is this notebook's lap of `EVENT` (the skidpad is solved again on both sides instead). The second is the
stored library of the **predictive** laps (`data/mb/ic_sensitivity.json`, written by `web/export_mb.py --sensitivity`),
which also prices `SETUP_CHANGES` without a solve.
""")
nb.code(r'''
from fsae_vd import mb_sensitivity as MS
if RUN_SLOPES:
    with ME.quiet():                               # solver search warnings are not shown
        slopes = MS.table(S, SETTINGS, r, EVENT, paths=SLOPE_PATHS, say=lambda t: print("slope:", t))
    slopes["ms_per_step"] = 1e3 * slopes["s_per_step"]
    display(save_table(slopes[["setting", "value", "step", "ms_per_step", "error"]]
                       .sort_values("ms_per_step", key=abs, ascending=False), "slopes"))
''')
nb.code(r'''
import json
lib_file = ROOT / "data" / "mb" / "ic_sensitivity.json"
if lib_file.exists():
    lib = json.loads(lib_file.read_text())["events"]
    print("stored predictive laps:", {e: f"{x['time']:.3f} s ({x['model']})" for e, x in lib.items()})
    tab = pd.DataFrame({f"{e} [ms/step]": {v["setting"]: 1e3 * v["slope"] * v["step"] for v in x["slopes"].values()}
                        for e, x in lib.items()})
    display(save_table(tab.round(2), "slopes_predictive_library"))
    if SETUP_CHANGES:
        si = {p: S.value(p) for p in SETUP_CHANGES}
        print("SETUP_CHANGES priced on the stored predictive laps (no solve):")
        display(pd.DataFrame({e: MS.predict(lib, e, si) for e in lib}).T)
else:
    print("no stored library (data/mb/ic_sensitivity.json)")
''')
nb.md("""
## 7. A sweep
One setting over a range, `EVENT` solved again for each value and graded. The setup is put back afterwards.
""")
nb.code(r'''
if RUN_SWEEP:
    with ME.quiet():                               # solver search warnings are not shown
        sw = S.sweep(EVENT, SWEEP_PATH, SWEEP_VALUES, SETTINGS, stage=print)
    display(save_table(sw[["grade", "lap time [s]", "replay [s]", "optimal", "IPOPT iterations"]], "sweep"))
    PM.sweep_plot(sw, SWEEP_PATH).show()
''')
nb.md("""
## 8. The skidpad as the rules lay it out
Section 2's skidpad is the steady limit of one circle. This drives the whole event in the time domain with the
predictive driver: in on the straight between the circles, two laps right, two laps left, out; the second lap of each
circle is timed. It shows whether the car has settled when the clock starts, what the change of direction costs and
whether left and right differ (`fsae_vd.skidpad8`). Driven on the corner model at the quick level (the axle model has no
wheels to steer through the change of direction).
""")
nb.code(r'''
if RUN_FIGURE_EIGHT:
    from fsae_vd import skidpad8
    with ME.quiet():                                             # the steady-state search prints solver warnings by the page
        r8 = skidpad8.run(S, ME.level_settings("standard" if LEVEL == "quick" else LEVEL, "skidpad"), say=print)
    print(f"event time {r8.time:.3f} s (right {r8.right:.3f}, left {r8.left:.3f}); steady circle {r8.steady:.3f} s; "
          f"completed: {r8.completed}; closest to the cones {r8.clearance:.2f} m {r8.error}")
    d8 = r8.df.copy()
    d8["speed"] = np.hypot(d8["u"], d8["v"])                    # states are body-axis speeds u (forward), v (sideways)
    tr8 = r8.track
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.2), constrained_layout=True)
    if tr8.x is not None:
        hx, hy = np.gradient(tr8.x, tr8.s), np.gradient(tr8.y, tr8.s)        # the line's direction; n is to its left
        ip = lambda a: np.interp(d8["s"], tr8.s, a)
        d8["x"], d8["y"] = ip(tr8.x) - d8["n"] * ip(hy), ip(tr8.y) + d8["n"] * ip(hx)
        sc = axs[0].scatter(d8["x"], d8["y"], c=3.6 * d8["speed"], s=3, cmap="viridis")
        fig.colorbar(sc, ax=axs[0], label="km/h")
    axs[0].set_aspect("equal"); axs[0].set_title("driven line", loc="left", fontsize=10)
    axs[1].plot(d8["s"], 3.6 * d8["speed"], color="#2a78d6", label="driven")
    axs[1].plot(d8["s"], 3.6 * d8["u_ref"], color="#52514e", lw=0.9, ls="--", label="plan")
    axs[1].set(xlabel="distance [m]", ylabel="km/h"); axs[1].legend(fontsize=8)
    axs[1].set_title("speed through the event", loc="left", fontsize=10); axs[1].grid(True, color="#e4e3df", lw=0.6)
    save(fig, "skidpad_figure_eight")
    save_table(d8, "skidpad_figure_eight", index=False);
''')
nb.md("""
## 9. A logged run, driven by the model
The corner model drives the logged run's own GPS line with the logged pedals (`fsae_vd.replay_log`); what it does is
compared with what the car did. Speed is then an output: the test of grip, power, drag and traction. A `time_err_pct`
below zero means the model is faster than the car. Needs the AiM logs in `data/logs` (not in git).
""")
nb.code(r'''
log_path = ROOT / "data" / "logs" / LOG_RUN[0]
if RUN_LOG_REPLAY and log_path.exists():
    from fsae_vd import replay_log as RL
    from fsae_vd.chassis_corner_sym import CornerChassisModel
    from fsae_vd.vehicle import for_model
    cfg_now, ptc_now = S.configs()
    run = RL.load_run(log_path, LOG_RUN[1], LOG_RUN[2], cfg_now, ptc_now)
    rp = RL.replay(CornerChassisModel(for_model(S.vehicle(), "corner"), driveline="halfshafts"), run, mode="pedals")
    for n in list(run.notes) + list(rp.notes): print("note:", n)
    title = f"{run.name} ({'completed' if rp.completed else 'NOT completed: ' + rp.error})"
    display(save_table(pd.Series(rp.metrics, name=title).to_frame(), "log_replay_metrics"))
    d = rp.df
    pairs = [(f"{c}_log", f"{c}_model", lab) for c, lab in (("v", "speed [m/s]"), ("ax", "ax [m/s2]"), ("ay", "ay [m/s2]"),
                                                            ("yaw_rate", "yaw rate [rad/s]"))]
    if pairs:
        fig, axs = plt.subplots(len(pairs), 1, figsize=(14, 2.4 * len(pairs)), sharex=True, constrained_layout=True, squeeze=False)
        for a_, (lg, mo, lab) in zip(axs[:, 0], pairs):
            a_.plot(d["s"], d[lg], color="#52514e", lw=1.0, label="logged")
            a_.plot(d["s"], d[mo], color="#2a78d6", lw=1.2, label="model")
            a_.set_ylabel(lab, fontsize=9); a_.grid(True, color="#e4e3df", lw=0.6)
        axs[0, 0].legend(fontsize=8, ncol=2); axs[-1, 0].set_xlabel("distance [m]")
        save(fig, "log_replay")
    save_table(d, "log_replay", index=False);
else:
    print("skipped:", "RUN_LOG_REPLAY is off" if not RUN_LOG_REPLAY else f"{log_path} is not on this machine")
''')
nb.md("""
## 10. The golden laps
Reference lap times of a fixed car (calibrated without the logs, so they can be checked anywhere) that every commit is
tested against (`tests/golden/golden_laps.json`, `python tools/golden_laps.py`). `ocp_mbd_autocross` is the predictive
autocross; the `qss_*` rows are the archived quasi-steady solver, kept to see when it moves.
""")
nb.code(r'''
from fsae_vd import golden
display(save_table(pd.DataFrame(golden.load()).T, "golden_laps"))
''')
nb.md("""
## 11. Every run of this notebook
""")
nb.code(r'''
display(save_table(S.compare(), "all_runs"))
''')
NC.finish(nb.code)
nb.write("1_multibody_scripted")

(OUT / "README.md").write_text(r"""# Multibody notebooks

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
`tools/validate_multibody.py` compares the events with the 2026 Michigan logs from the command line.
`ROADMAP.md` (this folder): what would make the multibody results more robust, and the steps to a full multibody car.

The notebooks are written by `tools/make_multibody_notebooks.py`: change that file and run it rather than editing a notebook.
""")
print("wrote", OUT / "README.md")
