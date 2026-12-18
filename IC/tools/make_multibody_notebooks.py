"""Writes the multibody notebooks, notebooks/multibody/*.ipynb (run: python tools/make_multibody_notebooks.py).

    0_multibody_panel     the panel: event, model, mesh, track corridor, car setup, checks, sweeps,
                          comparisons, interactive figures - boxes, sliders and buttons
    1_multibody_scripted  the same in code: one event step by step, every robustness check, a sweep,
                          validation against the logs, for runs to keep and reproduce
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


def setup(run_name):
    return r'''
# --- 0. setup: run this cell first ---------------------------------------------
import sys, pathlib, warnings
ROOT = pathlib.Path.cwd().resolve()
while not (ROOT / "fsae_vd").exists() and ROOT != ROOT.parent:      # find the project folder from wherever this runs
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools"))
warnings.filterwarnings("ignore")
%matplotlib inline
import numpy as np, pandas as pd, matplotlib.pyplot as plt
import fsae_susp as SU
from fsae_vd import mb_study as MB, plots_mb as PM
pd.set_option("display.width", 220, "display.max_columns", 40, "display.max_rows", 200, "display.precision", 4)

# ============================ WHICH CAR: change these ================================================
START_FROM = "as built"     # "as built" or the name of a saved suspension design (designs/suspension/<name>)
# ========================================================================================================
''' + NC.run_setup(run_name) + r'''
car = SU.baseline_car(ROOT, TS)                              # the car as built: engine and grip calibrated on the logs
DESIGN = None if START_FROM == "as built" else SU.SuspensionDesign.load(START_FROM)
print("saved suspension designs:", SU.list_designs() or "none yet")
'''


LIMITS = r"""
## What the multibody lap is, and how far to trust it
The optimizer drives the car model as fast as it can around the track: speed, line, steering, drive and brake all come
out of one optimization (direct collocation in distance, IPOPT). Unlike the quasi-steady lap, the car has to get from one
state to the next: yaw, roll, pitch, heave, tire slip build-up, wheel spin and the driveline's inertia all take time.

| model | states | what it has | autocross (2 m mesh) |
|---|---|---|---|
| corner | 31 | four unsprung masses, wheel spin, tire carcass slip, hardpoint kinematics (camber, bump steer, roll center, motion ratio vs travel), combined-slip tires (MF 6.1 or the simple tire), powertrain torque limits, engine braking / regen, driveline inertia | ~30 min |
| axle | 15 | lumped axle springs, roll stiffness and anti geometry, fixed-relaxation lateral slip, powertrain force limit | ~3-7 min |

**Grades.** Every run is checked and graded: **A** dynamically consistent, IPOPT-optimal, the time-domain replay of the optimal
inputs within 2 % (and the finer mesh within 0.5 % if run); **B** consistent with one warning; **C** consistent with two or more
warnings - read them; **F** not consistent - do not use the number.

**Known limits.**
* **The track is a center line and a constant half width.** On a slalom the corridor can be much wider than the cones allow,
  and the optimal line straightens it. A full-width autocross time can be 10-25 % under the quasi-steady one for that reason
  alone (the check says so). Use *hold the center line* for a like-for-like comparison with the quasi-steady lap, or a cone
  corridor where it matters.
* Rigid frame (the frame notebook's torsional stiffness is in the quasi-steady model only), fixed tire temperature, no
  gear-shift time (continuous best gear), no compliance steer, no track bumps, DRS closed, no wind.
* The car's parameters are compiled into the optimizer: a setup change rebuilds it (seconds for short events, about a minute
  for an autocross with the corner model).
"""

# =============================================================================================
# 0. panel
# =============================================================================================
nb = NB()
nb.md(r"""
# Multibody 0 — panel
**The multibody minimum-lap-time simulation with boxes, sliders and buttons.**

Run the two cells. In the panel:

| tab | what is in it |
|---|---|
| event and model | the event (or any track file), corner or axle model, mesh, track half width or *hold the center line*, margin to the cones, steer rate and angle limits, start speed, tire temperature, iteration limit - and an estimate of the run time on this machine |
| car setup | springs, anti-roll bars, damping ratios, static camber, tire grip scale, mass, driver, weight distribution, CG height, yaw inertia, brake bias, whole-car ClA / CdA, engine torque scale; or a saved suspension design from the suspension notebooks. Every box shows the present value; a changed box turns amber |
| checks | which checks to run after the solve (replay, finer mesh, independent numpy model, logged runs) and the warm start |
| sweep | one setting over a range: lap time and grade of every value, in one plot |
| compare | any runs of this session side by side, with their speed traces |

* **Run** applies the changed setup boxes and solves in the background: the bar shows the IPOPT iteration, the status line the
  lap time so far and the constraint violation. **Stop** ends the solve cleanly.
* The answer comes with a **grade** and the checks behind it, a summary table and eight interactive figures (track map with the
  optimal line colored by speed, speed against the quasi-steady lap and the logged run, inputs, g-g, tires, chassis,
  powertrain, robustness). Hover for values, drag to zoom, double-click to reset, click a legend entry to hide it.
* The **distance** slider marks one place on every figure and shows the car there: speed, steer, attitude, and each corner's
  load, forces, tire use, slip and travel.
* **Save results** writes the summary, the lap channels, the checks, the setup changes and every figure (interactive .html) to
  `results/multibody_panel/<date_time>/`.

Start with the **skidpad** or **acceleration** and the **axle** model (seconds), then the autocross. If no panel appears, the
notebook's widget support is not installed: `pip install -U ipywidgets jupyterlab_widgets plotly`, then restart Jupyter.
""" + LIMITS)
nb.code(setup("multibody_panel"))
nb.code(r'''
from fsae_vd.mb_panel import MBPanel
panel = MBPanel(car, TS, design=DESIGN)
panel.show()
''')
nb.md("""
### The same runs in code
After using the panel, `panel.study` holds every run (`panel.study.history`) and `panel.result` the last one; the commands of
notebook 1 work on them.
""")
nb.code(r'''
if panel.study.history:
    display(panel.study.compare())
# r = panel.result; r.checks; r.df          # the last run: its checks and every channel along the lap
''')
nb.write("0_multibody_panel")

# =============================================================================================
# 1. scripted
# =============================================================================================
nb = NB()
nb.md(r"""
# Multibody 1 — in code: an event, its checks, a sweep, the logs
**Everything the panel does, as code to keep and re-run.** Change the settings cell, run top to bottom. Tables and figures go
to `results/multibody_scripted/<date_time>/`.
""" + LIMITS)
nb.code(setup("multibody_scripted"))
nb.md("""
## 1. Settings
""")
nb.code(r'''
EVENT = "skidpad"                     # "acceleration", "skidpad", "autocross", "endurance", "brake_test" or a track file
SETTINGS = MB.MBSettings(
    model="axle",                     # "corner" (31 states) or "axle" (15 states, ~5x faster)
    ds=1.0,                           # m per interval (2 m for the autocross)
    half_width=1.75,                  # m, center line to the track edge
    center_line=False,                # True: no racing line (like for like with the quasi-steady lap)
    replay=True, mesh_check=True,     # robustness checks
    independent_check=True,           # numpy transient model on the speed profile (skidpad / center-line runs)
    compare_logs=True)
SETUP_CHANGES = {
    # "rear.spring_rate": "300 lbf/in",
    # "front.arb_blade_length": "3.5 in",
    # "tires.lambda_mu": 0.9,
    # "pt:engine.torque_scale": 1.02,
}
S = MB.Study(DESIGN.to_config(car.cfg) if DESIGN else car.cfg, car.ptc, TS, ROOT)
for k, v in SETUP_CHANGES.items():
    S.set(k, v)
display(S.setup_table())
print(f"estimated run time: {S.estimate_seconds(EVENT, SETTINGS) / 60:.1f} min")
''')
nb.md("""
## 2. Solve and check
""")
nb.code(r'''
r = S.run(EVENT, SETTINGS, stage=print)
print(f"\n{r.event}: {r.time:.3f} s  grade {r.grade}")
for level, text in r.checks:
    print(f"  [{level}] {text}")
display(save_table(r.summary().to_frame("value"), "summary"))
save_table(r.df, "lap_channels", index=False);
''')
nb.md("""
## 3. Figures
Interactive (hover, zoom). `s_mark` marks one distance on each of them.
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
## 4. A sweep
One setting over a range; every value is graded. The setup is put back afterwards.
""")
nb.code(r'''
SWEEP_PATH, SWEEP_VALUES = "rear.spring_rate", ["200 lbf/in", "250 lbf/in", "300 lbf/in", "350 lbf/in"]
sw = S.sweep(EVENT, SWEEP_PATH, SWEEP_VALUES, SETTINGS, stage=print)
display(save_table(sw[["grade", "lap time [s]", "quasi-steady [s]", "replay [s]", "optimal", "IPOPT iterations"]], "sweep"))
PM.sweep_plot(sw, SWEEP_PATH).show()
''')
nb.md("""
## 5. Every run of this notebook
""")
nb.code(r'''
display(save_table(S.compare(), "all_runs"))
''')
NC.finish(nb.code)
nb.write("1_multibody_scripted")

(OUT / "README.md").write_text(r"""# Multibody notebooks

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
""")
print("wrote", OUT / "README.md")
