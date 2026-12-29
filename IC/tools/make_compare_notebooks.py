"""Writes the comparison notebooks, notebooks/compare/*.ipynb (run: python tools/make_compare_notebooks.py).

One notebook per subsystem of the car. Each one has:
  1. a panel (ipywidgets): one row per value of the subsystem, one column per variant -> Run comparison -> ranked
     table, changes from the car as built, laps, g-g, the subsystem's own tables and figures
  2. the same comparison in code (several distinct variants side by side, kept and re-runnable)
  3. a sweep of one value, and (where it helps) a grid of two
  4. every value of the subsystem with its as-built value and whether it moves the lap
Plus 00_all_subsystems: every subsystem's values in one panel, to mix changes across subsystems.

Code: fsae_compare/ (catalog = what can be changed, study = runs and comparisons, panel = the widgets,
details = per-subsystem outputs, plots). Change this file and re-run it rather than editing a notebook's fixed cells.
"""
import sys
from pathlib import Path

import nbformat as nbf

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nb_common as NC  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "notebooks" / "compare"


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
from IPython.display import display
import fsae_compare as FC
pd.set_option("display.width", 220, "display.max_columns", 40, "display.max_rows", 200, "display.precision", 4)
''' + NC.run_setup(run_name) + r'''
study = FC.Study.baseline(ROOT, TS)          # the car as built: engine and grip calibrated once, held for every variant (~10 s)
print("car as built:", study.car.cfg.name, "| events:", ", ".join(study.events))
'''


HOW = """
**How to compare.** Each column of the panel is one variant of the car. Every box starts at the car-as-built value; change a
box and it turns orange, and only that value changes in that variant. Give each variant a name in the top row,
**Add variant** copies the last column (so three different versions of the same part are quick to type), then
**Run comparison**. The car as built and every variant run through acceleration, skidpad, autocross and endurance
(about 4 s each; a variant you did not change is not run again), and the tabs show:

* **ranking**: every run's times and points, its change from the car as built (green = better), rank 1 highlighted,
  and which run wins each event
* **change from as built**: time change per event and points change per variant (best starred), stacked points
* **laps**: speed along the lap, and where on the lap each variant gains or loses time
* **g-g**: the accelerations each variant used
* **subsystem detail**: this subsystem's own tables and figures
* **what changed / checks**: the changes as entered, warnings (e.g. a linkage that does not close), every number

**Best by** picks what "best" means (total dynamic points by default, or one event's time). **Add a value** puts any
other value of the car in as a row. ⚠ marks a value that did not move any event time on the car as built
(`fsae_compare/lap_effect.csv`, made by `tools/audit_lap_effect.py`); its effect, if any, is in the detail tab.
**Save set / Load set** keep a set of variants (designs/compare/), **Save results** writes the tables and figures to
this run's results folder.
"""

MODEL_NOTE = """
**Read the numbers with the model in mind.** The lap is quasi-steady (no damper rates, yaw inertia or transients;
the multibody notebooks have those). Tire grip (`tires.lambda_mu`) and the engine are calibrated once on the car as
built and held, so a difference between runs is the change's doing. Endurance points are capped at the event maximum
when the simulated time beats the Tmin entered in the car config, so on the CT17 an endurance gain shows in the
endurance time, not its points. Efficiency scores 0 with the present scoring constants.
"""


def common_tail(nb, sub, run_name, sweep=None, grid=None, n=3):
    if sweep:
        key, vals, extra = sweep
        nb.md(f"""
## {n}. One value over a range
`study.sweep(key, values)` runs one variant per value (everything else as built). The star marks the best value, the
dashed line is the car as built. Change `KEY` / `VALUES` to sweep anything else (`FC.find("...")` lists the keys).
{extra}
""")
        nb.code(f'''
KEY = "{key}"
VALUES = {vals}
sw = study.sweep(KEY, VALUES)
display(save_table(sw.sweep_table()[[c for c in ("acceleration [s]", "skidpad [s]", "autocross [s]", "endurance lap [s]",
                                                  "dynamic events total [pts]") if c in sw.sweep_table()]], "sweep"))
save(sw.plot_sweep(), "sweep");
''')
        n += 1
    if grid:
        ka, va, kb, vb, metric = grid
        nb.md(f"""
## {n}. Two values together
Every combination of two values, as a heat map of `{metric}` (best cell boxed). Interactions show up here: the best
value of one can depend on the other.
""")
        nb.code(f'''
gr = study.grid("{ka}", {va}, "{kb}", {vb})
display(save_table(gr.grid_table("{metric}"), "grid"))
save(gr.plot_grid("{metric}"), "grid");
''')
        n += 1
    nb.md(f"""
## {n}. Every value of this subsystem
What the panel shows: the value as built, the unit you type it in, the config key, and whether it moves the
quasi-steady lap. In code, `FC.find("camber")` searches every value of the car, `study.value(key)` reads one.
""")
    nb.code(f'''
params = FC.subsystem("{sub}") if "{sub}" != "all" else [p for s in FC.SUBSYSTEMS for p in FC.subsystem(s)]
tab = FC.catalog.table(params)
tab.insert(0, "as built", [panel.base.get(k) for k in tab.index])
tab["moves the lap"] = ["no" if "NO LAP EFFECT" in n else "yes" for n in tab["note"]]
display(save_table(tab, "values"))
''')
    n += 1
    nb.md(f"""
## {n}. Keep the panel's comparison
After **Run comparison** in the panel, `panel.comparison` is that result and `panel.variants()` the variants as code
(paste them into section 2 to keep them). This cell saves the panel's last comparison with this run's results.
""")
    nb.code('''
if panel.comparison is not None:
    print("panel variants:", panel.variants())
    panel.comparison.save(RUN, "panel")
else:
    print("the panel has not been run yet")
''')
    NC.finish(nb.code)


SPECS = [
    # name, subsystem, title, intro, variants code, sweep, grid
    ("01_mass_cg", "mass_cg", "Mass, CG, wheelbase and track",
     """Car and driver mass, weight split, CG height, unsprung mass, wheelbase, track, and adding or taking off a part
anywhere on the car (its mass, position and height move the total mass, CG and weight split). Inertias only matter in
the multibody (transient) lap.""",
     '''
VARIANTS = [
    FC.Variant("5 kg lighter",              {"vd.mass.mass_no_driver": "206.4 kg"}),
    FC.Variant("CG 10 mm lower",            {"vd.mass.cg_height": 0.2794 - 0.010}),
    FC.Variant("50 % front weight",         {"vd.mass.front_weight_fraction": 0.50}),
    FC.Variant("2 kg battery at the front, low", {"special.added_mass.kg": 2.0, "special.added_mass.x": "10 in",
                                                  "special.added_mass.z": "6 in"}),
    FC.Variant("wheelbase +2 in",           {"vd.geometry.wheelbase": "63 in"}),
]''',
     ("vd.mass.cg_height", '["9.5 in", "10 in", "10.5 in", "11 in", "11.5 in"]', ""),
     ("vd.mass.mass_no_driver", '["201.4 kg", "206.4 kg", "211.4 kg"]', "vd.mass.cg_height", '["10 in", "11 in"]',
      "dynamic events total [pts]")),
    ("02_suspension_geometry_a_arms", "suspension_geometry", "Suspension geometry: A-arms, hard points, upright",
     """Change the A-arms and the upright in several distinct ways and see which is best: move any hard point (frame
pickups, ball joints, tie rod, rod, rocker, bar) by dx / dy / dz in mm, raise or widen a whole arm's frame pickups, open
or close an arm's included angle, set kingpin inclination, caster, camber, toe and half track. Roll center, camber gain,
bump steer, anti-dive / squat and the motion ratio are re-solved from the linkage for every variant.

Axes: **x forward** from the front axle, **y outboard** (left corner; the right is its mirror), **z up**. Numbers in mm.""",
     '''
VARIANTS = [
    FC.Variant("front LCA pickups down 10 mm",   {"susp.front.lower_arm_inboard.dz": -10}),
    FC.Variant("front UCA pickups up 10 mm",     {"susp.front.upper_arm_inboard.dz": 10}),
    FC.Variant("front upper ball joint up 5 mm", {"susp.front.move.UPRI_UppPnt.dz": 5}),
    FC.Variant("front LCA down + UBJ up",        {"susp.front.lower_arm_inboard.dz": -10, "susp.front.move.UPRI_UppPnt.dz": 5}),
    FC.Variant("rear LCA pickups down 10 mm",    {"susp.rear.lower_arm_inboard.dz": -10}),
    FC.Variant("front KPI 12 deg, caster 6 deg", {"susp.front.kpi": 12, "susp.front.caster": 6}),
]''',
     ("susp.front.lower_arm_inboard.dz", "[-15, -10, -5, 0, 5, 10]",
      "Here: both front lower-arm frame pickups moved up / down together, which moves the front roll center."),
     ("susp.front.lower_arm_inboard.dz", "[-10, -5, 0, 5]", "susp.front.upper_arm_inboard.dz", "[-5, 0, 5, 10]",
      "dynamic events total [pts]")),
    ("03_rods_rockers", "rods_rockers", "Pull / push rods and rockers",
     """Pull or push rod, rod angle, rocker arm lengths and the angle between them, and where the whole rocker sits. The
motion ratio, wheel rate, roll stiffness and damper travel follow from the linkage. (The rocker values in the car config
are overridden by the hard-point files; change the rocker here.)""",
     '''
VARIANTS = [
    FC.Variant("front rod arm 40 mm",        {"susp.front.rod_arm": 40}),
    FC.Variant("front rod arm 50 mm",        {"susp.front.rod_arm": 50}),
    FC.Variant("front damper arm 90 mm",     {"susp.front.damper_arm": 90}),
    FC.Variant("front rod angle 60 deg",     {"susp.front.rod_angle": 60}),
    FC.Variant("rear rod arm 40 mm",         {"susp.rear.rod_arm": 40}),
]''',
     ("susp.front.rod_arm", "[38, 42, 45.23, 48, 52]", "The front rocker's rod-side arm (as built 45.2 mm)."),
     None),
    ("04_springs_dampers_arb", "springs_dampers_arb", "Springs, dampers, anti-roll bars, anti geometry",
     """Spring rates, preload, ride height, damping ratios, damper stroke, anti-roll bar blade / tube / torsion length, and
the anti geometry. Springs and bars move the roll stiffness split and so the balance; dampers do not change the
quasi-steady lap (they are in the multibody notebooks).""",
     '''
VARIANTS = [
    FC.Variant("front 300 lbf/in",           {"vd.front.spring_rate": "300 lbf/in"}),
    FC.Variant("front 400 lbf/in",           {"vd.front.spring_rate": "400 lbf/in"}),
    FC.Variant("rear 300 lbf/in",            {"vd.rear.spring_rate": "300 lbf/in"}),
    FC.Variant("front bar short blade",      {"vd.front.arb_blade_length": "2.42 in"}),
    FC.Variant("rear bar short blade",       {"vd.rear.arb_blade_length": "2.42 in"}),
    FC.Variant("front 300 + rear 300",       {"vd.front.spring_rate": "300 lbf/in", "vd.rear.spring_rate": "300 lbf/in"}),
]''',
     ("vd.front.spring_rate", '["200 lbf/in", "250 lbf/in", "300 lbf/in", "350 lbf/in", "400 lbf/in"]', ""),
     ("vd.front.spring_rate", '["250 lbf/in", "300 lbf/in", "350 lbf/in", "400 lbf/in"]', "vd.rear.spring_rate",
      '["200 lbf/in", "250 lbf/in", "300 lbf/in"]', "dynamic events total [pts]")),
    ("05_suspension_tubes_materials", "members", "Suspension tubes, materials, upright mass",
     """Outside diameter, wall and material of every link (lower and upper A-arm, tie rod, pull / push rod), and the wheel
assembly's mass. A tube changes the car's mass, unsprung mass and CG (half of each link moves with the wheel) and its
safety factors, not the wheel's motion (links are rigid here). The A-arm and tie-rod sizes are ASSUMED placeholders:
enter the car's own first.""",
     '''
VARIANTS = [
    FC.Variant("A-arms 0.035 in wall",       {"susp.front.member.lower_arm.wall": 0.889, "susp.front.member.upper_arm.wall": 0.889,
                                              "susp.rear.member.lower_arm.wall": 0.889, "susp.rear.member.upper_arm.wall": 0.889}),
    FC.Variant("A-arms 0.049 in wall",       {"susp.front.member.lower_arm.wall": 1.245, "susp.front.member.upper_arm.wall": 1.245,
                                              "susp.rear.member.lower_arm.wall": 1.245, "susp.rear.member.upper_arm.wall": 1.245}),
    FC.Variant("A-arms 7075 aluminum",      {f"susp.{a}.member.{m}.material": "7075-T6 aluminum" for a in ("front", "rear")
                                              for m in ("lower_arm", "upper_arm")}),
    FC.Variant("uprights 0.3 kg lighter",    {"susp.front.upright_mass_change": -0.3, "susp.rear.upright_mass_change": -0.3}),
]''',
     ("susp.front.upright_mass_change", "[-0.6, -0.3, 0.0, 0.3]", "Wheel-assembly mass change per front corner [kg]."),
     None),
    ("06_tires", "tires", "Tires",
     """Grip level, tire model (.tir file or the simple model), size, pressures, rolling resistance, and the tire
dynamics / temperature model. Grip is calibrated on the car as built (skidpad); change `lambda_mu` to ask what a grippier
or less grippy tire is worth. The detail tab runs the tire temperature model over one autocross lap per variant; that
model does not feed back into the lap time.""",
     '''
G = study.value("vd.tires.lambda_mu")           # the calibrated grip scale
VARIANTS = [
    FC.Variant("grip -5 %",                  {"vd.tires.lambda_mu": 0.95 * G}),
    FC.Variant("grip +5 %",                  {"vd.tires.lambda_mu": 1.05 * G}),
    FC.Variant("pressures 12 / 12 psi",      {"vd.tires.pressure_front": "12 psi", "vd.tires.pressure_rear": "12 psi"}),
    FC.Variant("Crr 0.015",                  {"vd.tires.rolling_resistance": 0.015}),
]''',
     ("vd.tires.lambda_mu", "[round(G * k, 4) for k in (0.9, 0.95, 1.0, 1.05, 1.1)]", ""),
     None),
    ("07_aero", "aero", "Aerodynamics",
     """Whole-car ClA and CdA, the aero balance, every wing's CFD split, position, height, span, pitch and yaw
sensitivity, ground clearance and mass, air density, wings off and the DRS what-if.""",
     '''
CLA, CDA = study.value("vd.aero.calib_ClA"), study.value("vd.aero.calib_CdA")
VARIANTS = [
    FC.Variant("ClA +10 %",                  {"vd.aero.calib_ClA": 1.1 * CLA}),
    FC.Variant("CdA -10 %",                  {"vd.aero.calib_CdA": 0.9 * CDA}),
    FC.Variant("ClA +10 %, CdA +10 %",       {"vd.aero.calib_ClA": 1.1 * CLA, "vd.aero.calib_CdA": 1.1 * CDA}),
    FC.Variant("balance 48 % front",         {"vd.aero.calib_front_axle_share": 0.48}),
    FC.Variant("wings off",                  {"special.wings_off": True}),
    FC.Variant("DRS",                        {"vd.aero.drs.enabled": True}),
]''',
     ("vd.aero.calib_front_axle_share", "[0.44, 0.48, 0.52, 0.534, 0.56]", "Share of the aero load on the front axle."),
     ("vd.aero.calib_ClA", "[round(CLA * k, 3) for k in (0.8, 1.0, 1.2)]", "vd.aero.calib_CdA",
      "[round(CDA * k, 3) for k in (0.8, 1.0, 1.2)]", "dynamic events total [pts]")),
    ("08_engine_intake_fuel", "engine", "Engine, intake, fuel",
     """Torque scale (tune), rev limit, launch rpm, VE table, combustion and friction, restrictor, intake runner and
exhaust primary lengths, fuel type and ambient conditions. Endurance fuel use and efficiency come with every run.""",
     '''
VARIANTS = [
    FC.Variant("endurance tune (0.973)",     {"pt.engine.torque_scale": 0.973}),
    FC.Variant("rev limit 12 500",           {"pt.engine.rev_limit": 12500}),
    FC.Variant("19 mm restrictor (E85 rule)", {"pt.intake.restrictor_diameter": "19 mm"}),
    FC.Variant("E85, 19 mm",                 {"pt.fuel.type": "e85", "pt.intake.restrictor_diameter": "19 mm"}),
    FC.Variant("runner +1 in",               {"pt.engine.intake_runner_length": "5.11 in"}),
]''',
     ("pt.engine.torque_scale", "[0.94, 0.97, 1.0, 1.03]", ""),
     None),
    ("09_gearing_drivetrain_diff", "drivetrain", "Gearing, differential, driveline",
     """Sprockets, primary and gear ratios, shift rpm, lowest running gear, shift time, the differential (Drexler preload
and ramps, or open / spool / ideal), driveline losses and inertias.""",
     '''
VARIANTS = [
    FC.Variant("11/30",                      {"pt.final_drive.rear_sprocket": 30}),
    FC.Variant("11/31",                      {"pt.final_drive.rear_sprocket": 31}),
    FC.Variant("12/32",                      {"pt.final_drive.front_sprocket": 12}),
    FC.Variant("diff preload 20 N*m",        {"pt.differential.preload": 20}),
    FC.Variant("spool",                      {"pt.differential.type": "spool"}),
    FC.Variant("open diff",                  {"pt.differential.type": "open"}),
    FC.Variant("shift at 12 000 rpm",        {"pt.gearbox.shift_rpm": 12000}),
]''',
     ("pt.differential.preload", "[5, 20, 43, 60]", "Drexler preload [N*m]."),
     ("pt.final_drive.front_sprocket", "[10, 11, 12]", "pt.final_drive.rear_sprocket", "[30, 31, 32, 33]", "dynamic events total [pts]")),
    ("10_cooling_electrical", "cooling_electrical", "Cooling and 12 V electrical",
     """Radiator, ducting, fan, thermostat, pump, the engine's heat to coolant and oil, the derate temperature, and the 12 V
system. On the car as built the coolant stays just below the 105 degC derate temperature, so cooling changes only move
the lap when they push it over (a hot day, a smaller radiator): the variants below include such a case. The detail tab
shows coolant, oil, fan, derate, fuel and battery lap by lap through endurance.""",
     '''
VARIANTS = [
    FC.Variant("35 degC day",                {"pt.ambient.temperature": 35, "vd.aero.ambient_temperature_C": 35}),
    FC.Variant("radiator UA -30 %",          {"pt.cooling.ua_ref": 630}),
    FC.Variant("35 degC + UA -30 %",         {"pt.ambient.temperature": 35, "vd.aero.ambient_temperature_C": 35, "pt.cooling.ua_ref": 630}),
    FC.Variant("fan on at 92 degC",          {"pt.cooling.fan_on_temp": 92, "pt.cooling.fan_off_temp": 88}),
    FC.Variant("bigger duct",                {"pt.cooling.duct_ratio": 0.4}),
]''',
     ("pt.cooling.ua_ref", "[500, 650, 800, 900, 1100]", "Radiator UA at the reference air flow [W/K]."),
     None),
    ("11_brakes", "brakes", "Brakes",
     """Brake bias, a deceleration cap, line-pressure split, calipers, pads, rotors, the pedal box. The quasi-steady lap is
tire-limited in braking, so it reacts to the bias and a cap; the hardware shows in the detail tab (actual vs ideal brake
balance and which axle locks first, rotor temperature over ten hard stops).""",
     '''
VARIANTS = [
    FC.Variant("bias 55 % front",            {"vd.brakes.front_bias": 0.55}),
    FC.Variant("bias 65 % front",            {"vd.brakes.front_bias": 0.65}),
    FC.Variant("cap 1.4 g",                  {"vd.brakes.max_decel": "1.4 g"}),
    FC.Variant("heavier front rotor",        {"vd.brakes.rotor_mass_front": 0.8}),
]''',
     ("vd.brakes.front_bias", "[0.50, 0.55, 0.60, 0.65, 0.70]", ""),
     None),
    ("12_frame", "frame", "Frame",
     """The frame's torsional stiffness (a soft frame pulls the lateral load-transfer split towards the weight split, so
springs and bars do less than intended) and its mass and CG. The frame notebook builds the stiffness and mass from the
frame CAD; put its numbers here to compare frames.""",
     '''
PER_DEG = 180 / np.pi                         # frame stiffness in code is N*m/rad; the panel takes N*m/deg
VARIANTS = [
    FC.Variant("1000 N*m/deg",               {"special.frame_stiffness": 1000 * PER_DEG}),
    FC.Variant("2000 N*m/deg",               {"special.frame_stiffness": 2000 * PER_DEG}),
    FC.Variant("4000 N*m/deg",               {"special.frame_stiffness": 4000 * PER_DEG}),
    FC.Variant("frame +3 kg, at CG height",  {"special.added_mass.kg": 3.0}),
    FC.Variant("2000 N*m/deg and +3 kg",     {"special.frame_stiffness": 2000 * PER_DEG, "special.added_mass.kg": 3.0}),
]''',
     ("special.frame_stiffness", "[k * 180 / np.pi for k in (500, 1000, 2000, 4000, 8000)]",
      "Frame stiffness in N*m/rad (500 ... 8000 N*m/deg)."),
     None),
    ("13_steering_alignment", "steering_alignment", "Steering and alignment",
     """Ackermann, steering ratio and hardware (steering effort only), static camber and toe, and the trackside
adjustments (camber shims, tie-rod and pull-rod lengths).""",
     '''
VARIANTS = [
    FC.Variant("Ackermann 0 %",              {"vd.steering.ackermann_fraction": 0.0}),
    FC.Variant("Ackermann 100 %",            {"vd.steering.ackermann_fraction": 1.0}),
    FC.Variant("front camber -2 deg",        {"vd.front.static_camber_deg": -2.0}),
    FC.Variant("rear camber -2 deg",         {"vd.rear.static_camber_deg": -2.0}),
    FC.Variant("front toe-out 0.25 deg",     {"vd.front.static_toe_deg": -0.25}),
]''',
     ("vd.front.static_camber_deg", "[-2.5, -2.0, -1.5, -1.25, -1.0, -0.5]", ""),
     ("vd.front.static_camber_deg", "[-2.0, -1.5, -1.0]", "vd.rear.static_camber_deg", "[-2.0, -1.5, -1.0]",
      "dynamic events total [pts]")),
    ("14_events_tracks_scoring", "events_scoring", "Events, tracks, scoring, solver",
     """Which track set the events run on, event lengths and the endurance distance, the scoring Tmin values, and the
solver's resolution (to check the results do not depend on it). Track sets live in configs/tracks/.""",
     '''
VARIANTS = [
    FC.Variant("endurance Tmin 1250 s",      {"vd.events.tmin_endurance": 1250.0}),
    FC.Variant("autocross Tmin 45 s",        {"vd.events.tmin_autocross": 45.0}),
    FC.Variant("finer distance step 0.25 m", {"vd.sim.ds": 0.25}),
    FC.Variant("finer GGV 40 x 35",          {"vd.sim.n_v": 40, "vd.sim.n_ay": 35}),
]''',
     ("vd.sim.ds", "[0.25, 0.5, 1.0]", "Solver distance step: the times should hardly change."),
     None),
]


def subsystem_notebook(spec):
    name, sub, title, intro, variants, sweep, grid = spec
    run_name = f"compare_{name.split('_', 1)[1]}"
    nb = NB()
    nb.md(f"""
# Compare: {title}
{intro}

{NC.usage("3 min to open and run the examples; each new variant about 4 s", f"results/{run_name}/<date_time>/", settings="the boxes of the panel, or the variant list of section 2", laps="qss-only")}

Every variant starts from the car as built and is run through the four dynamic events; the comparison ranks them.
{MODEL_NOTE}
""")
    nb.code(setup(run_name))
    NC.tracks_section(nb.md, nb.code, title="0. Tracks of this run")
    nb.md("## 1. The panel: one column per variant\n" + HOW)
    nb.code(f'''
panel = FC.ComparePanel(study, "{sub}", n_variants=3, run=RUN)
panel.show()
''')
    nb.md("""
## 2. The same in code: several distinct variants side by side
Each `FC.Variant` is a name and the values it changes (keys: section 6, or `FC.find("...")`). Values take units as
strings ("300 lbf/in") or SI numbers; suspension (`susp.*`) values are mm, degrees and kg. Edit the list and re-run.
`panel.set_variants(VARIANTS)` puts them into the panel above too.
""")
    nb.code(variants.strip() + '''

cmp = study.compare(VARIANTS)
print(cmp, "| best by dynamic points:", cmp.best())
display(save_table(cmp.summary(), "summary"))
display(save_table(cmp.best_per_event(), "best_per_event"))
''')
    nb.code('''
save(cmp.plot_deltas(), "deltas")
save(cmp.plot_points(), "points")
save(cmp.plot_laps("autocross", channels=("speed", "time gained")), "autocross_laps");
''')
    nb.md("### This subsystem's own tables and figures")
    nb.code(f'''
import matplotlib.figure as mf
for i, (title, x) in enumerate(FC.detail(cmp, "{sub}")):
    print("\\n" + title)
    if isinstance(x, mf.Figure):
        save(x, f"detail_{{i}}"); display(x); plt.close(x)
    else:
        display(save_table(x, f"detail_{{i}}"))
ck = cmp.checks()
if len(ck): display(ck)
''')
    common_tail(nb, sub, run_name, sweep, grid, n=3)
    nb.write(name)


def all_notebook():
    nb = NB()
    nb.md(f"""
# Compare: the whole car (every subsystem in one panel)
Every value of every subsystem in one panel, grouped by subsystem, so a variant can mix changes across the car (e.g. a
new aero package with a new spring set and gearing). The subsystem notebooks (01-14) have the same panel limited to one
subsystem, plus that subsystem's own detail tables, sweeps and grids.

{NC.usage("6 min to open and run the examples; each new variant about 4 s", "results/compare_all_subsystems/<date_time>/", settings="the boxes of the panel, or the variant list of section 2", laps="qss-only")}
{MODEL_NOTE}
""")
    nb.code(setup("compare_all_subsystems"))
    nb.md("## 1. The panel\n" + HOW + """
Here the rows are every subsystem's values (one fold-out group per subsystem part). **Subsystem detail** shows the
details of every subsystem.""")
    nb.code('''
params = []
for s, (title, _) in FC.SUBSYSTEMS.items():
    for p in FC.subsystem(s):
        if p.key not in {q.key for q in params}:
            p.group = f"{title}: {p.group}"
            params.append(p)
panel = FC.ComparePanel(study, "all", n_variants=3, params=params, run=RUN, title="The whole car")
print(len(params), "values")
panel.show()
''')
    nb.md("""
## 2. Mix and match in code
Combine the best of several subsystem studies: `study.combine(a, b, ...)` makes one variant with all their changes.
""")
    nb.code('''
CLA = study.value("vd.aero.calib_ClA")
aero = FC.Variant("aero +10 % ClA", {"vd.aero.calib_ClA": 1.1 * CLA})
springs = FC.Variant("front 300 lbf/in", {"vd.front.spring_rate": "300 lbf/in"})
geom = FC.Variant("front LCA pickups down 10 mm", {"susp.front.lower_arm_inboard.dz": -10})
gearing = FC.Variant("11/31", {"pt.final_drive.rear_sprocket": 31})
VARIANTS = [aero, springs, geom, gearing, study.combine(aero, springs, geom, gearing, name="all four")]
cmp = study.compare(VARIANTS)
display(save_table(cmp.summary(), "summary"))
save(cmp.plot_deltas(), "deltas");
''')
    nb.md("""
Are the gains additive? The sum of the single changes against the combination: a large difference means the changes
interact (for example a geometry change that only pays with the stiffer springs).
""")
    nb.code('''
d = cmp.delta()
row = "dynamic events total [pts]"
singles = d.loc[row, [v.name for v in VARIANTS[:-1]]]
display(pd.DataFrame({"points change": list(singles) + [singles.sum(), d.loc[row, "all four"]]},
                     index=list(singles.index) + ["sum of the singles", "all four together"]))
''')
    common_tail(nb, "all", "compare_all_subsystems", None, None, n=3)
    nb.write("00_all_subsystems")


README = """# Comparison notebooks

Change any part of the car in several distinct ways **at the same time** and see which is best: for example three
different A-arm layouts, four spring sets or five aero packages, side by side against the car as built, ranked.

| notebook | change | detail outputs |
|---|---|---|
| `00_all_subsystems` | every value below in one panel, to mix changes across subsystems; additivity check | all of them |
""" + "".join(f"| `{s[0]}` | {s[2]} | " + {
    "mass_cg": "mass, CG, handling numbers, roll over the lap",
    "suspension_geometry": "roll center, camber gain, bump steer, KPI, caster, scrub, trail, anti, motion ratio; curves over travel; drawing of the best vs as built; link loads; checks",
    "rods_rockers": "motion ratio and wheel rate over travel, damper travel, rod / damper forces; checks",
    "springs_dampers_arb": "wheel / ride rates, ride frequency, roll stiffness and split, roll gradient, understeer gradient",
    "members": "link and unsprung masses, peak link forces, checks",
    "tires": "handling numbers, tire temperatures over a lap, g-g used",
    "aero": "ClA front / rear, CdA, downforce and drag at speed, lateral g along the lap",
    "engine": "trap and top speed, fuel, gears and shifts, what limits the car, rpm along the run",
    "drivetrain": "as engine",
    "cooling_electrical": "coolant, oil, fan, derate, fuel and battery lap by lap through endurance",
    "brakes": "actual vs ideal brake balance, which axle locks first, rotor temperature over 10 stops",
    "frame": "load-transfer split with the frame's twist, roll authority",
    "steering_alignment": "handling numbers, lateral g along the lap",
    "events_scoring": "endurance lap by lap, autocross / endurance laps",
}[s[1]] + " |\n" for s in SPECS) + """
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
`fsae_compare/lap_effect.csv` (made by `python tools/audit_lap_effect.py`, ~40 min) records, for every value of both
configs, whether a 10 % nudge on the car as built changed any event time or score. The panels mark the ones that did not
with ⚠: dampers, brake hardware, tire temperature and carcass values, steering hardware, values the hard-point files
override (the rocker, motion ratio, roll center and anti values in the config), and cooling (until the coolant passes the
derate temperature). Re-run the audit when the model changes.

## Regenerating
`python tools/make_compare_notebooks.py` writes these notebooks and this README. Code: `fsae_compare/`
(`catalog.py` what can be changed, `study.py` runs and comparisons, `panel.py` widgets, `details.py` per-subsystem
outputs, `plots.py`). Tests: `tests/test_compare.py`.
"""


if __name__ == "__main__":
    all_notebook()
    for s in SPECS:
        subsystem_notebook(s)
    (OUT / "README.md").write_text(README)
    print("wrote", OUT / "README.md")
