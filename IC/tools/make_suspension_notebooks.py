"""Writes the suspension team's notebooks, notebooks/suspension/*.ipynb
(run: python tools/make_suspension_notebooks.py).

    0_quick_panel              boxes and a Run button for the common changes (ipywidgets)
    1_geometry_hardpoints      frame pickups, hard points, upright, A-arms, wheel  -> kinematics -> lap
    2_rods_rockers_springs     pull / push rod, rocker place and shape, springs, bars -> motion ratio, rates -> lap
    3_members_materials_loads  tube sizes, wall thickness, material, upright mass -> masses, link loads, safety factors -> lap
    4_compare_and_sweep        saved designs side by side; one change swept over a range

Each one starts from the car as built or from a saved design (START_FROM), and can save what it
made (SAVE_AS) for the next notebook to pick up.
"""
import sys
from pathlib import Path

import nbformat as nbf

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nb_common as NC  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "notebooks" / "suspension"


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


def setup(run_name, start_default='"as built"', extra=""):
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
from fsae_susp import plots as SP
pd.set_option("display.width", 220, "display.max_columns", 40, "display.max_rows", 200, "display.precision", 3)

# ============================ SETTINGS: everything meant to be changed is in this block ==================
START_FROM = ''' + start_default + r'''     # "as built" = the CT17 hard-point files in data/hardpoints, or the name of a saved design
SAVE_AS = None              # a name, e.g. "front_rc_lower" -> saved to designs/suspension/front_rc_lower/ at the end
''' + extra + r'''# ========================================================================================================
''' + NC.run_setup(run_name) + r'''
car = SU.baseline_car(ROOT, TS)                              # the car as built: engine and grip calibrated once, held for every design
D0 = SU.SuspensionDesign.from_config(car.cfg)                # its suspension
D = D0.copy() if START_FROM == "as built" else SU.SuspensionDesign.load(START_FROM)
print("saved designs:", SU.list_designs() or "none yet")
print("starting from:", D)
'''


def lap_section(nb, n, intro, extra_tables=""):
    nb.md(f"""
## {n}. The lap
{intro}

The engine and the tire grip level are the ones calibrated on the car as built and are the same for every design, so a difference in the table is the suspension's doing. **Negative time change = faster.**
""")
    nb.code(r'''
BASE = SU.run(D0, car, name="as built")
NEW = SU.run(D, car, name=D.name if D.name != D0.name else "this design")
RESULTS = {"as built": BASE, NEW.name: NEW}
cmp = SU.compare(RESULTS)
display(save_table(SU.tidy(cmp), "lap_and_vehicle_dynamics"))
save(SP.event_deltas(cmp, "as built"), "event_changes");
''' + extra_tables)
    nb.md("""
### Before trusting it
Checks on the geometry and on the run. An empty list means none of them tripped; it does not mean the design is buildable.
""")
    nb.code(r'''
for line in NEW.checks or ["no check tripped"]:
    print("-", line)
''')


def save_section(nb, n):
    nb.md(f"""
## {n}. Keep it
Set `SAVE_AS` in the first cell (or here) to keep this design. It is written to `designs/suspension/<name>/` as `front.csv` and `rear.csv` in the OptimumK export layout, plus `design.yaml` for the rod type, tubes, materials and car-config changes. Another notebook picks it up with `START_FROM = "<name>"`.
""")
    nb.code(r'''
if SAVE_AS:
    D.notes.append(f"saved from {RUN.notebook}, run {RUN.stamp}")
    print("saved to", D.save(SAVE_AS))
else:
    print("not saved (SAVE_AS is None)")
''')
    NC.finish(nb.code)


LIMITS = """
* **Quasi-steady state.** The lap is a sequence of balanced cornering / braking / accelerating states. Damper rates, yaw inertia and how fast the car takes a set are not in the lap time.
* **Rigid parts.** Links, uprights, rockers and the frame do not flex here (the frame's twist can be added from the frame notebook). A stiffer or softer tube changes the mass and the safety factor in notebook 3, not the wheel's motion.
* **Camber only matters through the tire model.** How much grip a degree of camber is worth comes from the tire fit (`tires.gamma_opt_deg`, `tires.k_gamma` in the car config, both marked CHECK there). Until that fit is trusted, treat camber-driven lap-time changes as a direction, not a number.
* **Left corner only.** The right side is the mirror image.
"""

# =============================================================================================
# 0. quick panel
# =============================================================================================
nb = NB()
nb.md(r"""
# Suspension 0 — quick panel
**Boxes and buttons instead of code: type a value, press *Run lap sim*, read the change against the car as built.**

""" + NC.usage("1 min to open; a lap run takes about 4 s", "results/suspension_panel/<date_time>/", settings="the boxes of the panel (and `START_FROM` in the first code cell)", laps="qss-only") + r"""

Run the two cells. In the panel:

| tab | what is in it |
|---|---|
| hard points | any hard point, one at a time: pick the axle and the point, type x, y, z in mm |
| geometry | kingpin inclination, caster, static camber and toe, half track |
| rod and rocker | rod angle, rocker arm lengths, angle between the arms |
| springs and bars | spring rate, anti-roll bar blade length |
| tubes and mass | each link's tube (OD, wall, material) and the wheel assembly's mass change |

* Every box shows the design's present value. Only a box you change does anything.
* **Run lap sim** applies the boxes and runs acceleration, skidpad, autocross and endurance (about 4 s; the first press also runs the car as built). **Apply only** shows the drawing and the list of changes without the lap. **Start again** goes back to the design the panel opened with.
* **Save design** writes `designs/suspension/<name>/`, which notebooks 1-4 open with `START_FROM = "<name>"`.
* Axes: x forward from the front axle, y outboard (left), z up. Changing a ball joint or the track also moves numbers in other boxes (the rod angle, say): the boxes are refreshed after every press.

The panel covers the common changes. A push-rod conversion, moving the rocker bodily, an A-arm's leg angle, sweeps and the link-load checks are in notebooks 1-4; `panel.design` is the design as it stands, so their commands work on it too (last cell).

If no panel appears under the second cell, the notebook's widget support is not installed: `pip install -U ipywidgets jupyterlab_widgets`, then restart Jupyter.
""")
nb.code(setup("suspension_panel"))
nb.code(r'''
panel = SU.Panel(car, D)
panel.show()
''')
nb.md("""
### The same design in code
After using the panel, anything from the other notebooks works on `panel.design` and `panel.result`.
""")
nb.code(r'''
display(panel.design.changes(D0))
# panel.design.set_arm_angle("front", "lower", 45); panel.run()       # a command the panel has no box for, then the lap again
# chk = SU.member_check(panel.design, panel.result.peaks)             # tube checks on the last run (notebook 3)
''')
nb.write("0_quick_panel")

# =============================================================================================
# 1. geometry
# =============================================================================================
nb = NB()
nb.md(r"""
# Suspension 1 — geometry: frame pickups, hard points, upright, A-arms
**Move the points, see what the wheel does, run the lap.**

""" + NC.usage("2 min", "results/suspension_geometry/<date_time>/", settings="the **SETTINGS** block of the first code cell and the *change here* cell", laps="qss-only") + r"""

Chain: *hard points (the CT17 OptimumK exports, or a saved design) → your changes → 3-D linkage solution (camber, toe, roll center, anti-dive / squat, scrub, trail, motion ratio) → the four events → times, points and the vehicle-dynamics numbers, against the car as built.*

| you want to change | use | section |
|---|---|---|
| where the arms, rocker, damper bolt to the frame | `D.set_points(axle, {...})`, `D.move(...)` on the `CHAS_` points | 2 |
| any single hard point | `D.set_point(axle, name, [x, y, z])`, `D.move(axle, name, dx, dy, dz)` | 2 |
| the upright: ball joints, steering arm, kingpin inclination, caster | `UPRI_` points, `D.set_upright(axle, kpi_deg=, caster_deg=)` | 2 |
| the angle between an A-arm's legs | `D.set_arm_angle(axle, "lower", deg)` | 2 |
| track, static camber and toe, tire size | `D.set_wheel(axle, half_track=, camber_deg=, toe_deg=)` | 2 |

**Axes and units** (OptimumK's): x forward from the front axle, y to the car's left (outboard for the corner stored here), z up from the ground. A plain number is **millimeters**; a string carries its unit (`"0.25 in"`). Rods, rockers and springs are notebook 2; tubes and materials are notebook 3.
""")
nb.code(setup("suspension_geometry"))
nb.md("""
## 1. The points you can move
Every hard point of the left front and left rear corner, grouped by the part it belongs to. `CHAS_` points are on the frame, `UPRI_` on the upright, `ROCK_` on the rocker.
""")
nb.code(r'''
for axle in ("front", "rear"):
    print(f"\n{axle}  (wheel: half track {D.axle(axle).wheel['half_track'] * 1e3:.1f} mm, static camber {D.axle(axle).wheel['camber_deg']:+.2f} deg, "
          f"toe {D.axle(axle).wheel['toe_deg']:+.2f} deg, tire diameter {D.axle(axle).wheel['tire_diameter'] * 1e3:.1f} mm)")
    display(D.points_table(axle).round(2))
''')
nb.md("""
## 2. Your changes
**Edit this cell.** Every line is an example and is commented out, so as shipped the design is the car as built. Uncomment, change the numbers, add your own, then run the rest of the notebook. Re-run the setup cell to start again from scratch.
""")
nb.code(r'''
# ----- frame pickups: put the frame-side points where the new frame has them (mm) ---------------------------
# D.set_points("front", {"CHAS_LowFor": [74.7, 240.4, 128.1],      # lower A-arm, front pickup
#                        "CHAS_LowAft": [-120.8, 260.6, 147.7]})   # lower A-arm, rear pickup
# D.move("rear", ["CHAS_UppFor", "CHAS_UppAft"], dz=-8)            # both rear upper pickups 8 mm lower

# ----- any hard point by hand --------------------------------------------------------------------------------
# D.move("front", "UPRI_UppPnt", dz="0.25 in")                     # front upper ball joint up a quarter inch
# D.set_point("rear", "UPRI_TiePnt", [-1616.7, 471.7, 170.0])      # rear toe-link point on the upright

# ----- upright --------------------------------------------------------------------------------------------
# D.set_upright("front", kpi_deg=12, caster_deg=5)                 # tilts the steering axis by moving the upper ball joint
# D.move("front", "UPRI_TiePnt", dx=-5)                            # steering arm 5 mm further back

# ----- A-arms ---------------------------------------------------------------------------------------------
# D.set_arm_angle("front", "lower", 45)                            # angle between the legs; pickups slide along the pivot axis

# ----- wheel ----------------------------------------------------------------------------------------------
# D.set_wheel("front", camber_deg=-1.75, toe_deg=-0.1)             # static alignment (toe + = toe in)
# D.set_wheel("rear", half_track="23.5 in")                        # rear track 47 in; the upright moves out with the wheel

D.name = D.name if D.changes(D0).empty else (SAVE_AS or "this design")
''')
nb.md("""
## 3. What changed
The list of differences from the car as built, the linkage's angles, and the corner drawn to scale with the as-built one in gray underneath.
""")
nb.code(r'''
ch = D.changes(D0)
print("no changes: this is the car as built" if ch.empty else f"{len(ch)} changes from the car as built")
if not ch.empty:
    display(save_table(ch.round(3), "changes", index=False))
ang = pd.concat({(a, n): d.angles(a) for a in ("front", "rear") for n, d in (("as built", D0), ("this design", D))}, axis=1)
display(save_table(ang.round(2), "linkage_angles"))
save(SP.views(D, reference=None if ch.empty else D0), "hardpoints");
''')
nb.md("""
### Do the frame points still land on the frame?
Distance from each frame-side point to the nearest frame tube centerline (the tube list read from the frame CAD, `data/frame/`). On the car as built they are 20–50 mm away: a tab's length. A point much further out has nothing to bolt to, so either the frame changes too or the point moves back. The front tie rod's inboard end is the steering rack, not a tab, and is left out.
""")
nb.code(r'''
import fsae_frame as FF
TUBES = FF.to_car(FF.load_tubes(ROOT / "data" / "frame" / "ct17_spaceframe_tubes.csv"))
fc = SU.frame_check(D, TUBES, limit=0.06)
fc["as_built_mm"] = SU.frame_check(D0, TUBES)["distance_mm"]
display(save_table(fc[["distance_mm", "as_built_mm", "tube_od_mm", "ok"]].round(1), "frame_pickup_distance"))
print("every frame point is within 60 mm of a tube" if fc["ok"].all() else f"NOT on the frame: {[i[1] + ' (' + i[0] + ')' for i in fc.index[~fc['ok']]]}")
''')
lap_section(nb, 4, "Both cars through acceleration, skidpad, autocross and endurance. The first table is the lap and the handling numbers; the second is the geometry behind them.", r'''
kin = SU.compare_kinematics(RESULTS)
display(save_table(kin.round(3), "kinematics"))
save(SP.kinematic_curves(RESULTS), "kinematic_curves");
''')
nb.md("""
### Reading the numbers
* **roll-center height**: higher puts more of that axle's load transfer through the links (quick, no roll) and less through the springs; the gap front to rear sets the roll axis.
* **camber gain**: negative = the wheel leans in as it rises. More gain keeps the outside tire upright in roll, at the cost of camber change under braking and over bumps.
* **bump steer**: toe change with travel. Near zero unless you mean it.
* **anti-dive / anti-lift / anti-squat**: share of the pitch load carried by the links instead of the springs.
* **scrub radius, mechanical trail**: steering feel and effort; the lap time does not see them.
* **front share of lateral load transfer**: more front share = more understeer at the limit. Compare it with the front weight percentage.
* **limit balance**: which axle runs out of grip first at that speed.
""")
save_section(nb, 5)
nb.md("## What this does not model" + LIMITS)
nb.write("1_geometry_hardpoints")

# =============================================================================================
# 2. rods, rockers, springs
# =============================================================================================
nb = NB()
nb.md(r"""
# Suspension 2 — pull / push rods, rockers, springs and bars
**Where the rod and rocker sit, how the rocker is shaped, what spring and bar hang off it — and what that does to the motion ratio, the rates and the lap.**

""" + NC.usage("2 min", "results/suspension_rods_rockers/<date_time>/", settings="the **SETTINGS** block of the first code cell and the *change here* cell", laps="qss-only") + r"""

Chain: *rod end points, rocker pivot, axis and arms, damper mount → rocker rotation and damper length over wheel travel → motion ratio → wheel rate, ride frequency, roll stiffness and its front / rear split → the four events.*

| you want to change | use |
|---|---|
| pull rod or push rod, and what its outboard end bolts to | `D.set_rod(axle, rod_type=, attach=, outboard=, rocker_end=)` |
| the rod's angle | `D.set_rod_angle(axle, deg_from_vertical)` |
| where the rocker sits | `D.move_rocker(axle, dx, dy, dz)`, `D.set_rocker(axle, pivot=[x, y, z])` |
| the rocker's shape: arm lengths, angle between the arms, pivot axis | `D.set_rocker(axle, rod_arm=, damper_arm=, angle_deg=, axis=)` |
| the damper's frame mount | `D.move(axle, "CHAS_AttPnt", ...)` |
| spring, anti-roll bar, damping, rod length adjustment | `D.set("front.spring_rate", "300 lbf/in")` and the other car-config values |

Numbers are millimeters unless a unit is written (`"4 in"`). Axes: x forward, y outboard (left), z up.
""")
nb.code(setup("suspension_rods_rockers"))
nb.md("""
## 1. The rod and rocker as they are
The rocker's shape, the angles the rod and damper make with it, and the points that define them. *Damper force / rod force* is the rocker's lever ratio; a rod or damper well out of the rocker's plane loads the pivot sideways.
""")
nb.code(r'''
rk = pd.DataFrame({a: D.rocker(a) for a in ("front", "rear")})
rk.loc["rod type"] = [D.front.rod_type, D.rear.rod_type]
rk.loc["rod's outboard end is on the"] = [D.front.rod_attach, D.rear.rod_attach]
display(SU.tidy(rk, 4))
for axle in ("front", "rear"):
    display(pd.concat([D.points_table(axle, "rod"), D.points_table(axle, "rocker"),
                       D.points_table(axle).loc[["CHAS_RocPiv", "CHAS_RocAxi", "CHAS_AttPnt"]]]).round(2).rename_axis(f"{axle} point"))
print("springs and bars now:")
SETUP_KEYS = ["spring_rate", "arb_blade_length", "arb_torsion_length", "arb_od", "arb_id", "damping_ratio_bump", "damping_ratio_rebound",
              "damper_stroke_available"]
display(pd.DataFrame({a: {k: getattr(getattr(car.cfg, a), k) for k in SETUP_KEYS} for a in ("front", "rear")}).rename_axis("car config value (SI units)"))
''')
nb.md("""
## 2. Your changes
**Edit this cell.** Every line is a commented-out example; as shipped the design is the car as built.
""")
nb.code(r'''
# ----- rocker shape ----------------------------------------------------------------------------------------
# D.set_rocker("front", damper_arm="4.25 in")                      # longer damper arm: more damper travel per wheel travel
# D.set_rocker("rear", rod_arm=48, angle_deg=95)                   # rod arm 48 mm, 95 deg between the arms

# ----- rocker place ----------------------------------------------------------------------------------------
# D.move_rocker("front", dz=10, with_damper_mount=True)            # rocker and damper 10 mm higher on the frame
# D.set_rocker("rear", pivot=[-1425.8, 237.9, 175.0])              # pivot at a point; the rocker goes with it
# D.move("front", "CHAS_AttPnt", dx=-10)                           # damper's frame mount 10 mm back

# ----- rod -------------------------------------------------------------------------------------------------
# D.set_rod_angle("front", 60)                                     # 60 deg from vertical: the rocker and damper move with the rod's end
# D.move("rear", "NSMA_PPAttPnt", dz=-15)                          # rod's outboard end 15 mm lower
# a push rod is a new layout, so give all of it: the rod's two ends and what it bolts to, the rocker (pivot, a
# second point on its axis, the bar-link point) and the damper. EXAMPLE NUMBERS, not a design:
# D.set_rod("front", rod_type="push", attach="lower", outboard=[5, 500, 112], rocker_end=[0, 327, 431])
# D.set_points("front", {"CHAS_RocPiv": [0, 275, 400], "CHAS_RocAxi": [50, 275, 400], "NSMA_UBarAttPnt": [0, 250, 430],
#                        "ROCK_CoiPnt": [0, 268, 470], "CHAS_AttPnt": [0, 83, 470]})

# ----- springs, bars, dampers (any value of the car config; "front." or "rear.") ---------------------------
# D.set("front.spring_rate", "300 lbf/in")
# D.set("rear.spring_rate", "275 lbf/in")
# D.set("front.arb_blade_length", "2.42 in")                       # shorter blade = stiffer bar
# D.set("rear.arb_od", "14 mm")
# D.set("front.damping_ratio_bump", 0.7)
# D.set("adjust.pull_rod_front", "2 mm")                           # trackside: rod 2 mm longer (ride height)

D.name = D.name if D.changes(D0).empty else (SAVE_AS or "this design")
''')
nb.md("""
## 3. What changed
""")
nb.code(r'''
ch = D.changes(D0)
print("no changes: this is the car as built" if ch.empty else f"{len(ch)} changes from the car as built")
if not ch.empty:
    display(save_table(ch.round(3), "changes", index=False))
rk2 = pd.concat({(a, n): pd.Series(d.rocker(a)) for a in ("front", "rear") for n, d in (("as built", D0), ("this design", D))}, axis=1)
display(save_table(rk2.round(3), "rocker"))
save(SP.views(D, reference=None if ch.empty else D0), "hardpoints");
''')
lap_section(nb, 4, "Both cars through the four events, then the motion ratio and the rates that come out of the rocker.", r'''
kin = SU.compare_kinematics(RESULTS)
ROWS = ["motion ratio wheel/damper", "rod angle from vertical [deg]", "rod length [mm]", "damper length at ride height [mm]",
        "wheel rate [N/mm]", "wheel rate [lbf/in]", "ride rate [N/mm]", "ride frequency [Hz]", "roll stiffness, springs [N*m/deg]",
        "roll stiffness, anti-roll bar [N*m/deg]", "roll stiffness incl. tires [N*m/deg]"]
display(save_table(kin.loc[ROWS].round(3), "rates"))
save(SP.motion_ratio(RESULTS), "motion_ratio");
travel = cmp.loc[[i for i in cmp.index if "travel" in i or "damper peak" in i or "rod peak" in i]]
stroke = {a: getattr(car.cfg, a).damper_stroke_available for a in ("front", "rear")}
display(save_table(SU.tidy(travel), "travel_and_forces"))
print("damper stroke available:", {a: (f"{1e3 * s:.0f} mm" if s else "not recorded") for a, s in stroke.items()})
''')
nb.md("""
### Reading the numbers
* **motion ratio wheel/damper**: wheel travel per damper travel. Wheel rate = spring rate ÷ ratio². A ratio that falls in bump gives a rising rate.
* **ride frequency**: front a little above or below the rear by intent; both move with spring rate and the ratio squared.
* **roll stiffness and its front share**: the lever on balance. More front share = more understeer. *Front share of lateral load transfer* in the first table also counts the roll centers.
* **rod and damper peak force**: what the rod, rocker pivot and damper see over the events (quasi-static, no curbs). Tube checks are in notebook 3.
* **damper travel**: keep the autocross travel well inside the stroke.
""")
save_section(nb, 5)
nb.md("## What this does not model" + LIMITS)
nb.write("2_rods_rockers_springs")

# =============================================================================================
# 3. members, materials, loads
# =============================================================================================
nb = NB()
nb.md(r"""
# Suspension 3 — tubes, wall thickness, material, link loads
**What each link is made of, what it weighs, what force it carries over the lap, and how much margin it has.**

""" + NC.usage("2 min", "results/suspension_members_loads/<date_time>/", settings="the **SETTINGS** block of the first code cell and the *change here* cell", laps="qss-only") + r"""

Chain: *tube size, wall and material of every link, mass change of the wheel assembly → link masses → unsprung mass, car mass, CG → the four events → tire forces at every point of every lap → force in each of the six links (statics) → stress, buckling and stretch of each tube.*

| you want to change | use |
|---|---|
| a link's tube: outside diameter, wall, material | `D.set_member(axle, member, od=, wall=, material=)`, members `"lower_arm"`, `"upper_arm"`, `"tie_rod"`, `"rod"` |
| a material that is not in the list | `SU.add_material(name, E, density, yield_strength)` |
| the upright / hub / brake / wheel mass | `D.set_upright_mass(axle, change="-0.3 kg")` or `old=`, `new=` |
| the margin on the lap loads | `LOAD_FACTOR` |

**Read this first.** The car config records the pull-rod tube (0.5 in OD) but **not** the A-arm or tie-rod tube sizes, and no alloy for any of them. Those sizes are placeholders (marked `ASSUMED` in the table below): put the real ones in with `D.set_member(...)` in section 2 before reading any mass or safety factor as the car's. Only a *change* of tube moves the car's mass in the lap, so the placeholders do not disturb the as-built lap.
""")
nb.code(setup("suspension_members_loads", extra='LOAD_FACTOR = 1.0           # multiplies the lap loads in the tube checks (the lap is smooth-track, quasi-static: no curbs or bumps)\n'))
nb.md("""
## 1. Links and materials as they are
""")
nb.code(r'''
display(pd.DataFrame(SU.MATERIALS).T.assign(E_GPa=lambda d: d["E"] / 1e9, yield_MPa=lambda d: d["yield"] / 1e6)
        [["E_GPa", "density", "yield_MPa", "note"]].rename(columns={"density": "density_kg_m3"}))
for axle in ("front", "rear"):
    display(D.members_table(axle).round(2).rename_axis(f"{axle} link"))
''')
nb.md("""
## 2. Your changes
**Edit this cell.** Commented-out examples; as shipped nothing is changed. `axle` can be `"front"`, `"rear"` or `"both"`.
""")
nb.code(r'''
# ----- the real tube sizes of the car (replace the ASSUMED placeholders first) ------------------------------
# D.set_member("both", "lower_arm", od="0.625 in", wall="0.035 in", material="4130 steel")
# D.set_member("both", "upper_arm", od="0.625 in", wall="0.035 in", material="4130 steel")
# D.set_member("both", "tie_rod", od="0.5 in", wall="0.035 in", material="4130 steel")
# D.mark_as_built(); D0 = D.copy()   # uncomment after entering the real sizes, so they become the reference

# ----- a change of tube ------------------------------------------------------------------------------------
# D.set_member("front", "lower_arm", wall="0.049 in")              # thicker wall
# D.set_member("rear", "rod", od="0.625 in", wall="0.035 in")      # bigger pull rod
# D.set_member("both", "upper_arm", material="6061-T6 aluminum", od="0.75 in", wall="0.058 in")

# ----- a material of your own -------------------------------------------------------------------------------
# SU.add_material("carbon tube, supplier X", E=110e9, density=1550, yield_strength=700e6)     # Pa, kg/m^3, Pa
# D.set_member("both", "rod", material="carbon tube, supplier X", od="16 mm", wall="1.5 mm")

# ----- wheel assembly mass (upright, hub, bearings, brake, wheel), per corner -------------------------------
# D.set_upright_mass("front", change="-0.35 kg")                   # e.g. a lighter upright
# D.set_upright_mass("rear", old="1.42 kg", new="1.10 kg")

D.name = D.name if D.changes(D0).empty else (SAVE_AS or "this design")
''')
nb.md("""
## 3. Masses
Per corner. Half of each link's mass moves with the wheel (unsprung), the other half with the frame; the wheel assembly is all unsprung. The changes go into the car's total mass, weight distribution and CG height for the lap.
""")
nb.code(r'''
ch = D.changes(D0)
print("no changes: this is the car as built" if ch.empty else f"{len(ch)} changes from the car as built")
if not ch.empty:
    display(save_table(ch[["axle", "item", "what"]], "changes", index=False))
mc = pd.DataFrame(D.mass_change()).rename(index={"links_kg": "six links, per corner [kg]", "d_links_kg": "change of the links [kg]",
     "d_upright_kg": "change of the wheel assembly [kg]", "d_unsprung_kg": "unsprung mass change, per corner [kg]",
     "d_corner_kg": "total change, per corner [kg]"}).drop(index=["links_height_m", "wheel_center_height_m"])
display(save_table(mc.round(4), "mass_change"))
''')
lap_section(nb, 4, "Both cars through the four events. A tube or upright change reaches the lap through mass only: total mass, front weight, CG height and unsprung mass.")
nb.md("""
## 5. Link loads and tube checks
At every point of every simulated lap the tire forces on each wheel (vertical load, cornering force, braking at the contact patch, drive at the wheel center) are resolved into the six links by statics. The table takes each link's largest tension and compression over all events, times `LOAD_FACTOR`.

* **yield SF** = yield strength ÷ axial stress. **buckling SF** = Euler buckling load (pinned ends, full link length) ÷ compression. **lowest SF** is the smaller.
* **stretch** = change of length under the peak load: a feel for how much the link's give moves the wheel.
* Rod ends, threads, welds, tabs, bolts and bending are **not** checked. Neither are curb strikes or a dropped wheel: that is what `LOAD_FACTOR` and a hand load case (next cell) are for.
""")
nb.code(r'''
chk = SU.member_check(D, NEW.peaks, LOAD_FACTOR)
chk0 = SU.member_check(D0, BASE.peaks, LOAD_FACTOR)
chk["lowest_SF_as_built"] = chk0["lowest_SF"]
display(save_table(SU.tidy(chk.drop(columns=["size_source"]), 4), "member_check"))
print("where each peak happens:")
display(save_table(SU.tidy(NEW.peaks, 4), "peak_link_loads"))
save(SP.link_loads(chk, f"Peak link forces over the four events x {LOAD_FACTOR:g}  (SF = lowest of yield and buckling)"), "link_loads");
low = chk[chk["lowest_SF"] < 2.0]
print("no link below a safety factor of 2 on these loads" if low.empty else f"below a safety factor of 2: {[f'{a} {l} ({s:.2f})' for (a, l), s in low['lowest_SF'].items()]}")
if (chk["size_source"].str.contains("ASSUMED")).any():
    print("NOTE: some tube sizes or alloys are still the ASSUMED placeholders - see section 2")
''')
nb.code(r'''
save(SP.lap_links(NEW, "autocross", "fo"), "autocross_links_front_outside");
save(SP.lap_links(NEW, "autocross", "ro"), "autocross_links_rear_outside");
''')
nb.md("""
### Hand load cases
For loads the lap does not contain. Each case is the force on one wheel in multiples of that corner's static load: `(braking, cornering, vertical)`. Edit the list: the cases below are common starting points, not a team standard.
""")
nb.code(r'''
CASES = {                      # name: (braking, cornering toward the car, vertical), x static corner load
    "static": (0.0, 0.0, 1.0),
    "3 g bump": (0.0, 0.0, 3.0),
    "1.5 g braking": (1.5, 0.0, 1.6),
    "1.5 g cornering, outside wheel": (0.0, 1.5 * 1.7, 1.7),
    "braking + cornering + bump": (1.0, 1.5, 2.5),
}
rows = {}
for axle, share in (("front", NEW.veh.ff), ("rear", 1 - NEW.veh.ff)):
    W = NEW.veh.m * 9.80665 * share / 2
    for name, (b, c, v) in CASES.items():
        rows[(axle, name)] = SU.load_case(D, axle, fx_brake=-b * W, fy=-c * W, fz=v * W)
display(save_table(pd.DataFrame(rows).T.round(0), "hand_load_cases"))
''')
save_section(nb, 6)
nb.md("## What this does not model" + LIMITS + """
* **Statics of six links.** With the rod on the upright (the car as built) the link forces are exact for rigid links. With the rod on an A-arm, that arm also bends; the leg forces shown are then its axial share only.
* **Steering angle.** Link directions are taken with the wheels straight; the front tie-rod force in a tight corner is a little different.
""")
nb.write("3_members_materials_loads")

# =============================================================================================
# 4. compare and sweep
# =============================================================================================
nb = NB()
nb.md(r"""
# Suspension 4 — compare designs, sweep one change
**Saved designs side by side, and one dimension walked across a range to see where the lap time goes.**

""" + NC.usage("3 min", "results/suspension_compare/<date_time>/", settings="the **SETTINGS** block of the first code cell and the sweep cell", laps="qss-only") + r"""

* **Compare** (section 1): every design saved by notebooks 1–3 (or the ones you list) against the car as built.
* **Sweep** (section 2): one change applied over a list of values, the four events run for each. This is how to find out whether a dimension matters before moving it in CAD.

Each run of the four events takes about four seconds, so a sweep of nine values is a little over half a minute.
""")
nb.code(setup("suspension_compare", extra='COMPARE = "all"             # "all" = every saved design, or a list of names: ["front_rc_lower", "pushrod_front"]\n'))
nb.md("""
## 1. Saved designs against the car as built
""")
nb.code(r'''
names = SU.list_designs() if COMPARE == "all" else list(COMPARE)
RESULTS = {"as built": SU.run(D0, car, name="as built")}
for n in names:
    RESULTS[n] = SU.run(SU.SuspensionDesign.load(n), car, name=n)
if START_FROM != "as built" and START_FROM not in RESULTS:
    RESULTS[START_FROM] = SU.run(D, car, name=START_FROM)
cmp = SU.compare(RESULTS)
display(save_table(SU.tidy(cmp), "designs_compared"))
display(save_table(SU.compare_kinematics(RESULTS).round(3), "kinematics_compared"))
if len(RESULTS) > 1:
    save(SP.event_deltas(cmp, "as built"), "event_changes");
    for n, r in RESULTS.items():
        if n != "as built":
            print(f"\n{n}: what was changed"); display(r.design.changes(D0)[["axle", "item", "what", "dx_mm", "dy_mm", "dz_mm"]].round(2))
            for line in r.checks: print("  check:", line)
else:
    print("no saved designs yet: save one from notebook 1, 2 or 3 (SAVE_AS) and it appears here")
save(SP.kinematic_curves(RESULTS), "kinematic_curves");
''')
nb.md("""
## 2. Sweeps
Each entry is a label, a change, and the values to try. The change is a function of the design `d` and the value `v`, written with the same commands as the other notebooks. The sweep starts from `START_FROM`. **Edit, add or remove entries.**

A value whose linkage cannot be assembled, or whose run fails, stays in the table with the reason in `checks`.
""")
nb.code(r'''
SWEEPS = {
    # label (x axis)                        change(d, v)                                                  values
    "front upper ball joint height change [mm]": (lambda d, v: d.move("front", "UPRI_UppPnt", dz=v), [-15, -10, -5, 0, 5, 10, 15]),
    "rear lower frame pickups height change [mm]": (lambda d, v: d.move("rear", ["CHAS_LowFor", "CHAS_LowAft"], dz=v), [-15, -10, -5, 0, 5, 10, 15]),
    "front spring rate [lbf/in]": (lambda d, v: d.set("front.spring_rate", f"{v} lbf/in"), [150, 200, 250, 300, 350, 400]),
    "front rocker damper arm [mm]": (lambda d, v: d.set_rocker("front", damper_arm=v), [85, 90, 95, 101.6, 108, 115]),
    # "front static camber [deg]": (lambda d, v: d.set_wheel("front", camber_deg=v), [-2.5, -2.0, -1.5, -1.25, -1.0, -0.5]),
    # "rear upright mass change [kg]": (lambda d, v: d.set_upright_mass("rear", change=f"{v} kg"), [-0.6, -0.3, 0, 0.3]),
}
SHOW = ["acceleration [s]", "skidpad [s]", "autocross [s]", "endurance lap [s]", "dynamic events total [pts]",
        "front share of lateral load transfer at 1 g [%]", "roll gradient [deg/g]"]
SWEPT = {}
for label, (change, values) in SWEEPS.items():
    sw = SU.sweep(D, car, change, values, label)
    SWEPT[label] = sw
    axle = label.split()[0]
    extra = [f"{axle} {k}" for k in ("roll-center height [mm]", "camber gain [deg per 25 mm bump]", "motion ratio wheel/damper", "ride frequency [Hz]")]
    print(f"\n{label}")
    display(save_table(sw[[c for c in SHOW + extra + ["checks"] if c in sw.columns]].round(4), "sweep_" + label.split(" [")[0].replace(" ", "_")))
    fig = SP.sweep_plot(sw, ("autocross [s]", "skidpad [s]", "dynamic events total [pts]", "front share of lateral load transfer at 1 g [%]"))
    fig.suptitle(label, fontsize=11, x=0.01, ha="left")
    save(fig, "sweep_" + label.split(" [")[0].replace(" ", "_"));
''')
nb.md("""
### What each sweep is worth
The spread of each sweep in autocross time and in dynamic-event points: a quick ranking of which dimension the lap cares about over the range tried.
""")
nb.code(r'''
rank = pd.DataFrame({label: {"values tried": len(sw), "autocross spread [s]": sw["autocross [s]"].max() - sw["autocross [s]"].min(),
                             "points spread": sw["dynamic events total [pts]"].max() - sw["dynamic events total [pts]"].min(),
                             "best value for points": sw["dynamic events total [pts]"].astype(float).idxmax(),
                             "values with a check tripped": int((sw["checks"].astype(str) != "").sum())}
                     for label, sw in SWEPT.items() if "autocross [s]" in sw}).T
display(save_table(rank.sort_values("points spread", ascending=False), "sweep_ranking"))
''')
NC.finish(nb.code)
nb.md("## What this does not model" + LIMITS)
nb.write("4_compare_and_sweep")

(OUT / "README.md").write_text("""# Suspension notebooks

The suspension team's way into the lap simulation: change the suspension here, get the lap time, the points and the
vehicle-dynamics numbers back, against the car as built.

| notebook | change | get |
|---|---|---|
| `0_quick_panel` | the common values in boxes: hard points, KPI, caster, camber, toe, track, rod angle, rocker arms, springs, bar blades, tubes, upright mass | a **Run lap sim** button: lap, handling and geometry tables and drawings against the car as built |
| `1_geometry_hardpoints` | frame pickups, any hard point, upright (ball joints, steering arm, KPI, caster), A-arm angle, track, camber, toe | camber / toe / roll-center curves, anti-dive / lift / squat, scrub, trail, pickup-to-frame distance, the lap |
| `2_rods_rockers_springs` | pull or push rod, rod angle, rocker position / arms / angle / axis, damper mount, springs, bars, damping | motion ratio over travel, wheel rate, ride frequency, roll stiffness and its split, damper travel, the lap |
| `3_members_materials_loads` | tube OD, wall thickness and material of every link, upright mass | link and unsprung masses, force in every link over the lap, yield and buckling safety factors, the lap |
| `4_compare_and_sweep` | nothing (reads saved designs), or one change over a range | designs side by side, sweep plots, which dimension the lap cares about |

## How to use them
1. Open a notebook and run the first cell. It builds the car as built (about 5 s).
2. Edit the cell under **"Your changes"**. Every line there is a commented-out example.
3. Run the rest. The lap table compares your design with the car as built; negative time change = faster.
4. To keep the design, set `SAVE_AS = "some_name"` in the first cell. It goes to `designs/suspension/some_name/`.
5. To carry on in another notebook, set `START_FROM = "some_name"` there. Notebook 4 compares everything saved.

Figures and tables of each run are written to `results/suspension_*/<date_time>/`.

## Points, axes, units
* Axes are OptimumK's: **x forward** from the front axle, **y to the car's left** (outboard for the stored corner), **z up** from the ground. Only the left corner is stored; the right is its mirror.
* A plain number is **millimeters**. A string carries its unit: `"0.25 in"`, `"6 mm"`, `"300 lbf/in"`.
* Point names are OptimumK's: `CHAS_` on the frame, `UPRI_` on the upright, `ROCK_` on the rocker. Notebook 1, section 1 lists every point with a plain description.
* A saved design's `front.csv` / `rear.csv` have the layout of the OptimumK exports in `data/hardpoints/`.

## Without a notebook
```python
import fsae_susp as SU
from fsae_vd import notebook_utils as nu
car = SU.baseline_car(ROOT, nu.load_track_set("ic_2026"))
D = SU.SuspensionDesign.from_config(car.cfg)
D.move("front", "UPRI_UppPnt", dz="5 mm")
r = SU.run(D, car)          # r.metrics, r.kin, r.peaks, r.checks
```

## Regenerating
The notebooks are written by `tools/make_suspension_notebooks.py`. Change that file and run it rather than editing a
notebook's fixed cells, or the edit is lost the next time they are regenerated. Tests: `tests/test_susp.py`.

## What is not modeled
""" + LIMITS.strip() + "\n")
print("wrote", OUT / "README.md")
