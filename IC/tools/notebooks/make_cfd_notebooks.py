"""Regenerate notebooks/cfd_full_car.ipynb and notebooks/cfd_verification.ipynb.

    python tools/notebooks/make_cfd_notebooks.py
    jupyter nbconvert --to notebook --execute --inplace notebooks/cfd_full_car.ipynb   # optional
"""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[2]


class NB:
    def __init__(self):
        self.cells = []

    def md(self, s):
        self.cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))

    def code(self, s):
        self.cells.append(nbf.v4.new_code_cell(s.strip("\n")))

    def write(self, path):
        nb = nbf.v4.new_notebook()
        nb.cells = self.cells
        nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
        nbf.write(nb, path)
        print("wrote", path)


SETUP = """
import sys, time, json
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display, Markdown
%matplotlib inline
pd.set_option("display.max_columns", 30, "display.width", 220, "display.precision", 4)
plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
"""

# =============================================================================== full car notebook
n = NB()
n.md("""
# CT17-IC full-car aerodynamics: local CFD

Runs a 3D large-eddy simulation of the air flowing around the car as it moves, on this machine, and
reports drag, downforce, side force, the front/rear split and the whole flow field. It is the local
counterpart to the PyFluent runs on the HPC: same physics questions, fewer cells, minutes to hours
instead of a queue.

**How to use**
1. Run top to bottom as is: the *quick* resolution of the baseline car at 15 m/s (about 10-15 min).
   A saved result with the same settings is reloaded instead of re-run (set `RERUN = True` to force).
2. Change the motion in the *Motion* cell: speed, corner radius (cornering is simulated in the
   rotating frame of the car), sideslip, crosswind, ride heights, roll.
3. Use `RESOLUTION = "coarse"` or `"medium"` for numbers you quote (see the grid-convergence section),
   and replace parametric parts with CAD STL exports in `configs/ct17_cfd.yaml` (`stl_parts`).

**What the model is** (details in `README.md`): incompressible Navier-Stokes, finite volume on a
stretched Cartesian grid; Vreman LES eddy viscosity; hybrid immersed boundary (sharp wall-function
interface on wings and body, exact-volume-fraction penalization on the wheels and tubes); exact direct
pressure solve; moving ground, rotating wheels, radiator as a porous core; cornering through Coriolis
and centrifugal terms.

**Known limit:** at quick/coarse resolution the slot gaps of the multi-element wings are smaller than a
cell, so the rear-wing flaps stall and the front/rear balance is biased forward (quick 104 %, coarse 89 %
front vs 56 % coast-down). Use medium/fine for wing and balance work, compare changes between states at
one resolution, and use the calibration factors in section 6 (coast-down / Fluent).
The verification and validation evidence is in `notebooks/cfd_verification.ipynb`; each run below also
carries its own checks (section 7).
""")
n.md("## 1. Setup")
n.code(SETUP + """
from fsae_cfd import CarCase, CarResult, VehicleMotion, Atmosphere, build_car, RESOLUTIONS
from fsae_cfd import post
from fsae_cfd.geometry import mesh as M

CONFIG = ROOT / "configs/ct17_cfd.yaml"
RESOLUTION = "quick"          # quick | coarse | medium | fine   (cell size around the car: see RESOLUTIONS)
RERUN = False                 # True: ignore a saved result with the same settings
RESULTS = ROOT / "results" / "cfd"
print({k: v["h"] for k, v in RESOLUTIONS.items()}, "m")
""")

n.md("""
## 2. Geometry
Parametric CT17 from the config (binder dimensions where recorded, ASSUMED shapes elsewhere). Every
part is a closed triangle mesh; the frontal area is checked against the aero binder's 1.098 m^2 (AB22).
""")
n.code("""
car = build_car(CONFIG)
display(car.table().drop(columns=["triangles"]))
A = car.frontal_area(0.003)
print(f"frontal area {A:.3f} m^2 vs AB22 {car.reference['area']:.3f} m^2 ({100 * (A / car.reference['area'] - 1):+.1f} %)")
for grp in ["front_wing", "rear_wing", "wheels", "body", "sidepods", "driver"]:
    print(f"   {grp:10s} {car.frontal_area(0.003, [grp]):.3f} m^2")
print(f"wetted area {car.wetted_area():.2f} m^2; all parts closed: {all(p.mesh.is_watertight() for p in car.parts)}")
""")
n.code("""
fig, axs = plt.subplots(1, 2, figsize=(14, 4))
colors = {"front_wing": "C0", "rear_wing": "C1", "wheels": "k", "body": "C2", "sidepods": "C4", "driver": "C3",
          "roll_hoop": "C5", "suspension": "0.5"}
for p in car.parts:
    v = p.mesh.vertices
    axs[0].plot(v[:, 0], v[:, 2], ",", color=colors.get(p.group, "C7"), alpha=0.5)
    axs[1].plot(v[:, 0], v[:, 1], ",", color=colors.get(p.group, "C7"), alpha=0.5)
axs[0].set(aspect="equal", xlabel="x [m] (rearward)", ylabel="z [m]", title="side view (mesh vertices)")
axs[1].set(aspect="equal", xlabel="x [m]", ylabel="y [m] (right)", title="top view")
for sec in car.wing_sections.values():
    for poly in sec:
        axs[0].fill(poly[:, 0], poly[:, 1], color="C0", alpha=0.6)
plt.show()
""")
n.code("""
import plotly.graph_objects as go
pcol = {"front_wing": "#1f77b4", "rear_wing": "#ff7f0e", "wheels": "#222222", "body": "#2ca02c", "sidepods": "#9467bd",
        "driver": "#d62728", "roll_hoop": "#8c564b", "suspension": "#7f7f7f"}
data = [go.Mesh3d(x=p.mesh.vertices[:, 0], y=p.mesh.vertices[:, 1], z=p.mesh.vertices[:, 2],
                  i=p.mesh.faces[:, 0], j=p.mesh.faces[:, 1], k=p.mesh.faces[:, 2], color=pcol.get(p.group, "#bbbbbb"),
                  name=p.name, opacity=1.0, flatshading=True) for p in car.parts]
go.Figure(data).update_layout(scene={"aspectmode": "data"}, height=500, margin=dict(l=0, r=0, t=0, b=0))
""")

n.md("""
## 3. Air and motion
Michigan ambient from the CT17 configs (95.9 kPa engine-off MAP, 25 C). The motion defines the flow:
straight running at `speed`; `corner_radius` (+ = left) switches to the rotating frame; `sideslip_deg`,
`wind_speed` / `wind_from_deg`, ride-height changes `dz_front` / `dz_rear` and `roll_deg` set the attitude.
""")
n.code("""
atm = Atmosphere.michigan()
motion = VehicleMotion(speed=15.0)               # e.g. VehicleMotion(speed=12.0, corner_radius=9.125, sideslip_deg=2.0)
print(atm.describe())
print(motion.describe())
print(f"Reynolds number on the car length: {motion.airspeed() * 2.9 / atm.kinematic_viscosity:.2e}")
""")

n.md("## 4. Build the case (grid, immersed boundary, boundary conditions)")
n.code("""
case = CarCase(CONFIG, motion, atmosphere=atm, resolution=RESOLUTION)
case.build()
g = case.grid
print(case.bc.describe())
fig, ax = plt.subplots(1, 2, figsize=(14, 3.5))
ax[0].plot(g.xc, g.dxs * 1000, label="dx"); ax[0].plot(g.yc, g.dys * 1000, label="dy"); ax[0].plot(g.zc, g.dzs * 1000, label="dz")
ax[0].set(xlabel="coordinate [m]", ylabel="cell size [mm]", title="stretched grid: fine at the car, coarse far away"); ax[0].legend()
k = np.searchsorted(g.zc, 0.3)
ax[1].pcolormesh(g.xf, g.yf, case.ib.chi[:, :, k].T, cmap="Greys", shading="flat")
for x in g.xf[::2]: ax[1].axvline(x, lw=0.2, color="C0")
for y in g.yf[::2]: ax[1].axhline(y, lw=0.2, color="C0")
ax[1].set(xlim=(-1.5, 3), ylim=(-1.2, 1.2), aspect="equal", title="solid fraction at z = 0.3 m (every 2nd grid line)")
plt.show()
""")

n.md("""
## 5. Run
Ten car lengths of travel (t* = t V / L); loads and fields are averaged from t* = 4. Progress lines show
time step, CFL number, continuity error (round-off) and the instantaneous total force.
""")
n.code("""
tag = f"{RESOLUTION}_V{motion.speed:g}_R{motion.corner_radius}_b{motion.sideslip_deg:g}_w{motion.wind_speed:g}" \\
      f"_f{motion.dz_front * 1000:g}_r{motion.dz_rear * 1000:g}_roll{motion.roll_deg:g}"
out = RESULTS / tag
if (out / "meta.json").exists() and not RERUN:
    res = CarResult.load(out)
    res.geom = case.geom                 # geometry for surface plots
    print("loaded", out)
else:
    t0 = time.time()
    res = case.run(car_lengths=10, average_from=4, progress=400)
    res.save(out)
    print(f"done in {(time.time() - t0) / 60:.1f} min -> {out}")
""")

n.md("## 6. Loads")
n.code("""
display(res.summary_table())
display(res.group_table())
s = res.summary()
print(f"ClA = {s['ClA_m2'][0]:.3f} +/- {s['ClA_m2'][1]:.3f} m^2   CdA = {s['CdA_m2'][0]:.3f} +/- {s['CdA_m2'][1]:.3f} m^2   "
      f"front balance = {100 * s['front_balance'][0]:.1f} %   L/D = {s['L_over_D'][0]:.2f}")
fig, ax = plt.subplots(figsize=(10, 3.5)); post.plot_group_bars(res, ax); plt.show()
post.plot_force_history(res); plt.show()
""")
n.md("""
### Comparison with the team's data
Binder CFD (AB33, Fluent full car), coast-down (AB36-38, wings on, 45 mph) and the AB22 component
split. The parametric geometry is an approximation of CT17 (wing sections are NACA stand-ins for the
FX/GOE/Ah profiles, body shapes are ASSUMED), so differences here mix geometry error and model error;
with the CAD STLs loaded the comparison isolates the model.
""")
n.code("""
val = car.config["validation"]
A = car.reference["area"]
rows = [
    {"quantity": "ClA [m^2]", "local": s["ClA_m2"][0], "binder CFD (AB33)": val["binder_cfd"]["CL"] * A, "coast-down (AB38)": val["coast_down"]["ClA"]},
    {"quantity": "CdA [m^2]", "local": s["CdA_m2"][0], "binder CFD (AB33)": val["binder_cfd"]["CD"] * A, "coast-down (AB38)": val["coast_down"]["CdA"]},
    {"quantity": "front balance", "local": s["front_balance"][0], "binder CFD (AB33)": np.nan, "coast-down (AB38)": val["coast_down"]["front_fraction"]},
]
cmp_ = pd.DataFrame(rows)
cmp_["vs coast-down %"] = 100 * (cmp_["local"] / cmp_["coast-down (AB38)"] - 1)
display(cmp_)
lbf = 4.44822
split = pd.DataFrame(val["binder_component_split"]).T * lbf
split["downforce share"] = split["downforce"] / split["downforce"].sum()
split["drag share"] = split["drag"] / split["drag"].sum()
gt = res.group_table().set_index("group")
loc = pd.DataFrame({"front_wing": gt.loc["front_wing"], "rear_wing": gt.loc["rear_wing"],
                    "body": gt.drop(index=["front_wing", "rear_wing", "TOTAL"]).sum()}).T
split["local downforce share"] = loc["downforce [N]"] / loc["downforce [N]"].sum()
split["local drag share"] = loc["drag [N]"] / loc["drag [N]"].sum()
display(split[["downforce share", "local downforce share", "drag share", "local drag share"]])
""")
n.md("""
**Calibration.** Until the CAD geometry and a finer grid close the gap, scale factors from a measured
reference turn *changes* predicted here (ride height, yaw, cornering, wing settings) into calibrated
loads: `ClA_cal = ClA_local x k_L`, `CdA_cal = CdA_local x k_D`.
""")
n.code("""
k_L = val["coast_down"]["ClA"] / s["ClA_m2"][0]
k_D = val["coast_down"]["CdA"] / s["CdA_m2"][0]
print(f"calibration vs coast-down at this resolution: k_L = {k_L:.2f}, k_D = {k_D:.2f}")
""")

n.md("## 7. Checks on this run")
n.code("""
s = res.summary()
checks = []
checks.append(("continuity (max |div u|, 1/s)", res.meta["max_div"], res.meta["max_div"] < 1e-8))
ci = s["ClA_m2"][1] / max(abs(s["ClA_m2"][0]), 1e-9)
checks.append(("statistical uncertainty of ClA (95 %)", ci, ci < 0.05))
ci = s["CdA_m2"][1] / s["CdA_m2"][0]
checks.append(("statistical uncertainty of CdA (95 %)", ci, ci < 0.05))
if motion.yaw_rate == 0 and motion.sideslip_deg == 0 and motion.wind_speed == 0:
    sym = abs(s["side_N"][0]) / max(s["downforce_N"][0], s["drag_N"][0])
    checks.append(("symmetry: |side force| / max(downforce, drag)", sym, sym < 0.10))
fr = s["friction_drag_N"][0] / s["drag_N"][0]
checks.append(("skin-friction share of drag (typ. 5-20 % for a race car)", fr, 0.02 < fr < 0.3))
blk = res.meta["frontal_area_geometry"] / ((case.grid.yf[-1] - case.grid.yf[0]) * case.grid.zf[-1])
checks.append(("blockage (frontal area / box section)", blk, blk < 0.03))
display(pd.DataFrame(checks, columns=["check", "value", "ok"]))
print("immersed boundary:", res.meta["ib_info"])
""")

n.md("## 8. Flow field")
n.code("""
fig, axs = plt.subplots(3, 1, figsize=(13, 11))
lim = ((-1.2, 3.8), (0.0, 1.5))
post.plot_slice(res, "speed", "y", 0.0, ax=axs[0], lim=lim, title="time-averaged speed, centerline")
post.plot_slice(res, "cp", "y", 0.0, ax=axs[1], lim=lim, title="pressure coefficient, centerline")
post.plot_slice(res, "cp0", "y", 0.0, ax=axs[2], lim=lim, title="total-pressure coefficient (losses), centerline")
plt.tight_layout(); plt.show()
""")
n.code("""
fig, axs = plt.subplots(2, 1, figsize=(13, 8))
post.plot_streamlines(res, "y", 0.3, lim=((-1.2, 3.2), (0.0, 1.4)), ax=axs[0])
axs[0].set_title("streamlines at y = 0.3 m (through the front wing, sidepod and rear wing)")
post.plot_slice(res, "cp", "z", 0.03, ax=axs[1], lim=((-1.2, 3.2), (-1.2, 1.2)), title="Cp 30 mm above the ground (under the front wing)")
plt.tight_layout(); plt.show()
""")
n.code("""
fig, axs = plt.subplots(1, 2, figsize=(14, 4.5))
post.wake_survey(res, 2.3, "cp0", ax=axs[0]); axs[0].set_title("wake survey: Cp0 at x = 2.3 m (behind the rear wing)")
post.plot_slice(res, "vort_x", "x", 2.3, ax=axs[1], lim=((-1.0, 1.0), (0.0, 1.3)), title="streamwise vorticity at x = 2.3 m (wing-tip and wheel vortices)")
plt.tight_layout(); plt.show()
""")
n.code("""
fig, axs = plt.subplots(1, 2, figsize=(14, 4))
post.plot_wing_sections(res, "front_wing", ax=axs[0])
post.plot_wing_sections(res, "rear_wing", ax=axs[1])
plt.tight_layout(); plt.show()
""")
n.code("""
post.plot_surface_cp(res)
""")

n.md("""
## 9. Grid convergence (solution verification)
Optional (long): the same case at three resolutions, observed order and Grid Convergence Index (Celik
et al. 2008). Quote ClA / CdA with this uncertainty plus the statistical one from section 6.
""")
n.code("""
RUN_GRID_STUDY = False
from fsae_cfd.verification.gci import gci_three_grids
if RUN_GRID_STUDY:
    levels = ["coarse", "quick", None]   # fine -> coarse order is built below
    hs = [RESOLUTIONS["medium"]["h"], RESOLUTIONS["coarse"]["h"], RESOLUTIONS["quick"]["h"]]
    vals = []
    for h in hs:
        r = CarCase(CONFIG, motion, atmosphere=atm, h=h).run()
        r.save(RESULTS / f"gci_h{h:.3f}")
        vals.append(r.coefficients())
    for k in ("ClA_m2", "CdA_m2", "front_balance"):
        gq = gci_three_grids([v[k] for v in vals], hs)
        print(f"{k}: values {np.round(gq['phi'], 4)}, observed order {gq['p']:.2f}, extrapolated {gq['phi_ext']:.4f}, "
              f"GCI(fine) {100 * gq['gci21']:.1f} %  ({gq['convergence']})")
""")

n.md("""
## 10. Motion studies and an aero map for the lap simulator
Examples (switch on as needed; each state is one run). The map table can be written as the
`aero.aero_map_file` of `ct17_baseline.yaml`.
""")
n.code("""
RUN_STUDIES = False
from fsae_cfd.aeromap import sweep, ride_height_grid
if RUN_STUDIES:
    states = [VehicleMotion(speed=15.0),
              VehicleMotion(speed=12.0, corner_radius=9.125),          # skidpad, left
              VehicleMotion(speed=15.0, sideslip_deg=4.0),
              VehicleMotion(speed=15.0, wind_speed=5.0, wind_from_deg=90),
              VehicleMotion(speed=15.0, dz_front=-0.010, dz_rear=0.005)]
    amap = sweep(CONFIG, states, resolution=RESOLUTION, save_dir=RESULTS / "studies")
    display(amap)
    amap.to_csv(RESULTS / "aero_map.csv", index=False)
""")

n.md("""
## 11. Comparing with a Fluent run
1. `fluent.write_probe_points(res, "probes.csv", frame)` with a `FluentFrame` describing the Fluent model's axes.
2. On the HPC: `python tools/cfd/cfd_pyfluent_export.py --case ... --data ... --points probes.csv --out fluent_points.csv`.
3. Point `FLUENT_POINTS` / `FLUENT_FORCES` below at the exported files.
""")
n.code("""
from fsae_cfd import fluent
FLUENT_POINTS = None          # e.g. ROOT / "data/fluent/fluent_points.csv"
FLUENT_FORCES = None          # e.g. ROOT / "data/fluent/fluent_forces.json"
frame = fluent.FluentFrame(axes=("x", "y", "z"), origin=(0, 0, 0), scale=1.0)
fluent.write_probe_points(res, RESULTS / "probes_for_fluent.csv", frame)
if FLUENT_POINTS:
    fdf = fluent.load_fluent_points(FLUENT_POINTS, frame, rho=res.meta["rho"], speed=res.meta["airspeed"])
    table, loc = fluent.compare_fields(res, fdf)
    display(table)
    fluent.plot_field_comparison(loc, fdf); plt.show()
if FLUENT_FORCES:
    display(fluent.compare_forces(res, json.loads(Path(FLUENT_FORCES).read_text())))
""")
n.write(ROOT / "notebooks" / "cfd_full_car.ipynb")

# =============================================================================== verification notebook
v = NB()
v.md("""
# Verification and validation of the fsae_cfd solver

Three layers of evidence that the local CFD is right:

1. **Code verification** - the equations are solved as written: exact solutions converge at the
   designed order, the pressure solve and continuity hold to round-off, momentum is conserved
   exactly (so the aerodynamic force is exactly the momentum the car takes out of the air), the
   rotating cornering frame preserves its exact far field, the geometry pipeline reproduces exact
   volumes and distances.
2. **Validation** - the right physics: classic benchmark flows against experiments and reference
   solutions (lid-driven cavity, Taylor-Couette, cylinder at Re 40 and 100, sphere, NACA 0012,
   turbulent flat plate, wing in ground effect, Ahmed body).
3. **Solution verification** on the car itself - grid convergence (GCI), statistical
   uncertainty, symmetry and continuity checks: in `cfd_full_car.ipynb` sections 7 and 9.

`LEVEL = "quick"` (~10 min) uses the coarse grids of the unit tests; `"full"` (~1-2 h) the finer
ones, including the Ahmed body. The same cases run under `pytest` (`pytest` and `pytest -m slow`).
""")
v.code(SETUP + """
from fsae_cfd.verification import cases as C
from fsae_cfd.verification.report import run_suite, table, markdown
LEVEL = "quick"           # quick | full
CONFIG = ROOT / "configs/ct17_cfd.yaml"
""")
v.md("## Run the suite")
v.code("""
t0 = time.time()
exclude = () if LEVEL == "full" else ("ahmed_body",)
results = run_suite(LEVEL, exclude=exclude, config=CONFIG)
by = {r.name: r for r in results}
df = table(results)
print(f"{(df['pass'] == 'PASS').sum()} / {len(df)} passed in {(time.time() - t0) / 60:.1f} min")
display(df)
(ROOT / "results" / "cfd").mkdir(parents=True, exist_ok=True)
(ROOT / "results" / "cfd" / f"verification_{LEVEL}.md").write_text(markdown(results))
""")
v.md("## Code verification: order of accuracy")
v.code("""
fig, axs = plt.subplots(1, 3, figsize=(15, 4))
for nm in ("Taylor-Green vortex (central)", "Taylor-Green vortex (koren)"):
    d = by[nm].details
    h = np.pi / np.array(d["n"])
    axs[0].loglog(h, d["errors"], "o-", label=nm.split("(")[1][:-1])
axs[0].loglog(h, d["errors"][0] * (h / h[0]) ** 2, "k--", label="slope 2")
axs[0].set(xlabel="h", ylabel="L2 velocity error", title="Taylor-Green vortex"); axs[0].legend()
d = by["Kovasznay flow, stretched grid"].details
axs[1].loglog(d["h"], d["errors"], "o-"); axs[1].loglog(d["h"], d["errors"][0] * (np.array(d["h"]) / d["h"][0]) ** 2, "k--")
axs[1].set(xlabel="h (mean)", title=f"Kovasznay (stretched): order {by['Kovasznay flow, stretched grid'].value:.2f}")
if "Poiseuille flow, stretched grid" in by:
    d = by["Poiseuille flow, stretched grid"].details
    axs[2].loglog(d["h"], d["errors"], "o-"); axs[2].loglog(d["h"], d["errors"][0] * (np.array(d["h"]) / d["h"][0]) ** 2, "k--")
    axs[2].set(xlabel="dz max", title=f"Poiseuille (stretched): order {by['Poiseuille flow, stretched grid'].value:.2f}")
plt.tight_layout(); plt.show()
""")
v.code("""
fig, ax = plt.subplots(figsize=(10, 3.5))
x = np.linspace(0, 1, 200)
for nm in ("koren", "vanleer", "superbee", "central"):
    ax.plot(x, by[f"TVD boundedness ({nm})"].details["profile"], label=nm)
ax.set(title="square wave after 0.4 domain lengths: limiters stay bounded, central oscillates", xlabel="x")
ax.legend(); plt.show()
print(json.dumps(by["Discrete momentum conservation"].details["last"], indent=1))
""")
v.md("## Validation")
v.code("""
d = by["Lid-driven cavity Re 100"].details
fig, axs = plt.subplots(1, 2, figsize=(12, 4))
axs[0].plot(d["u"], d["y"], "o", label="fsae_cfd"); axs[0].plot(d["u_ref"], d["y"], "k+", ms=10, label="Ghia et al. 1982")
axs[0].set(xlabel="u", ylabel="y", title="u on the vertical centerline"); axs[0].legend()
axs[1].plot(d["x"], d["v"], "o"); axs[1].plot(d["x"], d["v_ref"], "k+", ms=10)
axs[1].set(xlabel="x", ylabel="v", title="v on the horizontal centerline")
plt.tight_layout(); plt.show()
""")
v.code("""
fig, axs = plt.subplots(1, 2, figsize=(13, 3.8))
d = by["Cylinder Re 40: wake length"].details
axs[0].plot(d["x"], d["u"]); axs[0].axhline(0, color="k", lw=0.6)
axs[0].set(xlabel="x / D", ylabel="u / U", title="Re 40: centerline velocity behind the cylinder")
d = by["Cylinder Re 100: mean drag"].details
axs[1].plot(d["t"], d["cl"]); axs[1].set(xlabel="t U / D", ylabel="Cl", title="Re 100: lift (vortex shedding)")
plt.tight_layout(); plt.show()
d = by["Wing in ground effect: trend"].details
plt.figure(figsize=(5, 3.5)); plt.plot(d["h_over_c"], d["ClA"], "o-"); plt.xlabel("h / c"); plt.ylabel("downforce coefficient")
plt.title("inverted NACA 4412 over a moving ground"); plt.gca().invert_xaxis(); plt.show()
""")
v.md("## Summary")
v.code("""
for cat in ("code verification", "validation"):
    sub = df[df.category == cat]
    print(f"{cat}: {(sub['pass'] == 'PASS').sum()} / {len(sub)} passed")
display(Markdown(markdown(results)))
""")
v.write(ROOT / "notebooks" / "cfd_verification.ipynb")
