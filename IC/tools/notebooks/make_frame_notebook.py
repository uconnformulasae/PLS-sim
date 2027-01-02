"""Writes notebooks/frame.ipynb (run: python tools/notebooks/make_frame_notebook.py)."""
from pathlib import Path

import nbformat as nbf

import nb_common as NC

C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# CT-17IC — spaceframe and the lap
**The frame alone: its tubes read from the CAD, its mass and stiffness from a beam model, and what both do to the four events.**

""" + NC.usage("3 min", "results/frame/<date_time>/", laps="qss-only") + r"""

Chain: *`A13-17IC Spaceframe.SLDPRT` → tube centerlines, sizes and walls (`fsae_frame/tubes.py`) → checked against the suspension hard points → mass, CG, inertia → beam finite-element model twisted between the axles (`fsae_frame/model.py`) → the frame's torsional stiffness and mass put into the lap simulation (`fsae_frame/lapsim.py`, `fsae_vd`) → which tubes to change.*

| piece | file |
|---|---|
| tubes from the SolidWorks part (no SolidWorks needed) | `fsae_frame/tubes.py`, `tools/cad/sw_read.py` |
| nodes, beam elements, torsion test, mass properties | `fsae_frame/model.py` |
| frame → vehicle model, sweeps | `fsae_frame/lapsim.py`, `Vehicle.elastic_share_front` |
| command line | `tools/cad/frame.py tubes / register / report` |
| tests | `tests/test_frame.py` |
| results of a run | `results/frame/<date_time>/` (`results/frame/latest` = the newest) |

**What the model is and is not.** Every tube is a beam (axial, torsion, bending) rigidly welded at the nodes; material 4130 steel (E 205 GPa). The engine, floor, firewall and body panels are not in it, and welds, tabs and brackets carry no mass, so the stiffness is that of the bare frame and the mass is the tubes only. Treat the stiffness as a comparison between frames first and an absolute number second, until a twist test on the real frame calibrates it (section 7).
""")
code(r"""
# --- 0. setup ------------------------------------------------------------------
import sys, pathlib, warnings, contextlib, io, math
ROOT = pathlib.Path.cwd().resolve()
if ROOT.name == "notebooks":
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools" / "cad"))
warnings.filterwarnings("ignore")
%matplotlib inline
import numpy as np, pandas as pd, matplotlib.pyplot as plt
import fsae_vd as vd
import fsae_pt as fp
import fsae_frame as FF
from fsae_frame import lapsim as FL, plots as FP
from fsae_frame.tubes import INCH, Tube
pd.set_option("display.width", 220, "display.max_columns", 40, "display.precision", 3)

# ============================ SETTINGS: everything meant to be changed is in this cell ====================
FRAME_CAD = ROOT / "data" / "cad" / "A13-17IC Spaceframe.SLDPRT"                    # re-read when present; otherwise the saved tube list is used
TUBE_LIST = ROOT / "data" / "frame" / "ct17_spaceframe_tubes.csv"
HARDPOINTS = (ROOT / "data" / "hardpoints" / "CT17_front.csv", ROOT / "data" / "hardpoints" / "CT17_rear.csv")
STIFFNESS_SWEEP = [300, 600, 1000, 1500, 2500, 4000, 8000, np.inf]  # frame torsional stiffness [N*m/deg], inf = rigid
MASS_SCALE = [0.8, 0.9, 1.0, 1.1, 1.2]                             # frame mass relative to the CAD
C_BLUE, C_ORANGE, C_AQUA, C_INK2 = "#2a78d6", "#eb6834", "#1baf7a", "#52514e"
""" + NC.run_setup("frame"))

md("""
## 1. Tubes from the CAD
The SolidWorks part stores the mesh it draws on screen, one patch per CAD face with surface normals. A point on a tube's outer surface moved inward along its normal by the tube radius lands on the centerline, for straight tubes and bends alike; the coaxial bore gives the wall. Square tubes are found from their four corner fillets. `tools/cad/frame.py tubes <part>` writes the list to `data/frame/`.
""")
code(r"""
if FRAME_CAD.exists():
    from sw_read import SwFile
    mesh = next(iter(SwFile(FRAME_CAD).meshes().values()))
    cad_tubes = FF.extract_tubes(mesh)
    FF.save_tubes(cad_tubes, TUBE_LIST, note=f"{FRAME_CAD.name}, part axes (x across, y up, z forward; origin front axle center on the ground), meters")
    cad_mass = 7850 * mesh.volume()
    print(f"read {FRAME_CAD.name}: {len(mesh.faces)} CAD faces -> {len(cad_tubes)} tube pieces; CAD solid volume {1e6 * mesh.volume():.0f} cm^3 = {cad_mass:.1f} kg as steel")
else:
    cad_mass = None
    print(f"{FRAME_CAD.name} not here: using {TUBE_LIST.relative_to(ROOT)}")
tubes = FF.to_car(FF.load_tubes(TUBE_LIST))          # car axes: x rearward from the front axle, y right, z up
s = FF.summary(tubes)
sizes = pd.DataFrame([{"shape": k[0], "size_in": k[1], "wall_in": k[2], "pieces": v[0], "length_m": v[1], "mass_kg": v[2]}
                      for k, v in sorted(s["sizes"].items())])
sizes.loc[len(sizes)] = {"shape": "total", "size_in": np.nan, "wall_in": np.nan, "pieces": s["count"], "length_m": s["length"], "mass_kg": s["mass"]}
display(save_table(sizes.round(3), "tube_sizes", index=False))
save(FP.frame_views(tubes, title="CT-17IC spaceframe: tubes by size (line width = tube size)"), "frame_tubes");
""")

md("""
## 2. Does the frame sit where the suspension expects it?
The chassis-side suspension points come from the OptimumK hard-point exports (`data/hardpoints/`), measured from the front axle center on the ground. If the frame CAD uses the same datum, every pickup lies a tab's length from a tube with no shift at all. That is the check that lets the frame (and the nose, drawn in the same CAD datum) be placed in the CFD model without a tape measure.
""")
code(r"""
pickups = FF.load_pickups(*HARDPOINTS)
reg = FF.register(tubes, pickups)
print(f"{len(pickups)} pickups; distance to the nearest tube centerline with no shift: rms {1e3 * reg['rms_no_shift']:.1f} mm, "
      f"largest {1e3 * max(reg['distance'].values()):.1f} mm")
print(f"best shift of the hard points: {1e3 * reg['shift_x']:+.1f} mm fore-aft, {1e3 * reg['shift_z']:+.1f} mm vertical "
      f"(rms then {1e3 * reg['rms_best']:.1f} mm) -> the two share one datum")
save_table(pd.Series(reg["distance"], name="distance_m").to_frame(), "pickup_distance")
save(FP.frame_views(tubes, pickups=pickups, title="Suspension chassis pickups on the frame"), "frame_pickups");
""")

md("""
## 3. Mass, center of gravity, inertia
Tubes only (thin rods of their real section). Pieces overlap a little where they meet, so the sum runs a few percent above the CAD solid; welds, tabs and brackets add back about as much on a real frame.
""")
code(r"""
frame = FF.FrameModel(tubes, pickups)
mp = frame.mass_properties()
with contextlib.redirect_stdout(io.StringIO()):
    cfg, ptc, logs, info = fp.calibrate.build_car(ROOT, verbose=False, **TS.build_car_kwargs())
L = cfg.geometry.wheelbase
car_x = (1 - cfg.mass.front_weight_fraction) * L
props = pd.DataFrame({
    "frame": {"mass_kg": mp["mass"], "cg_x_behind_front_axle_m": mp["cg"][0], "cg_height_m": mp["cg"][2],
              "roll_inertia_kgm2": mp["Ixx_roll"], "pitch_inertia_kgm2": mp["Iyy_pitch"], "yaw_inertia_kgm2": mp["Izz_yaw"]},
    "car with driver": {"mass_kg": cfg.mass.total, "cg_x_behind_front_axle_m": car_x, "cg_height_m": cfg.mass.cg_height,
                        "roll_inertia_kgm2": cfg.mass.roll_inertia, "pitch_inertia_kgm2": cfg.mass.pitch_inertia,
                        "yaw_inertia_kgm2": cfg.mass.yaw_inertia}})
display(save_table(props, "mass_properties"))
print(f"the frame is {100 * mp['mass'] / cfg.mass.total:.0f} % of the car with driver"
      + (f"; CAD solid {cad_mass:.1f} kg" if cad_mass else ""))
print(f"its CG is {1e3 * (mp['cg'][2] - cfg.mass.cg_height):+.0f} mm from the car's in height and "
      f"{1e3 * (mp['cg'][0] - car_x):+.0f} mm in x (+ = behind)")
""")

md("""
## 4. Beam model and the twist test
Tubes become beam elements between nodes: a tube that ends on the side of another splits it there, and ends within 22 mm of each other are one welded node. Each suspension pickup hangs on the nearest tube through a short stiff link, standing in for its tab.

**Twist test:** the rear A-arm pickups are held, the front A-arm pickups get equal and opposite vertical loads left and right (1000 N·m), and the stiffness is that moment over the twist of the front pickups. This is what a twist fixture bolted to the suspension points measures.
""")
code(r"""
pieces, free = frame.connectivity()
tt = frame.torsion_test()
K_FRAME = tt["stiffness_per_deg"]
print(f"{len(frame.tubes)} tube pieces -> {len(frame.nodes)} nodes, {len(frame.elements)} beam elements, {pieces} connected piece, {len(free)} free tube ends")
print(f"torsional stiffness between the axles: {K_FRAME:.0f} N*m/deg   ({K_FRAME / mp['mass']:.0f} N*m/deg per kg of frame)")
print(f"twist under 1000 N*m: {tt['twist_deg']:.3f} deg; strain energy / external work = {tt['work_check']:.6f}")
u = tt["u"]
scale = 0.04 / np.abs(u[:, :3]).max()
save(FP.frame_views(tubes, displaced=(frame, u, scale), pickups=pickups,
                    title=f"Twist test: deformed shape (orange, x{scale:.0f}); rear pickups held, front pickups loaded"), "twist_deformed");
""")
md("""
### Which tubes carry the twist
Share of the strain energy in each tube. A tube with a large share is working hard: making it stiffer raises the frame's stiffness most. A tube with almost none is along for the ride in torsion (it may still be there for the rules, for bending, or to hold something).
""")
code(r"""
tab = frame.tube_table(tt["energy_by_tube"])
tab["energy_per_kg"] = tab["energy_share"] / tab["mass_kg"]
save_table(tab.round(4), "tubes_twist_energy", index=False)
display(tab.sort_values("energy_share", ascending=False).head(12).round(3))
save(FP.frame_views(tubes, values=100 * tab["energy_share"].to_numpy(), label="share of twist strain energy [%]", cmap="YlOrRd",
                    title="Where the twist is carried"), "twist_energy");
by = tab.assign(region=pd.cut(tab["x_mid"], [-1, -0.05, 0.3, 0.95, 2.0], labels=["front bay (bulkhead - front axle)", "front hoop bay", "cockpit", "engine bay"]))
reg_tab = by.groupby("region", observed=True).agg(mass_kg=("mass_kg", "sum"), energy_share=("energy_share", "sum"))
reg_tab["share_per_kg"] = reg_tab["energy_share"] / reg_tab["mass_kg"]
display(save_table(reg_tab.round(3), "twist_energy_by_region"))
""")

md("""
## 5. Into the lap: stiffness
In the vehicle model the frame is a torsion spring between the front and rear roll stiffness. The roll moment enters each end in proportion to the weight it carries; a rigid frame hands it all to the springs and bars to share out as set up, a soft one passes on only part. So a soft frame pulls the lateral load-transfer split towards the weight distribution, and a spring or bar change does less than intended.

* **roll authority** = how much of the set-up's intended shift of the split (away from the weight distribution) survives: 1 = rigid frame.
* The usual target is a frame several times stiffer than the car's total roll stiffness.
""")
code(r"""
veh = fp.PTVehicle(cfg, ptc)
K_ROLL = (veh.Kf + veh.Kr) * math.pi / 180
print(f"roll stiffness: front {veh.Kf * math.pi / 180:.0f} + rear {veh.Kr * math.pi / 180:.0f} = {K_ROLL:.0f} N*m/deg; "
      f"frame {K_FRAME:.0f} N*m/deg = {K_FRAME / K_ROLL:.1f} x")
ks = sorted(set(STIFFNESS_SWEEP + [K_FRAME]))
sw = FL.stiffness_sweep(cfg, ptc, ks)
sw["this_frame"] = np.isclose(sw["frame_Nm_per_deg"], K_FRAME)
rigid = sw.iloc[-1]
for c_ in ("skidpad_s", "autocross_s", "endurance_lap_s", "dynamic_pts"):
    sw["d_" + c_] = sw[c_] - rigid[c_]
show = ["frame_Nm_per_deg", "frame_over_roll_stiffness", "elastic_share_front", "roll_authority", "skidpad_s", "autocross_s",
        "endurance_lap_s", "dynamic_pts", "d_autocross_s", "d_dynamic_pts", "this_frame"]
display(save_table(sw[show].round(4), "stiffness_sweep", index=False))

fig, axs = plt.subplots(1, 3, figsize=(16, 4.3), constrained_layout=True)
fin = sw[np.isfinite(sw["frame_Nm_per_deg"])]
for ax, col, lab in zip(axs, ("roll_authority", "d_autocross_s", "d_dynamic_pts"),
                        ("roll authority [-]", "autocross time vs rigid [s]", "dynamic points vs rigid")):
    ax.plot(fin["frame_Nm_per_deg"], fin[col], "-o", color=C_BLUE, ms=4)
    ax.axvline(K_FRAME, color=C_ORANGE, lw=1.2, ls="--", label=f"this frame ({K_FRAME:.0f})")
    ax.axvline(K_ROLL, color=C_INK2, lw=0.8, ls=":", label=f"roll stiffness ({K_ROLL:.0f})")
    ax.set_xscale("log"); ax.set_xlabel("frame torsional stiffness [N*m/deg]"); ax.set_ylabel(lab)
    ax.grid(True, color="#e4e3df", lw=0.6); ax.legend(fontsize=8, frameon=False)
    for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
fig.suptitle("Frame torsional stiffness in the lap simulation", fontsize=11, x=0.01, ha="left")
save(fig, "stiffness_sweep");
""")
md("""
### Does a set-up change still work?
Stiffen the front roll stiffness by 25 % and see how far the front share of the load transfer moves on each frame, against a rigid frame.
""")
code(r"""
ba = FL.balance_authority(cfg, ptc, ks, d_front_bar=0.25)
ba["this_frame"] = np.isclose(ba["frame_Nm_per_deg"], K_FRAME)
display(save_table(ba.round(4), "balance_authority", index=False))
row = ba[ba["this_frame"]].iloc[0]
print(f"on this frame a +25 % front roll stiffness moves the split by {100 * row['moved']:.2f} points of load transfer, "
      f"{100 * row['fraction_of_rigid']:.0f} % of what it would on a rigid frame")
""")

md("""
## 6. Into the lap: mass
The same frame made lighter or heavier (thinner or thicker tubes everywhere): the car's mass, CG height and weight distribution move with it. Stiffness is left as it is here, to see the mass alone.
""")
code(r"""
ms = FL.mass_sweep(FL.with_stiffness(cfg, K_FRAME), ptc, mp, MASS_SCALE)
ref = ms[np.isclose(ms["frame_mass_kg"], mp["mass"])].iloc[0]
for c_ in ("acceleration_s", "skidpad_s", "autocross_s", "endurance_lap_s", "dynamic_pts"):
    ms["d_" + c_] = ms[c_] - ref[c_]
display(save_table(ms[["frame_mass_kg", "car_mass_kg", "cg_height_m", "front_weight_fraction", "acceleration_s", "skidpad_s",
                       "autocross_s", "endurance_lap_s", "dynamic_pts", "d_autocross_s", "d_dynamic_pts"]].round(4), "mass_sweep", index=False))
slope = np.polyfit(ms["frame_mass_kg"], ms["dynamic_pts"], 1)[0]
slope_t = np.polyfit(ms["frame_mass_kg"], ms["autocross_s"], 1)[0]
PTS_PER_KG = slope
print(f"about {slope:+.2f} dynamic points and {1e3 * slope_t:+.0f} ms of autocross per kg of frame")
""")

md("""
## 7. Stiffness for the weight: which tubes to change
Two edits of the CAD frame, each through the beam model and then the lap:

* **stiffen the workers**: the 12 tubes with the most twist energy go up one wall gauge;
* **lighten the idlers**: tubes with next to no twist energy go down one gauge, where the rules leave room. Rule-minimum sizes are not checked here: the 1 in × 0.095 hoops and the other regulated members are left alone by only touching walls of 0.065 in and thinner tubes that are not hoops or bends.

Points use the mass slope from section 6 and the stiffness sweep from section 5.
""")
code(r"""
GAUGES = [0.035, 0.049, 0.065, 0.095, 0.120]        # wall thicknesses on the shelf [in]
def regauge(t, step):
    g = min(range(len(GAUGES)), key=lambda k: abs(GAUGES[k] - t.wall / INCH))
    g2 = int(np.clip(g + step, 0, len(GAUGES) - 1))
    return Tube(t.p0, t.p1, t.od, GAUGES[g2] * INCH, t.shape, t.bend, t.member)

order = tab.sort_values("energy_share", ascending=False)["tube"].tolist()
workers = set(order[:12])
idlers = {int(r.tube) for r in tab.itertuples() if r.energy_share < 0.002 and r.wall_in <= 0.066 and not r.bend and r.length_m > 0.15}
variants = {"CAD frame": frame,
            "workers +1 gauge": frame.with_tubes(lambda t, i: regauge(t, +1) if i in workers else t),
            "idlers -1 gauge": frame.with_tubes(lambda t, i: regauge(t, -1) if i in idlers else t),
            "both": frame.with_tubes(lambda t, i: regauge(t, +1) if i in workers else regauge(t, -1) if i in idlers else t)}
rows = []
for name, fm in variants.items():
    m_ = fm.mass_properties(); k_ = fm.torsion_test()["stiffness_per_deg"]
    car = FL.with_stiffness(FL.swap_frame(cfg, mp, m_), k_)
    r = {"frame": name, "mass_kg": m_["mass"], "stiffness_Nm_per_deg": k_, "stiffness_per_kg": k_ / m_["mass"],
         "roll_authority": FL.roll_authority(veh.Kf, veh.Kr, k_ * 180 / math.pi, veh.ff)}
    r.update(FL.events(car, ptc)); rows.append(r)
var = pd.DataFrame(rows).set_index("frame")
for c_ in ("mass_kg", "stiffness_Nm_per_deg", "autocross_s", "dynamic_pts"):
    var["d_" + c_] = var[c_] - var.loc["CAD frame", c_]
print(f"{len(workers)} worker tubes, {len(idlers)} idler tubes")
display(save_table(var[["mass_kg", "stiffness_Nm_per_deg", "stiffness_per_kg", "roll_authority", "autocross_s", "dynamic_pts",
                        "d_mass_kg", "d_stiffness_Nm_per_deg", "d_autocross_s", "d_dynamic_pts"]].round(4), "frame_variants"))
""")

md("""
## 8. Read this before using the numbers
* **Bare frame.** The engine bolted between its mounts, the floor and firewall panels all add torsional stiffness that is not modeled; a real twist test usually reads higher than a bare beam model in the engine bay and lower at the joints (welds and tabs are not rigid). One measured twist test on the frame calibrates the number.
* **Where the load goes in.** The twist is applied at the A-arm pickups. The spring and bar loads actually enter at the rocker and damper mounts; a test through those points can read lower.
* **Lap-time effect is steady-state.** The lap simulation sees the frame through the load-transfer split only. What a soft frame costs in transient response and in how predictably the car answers a set-up change is not in the lap time; the *roll authority* figure is the better guide to that.
* **Mass is tubes only.** No welds, tabs, brackets, mounts or paint.

**Frame data still needed**
1. A measured twist test (moment and twist between the axles): calibrates the stiffness.
2. The weighed bare frame: calibrates the mass (and says how much is tabs and brackets).
3. Tube material and any heat-treated or non-4130 members.
4. Engine mounting stiffness if the engine is to be counted as structure.
5. Body-panel CAD behind the front hoop (for the CFD body, which is still the frame's envelope there).
""")

nb = nbf.v4.new_notebook()
nb["cells"] = C
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = Path(__file__).resolve().parents[2] / "notebooks" / "frame.ipynb"
nbf.write(nb, out)
print("wrote", out)
