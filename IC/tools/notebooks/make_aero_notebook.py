"""Writes notebooks/aerodynamics.ipynb (run: python tools/notebooks/make_aero_notebook.py)."""
import sys
import nbformat as nbf
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import nb_common as NC  # noqa: E402

C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# CT-17IC aerodynamics: attitude-sensitive aero in the lap simulation
**Front wing + rear wing + body, coupled to the suspension (`fsae_vd`) and powertrain (`fsae_pt`) models, checked by a transient chassis and by the multibody events.**

""" + NC.usage("8 min (4 min with `RUN_SWEEPS` and `RUN_TRANSIENT` off)", "results/aerodynamics/<date_time>/", laps="qss") + r"""

Chain: *aero binder (CFD split, coast-down, CoP) → component aero model → fixed point with ride height / pitch / roll / body slip in every vehicle state → GGV → the four events gear by gear → aero channels, wing loads, energy → aero variants and design sweeps → transient multibody (pitch, roll, yaw dynamics) vs the quasi-steady laps and the Michigan logs → crosswind.*

What the aero model includes (`fsae_vd/aero.py`):

| effect | how |
|---|---|
| downforce / drag per component | binder 3D CFD split (AB22), whole car scaled to the coast-down CL 1.81 / CD 1.10 (AB38) at 45 mph, at the ride height the car has at 45 mph |
| balance | downforce CoP 56.2 % front (AB8) sets the body's center of pressure; drag acts at each component's height, so the **drag moment unloads the front axle** |
| heave + pitch | the front wing runs in **ground effect** (CL vs h/c); nose-down pitch raises every wing's angle of attack (saturating) |
| roll | each wing = two halves; roll moves them toward / away from the ground; in a turn the **outer half is faster** → aero rolling moment |
| yaw | every component sees its own flow angle β + x·κ (curved flow): **front wing from inside the turn, rear wing from outside**; downforce falls and drag rises with angle²; endplates/body give side force and an aero yaw moment that enters the axle yaw balance |
| DRS | rear-flap what-if (AB27; not on the car) |
| air density | from the Michigan ambient (95.9 kPa, 25 °C) |

Values tagged **ASSUMED** / **RENDER** in `configs/ct17_baseline.yaml` (`aero:` section) are estimates; the last section lists what to measure. Every figure and table of a run goes to `results/aerodynamics/<date_time>/` (`results/aerodynamics/latest` = the newest run).
""")
code(r"""
# --- 0. setup ------------------------------------------------------------------
import sys, pathlib, warnings, time, contextlib, io
ROOT = pathlib.Path.cwd().resolve()
if ROOT.name == "notebooks":
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, matplotlib.pyplot as plt
import fsae_vd as vd
import fsae_pt as fp
from fsae_vd import aero, aero_study as AS, multibody as mb, plots_aero as pa
from fsae_vd.track import straight, circle
from fsae_vd.units import G0, LBF
pd.set_option("display.width", 220, "display.max_columns", 40, "display.precision", 3)

# ============================ SETTINGS: everything meant to be changed is in this cell ====================
RUN_SWEEPS = True        # ClA x CdA map, balance and wing-height sweeps (~2 min)
RUN_TRANSIENT = True     # multibody check of every event (~20 s) and the crosswind study (~1 min)
DRIVER_LEVEL = 0.98      # transient driver: fraction of the quasi-steady speed profile
""" + NC.MB_SETTINGS + NC.run_setup("aerodynamics"))
NC.tracks_section(md, code)

md("""
## 1. The calibrated car
`fp.calibrate.build_car` identifies the powertrain from the Michigan logs and takes the stored tire grip (`tires.lambda_mu` 0.6385: the corner multibody model's steady limit on the driven skidpad circle = the logged 5.092 s, **with the full aero model in the loop**, so grip is not asked to cover for aero; each lap model has its own ratio on top). Everything below holds that grip constant.
""")
code(r"""
with contextlib.redirect_stdout(io.StringIO()):          # (libxrk prints unit warnings)
    cfg, ptc, logs, info = fp.calibrate.build_car(ROOT, verbose=False, **TS.build_car_kwargs())
print(f"grip lambda_mu = {cfg.tires.lambda_mu:.3f},  air density {cfg.aero.rho:.4f} kg/m^3")
veh = fp.PTVehicle(cfg, ptc)
for w in veh.warnings: print("note:", w)
display(veh.aero_model.table().round(3))
display(aero.binder_reference(veh).round(3))
""")
md("""
**Read this table first.** The model reproduces the coast-down CL / CD at 45 mph by construction and lands within ~2–4 % of the 3D CFD. The AB8 / B65 *35 mph* axle loads (62.16 + 48.84 lbf) imply ClA ≈ 3.3 m², 65 % more than the coast-down and CFD: they are used only for the balance (56.2 % front), not the magnitude.
""")

md("## 2. The aero model")
code(r"""
save(pa.components(veh, v=20.0), "components")
save(pa.speed_sweep(veh), "speed_sweep")
""")
md("""
* **Drag moment.** The rear wing's drag acts ~0.9 m above the ground. Its pitching moment moves load from the front to the rear axle, so the *front-axle share* of the aero load (dashed) is well below the downforce center of pressure (solid) and below the static weight distribution: **at speed the aero package adds understeer**.
* The car squats more at the rear than the front under aero load → slight nose-up pitch with speed, which reduces wing incidence.
""")
code(r"""
save(pa.attitude_sensitivity(veh, v=20.0), "attitude_sensitivity")
""")
md("""
Columns: **heave** (front wing closer to the ground, along the ground-effect curve), **pitch** (incidence and front-wing height), **roll** (wing halves at different heights), **body slip** in a straight line (crosswind-like yaw), and **curvature** (yaw rate: curved flow plus the cornering body slip). Bottom row: balance.
""")

md("## 3. The four events (quasi-steady, gear by gear, aero in every state)\nThe archived quasi-steady solver: what the variants and sweeps of sections 4 and 5 run many times. The same events on the multibody model are in section 7.")
code(r"""
res = fp.run_events_pt(cfg, ptc, veh=veh)
tracks = fp.make_tracks(cfg)
tracks["acceleration"] = res.laps["acceleration"].track
tracks["skidpad"] = res.laps["skidpad"].track if res.laps["skidpad"].track.x is not None else circle(cfg.events.skidpad_radius, 0.25)
laps = {e: res.laps[e] for e in ("acceleration", "skidpad", "autocross", "endurance") if e in res.laps}
display(res.table().round(3))
summ = AS.lap_summary(veh, laps); display(summ.round(3))
save_table(summ, "aero_lap_summary")
""")
md("### Every track in the track set\nOne lap of each track file with the full aero model in every state; aero summary per track.")
code(r"""
laps_all = nu.laps_on_tracks(veh, res.tggv, TRACKS, solver="pt", tables=res.tables)
display(save_table(nu.lap_table(laps_all).round(2), "laps_every_track"))
summ_all = AS.lap_summary(veh, laps_all); display(save_table(summ_all.round(3), "aero_summary_every_track"))
save(nu.plot_lap_speeds(laps_all), "laps_every_track");
""")
code(r"""
for e, lap in laps.items():
    save(pa.event_traces(veh, lap, title=f"{e}: aero along the run"), f"traces_{e}")
""")
code(r"""
for e in ("autocross", "endurance", "skidpad"):
    if e in laps:
        save(pa.track_maps(veh, laps[e], title=f"{e}: where the aero works"), f"map_{e}")
save(pa.ground_effect(veh, laps), "ground_effect")
save(pa.aero_map(veh, 20.0, laps), "aero_map")
""")
md("### Wing loads and energy")
code(r"""
wl = AS.wing_loads(veh, laps); display(wl.round(1)); save_table(wl, "wing_loads")
save(pa.wing_loads(wl), "wing_loads")
en = {e: AS.energy(veh, lap) for e, lap in laps.items()}
display(pd.DataFrame(en).T.round(1))
save(pa.lap_energy(en), "energy")
""")

md("""
## 4. What the aero package and the new model are worth
* **wings off** — body only, scaled to the wings-off coast-down (CL −0.104, CD 0.58), wing mass (28.5 lb) removed and the CG lowered.
* **constant aero (old model)** — the same ClA / CdA / balance, but fixed: no ride height, pitch, roll, yaw or drag moment.
* **full attitude model** — this model.
* **full + DRS** — rear flap opened on straights (what-if; the binder says DRS was not fitted).
""")
code(r"""
var_cfgs = AS.variants(cfg)
var_table, var_res = AS.compare(var_cfgs, ptc, tracks)
display(var_table[["acceleration_s", "skidpad_s", "autocross_s", "endurance_lap_s", "dynamic_pts"]].round(3))
save_table(var_table, "aero_variants")
save(pa.variant_bars(var_table), "variants")
save(pa.ggv_compare({k: fp.PTVehicle(c, ptc) for k, c in var_cfgs.items() if "DRS" not in k}), "ggv_variants")
""")

md("## 5. Design studies")
code(r"""
if RUN_SWEEPS:
    t0 = time.time()
    grid = AS.sweep_cla_cda(cfg, ptc, tracks, k_lift=(0.5, 0.75, 1.0, 1.25, 1.5), k_drag=(0.6, 0.8, 1.0, 1.2, 1.4))
    save_table(grid, "sweep_cla_cda", index=False)
    area = cfg.aero.reference_area
    extra = {"binder 3D CFD": (1.8441 * area, 1.1417 * area), "binder 4-element 2D goal": (2.575 * area, 1.64 * area),
             "binder 3-element": (2.06 * area, 1.59 * area), "DRS open (AB27)": (1.259 * area, 0.954 * area)}
    save(pa.cla_cda_map(grid, current=(cfg.aero.calib_ClA, cfg.aero.calib_CdA), extra_points=extra), "cla_cda_map")
    print(f"{len(grid)} cars in {time.time() - t0:.0f} s")
""")
md("Left: total dynamic points (efficiency included: drag costs fuel). Dotted lines: constant L/D. Right: which events pay for drag and which gain from downforce.")
code(r"""
if RUN_SWEEPS:
    bal = AS.sweep_balance(cfg, ptc, tracks)
    save_table(bal, "sweep_balance", index=False)
    save(pa.sweep_lines(bal, "front_fraction", "downforce CoP, front fraction", "Aero balance",
                        mark=cfg.aero.calib_front_fraction), "sweep_balance")
    fwc = AS.sweep_fw_clearance(cfg, ptc, tracks)
    save_table(fwc, "sweep_fw_clearance", index=False)
    save(pa.sweep_lines(fwc, "fw_clearance_mm", "front-wing static ground clearance [mm]", "Front-wing height",
                        mark=fwc.attrs["design_mm"]), "sweep_fw_clearance")
    display(bal[["front_fraction", "skidpad_s", "autocross_s", "endurance_lap_s", "dynamic_pts"]].round(3))
    display(fwc[["fw_clearance_mm", "skidpad_s", "autocross_s", "endurance_lap_s", "dynamic_pts"]].round(3))
""")

md("""
## 6. Transient chassis check: pitch, roll and yaw dynamics
The quick time-domain chassis (seconds per lap) that follows the quasi-steady speed profile with a driver: it shows what the aero does while the car pitches, rolls and yaws, and it can take wind. The optimal laps of the multibody model are in section 7.

`fsae_vd.multibody.Chassis`: planar motion (u, v, yaw rate), sprung heave / pitch / roll with the springs, ARBs, dampers and anti geometry, tire slip lag (relaxation length), the same tires and aero (aero evaluated at the instantaneous ride heights, roll, body slip and yaw rate), and a path-following driver at 98 % of the quasi-steady speed profile with ideal traction control. Inertias are estimated (wings included) until CAD values are entered.
""")
code(r"""
if RUN_TRANSIENT:
    t0 = time.time()
    trs = mb.run_all(veh, laps, tracks, driver_level=DRIVER_LEVEL)
    tsum = pd.DataFrame({e: r.summary for e, r in trs.items()}).T
    display(tsum.drop(columns=["aero_balance_range"]).round(3))
    save_table(tsum, "transient_summary")
    for e, r in trs.items():
        save_table(r.df, f"transient_{e}", sub="channels", index=False)
        save(pa.transient_compare(r), f"transient_{e}")
    save(pa.transient_overview(trs), "transient_overview")
    print(f"transient runs in {time.time() - t0:.0f} s;", trs[next(iter(trs))].notes[:3])
""")
md("### Body rates against the Michigan logs")
code(r"""
ax_logs = sorted((ROOT / "data/logs").glob("*AutoX*.xrk"))
if RUN_TRANSIENT and ax_logs and "autocross" in trs:
    with contextlib.redirect_stdout(io.StringIO()):
        lg = pd.concat([AS.logged_rates(p) for p in ax_logs], ignore_index=True)
    save(pa.rates_vs_log(trs["autocross"], lg), "rates_vs_log")
    sim = trs["autocross"].df
    cmp_ = pd.DataFrame({
        "logged p95": [lg[k].abs().quantile(0.95) for k in ("yaw_rate", "roll_rate", "pitch_rate")],
        "model p95": [np.degrees(sim.yaw_rate.abs()).quantile(0.95), sim.roll_rate.abs().quantile(0.95),
                      sim.pitch_rate.abs().quantile(0.95)]}, index=["yaw rate [deg/s]", "roll rate [deg/s]", "pitch rate [deg/s]"])
    display(cmp_.round(2))
""")
md("""
### Tire cornering stiffness check
The baseline uses `cornering_stiffness_per_load = 25 /rad` (typical FSAE, peak slip ~8–10°). The TTC fit gave 12.9 /rad: the rear tires then reach peak force only near 20° slip, the car runs 12–13° body slip at the limit and the endurance transient lap has a rear slide. Both are shown (grip re-calibrated to the skidpad for each):
""")
code(r"""
if RUN_TRANSIENT:
    rows = []
    for cpl in (12.9, cfg.tires.cornering_stiffness_per_load):
        c2 = cfg.copy(); c2.tires.cornering_stiffness_per_load = cpl
        with contextlib.redirect_stdout(io.StringIO()):
            c2, lam = fp.calibrate.grip_to_skidpad(c2, ptc, 5.092)
        v2 = fp.PTVehicle(c2, ptc); r2 = fp.run_events_pt(c2, ptc, veh=v2)
        for e in ("autocross", "endurance"):
            t2 = mb.Chassis(v2, driver_level=DRIVER_LEVEL).run(tracks[e], r2.laps[e], v0=1.0 if e == "autocross" else None)
            ch2 = AS.lap_channels(v2, r2.laps[e])
            rows.append({"C_alpha/Fz [1/rad]": cpl, "lambda_mu": lam, "event": e, "quasi-steady [s]": r2.laps[e].time,
                         "transient [s]": t2.summary["time_s"], "max body slip QSS [deg]": ch2.beta_deg.abs().max(),
                         "max body slip transient [deg]": t2.summary["max_beta_deg"],
                         "max |rear-wing yaw| [deg]": ch2.rear_wing_yaw_deg.abs().max()})
    display(pd.DataFrame(rows).round(3))
""")

md("""
### Crosswind (yaw from the wind)
The quasi-steady lap cannot include wind (aero would depend on the heading). The transient model can: the air velocity is the car's velocity minus the wind, so the car's aero yaw angle and dynamic pressure change around the lap. Read the differences between directions, not the absolute times.
""")
code(r"""
if RUN_TRANSIENT and "endurance" in laps:
    rows = []
    for w in (0.0, 5.0):
        for d in ((0,) if w == 0 else (0, 90, 180, 270)):
            vw, rw = veh, res
            r = mb.Chassis(vw, driver_level=DRIVER_LEVEL, wind=(w, d)).run(tracks["endurance"], rw.laps["endurance"])
            rows.append({"wind_mps": w, "direction_deg": d, "time_s": r.summary["time_s"],
                         "mean_downforce_N": r.df.aero_F.mean(), "max_beta_air_deg": r.df.beta_air_deg.abs().max()})
    cw = pd.DataFrame(rows); display(cw.round(3)); save_table(cw, "crosswind", index=False)
    calm = cw.loc[cw.wind_mps == 0].iloc[0]
    cw_plot = pd.concat([cw[cw.wind_mps > 0]] + [calm.to_frame().T.assign(direction_deg=d) for d in (0, 90, 180, 270)])
    save(pa.crosswind(cw_plot.sort_values(["wind_mps", "direction_deg"])), "crosswind")
""")

NC.predictive_section(md, code, cfg="cfg", ptc="ptc", qss="res", number="7. ")
md("""
## 8. Data that would firm up the model (largest effect first)
1. **Front-wing ground clearance** (static, measured) and a **CFD ride-height / pitch sweep** of the front wing → replaces the published ground-effect shape (`aero.ground_effect`) and `dClA_dalpha`.
2. **Tire cornering stiffness** — the baseline assumes 25 /rad; the TTC Round 8 fit to the CT17 tire (vehicle_dynamics notebook, 43075 LC0 on a 7 in rim) gives ~36 /rad at 1000 N. It sets the body slip angle, so the wings' yaw angles and the tire cornering drag.
3. **CFD at yaw** (e.g. 0 / 5 / 10°) for each wing → `yaw_loss_10deg`, `side_area`; and the **heights of the drag centers** (`z`) — the drag moment is the biggest new effect on balance.
4. **Measured CoP** — the AB8 35 mph axle loads (111 lbf) disagree with the coast-down (ClA 2.0 → 66 lbf at 35 mph); repeating the strain-gauge coast-down with the axle split gives the balance directly.
5. **Yaw, roll, pitch inertias** from CAD (`mass.yaw_inertia`, `roll_inertia`, `pitch_inertia`) for the transient model.
6. **Damper pots** on the logger → ride height vs speed on the straights checks the downforce and its split on track.
7. **Coast-down table (AB38)**: D = 303 N does not equal M·a − Frr with M = 216.3 kg (gives 272 N), and 216.3 kg is below the car + driver mass — check which mass was used.
""")
code(r"""
save_table(var_table.round(4), "aero_variants")
for e, lap in laps.items():
    save_table(AS.lap_channels(veh, lap), f"aero_channels_{e}", sub="channels", index=False)
""")
NC.finish(code)

nb = nbf.v4.new_notebook()
nb["cells"] = C
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = Path(__file__).resolve().parents[2] / "notebooks" / "aerodynamics.ipynb"
nbf.write(nb, out)
print("wrote", out)
