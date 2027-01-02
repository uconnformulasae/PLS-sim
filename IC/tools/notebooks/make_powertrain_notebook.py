"""Writes notebooks/powertrain.ipynb (run: python tools/notebooks/make_powertrain_notebook.py)."""
import sys
import nbformat as nbf
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import nb_common as NC  # noqa: E402

C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))

md(NC.header(
    "CT17 powertrain: Yamaha R6, 6-speed, chain, Drexler FSAE V3 LSD",
    """
**The powertrain, coupled to the CT17 suspension / vehicle-dynamics model (`fsae_vd`).** *configs → ECU logs → identification (gearing, rolling radius, shifts, launch, engine VE / efficiency from WOT torque + MAP, cooling, fuel) → coupled car → events gear by gear → driveline, diff, loads → endurance thermal / fuel / electrical → design and setup studies*, then the same events on the multibody model.""",
    "10 to 15 min", "results/powertrain/<date_time>/", laps="qss", more="""
* The car is `configs/ct17_powertrain.yaml` (powertrain) and `configs/ct17_baseline.yaml` (suspension, tires, mass, aero); change parts there or with `ptc.set(...)` / `cfg.set(...)` in section 1.
* Values tagged **PT<n>** come from the CT-17 IC Powertrain Design Binder (Michigan 2026), page *n*; **LOG** from the 2026 logs; **ASSUMED** are estimates (`ptc.assumed_report()` lists them in section 1).
* Section 3 redoes the identification step by step so each fit can be seen. It ends with the same car as `fp.calibrate.build_car` (the car every other notebook, the website and the multibody model use): the table at the end of section 3 checks that.
* Needs the AiM logs in `data/logs` (not in git): sections 2 and 3 identify the car from them. Without the logs, use `fp.calibrate.build_car(ROOT)`, which falls back to the stored values, as the other notebooks do.
"""))
code(r"""
# --- 0. setup ------------------------------------------------------------------
import sys, pathlib, warnings
ROOT = pathlib.Path.cwd().resolve()
if ROOT.name == "notebooks":
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore", category=RuntimeWarning)
import numpy as np, pandas as pd, matplotlib.pyplot as plt
import fsae_vd as vd
import fsae_pt as fp
from fsae_pt import identify as idf, plots_pt as pp, sweep
from fsae_vd import plots as vdplots
from fsae_vd.units import parse_quantity as Q, G0
pd.set_option("display.width", 220, "display.max_columns", 40, "display.precision", 3)

LOG_DIR = ROOT / "data" / "logs"

# ============================ SETTINGS: everything meant to be changed is in this cell ====================
TRACK_CALIBRATE = True          # True: scale the dyno engine by the torque the car delivered on track (logs)
                                # False: the engine exactly as on the motor dyno (design / "what the engine can do")
REFIT_COOLING = False           # False: the stored cooling fit (both 2026 endurance stints, GPS dropouts repaired)
                                # True: refit heat to coolant and core UA on the endurance logs here and use that
""" + NC.MB_SETTINGS + NC.run_setup("powertrain"))
NC.tracks_section(md, code)

md("## 1. Configuration — suspension car + powertrain\nChange parts here. Units may be strings.")
code(r"""
cfg = vd.load_config(ROOT / "configs/ct17_baseline.yaml")          # suspension / tires / mass / aero (fsae_vd)
ptc = fp.load_pt_config(ROOT / "configs/ct17_powertrain.yaml")     # powertrain (fsae_pt)
TS.apply(cfg)                                                       # autocross / endurance tracks of TRACK_SET

# ---- examples: change any part of the powertrain (uncomment) -------------------
# ptc.set("final_drive.rear_sprocket", 31);           ptc.set("final_drive.front_sprocket", 11)
# ptc.set("gearbox.shift_rpm", 12000)                  # None = optimal
# ptc.set("gearbox.upshift_time", "60 ms")
# ptc.set("differential.preload", 30);                 ptc.set("differential.drive_ramp_deg", 40)
# ptc.set("differential.type", "spool")                # drexler | open | spool | ideal
# ptc.set("intake.restrictor_diameter", "19 mm");      ptc.set("fuel.type", "e85")
# ptc.set("engine.exhaust_primary_length", "0.55 m"); ptc.set("engine.rev_limit", 13500)
# ptc.set("cooling.core_height", "0.30 m");           ptc.set("cooling.fan_on_temp", 95)
# ptc.set("engine.crank_inertia", 0.008);              ptc.set("wheels.rear_corner_inertia", 0.17)
# cfg.set("rear.spring_rate", "275 lbf/in")            # suspension changes work exactly as in fsae_vd

display(pd.DataFrame(ptc.assumed_report(), columns=["ASSUMED value (replace when measured)", "value", "unit", "tag"]))
""")

md("## 2. Logged data (AiM + Syvecs S8)\nAll `.xrk` files in `data/logs` on one 50 Hz time base: GPS speed, RPM, gear, TPS, MAP, lambda, coolant/air temps, fuel flow, shift solenoids, battery.")
code(r"""
logs = idf.load_logs(LOG_DIR) if LOG_DIR.exists() else {}
amb = idf.ambient_from_logs(logs)            # barometric pressure = MAP with the engine stopped
idf.apply_ambient(ptc, amb); print("ambient from logs:", amb)
summary = pd.DataFrame({k: {"duration_s": d["t"].iloc[-1] - d["t"].iloc[0], "max_rpm": d["rpm"].max(),
                            "max_kph": 3.6 * d["v_s"].max(), "ECT_min": d["ect"].min(), "ECT_max": d["ect"].max(),
                            "fuel_used_L": d["fuel_used_l"].iloc[-1] - d["fuel_used_l"].iloc[0],
                            "MAP_min_kPa": d["map_Pa"].min() / 1e3} for k, d in logs.items()}).T
display(summary)
""")

md("## 3. Identification from the logs and the binder\n### 3a Gearing — which logged gear is which, and the final drive\nThe binder gives the sprockets (**11T / MJ Corse 32T**, p.55; the p.45 force table uses 30T). Only *final drive / rolling radius* is observable from rpm and GPS speed, so the logs then fix the effective rolling radius. The table lists every pair that would match the logs. The median of speed / rpm still holds the tires' drive slip (it reads as a smaller wheel), so the radius is then read at zero tire force (`idf.rolling_radius_factor`: 0.993 on the 2026 logs).")
code(r"""
gid = idf.identify_gearing(logs, ptc, cfg.tires.tire_radius)
print(f"logged gear = real gear + {gid['gear_channel_offset']}   (ratio-step fit error {gid['ratio_fit_rms_%']:.2f} %)")
display(gid["table"]); display(gid["candidates"].head(6))
idf.apply_gearing(ptc, gid, front=ptc.final_drive.front_sprocket, rear=ptc.final_drive.rear_sprocket,
                  tire_radius=cfg.tires.tire_radius)                 # binder sprockets; radius from the logs
if cfg.tires.mu0 is None:
    cfg.tires.mu0, cfg.tires.mu_fz = vd.identification.tire_from_two_points(Q("50 lbf"), 550, Q("250 lbf"), 2600)
_v = fp.PTVehicle(cfg, ptc)
rr = idf.rolling_radius_factor(logs, ptc, cfg.tires.tire_radius, _v.m, _v.resist)   # at zero tire force: the median above
if rr:                                                                               # still holds the drive slip
    ptc.wheels.rolling_radius_factor = rr["factor"]
print("using", ptc.final_drive.front_sprocket, "/", ptc.final_drive.rear_sprocket,
      f"rolling radius factor {ptc.wheels.rolling_radius_factor:.3f} (at zero tire force)")

fig, ax = plt.subplots(1, 2, figsize=(14, 4))
for name, d in logs.items():
    m = idf._steady(d)
    g = idf.real_gear(d, ptc)
    for k in range(1, 7):
        s = m & (g == k)
        ax[0].scatter(d["v_s"][s] * 3.6, d["rpm"][s], s=1, color=pp.gc(k), alpha=0.3)
v = np.linspace(0, 30, 50)
dtr = fp.Drivetrain(ptc, cfg.tires.tire_radius)
for k in range(1, 7):
    ax[0].plot(v * 3.6, dtr.rpm(v, k), color=pp.gc(k), lw=1.5, label=f"gear {k} (model)")
ax[0].set(title="Logged rpm vs GPS speed (steady samples) and model gear lines", xlabel="km/h", ylabel="rpm", ylim=(3000, 13500))
ax[0].legend(fontsize=7, ncol=2)
c = gid["candidates"].head(8)
ax[1].barh([f"{a}/{b}" for a, b in zip(c.front, c.rear)], c.radius_factor, color=pp.CAT[0], height=0.6)
ax[1].axvspan(0.95, 0.99, color=pp.GRID, alpha=0.6, lw=0, label="physical range")
ax[1].set(title="Sprocket pairs that match the logs: implied rolling radius / unloaded", xlabel="factor", xlim=(0.85, 1.05))
ax[1].legend(fontsize=8); ax[1].invert_yaxis(); fig.tight_layout(); save(fig, "id_gearing")
""")

md("### 3b Shifts and launch")
code(r"""
shift_ev, sh = idf.shift_events(logs)
print(sh)
ptc.gearbox.upshift_time = float(np.clip(sh["upshift_time_s"], 0.04, 0.25))
acc_logs = [k for k in logs if "accel" in k.lower()]
li = idf.launch_info(logs[acc_logs[-1]], ptc, cfg.tires.tire_radius)
ptc.engine.launch_rpm = float(round(li["launch_rpm"], -1))
print(f"launch rpm {li['launch_rpm']:.0f}, clutch lock-up at {li['lockup_speed_mps']:.1f} m/s")
tr_ = li["trace"]
fig, ax = plt.subplots(1, 3, figsize=(17, 3.8))
ax[0].plot(tr_["t_rel"], tr_["rpm"], color=pp.CAT[0], label="engine rpm"); ax[0].plot(tr_["t_rel"], tr_["rpm_road"], color=pp.INK2, ls="--", lw=1.2, label="road speed x ratio")
ax[0].set(title="Logged launch", xlabel="s", ylabel="rpm"); ax[0].legend(fontsize=8)
ax[1].plot(tr_["t_rel"], 100 * tr_["clutch_slip"].clip(-0.2, 1), color=pp.CAT[1]); ax[1].set(title="Clutch (+ tire) slip", xlabel="s", ylabel="%")
up = shift_ev[shift_ev["type"] == "up"]
ax[2].hist(up["duration_s"] * 1e3, bins=np.arange(0, 400, 10), color=pp.CAT[0], edgecolor="white")
ax[2].set(title="Upshift solenoid / cut duration", xlabel="ms", ylabel="count"); fig.tight_layout(); save(fig, "id_launch_shift")
""")

md("### 3c Engine and driveline — motor dyno, hub dyno, logs\n* **Driveline**: every stage loss is scaled so crank → hub efficiency equals the hub dyno (73.2 hp) / motor dyno (79.2 hp), binder p.61/63.\n* **Engine**: VE, indicated efficiency and friction are fitted to the **motor dyno** torque (at the dyno's correction ambient), the **logged MAP** and the **logged fuel flow + lambda** (at the Michigan ambient, 95.9 kPa). The model then predicts the Michigan output from physics.\n* **Track factor**: crank torque at every clean WOT sample, $T = (m_{eq}a + F_{drag} + F_{roll})\\,r$ back through the driveline, divided by the model — what the car actually delivered on track.")
code(r"""
cfg_fit = cfg.copy(); cfg_fit.tires.lambda_mu = 0.6       # the engine fit's own vehicle (as build_car); cfg keeps the stored grip
ptc, hub = idf.calibrate_driveline_to_hub(ptc, cfg.tires.tire_radius)
print("hub dyno calibration:", {k: round(v, 4) if isinstance(v, float) else v for k, v in hub.items()})
veh0 = fp.PTVehicle(cfg_fit, ptc)
for w in veh0.assumed: print("note:", w)
pts = idf.wot_points(logs, veh0, ptc)
prior = (list(ptc.engine.ve_rpm), list(ptc.engine.ve))
dyno = idf.load_dyno(ptc.engine.dyno_file)
ptc, eng_rep, _, map_bins = idf.fit_engine(ptc, pts, dyno=dyno)
veh0 = fp.PTVehicle(cfg_fit, ptc)
pts = idf.wot_points(logs, veh0, ptc)                   # logged crank torque with the calibrated driveline
tq_bins = idf.bin_points(pts, "T_crank")
tf = idf.track_torque_factor(pts, veh0)
display(pd.Series(eng_rep)); print("track torque factor:", tf)
save(pp.dyno_vs_model(ptc, dyno, tq_bins, tf["factor"]), "binder_dyno_vs_model")
if TRACK_CALIBRATE:
    ptc.engine.torque_scale = tf["factor"]
eng = fp.Engine(ptc)
unres = ptc.copy(); unres.intake.restrictor_diameter = 0.060
save(pp.engine_curves(eng, tq_bins, pts, fp.Engine(unres),
                      title=f"Engine at full throttle, Michigan ambient{' x track factor' if TRACK_CALIBRATE else ''}"), "engine_curves")
save(pp.restrictor(eng, map_bins, pts), "restrictor_choke")
save(pp.ve_curve(eng, *prior), "engine_ve")
save(pp.engine_losses(eng), "engine_losses")
""")
code(r"""
save(pp.torque_bsfc_maps(eng), "engine_maps")
save(pp.tuning_whatif(ptc, "intake"), "whatif_intake_runner")
save(pp.tuning_whatif(ptc, "exhaust"), "whatif_exhaust_primary")
save(pp.restrictor_and_ambient(ptc), "restrictor_ambient")
fc = {k: idf.fuel_check(d, veh0, ptc) for k, d in logs.items()}
display(pd.DataFrame(fc).T)
""")

md("### 3d The same car as `build_car`\nEvery other notebook, the website and the multibody model start from `fp.calibrate.build_car`, which runs the steps above in one call. The two must agree.")
code(r"""
import contextlib, io
with contextlib.redirect_stdout(io.StringIO()):
    cfg_ref, ptc_ref, _, _ = fp.calibrate.build_car(ROOT, verbose=False, track_calibrate=TRACK_CALIBRATE, **TS.build_car_kwargs())
_row = lambda c, p: {"rolling radius factor": p.wheels.rolling_radius_factor, "upshift time [s]": p.gearbox.upshift_time,
                     "launch rpm": p.engine.launch_rpm, "engine torque scale": p.engine.torque_scale,
                     "indicated efficiency": p.engine.eta_indicated, "fuel scale": p.engine.fuel_scale,
                     "peak crank power [kW]": float(fp.Engine(p).wot(np.arange(6000, 13001, 100.0))["power"].max()) / 1e3,
                     "tire grip scale lambda_mu": c.tires.lambda_mu}
same = pd.DataFrame({"this notebook": _row(cfg, ptc), "build_car": _row(cfg_ref, ptc_ref)})
same["difference %"] = 100 * (same["this notebook"] / same["build_car"] - 1)
display(save_table(same.round(4), "same_car_as_build_car"))
""")

md("## 4. Coupled car: suspension model + powertrain\n`PTVehicle` is the `fsae_vd.Vehicle` (CT17 hardpoint kinematics, load transfer, tire model, aero) with the diff split, the diff yaw moment and the engine/gearbox tractive force.\n\n**Grip** is the stored `tires.lambda_mu` (0.6385): the corner multibody model's steady limit on the driven skidpad circle = the best logged run, 5.092 s. Each lap model has its own ratio on top (`tires.lambda_mu_model_ratio`), fitted to the same run; the quasi-steady envelope below uses its own (0.927). To recalibrate to a new skidpad: `fp.calibrate.build_car(ROOT, skidpad_time=...)`.")
code(r"""
print(f"tire grip scale lambda_mu = {cfg.tires.lambda_mu:.4f} (stored), per-model ratios {cfg.tires.lambda_mu_model_ratio}")
veh = fp.PTVehicle(cfg, ptc)
for w in veh.warnings: print("note:", w)
tggv = veh.traction_ggv()                 # tires + diff + suspension
ggv = veh.ggv()                           # + engine envelope (works with every fsae_vd tool)
save(vdplots.suspension_summary(veh), "suspension_summary")
save(vdplots.ggv_surface(ggv), "ggv_with_powertrain")
pd.DataFrame(veh.dt.summary(veh.m)).set_index("gear")
""")

md("## 5. Gearing — tractive force, sawtooth, shift points (30 / 31 / 32 rear)")
code(r"""
save(pp.tractive_force(veh, tggv), "gearing_tractive_force")
save(pp.sawtooth(veh), "gearing_sawtooth")
save(pp.gear_chart(veh), "gearing_chart")
save(pp.shift_points(veh, shift_ev), "gearing_shift_points")
pd.DataFrame([fp.PTVehicle(cfg, ptc.copy().set("final_drive.rear_sprocket", z)).dt.chain_report()
              for z in ptc.final_drive.rear_sprocket_options])
""")

md("## 6. Events, gear by gear (quasi-steady)\nThe archived quasi-steady solver with the full powertrain: gear by gear, shift by shift. It is what the studies of section 9 run hundreds of times; the same events on the multibody model are in section 10. Tmin for points: set them (Michigan 2026 values used in the vehicle-dynamics notebook are below).")
code(r"""
cfg.events.tmin_accel = cfg.events.tmin_accel or 4.176
cfg.events.tmin_skidpad = cfg.events.tmin_skidpad or vd.scoring.infer_tmin("skidpad", 70, 5.159)
cfg.events.tmin_autocross = cfg.events.tmin_autocross or vd.scoring.infer_tmin("autocross", 116.2, 50.251)
# cfg.events.tmin_endurance = ...   (needed for endurance + efficiency points)
tracks = fp.make_tracks(cfg)
res = fp.run_events_pt(cfg, ptc, tracks, tggv=tggv, veh=veh, verbose=False)
for n in res.notes: print("note:", n)
display(res.table())
save(pp.events_overview(res), "events_overview")
pd.DataFrame({e: lr.summary for e, lr in res.laps.items() if hasattr(lr, "summary") and e in ("acceleration", "skidpad", "autocross", "endurance")})
""")
md("### Every track in the track set, gear by gear\nOne lap of each track file with the full powertrain (closed tracks flying, open tracks from a standing start).")
code(r"""
laps_all = nu.laps_on_tracks(veh, res.tggv, TRACKS, solver="pt", tables=res.tables)
display(save_table(nu.lap_table(laps_all).round(2), "laps_every_track"))
save(nu.plot_lap_speeds(laps_all), "laps_every_track");
""")
code(r"""
# acceleration: model vs the logged runs (standing start, aligned at launch)
logged_acc = []
for k in acc_logs:
    d = logs[k]; i = np.flatnonzero((d["tps"].values[1:] > 90) & (d["tps"].values[:-1] <= 90) & (d["v_s"].values[1:] < 1.5))
    for j in i:
        seg = d.iloc[j:j + 300]; logged_acc.append(pd.DataFrame({"t": seg["t"] - seg["t"].iloc[0], "v": seg["v"], "rpm": seg["rpm"]}))
runs = {}
for z in ptc.final_drive.rear_sprocket_options:
    p = ptc.copy(); p.final_drive.rear_sprocket = z
    vz = fp.PTVehicle(cfg, p)
    runs[f"{p.final_drive.front_sprocket}/{z}"] = fp.lapsim_pt.accel_run(vz, tggv, None)
save(pp.accel_compare(runs, logged_acc), "accel_vs_logged")
save(pp.lap_trace(res.laps["acceleration"], title="Acceleration (75 m + 0.3 m roll-in)"), "lap_acceleration")
""")
code(r"""
# autocross: simulated lap vs a logged autocross lap (distance scaled to the track length)
ax_log = [k for k in logs if "autox" in k.lower()]
logged_ax = None
if ax_log:
    d = logs[ax_log[-1]]
    runs_ = idf.find_runs(d)
    best = min(runs_, key=lambda r: abs((r[1] - r[0]) - 51))
    logged_ax = idf.logged_lap(d, ptc, *best)
lr_ax = res.laps["autocross"]
save(pp.lap_trace(lr_ax, title="Autocross"), "lap_autocross")
if logged_ax is not None:
    save(pp.sim_vs_log(lr_ax, logged_ax, "Autocross: simulated vs logged run (the logged course differs from the 2026 map)"), "autocross_sim_vs_log")
    save(pp.lap_trace(lr_ax, logged_ax, title="Autocross with a logged run overlaid (distance scaled, course alignment approximate)"),
         "lap_autocross_with_log")
save(pp.track_maps(lr_ax), "map_autocross")
save(pp.lap_histograms(lr_ax), "hist_autocross")
save(pp.gg_diagram([lr_ax, res.laps["endurance"]], tggv, logs[ax_log[-1]] if ax_log else None), "gg_diagram")
""")
code(r"""
save(pp.lap_trace(res.laps["skidpad"], title="Skidpad (steady state)"), "lap_skidpad")
save(pp.lap_trace(res.laps["endurance"], title="Endurance flying lap"), "lap_endurance")
save(pp.track_maps(res.laps["endurance"]), "map_endurance")
save(pp.lap_histograms(res.laps["endurance"]), "hist_endurance")
""")
md("### Suspension and powertrain together\nOne table per lap: wheel loads, roll, pitch, camber and damper travel from the suspension model next to gear, rpm, throttle, torques, diff split, losses, fuel and temperatures.")
code(r"""
full = lr_ax.frame()
display(full.iloc[::80].round(2))
fig, ax = plt.subplots(4, 1, figsize=(15, 10), sharex=True)
for k, c in zip(("fo", "fi", "ro", "ri"), pp.CAT): ax[0].plot(full.s, full[f"Fz_{k}"], color=c, label=k)
ax[0].set(ylabel="Fz [N]", title="Autocross: wheel loads (suspension model) with powertrain state"); ax[0].legend(ncol=4, fontsize=8)
ax[1].plot(full.s, full.pitch_deg, color=pp.CAT[0], label="pitch"); ax[1].plot(full.s, full.roll_deg, color=pp.CAT[1], label="roll"); ax[1].set(ylabel="deg"); ax[1].legend(fontsize=8)
for k, c in zip(("ro", "ri"), pp.CAT[2:4]): ax[2].plot(full.s, 1000 * full[f"damper_{k}"], color=c, label=f"damper {k}")
ax[2].set(ylabel="mm"); ax[2].legend(fontsize=8)
ax[3].plot(full.s, full.T_halfshaft_outer, color=pp.CAT[1], label="halfshaft outer"); ax[3].plot(full.s, full.T_halfshaft_inner, color=pp.CAT[0], label="halfshaft inner")
ax[3].set(ylabel="N m", xlabel="distance [m]"); ax[3].legend(fontsize=8); fig.tight_layout(); save(fig, "suspension_plus_powertrain")
""")

md("## 7. Driveline — stage losses, differential, loads, wheel slip, transients")
code(r"""
save(pp.stage_losses(veh, gear=2), "driveline_stage_losses")
save(pp.lap_energy(lr_ax, veh), "driveline_lap_energy")
save(pp.diff_behavior(lr_ax, veh), "diff_behavior_autocross")
save(pp.diff_lock_curves(ptc), "diff_lock_curves")
save(pp.component_loads(lr_ax, veh), "component_loads_autocross")
save(pp.wheel_slip(lr_ax), "wheel_slip_autocross")
""")
code(r"""
dm = fp.dynamics.DrivelineModel(veh)
tr_tc = dm.launch_and_shifts(5.0, traction_control=True)
tr_no = dm.launch_and_shifts(5.0, traction_control=False)
save(pp.transient(tr_tc, tr_no, dm), "transient_launch_shift")
print(f"peak halfshaft torque: {tr_tc.ch['T_hs_L'].max():.0f} N m with TC, {tr_no.ch['T_hs_L'].max():.0f} N m without "
      f"(QSS lap peak {lr_ax.summary['peak_halfshaft_Nm']:.0f} N m) -> design load; "
      f"shear stress {veh.dt.halfshaft_stress(tr_tc.ch['T_hs_L'].max()) / 1e6:.0f} MPa")
""")

md("## 8. Endurance — cooling, fuel, electrical, efficiency\n* **Cooling**: heat to coolant and core UA are stored in the powertrain file, fitted on both 2026 endurance stints together (`idf.fit_thermal_stints`). Those logs lose GPS for most of the driving, so the speed is filled from engine speed and gear first (`idf.engine_speed_repair`); the thermal mass is held (free, it trades against the other two). The cell shows the stored model against a logged stint and what a refit here gives (`REFIT_COOLING = True` uses it).\n* **Fuel**: at part load the flow is linear in torque from `fuel_zero_torque` (0.47 of the full-throttle flow at zero torque, from the logs) and the ECU's logged overrun flow replaces the assumed fuel cut. The 2026 endurance ran the **normal map** (`fuel.endurance_tune_used: false`).\n* Then 22 km is simulated lap by lap (quasi-steady) with the temperature carried over and the engine derated when hot. The multibody endurance (section 10 with `\"endurance\"` in `MB_EVENTS`) does the same on the transient lap.")
code(r"""
end_logs = [k for k in logs if "endurance" in k.lower()]
th_fit = None
if end_logs:
    from fsae_pt.thermal import Thermal
    from fsae_pt.fuel import props
    COOL = ("heat_to_coolant", "ua_ref")                                   # thermal_mass_coolant held, as in the stored fit
    refit, th_rep = idf.fit_thermal_stints({k: logs[k] for k in end_logs}, ptc, params=COOL)
    display(pd.DataFrame({"stored (ct17_powertrain.yaml)": {p: getattr(ptc.cooling, p) for p in COOL},
                          "refit on the logs here": {p: th_rep[p] for p in COOL}}))
    print("coolant rms error of the refit, per stint [C]:", {k: round(v, 2) for k, v in th_rep["rms_C"].items()})
    if REFIT_COOLING:
        ptc = refit
    d = logs[end_logs[0]].iloc[::10].reset_index(drop=True)                # the cooling model in use against one logged stint
    _f = props(ptc.fuel.type)
    fuel_W = d["fuel_rate_lps"].clip(lower=0).to_numpy() * 1e-3 * _f.rho * _f.lhv
    v_fix = idf.engine_speed_repair(d, ptc)
    out = Thermal(ptc).simulate(d["t"].to_numpy(), v_fix, d["rpm"].to_numpy(), fuel_W, Tc0=float(d["ect"].iloc[0]))
    th_fit = pd.DataFrame({"t": d["t"], "ect_log": d["ect"], "ect_model": out["Tc"], "fan": out["fan"], "v": v_fix,
                           "rpm": d["rpm"], "fuel_kW": fuel_W / 1e3, "Q_rad_kW": out["Q_rad"] / 1e3})
    print(f"{end_logs[0]}: coolant rms error {np.sqrt(np.mean((th_fit.ect_model - th_fit.ect_log) ** 2)):.1f} C")
    save(pp.thermal_fit(th_fit, title=f"Coolant model vs logged endurance stint ({end_logs[0]})"), "thermal_fit")
save(pp.radiator_map(ptc), "radiator_map")
veh = fp.PTVehicle(cfg, ptc)
end_df, end_laps = fp.endurance(veh, tggv, tracks["endurance"], cfg.events.endurance_distance)
display(end_df.round(3))
save(pp.endurance_summary(end_df, end_laps, th_fit), "endurance_summary")
save(pp.fuel_lap(end_laps[1]), "fuel_lap")
save(pp.electrical(end_laps, veh), "electrical")
if end_logs:
    used = {k: logs[k]["fuel_used_l"].iloc[-1] - logs[k]["fuel_used_l"].iloc[0] for k in end_logs}
    print("logged fuel per stint [L]:", {k: round(v, 2) for k, v in used.items()},
          f"-> sim {end_df['fuel_L'].sum():.2f} L for {cfg.events.endurance_distance / 1e3:.0f} km")
if "out_of_fuel_lap" in end_df.attrs: print("OUT OF FUEL on lap", end_df.attrs["out_of_fuel_lap"])
""")
md("### Normal vs endurance tune (binder p.64: 79.5 → 77.3 hp, 5.006 → 4.654 L)\nWhat the endurance tune would be worth. The 2026 endurance itself was driven on the normal map (the logs: the map selector never changes, and the full-throttle fuel flow, ignition and lambda are the autocross ones).")
code(r"""
pe = ptc.copy()
pe.engine.torque_scale = ptc.engine.torque_scale * ptc.fuel.endurance_tune_torque_scale     # PT64: 77.35 / 79.48 hp
pe.engine.fuel_scale = ptc.engine.fuel_scale * ptc.fuel.endurance_tune_fuel_scale
veh_e = fp.PTVehicle(cfg, pe)
end_e, end_laps_e = fp.endurance(veh_e, tggv, tracks["endurance"], cfg.events.endurance_distance)
tune = pd.DataFrame({"normal tune": [end_df["lap_time_s"].sum(), end_df["fuel_L"].sum(), end_df["co2_kg"].sum()],
                     "endurance tune": [end_e["lap_time_s"].sum(), end_e["fuel_L"].sum(), end_e["co2_kg"].sum()]},
                    index=["endurance time [s]", "fuel [L]", "CO2 [kg]"])
tune["binder (normal / endurance)"] = [np.nan, f"{ptc.fuel.endurance_fuel_normal * 1e3:.3f} / {ptc.fuel.endurance_fuel_endurance_tune * 1e3:.3f}", np.nan]
display(tune)
fig, ax = plt.subplots(1, 3, figsize=(15, 3.6))
for a, (lab, row) in zip(ax, tune.iloc[:, :2].iterrows()):
    a.bar(row.index, row.values.astype(float), color=pp.CAT[:2], width=0.55); a.set(title=lab)
    lo, hi = row.values.astype(float).min(), row.values.astype(float).max(); a.set_ylim(lo * 0.97, hi * 1.02)
ax[1].axhline(ptc.fuel.endurance_fuel_normal * 1e3, color=pp.CAT[0], ls="--", lw=1.2, label="binder normal")
ax[1].axhline(ptc.fuel.endurance_fuel_endurance_tune * 1e3, color=pp.CAT[1], ls="--", lw=1.2, label="binder endurance")
ax[1].axhline(ptc.fuel.tank_volume * 1e3, color=fp.LIMIT_COLORS["braking"], lw=1.4, label="tank 5.2 L")
ax[1].set_ylim(4.0, 5.5); ax[1].legend(fontsize=7.5)
fig.suptitle("Endurance: normal vs endurance tune"); fig.tight_layout(); save(fig, "endurance_tune")
""")
md("### Model against the powertrain design binder")
code(r"""
from fsae_pt.identify import dyno_engine
FTLB, LBF, HP = 1.3558179, 4.4482216, 745.7
ed = dyno_engine(ptc); ed.e.rev_limit = 1e9
rr = np.arange(5000, 14001, 25.0); wd = ed.wot(rr)
dtb = veh.dt
Te_cs = 40.16 * FTLB * ptc.gearbox.primary_ratio * ptc.gearbox.gear_ratios[0]       # binder: engine shaft torque 215 ft-lb
lr_acc = res.laps["acceleration"]
launch_shaft = np.nanmax(np.maximum(lr_acc.pt["T_halfshaft_inner"], lr_acc.pt["T_halfshaft_outer"])[lr_acc.s < 10])
rad, _ = fp.Thermal(ptc).radiator(100.0, 15.0, 10000, True)
rows = [
    {"check": "motor dyno peak torque", "model": wd["torque"].max() / FTLB, "binder": 40.16, "unit": "ft-lb"},
    {"check": "motor dyno peak power", "model": wd["power"].max() / HP, "binder": 79.24, "unit": "hp"},
    {"check": "rpm of peak torque", "model": rr[np.argmax(wd["torque"])], "binder": 9800, "unit": "rpm"},
    {"check": "engine shaft torque, 1st (binder p.45)", "model": Te_cs / FTLB, "binder": 215.1, "unit": "ft-lb"},
    {"check": "max chain tension (11T, 1st, peak torque)", "model": float(dtb.chain_tension(Te_cs)) / LBF, "binder": 2327, "unit": "lbf"},
    {"check": "chain factor of safety", "model": ptc.final_drive.chain_tensile_strength / float(dtb.chain_tension(Te_cs)), "binder": 3.28, "unit": "-"},
    {"check": "diff torque (with the p.45 30T)", "model": Te_cs * 30 / 11 / FTLB, "binder": 586.5, "unit": "ft-lb"},
    {"check": "Drexler lock-up 30°", "model": 100 * 0.51 / np.tan(np.radians(30)), "binder": 88, "unit": "%"},
    {"check": "Drexler lock-up 40°", "model": 100 * 0.51 / np.tan(np.radians(40)), "binder": 60, "unit": "%"},
    {"check": "launch axle torque (QSS, per shaft)", "model": launch_shaft / FTLB, "binder": 273, "unit": "ft-lb"},
    {"check": "launch axle torque (transient, per shaft, 0.2-1.5 s)", "model": float(np.max(tr_tc.ch["T_hs_L"][(tr_tc.t > 0.2) & (tr_tc.t < 1.5)])) / FTLB, "binder": 273, "unit": "ft-lb"},
    {"check": "peak dynamic axle torque (shift shock) vs stall", "model": float(np.max(tr_tc.ch["T_hs_L"])) / FTLB, "binder": 632, "unit": "ft-lb"},
    {"check": "radiator rejection (100 °C, 15 m/s, fan)", "model": rad / 1e3, "binder": 23.5, "unit": "kW (19-28)"},
    {"check": "endurance fuel, normal tune", "model": end_df["fuel_L"].sum(), "binder": 5.006, "unit": "L"},
    {"check": "endurance fuel, endurance tune", "model": end_e["fuel_L"].sum(), "binder": 4.654, "unit": "L"},
    {"check": "acceleration (CT-17 target)", "model": res.times["acceleration"], "binder": 4.100, "unit": "s"},
    {"check": "skidpad (CT-17 target)", "model": res.times["skidpad"], "binder": 5.050, "unit": "s"},
    {"check": "endurance (CT-17 target)", "model": end_df["lap_time_s"].sum(), "binder": 1335.352, "unit": "s"},
]
checks = pd.DataFrame(rows); checks["model/binder"] = checks["model"] / checks["binder"]
display(checks.round(3))
save(pp.binder_checks(rows), "binder_checks")
""")

md("## 9. Design and setup studies\n### Sprockets (front × rear)")
code(r"""
spr = sweep.sprocket_study(cfg, ptc, tracks, fronts=[ptc.final_drive.front_sprocket - 1, ptc.final_drive.front_sprocket,
                                                    ptc.final_drive.front_sprocket + 1],
                           rears=list(ptc.final_drive.rear_sprocket_options))
display(spr.round(3))
cur = spr[spr["pt.final_drive.front_sprocket"] == ptc.final_drive.front_sprocket].reset_index(drop=True)
save(pp.sprocket_comparison(cur), "sprocket_comparison")
save(pp.sprocket_comparison(spr.sort_values("final_drive").reset_index(drop=True)), "sprocket_comparison_all")
""")
md("### Shift rpm")
code(r"""
shs = sweep.shift_study(cfg, ptc, tracks)
display(shs.round(3))
fig, ax = plt.subplots(1, 3, figsize=(16, 3.8))
for a, e in zip(ax, ("acceleration", "autocross", "endurance")):
    a.plot(shs["pt.gearbox.shift_rpm"], shs[e], "o-", color=pp.CAT[0]); a.set(title=e, xlabel="upshift rpm", ylabel="s")
    a.axvline(sh["upshift_rpm_median"], color=pp.INK2, ls="--", lw=1.2, label="drivers' median")
    a.legend(fontsize=8)
fig.tight_layout(); save(fig, "shift_rpm_study")
""")
md("### Driver strategy: lowest gear used after the launch\nThe optimizer drops to 1st in slow corners; the 2026 drivers held 2nd. Same car, both strategies:")
code(r"""
strat = sweep.study(cfg, ptc, {"pt.gearbox.lowest_running_gear": [1, 2]}, tracks)
display(strat.round(3))
p2 = ptc.copy(); p2.gearbox.lowest_running_gear = 2
lr2 = fp.solve_pt(tracks["autocross"], fp.PTVehicle(cfg, p2), tggv, v0=0.0)
save(pp.lap_histograms(lr2), "hist_autocross_2nd_gear_strategy")
if logged_ax is not None:
    save(pp.sim_vs_log(lr2, logged_ax, "Autocross, drivers' strategy (no 1st after launch) vs logged"), "autocross_sim2_vs_log")
""")
md("### Drexler preload × drive ramp, and diff type")
code(r"""
dg, drefs = sweep.diff_study(cfg, ptc, tracks)
for e in ("autocross", "skidpad", "acceleration"):
    piv = dg.pivot(index="pt.differential.preload", columns="pt.differential.drive_ramp_deg", values=e)
    save(pp.heatmap(piv, f"{e}: Drexler preload x drive ramp", cbar="s"), f"diff_heatmap_{e}")
bestd = dg.sort_values("autocross").iloc[0].to_dict(); bestd["type"] = f"drexler best\n{bestd['pt.differential.preload']:.0f} Nm/{bestd['pt.differential.drive_ramp_deg']:.0f}°"
save(pp.diff_comparison(drefs, bestd), "diff_types")
display(drefs.round(3))
""")
md("### Two settings at once (heat map) and sensitivity tornado")
code(r"""
g2, piv = sweep.grid2(cfg, ptc, tracks, "pt.final_drive.rear_sprocket", list(ptc.final_drive.rear_sprocket_options),
                      "pt.gearbox.shift_rpm", [10500, 11500, 12500, 12900], metric="autocross", events=("autocross",))
save(pp.heatmap(piv, "Autocross: rear sprocket x shift rpm"), "grid_sprocket_shift")
steps = {
    "pt.final_drive.rear_sprocket": (30, 32),
    "pt.gearbox.upshift_time": (0.05, 0.15),
    "pt.gearbox.shift_rpm": (11000, 12900),
    "pt.differential.preload": (5, 60),
    "pt.differential.drive_ramp_deg": (30, 60),
    "pt.engine.launch_rpm": (10500, 12900),
    "pt.engine.rev_limit": (12500, 13500),
    "pt.engine.crank_inertia": (0.007, 0.013),
    "pt.wheels.rear_corner_inertia": (0.16, 0.24),
    "pt.engine.eta_indicated": (ptc.engine.eta_indicated * 0.97, ptc.engine.eta_indicated * 1.03),
    "pt.intake.restrictor_cd": (0.92, 0.98),
    "pt.ambient.temperature": (15, 35),
    "pt.resistance.assumed_CdA": (1.0, 1.4),
    "vd.mass.mass_no_driver": (201.4, 221.4),
}
base_q, sens = sweep.sensitivity(cfg, ptc, tracks, steps)
display(sens.round(4))
for e in ("acceleration", "autocross", "endurance"):
    save(pp.sensitivity_tornado(sens, f"d_{e}_s", title=f"{e}: lap-time change per setting"), f"tornado_{e}")
save(pp.sensitivity_tornado(sens, "d_points", title="Dynamic points change per setting"), "tornado_points")
""")
md("### Best trackside setup (discrete adjustments the car actually has)")
code(r"""
space = {"pt.final_drive.rear_sprocket": list(ptc.final_drive.rear_sprocket_options),
         "pt.differential.preload": [10, 20, 30, 45],
         "pt.differential.drive_ramp_deg": [30, 45, 60],
         "pt.gearbox.shift_rpm": [11500, 12500, None]}
best = sweep.optimize_setup(cfg, ptc, tracks, space, events=("acceleration", "skidpad", "autocross"))
display(best.head(10).round(3))
b = best.iloc[0]
best_pt = ptc.copy()
for k in space: best_pt.set(k[3:], None if pd.isna(b[k]) else b[k])
fp.save_pt_config(best_pt, RUN.file("recommended_powertrain_setup.yaml"))
print("recommended:", {k: b[k] for k in space})
""")
NC.predictive_section(md, code, cfg="cfg", ptc="ptc", qss="res", number="10. ")
md("## 11. Save")
code(r"""
for e in ("acceleration", "skidpad", "autocross", "endurance"):
    if e in res.laps: save_table(res.laps[e].frame(), f"sim_{e}_full_vehicle", sub="laps", index=False)
save_table(end_df, "endurance_laps"); save_table(spr, "sprocket_study", index=False)
save_table(dg, "diff_study", index=False); save_table(sens, "sensitivity", index=False)
fp.save_pt_config(ptc, RUN.file("identified_powertrain.yaml"))
""")
NC.finish(code)

nb = nbf.v4.new_notebook()
nb["cells"] = C
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = Path(__file__).resolve().parents[2] / "notebooks" / "powertrain.ipynb"
nbf.write(nb, out)
print("wrote", out)
