"""Writes notebooks/vehicle_dynamics.ipynb (run: python tools/notebooks/make_vd_notebook.py)."""
import sys
from pathlib import Path

import nbformat as nbf

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nb_common as NC  # noqa: E402

C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))

md(NC.header(
    "CT17 vehicle dynamics: from the data to a recommended setup",
    """
The full chain: **car configuration → data in the folders → logged-data cleaning → parameter identification → vehicle model → the four dynamic events → every track → trackside adjustments → sensitivity → optimization → recommendation**, then the same events on the multibody model.""",
    "about 10 min (`RUN_ADAPTATION` and `RUN_OPTIMIZATION`, off as set, each add hours)", "results/vehicle_dynamics/<date_time>/", laps="qss",
    more="""
* The car is `configs/ct17_baseline.yaml` (every value is commented with its source); change it there or with `cfg.set(...)` in section 1.
* Data used (all from `data/`; sections whose data is not on this machine say so and are skipped): the track set, the CT17 hardpoints, the Michigan 2026 logs, the **TTC Round 8** tire data (43075 16×7.5-10 LC0, 8-inch rim) and the engine identified from the motor dyno and the logs.
* Tire grip is the stored `tires.lambda_mu` (0.6385: the corner multibody model on the driven skidpad circle = the best logged 5.092 s). Every lap model scales it by its own ratio so all of them reproduce that skidpad.
"""))
code(r"""
# --- 0. setup -----------------------------------------------------------
# first time only:  !pip install numpy scipy pandas matplotlib pyyaml libxrk
import sys, pathlib, warnings, contextlib, io, time
ROOT = pathlib.Path.cwd().resolve()
if ROOT.name == "notebooks":
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")
%matplotlib inline
import numpy as np, pandas as pd, matplotlib.pyplot as plt
import fsae_vd as vd
import fsae_pt as fp
from fsae_vd import plots, identification as ident, optimize as opt
from fsae_vd.units import parse_quantity as Q, to_unit, G0
pd.set_option("display.width", 200, "display.max_columns", 30)

DATA = ROOT / "data"

# ============================ SETTINGS: everything meant to be changed is in this cell ====================
SKIDPAD_RESULT = 5.092       # s, the logged skidpad the grip was calibrated on (best CT-17 Michigan 2026 run): a check
USE_REFIT_TIRE = False       # False: the committed tire file and the stored grip (the same car as every other notebook,
                             #        the website and the golden laps)
                             # True:  lap with the MF 6.1 tire refitted here from the raw TTC data, grip refitted to
                             #        SKIDPAD_RESULT with the quasi-steady model (to try a new tire fit)
RUN_ADAPTATION = False       # section 8: best trackside adjustments per event. Hours: a search over every adjuster setting
RUN_SENSITIVITY = True       # section 9: what each setup parameter is worth per event (about 2 min)
RUN_OPTIMIZATION = False     # section 9: search for the best setup. Up to (iterations + 1) x 5 x population laps of every
OPT_MAXITER, OPT_POPSIZE = 25, 8    # event: hours as set here; 4 and 2 give a first answer in about half an hour
""" + NC.MB_SETTINGS + NC.run_setup("vehicle_dynamics"))

md("""
## 0b. The data in the folders
What is in `data/` and what each file is used for.
""")
code(r"""
inventory = nu.data_inventory()
display(save_table(inventory, "data_inventory", index=False))
LOGS = nu.xrk_logs()
display(pd.Series({k: [p.name for p in v] for k, v in LOGS.items()}, name="logs by role").to_frame())
display(nu.ttc_table())
""")
NC.tracks_section(md, code, images=True)

md("""
## 1. Car configuration
Change any value here or in the YAML file. Units may be given as strings.
""")
code(r"""
cfg = vd.load_config(ROOT / "configs/ct17_baseline.yaml")
TS.apply(cfg)                                  # autocross / endurance tracks of TRACK_SET (top of the notebook)

# ---- examples of changing the car (uncomment / edit) ----------------------
# cfg.set("front.rod_type", "push");          cfg.set("front.rod_angle_deg", "30 deg")
# cfg.set("front.static_camber_deg", "-1.75 deg"); cfg.set("rear.static_camber_deg", "-1.0 deg")
# cfg.set("front.caster_deg", "5 deg");       cfg.set("front.kpi_deg", "14 deg")
# cfg.set("front.roll_center_height", "3.2 in"); cfg.set("rear.roll_center_height", "2.3 in")
# cfg.set("front.spring_rate", "350 lbf/in"); cfg.set("rear.motion_ratio", 1.12)
# cfg.set("anti.anti_dive", 0.50);            cfg.set("anti.anti_squat", 0.45)
# cfg.set("steering.ackermann_fraction", 0.92)
# cfg.set("mass.cg_height", "11 in");         cfg.set("geometry.track_front", "47 in")

missing = pd.DataFrame(cfg.missing_report(), columns=["field", "meaning", "source", "unit"])
save_table(missing, "missing_values", index=False)
print(f"{len(missing)} values not recorded:")
missing
""")
code(r"""
# white-paper numbers reproduced by the code
checks = vd.validate.paper_checks(cfg)
save_table(checks, "paper_checks", index=False)
checks
""")
md("""
### CT17 hardpoints
The OptimumK exports in `data/hardpoints/` drive the kinematics (roll centers, camber and bump-steer curves, motion ratios, anti geometry, ARB drop-link geometry). The rear file is titled *CT-16IC* inside the export but is the CT17 rear. Rows marked `agrees = False` are real differences between the files and the paper, listed in the README.
""")
code(r"""
hp_checks = vd.validate.hardpoint_checks(cfg)
display(save_table(hp_checks.round(3), "hardpoint_checks", index=False))
save(plots.hardpoint_views(cfg), "ct17_hardpoints");
""")
code(r"""
save(plots.kinematics(cfg), "kinematics")
save(plots.rod_loads(cfg), "rod_loads");
""")

md("""
## 2. Load logged data
The **autocross** log is the one cleaned, fused and lapped below (it has laps and the full g-g range); the skidpad and accel logs are used for grip and power in section 4.
""")
code(r"""
CHANNEL_MAP = {}   # e.g. {"Steering Angle Sensor": "steer", "Shock FL": "damper_fl"}
GATE_LATLON = None # (lat, lon) of start/finish if the log has no laps or beacon

def load(p):
    with contextlib.redirect_stdout(io.StringIO()):          # libxrk prints unit warnings
        return vd.load_log(p, CHANNEL_MAP)

if LOGS["autocross"]:
    MAIN_LOG = LOGS["autocross"][0]
    log = load(MAIN_LOG)
    print(MAIN_LOG.name)
else:
    log = None
    print("No autocross log in data/logs - sections 3-4 use the other logs or are skipped")
if log is not None:
    print(log.summary())
""")

md("""
## 3. Clean the data (error minimization)
Spike/range/stuck-sensor removal → anti-aliased resampling → Winter cut-off + zero-phase filter → IMU alignment → Kalman/RTS fusion → spline path curvature → laps → distance-domain ensemble. See README *Data processing* for the method and the reasons.
""")
code(r"""
if log is not None:
    plog = vd.process_log(log, fs=100, gate_latlon=GATE_LATLON)
    display(save_table(vd.qc_table(plog).round(3), "qc_table"))
    print(plog.qc.get("imu"), plog.qc.get("fusion"), plog.qc.get("laps"))
    save(plots.qc_summary(plog), "qc_summary")
    for ch in ("ax", "ay", "yaw_rate", "speed_gps"):
        if ch in plog.df:
            save(plots.qc_channel(plog, ch), f"qc_{ch}")
else:
    plog = None
""")
code(r"""
if plog is not None and plog.laps:
    ens = vd.distance_ensemble(plog.df, plog.laps, ["v", "ax", "ay", "kappa"] + [c for c in ("steer",) if c in plog.df])
    print(ens.attrs)
    save(plots.lap_ensemble(ens, "v", "speed [m/s]"), "ensemble_speed")
    save(plots.lap_ensemble(ens, "kappa", "curvature [1/m]"), "ensemble_curvature")
else:
    ens = None
""")

md("""
## 4. Identify parameters from data
### Tire model — real TTC data
Two models share one interface: `pacejka_simple` (peak friction with load sensitivity and camber, Magic-Formula lateral curve, friction ellipse) and **`mf61`**, the full Pacejka Magic Formula 6.1. Both are fitted to the **FSAE TTC Round 8** free-rolling cornering runs of the CT17 tire (43075 16×7.5-10 LC0, 8-inch rim (the car's): runs 15 and 16 = slip-angle sweeps at 8–14 psi, three loads, camber −4…+4°). The cornering runs have no drive/brake data for this tire. **Braking/drive and combined slip come from a PROXY**: TTC project 1654 drive/brake runs of six other FSAE tires (`data/ttc/RunData_10inch_DriveBrake_ASCII_USCS_18x6`). Their curve *shape* (slip stiffness, curvature, combined-slip weighting) is fitted and the *peak* is set to (their own μx/μy, median over the six) × the CT17 tire's measured μy, so load and pressure sensitivity stay the CT17's. When real 43075 LC0 drive/brake runs are downloaded, list them in `notebook_utils.CT17_DRIVEBRAKE` and they are fitted directly instead.

The rig's belt gives more grip than asphalt; `lambda_mu` (next cell) scales the tire to the track.

The fit is redone here from the raw data so its quality can be seen (the raw TTC data is licensed and not in git; without it this cell is skipped). The laps use the committed result of the same fit, `data/ttc/ct17_43075_LC0_rim8_mf61.tir`, unless `USE_REFIT_TIRE = True`.
""")
code(r"""
ttc_files = nu.ttc_files()                                                   # real TTC: CT17 tire, 8-inch rim
print("TTC runs:", [p.name for p in ttc_files] or "none on this machine (data/ttc is not in git): the committed tire file is used")
ttc_data = vd.load_ttc(ttc_files) if ttc_files else None
if ttc_data is not None:
    fit = ident.fit_ttc(ttc_data)
    if USE_REFIT_TIRE or cfg.tires.model != "mf61":
        ident.apply_tire_fit(cfg, fit)
    display(pd.Series({k: v for k, v in fit.items() if k != "groups"}, name="simple-model fit").to_frame())
    tir = RUN.file("tire_mf61.tir")
    db_files = nu.ttc_drivebrake_files()                                     # real CT17 drive/brake runs, if any
    coef, rep = ident.fit_mf61_full(ttc_data, drivebrake=vd.load_ttc(db_files) if db_files else None,
                                    proxy_groups=nu.ttc_proxy_groups(), tir_out=tir)
    print("braking / drive:", rep["longitudinal_source"])
    if "proxy_mux_over_muy" in rep:
        display(save_table(pd.DataFrame(rep["proxy_mux_over_muy"]), "tire_proxy_mux_over_muy"))   # spread over proxy tires
    stages = {k: v for k, v in rep.items() if isinstance(v, dict)}
    display(save_table(pd.DataFrame(stages).T, "tire_mf61_fit_quality"))  # RMS error and R^2 of each fitting stage
    if USE_REFIT_TIRE:
        cfg.tires.model, cfg.tires.tir_file = "mf61", str(tir)
    from fsae_vd.mf61 import MF61Tire
    save(plots.tire_curves(MF61Tire(coef), ttc_data, title="MF 6.1 fit to TTC Round 8 (43075 LC0, 8 in rim)"), "tire_mf61")
print("tire used for the laps:", cfg.tires.model, cfg.tires.tir_file)
""")
md("""
### Grip on track, powertrain, drag
* **Grip**: `tires.lambda_mu` is stored in the car file: 0.6385, the value at which the corner multibody model's steady limit on the driven skidpad circle (8.77 m, from the GPS) equals the best logged run, 5.092 s. Each lap model uses a different part of the tire curve, so each has a ratio on top (`tires.lambda_mu_model_ratio`: quasi-steady 0.927, axle 0.894, full multibody 0.996) fitted to the same run. The cell prints the quasi-steady skidpad with it as a check, and the envelope of the logged skidpad + autocross as a second one. To recalibrate to a new skidpad: `fp.calibrate.build_car(ROOT, skidpad_time=...)` (corner model, a few minutes).
* **Powertrain**: the engine and gearing identified in the powertrain notebook (motor dyno `data/dyno`, logged gears, launch, WOT torque) — `fp.calibrate.build_car` — reduced to the force / power envelope this model uses. The single-log `fit_power` on the accel log is shown for comparison only (it cannot see the gearbox).
* **Drag**: from the aero model in the config (no coast-down log in `data/logs`).
""")
code(r"""
with contextlib.redirect_stdout(io.StringIO()):
    cfg_pt, ptc, _pt_logs, pt_info = fp.calibrate.build_car(ROOT, verbose=False, **TS.build_car_kwargs())
pveh = fp.PTVehicle(cfg_pt, ptc)
tab = fp.lapsim_pt.PTTables(pveh)
F_env = tab.F.max(0)
cfg.powertrain.max_drive_force = float(F_env.max())
cfg.powertrain.max_power = float((F_env * tab.v).max())
cfg.powertrain.drivetrain_efficiency = cfg.powertrain.drivetrain_efficiency or 1.0   # wheel force/power already
print(f"powertrain (identified, at the wheels): max force {cfg.powertrain.max_drive_force:.0f} N, "
      f"max power {cfg.powertrain.max_power/1e3:.1f} kW")
if LOGS["accel"]:
    with contextlib.redirect_stdout(io.StringIO()):
        p_acc = vd.process_log(load(LOGS["accel"][0]), fs=100)
    pw = ident.fit_power(p_acc, cfg)
    print("  for comparison, fit_power on", LOGS["accel"][0].name, ":", {k: round(float(v), 1) for k, v in pw.items() if k != "envelope"})

if USE_REFIT_TIRE:                         # a new tire fit needs its own grip scale: the quasi-steady fit, applied as that model's
    cfg, lam = ident.grip_to_skidpad(cfg, SKIDPAD_RESULT)
    cfg.tires.lambda_mu_model_ratio = {}
    print(f"grip refitted for the new tire (quasi-steady): lambda_mu = {lam:.3f} -> skidpad {SKIDPAD_RESULT} s. "
          "The multibody models need their own fit: fp.calibrate.build_car(skidpad_time=...)")
else:
    print(f"grip: stored lambda_mu = {cfg.tires.lambda_mu:.4f} (the corner multibody model at the logged skidpad, {SKIDPAD_RESULT} s); "
          f"the quasi-steady laps below use it x {cfg.tires.lambda_mu_model_ratio.get('qss', 1):.3f}")
env_logs = [plog] if plog is not None else []
if LOGS["skidpad"]:
    with contextlib.redirect_stdout(io.StringIO()):
        env_logs.append(vd.process_log(load(LOGS["skidpad"][-1]), fs=100))
if env_logs:
    env = pd.concat([ident.lateral_envelope(p) for p in env_logs])
    _, cal = ident.calibrate_grip(cfg.copy(), env, n_boot=10)
    print("check - grip fitted to the logged lateral envelope:", {k: round(float(v), 3) for k, v in cal.items()})
    save_table(env, "logged_lateral_envelope")
if plog is not None:
    try:
        cd = ident.fit_coastdown(plog, cfg); print("coast-down:", cd)
        cfg.aero.CdA, cfg.tires.rolling_resistance = cd["CdA"], cd["Crr"]
    except vd.MissingDataError as e:
        print("coast-down skipped:", e)
""")

md("## 5. Vehicle model")
code(r"""
veh = vd.Vehicle(cfg)
for w in veh.warnings: print("note:", w)
ggv = veh.ggv()
print(f"front ride {veh.Rf.ride_frequency:.2f} Hz, rear {veh.Rr.ride_frequency:.2f} Hz; "
      f"front roll-stiffness share {veh.Kf/(veh.Kf+veh.Kr):.1%}")
for v in (10, 20, 30):
    aym, mf, mr = veh.limit_balance(v)
    print(f"{v} m/s: ay_max {aym[0]/G0:.2f} g, {'FRONT-limited (understeer)' if mf[0] < mr[0] else 'REAR-limited (oversteer)'} at the limit")
save(plots.suspension_summary(veh), "suspension")
save(plots.kinematics(cfg, veh), "kinematics_with_vehicle")
save(plots.ggv_surface(ggv), "ggv")
save(plots.gg(plog, ident.gg_envelope(plog) if plog is not None else None, ggv), "gg");
""")
code(r"""
save(plots.kinematic_curves(veh), "ct17_kinematic_curves")
design, design_extra = vd.reports.design_report(veh)
display(save_table(design.round(3), "design_report")); display(design_extra)
""")

md("""
## 6. The four dynamic events (tracks of `TRACK_SET`), quasi-steady
The archived quasi-steady solver: the grip envelope of section 5 followed around each track. It is what the studies of sections 8 and 9 run hundreds of times. The same events on the multibody model are in section 10.
""")
code(r"""
# Tmin for scoring: set directly, or infer from a past result (Michigan 2026 examples)
cfg.events.tmin_accel = cfg.events.tmin_accel or 4.176                            # UConn won accel
cfg.events.tmin_skidpad = cfg.events.tmin_skidpad or vd.scoring.infer_tmin("skidpad", 70, 5.159)
cfg.events.tmin_autocross = cfg.events.tmin_autocross or vd.scoring.infer_tmin("autocross", 116.2, 50.251)
# endurance: UConn won, but the winning time is not in the binder -> set cfg.events.tmin_endurance

EV = nu.event_tracks(cfg.sim.ds, TS)            # the event files of TRACK_SET
tracks = {e: EV[e] for e in ("autocross", "endurance") if e in EV}
res = vd.run_events(cfg, tracks=tracks, ggv=ggv)
for n in res.notes: print("note:", n)
display(save_table(res.table(), "event_summary"))
save(plots.events_summary(res), "events")
for e in ("acceleration", "skidpad", "autocross", "endurance"):
    if e in res.laps:
        save(plots.lap(res.laps[e], ens if e == "autocross" else None), f"lap_{e}")
for e in ("autocross", "endurance"):
    if e in res.laps and res.laps[e].track.x is not None:
        save(plots.track_map(res.laps[e]), f"map_{e}")
if "endurance_energy_J" in res.laps:
    print(f"endurance tractive energy: {res.laps['endurance_energy_J']/3.6e6:.2f} kWh (at the wheels / efficiency)")
""")
code(r"""
# lap time and the other numbers judges score on / ask about, per event
ev_table = vd.reports.events_table(res)
display(save_table(ev_table, "event_details"))
display(save_table(vd.reports.component_loads(res).round(1), "component_loads"))
""")

md("""
## 7. Every track in the track set, and the logged autocross
One lap of each track file (closed tracks flying, open tracks from a standing start), plus the course reconstructed from the logged autocross run (GPS + IMU fusion, section 3).
""")
code(r"""
extra = dict(TRACKS)
if plog is not None and plog.laps:
    from fsae_vd.track import from_processed_log
    extra["logged_autocross_" + MAIN_LOG.stem] = from_processed_log(plog)
laps_all = nu.laps_on_tracks(veh, ggv, extra)
display(save_table(nu.lap_table(laps_all).round(2), "laps_every_track"))
save(nu.plot_lap_speeds(laps_all), "laps_every_track");
""")

md("""
## 8. Best adaptation of the CT17 adjustments, per event
Searches only the settings the car can physically reach (`cfg.adjustability`): springs (150–400 in steps of 50), ARB blades (1.755 / 2.42 / 3.14 in), camber shims (0.02 / 0.03 in), toe (tie-rod length), ride height (pull-rod length) and wing setting. Features without a recorded range are listed and left out; dampers are left out because they do not enter the quasi-steady model.
""")
code(r"""
# ---- fill in the ranges that are not recorded yet (examples; replace with the real limits) ----
# cfg.adjustability.camber_shim_range = [Q("-0.06 in"), Q("0.06 in")]
# cfg.adjustability.tie_rod_range, cfg.adjustability.tie_rod_step = [Q("-2 mm"), Q("2 mm")], Q("0.5 mm")
feats, skipped = vd.adjust.build_space(cfg)
print("optimized:", [f"{f.name} ({len(f.values)} settings)" for f in feats])
display(pd.DataFrame(skipped, columns=["not optimized", "reason"]))
""")
code(r"""
if RUN_ADAPTATION:
    adapt = vd.adjust.optimize_all_events(cfg, tracks)
    display(save_table(adapt["summary"], "adaptation_summary"))
    display(save_table(adapt["settings_by_event"], "adaptation_settings"))
    save(plots.adaptation(adapt), "adaptation")
    for e, r in adapt["per_event"].items():
        print(f"\n=== {e}: {r['baseline_time']:.3f} s -> {r['best_time']:.3f} s  ({r['evaluations']} setups evaluated)")
        display(vd.reports.events_table(r["result"]))
        vd.save_config(r["best_cfg"], RUN.file(f"setup_{e}.yaml"))
""")

md("""
## 9. Sensitivity, continuous optimization and recommendation
Choose the parameters, their bounds or discrete settings. Rule/physical limits go in the bounds.
""")
code(r"""
PARAMS = [
    opt.Param("front.spring_rate", (Q("250 lbf/in"), Q("450 lbf/in")), label="front spring"),
    opt.Param("rear.spring_rate", (Q("175 lbf/in"), Q("350 lbf/in")), label="rear spring"),
    opt.Param("front.static_camber_deg", (-3.0, -0.25), label="front static camber", step=0.25),
    opt.Param("rear.static_camber_deg", (-3.0, -0.25), label="rear static camber", step=0.25),
    opt.Param("steering.ackermann_fraction", choices=[0.92, 0.99], label="Ackermann"),
]
if RUN_SENSITIVITY:
    base, sens = opt.sensitivity(cfg, PARAMS, tracks)
    display(save_table(sens.round(4), "sensitivity"))
    save(plots.sensitivity_tornado(sens), "sensitivity");
""")
code(r"""
if RUN_OPTIMIZATION:
    t0 = time.time()
    result = opt.optimize(cfg, PARAMS, tracks, maxiter=OPT_MAXITER, popsize=OPT_POPSIZE, freq_bounds=(1.5, 4.0))
    rob = opt.robustness(cfg, result["best_cfg"], tracks)
    table, ev, verdict = opt.recommend(result, PARAMS, rob, units={
        "front.spring_rate": "lbf/in", "rear.spring_rate": "lbf/in"})
    display(save_table(table, "recommendation")); display(save_table(ev, "recommendation_events")); display(save_table(rob, "robustness"))
    print("\n".join(verdict)); print(f"({time.time() - t0:.0f} s)")
    save(plots.optimization_history(result), "optimization")
    vd.save_config(result["best_cfg"], RUN.file("recommended_setup.yaml"))
""")

NC.predictive_section(md, code, cfg="cfg", ptc="ptc", qss="res", number="10. ")
md("## 11. Save")
code(r"""
for e, lr in res.laps.items():
    if hasattr(lr, "frame"):
        save_table(lr.frame(), f"sim_{e}", sub="laps", index=False)
vd.save_config(cfg, RUN.file("car_as_simulated.yaml"))
""")
NC.finish(code)

nb = nbf.v4.new_notebook()
nb["cells"] = C
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = Path(__file__).resolve().parents[2] / "notebooks" / "vehicle_dynamics.ipynb"
nbf.write(nb, out)
print("wrote", out)
