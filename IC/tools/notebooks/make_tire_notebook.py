"""Writes notebooks/tire_dynamics.ipynb (run: python tools/notebooks/make_tire_notebook.py)."""
import sys
import nbformat as nbf
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import nb_common as NC  # noqa: E402

C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# CT-17IC tires and braking — deformation, slip dynamics, wheel lock-up, temperature
**Logged brake data → brake torque calibration → dynamic tire model (`fsae_vd/tire_dynamic.py`) → braking simulator → quasi-steady laps → transient chassis.**

""" + NC.usage("6 min", "results/tire_dynamics/<date_time>/", laps="qss-only") + r"""

What the dynamic tire adds to the steady tire model (`tire.py` / `mf61.py`):

| part | how |
|---|---|
| vertical deflection | measured stiffness table `tires.kt_*` (rate vs load and pressure), integrated over load |
| radii | loaded radius R0 − dz (lever arm of Fx); rolling radius R0 − dz/3 (sets wheel speed → slip) |
| contact patch | length from the deflected chord, width, area, mean contact pressure |
| carcass | fore-aft and lateral deflection F / k_carcass |
| tread | brush model: adhesion vs sliding zone along the patch, tread deflection |
| slip dynamics | carcass deflections are the states; relaxation length = slip stiffness / carcass stiffness (follows load and pressure) |
| wheel spin | I dω/dt = drive − brake − Fx·R_loaded − rolling loss: wheels can lock or spin; optional slip-controlled ideal ABS / traction control |
| temperature | tread surface + carcass nodes; sliding power heats the surface, hysteresis the carcass; grip vs temperature, pressure vs temperature |

Values tagged **ASSUMED** in `configs/ct17_baseline.yaml` (`tire_dynamics:`) are typical 10-inch FSAE numbers; brake torque per bar is **fitted from the CT-16 log** (`brakes:`, marked CHECK). The last section lists what to measure. Every figure and table of a run goes to `results/tire_dynamics/<date_time>/` (`results/tire_dynamics/latest` = the newest run); the brake analysis of each log is in its `brakes/` subfolder.
""")
code(r"""
# --- 0. setup ------------------------------------------------------------------
import sys, pathlib, warnings, time, contextlib, io, argparse
ROOT = pathlib.Path.cwd().resolve()
if ROOT.name == "notebooks":
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools" / "logs")); sys.path.insert(0, str(ROOT / "tools" / "studies"))
warnings.filterwarnings("ignore")
%matplotlib inline
import numpy as np, pandas as pd, matplotlib.pyplot as plt
import fsae_vd as vd
import fsae_pt as fp
from fsae_vd import tire_dynamic as td, multibody as mb
from fsae_vd.units import G0
import brake_analysis as BA            # tools/logs/brake_analysis.py
import tire_dynamics_demo as TD        # tools/studies/tire_dynamics_demo.py
import tire_braking_check as TB        # tools/logs/tire_braking_check.py
pd.set_option("display.width", 220, "display.max_columns", 40, "display.precision", 3)

CT16_LOG = ROOT / "data" / "logs" / "other" / "CT-16IC_Autocross_Generic testing_a_1719.xrk"
LOG_DIR = ROOT / "data" / "logs"
EV_BRAKE_LOGS = sorted((ROOT / "data" / "logs" / "other").glob("*brake test*.xrk"))   # the CT16-EV brake test
# ============================ SETTINGS: everything meant to be changed is in this cell ====================
RUN_ALL_LOGS = True      # brake analysis of every log in data/logs (~1 min)
RUN_TRANSIENT = True     # multibody autocross with dynamic tires, with and without ABS (~1 min)
TIRE_TEMP_C = 55.0       # tire temperature at the start of the braking studies (mid-session)
""" + NC.run_setup("tire_dynamics"))
NC.tracks_section(md, code)

md("""
## 1. Logged braking data
`tools/logs/brake_analysis.py` loads each AiM log, removes the pressure-sensor zero offsets, finds which IMU axis is really fore/aft (the logger is mounted 90° rotated on both cars), leaves logger dropouts empty instead of interpolating across them, and finds the braking events.

### 1a. CT-16 autocross (the log with front *and* rear pressure, front wheel speeds, rotor temperatures)
""")
code(r"""
def brake_log(path):
    with contextlib.redirect_stdout(io.StringIO()):
        log, info = BA.load_xrk(path)
    df, notes = BA.build_frame(log, info)
    ev = BA.find_events(df); fit = BA.fit_brake_gain(df)
    md_ = log.metadata or {}
    title = f"{md_.get('Vehicle', '')} {md_.get('Session', '')} {md_.get('Log Date', '')}".strip() or path.stem
    return df, ev, fit, notes, title

ct16, ev16, fit16, notes16, title16 = brake_log(CT16_LOG)
for n in notes16: print("-", n)
print({k: round(v, 4) if isinstance(v, float) else v for k, v in fit16.items()})
display(ev16.round(2))
""")
code(r"""
sub16 = "brakes/" + CT16_LOG.stem.replace(" ", "_")
save_table(ev16, "braking_events", sub=sub16, index=False)
BA.plot_overview(ct16, ev16, title16, RUN.path("overview.png", sub16))
BA.plot_analysis(ct16, ev16, fit16, title16, RUN.path("brake_analysis.png", sub16), 3.0)
BA.plot_map(ct16, ev16, title16, RUN.path("track_map.png", sub16));
""")
md("""
* **Bias**: rear ≈ 0.57 × front pressure (≈ 63 % front pressure). The logger's own `Brake_Bias` channel is unusable at low pressure.
* **Event 7** (≈ 82 → 32 km/h): the front-right wheel speed dips to ~12 km/h — a lock-up, or a speed-sensor glitch (the radar speed also glitches there).
* The **rear rotor runs ~90 °C hotter** than the front despite the front-heavy bias — check the IR sensor positions / emissivity or rotor sizes.

### 1b. Every log in `data/logs` (CT-17, Michigan 2026)
CT-17 notes: the rear pressure sensor reads ~116 bar at rest (faulty, ignored), there are no wheel speeds or radar (GPS speed only), and both endurance files are mostly logger dropouts.
""")
code(r"""
if RUN_ALL_LOGS:
    rows = []
    all_logs = [CT16_LOG] + EV_BRAKE_LOGS + sorted(LOG_DIR.glob("*.xrk"))
    args = argparse.Namespace(fs=50.0, threshold=3.0, out=OUT / "brakes", no_zero=False, show=False, all_channels=False,
                              xrk=all_logs)
    for p in all_logs:
        with contextlib.redirect_stdout(io.StringIO()):
            _, _, _, row = BA.analyze(p, args)
        plt.close("all")
        rows.append(row)
    brake_summary = pd.DataFrame(rows).set_index("log")
    display(save_table(brake_summary.round(2), "summary", sub="brakes"))
""")
code(r"""
if RUN_ALL_LOGS:
    autox = sorted(LOG_DIR.glob("*AutoX*.xrk"))
    if autox:
        d17, e17, f17, n17, t17 = brake_log(autox[0])
        BA.plot_overview(d17, e17, f"{autox[0].stem}: {t17}", RUN.path("overview.png", "brakes/" + autox[0].stem));
""")

md("""
### 1c. CT16-EV brake test (log in data/logs/other)
A dedicated brake test: front and rear line pressure, front-left wheel speed (lock-up check) and GPS. The logger's GPS clock is offset from the rest of the log in this file; the analysis lines it up by the log end.
""")
code(r"""
for p in EV_BRAKE_LOGS:
    dE, eE, fE, nE, tE = brake_log(p)
    for n in nE: print("-", n)
    subE = "brakes/" + p.stem.replace(" ", "_")
    display(save_table(eE, "braking_events", sub=subE, index=False).round(2))
    BA.plot_overview(dE, eE, tE, RUN.path("overview.png", subE))
    BA.plot_analysis(dE, eE, fE, tE, RUN.path("brake_analysis.png", subE), 3.0)
    BA.plot_map(dE, eE, tE, RUN.path("track_map.png", subE))
if not EV_BRAKE_LOGS:
    print("no extra .xrk logs in the project root")
""")
md("""
## 2. The car and the tire structure
The calibrated car from `fp.calibrate.build_car` (powertrain identified from the logs, grip scaled to the 5.092 s skidpad), as in the other notebooks.
""")
code(r"""
with contextlib.redirect_stdout(io.StringIO()):
    cfg, ptc, logs, info = fp.calibrate.build_car(ROOT, verbose=False, **TS.build_car_kwargs())
veh = fp.PTVehicle(cfg, ptc)
for w in veh.warnings: print("note:", w)
print(f"grip lambda_mu = {cfg.tires.lambda_mu:.3f};  tire pressures F/R = {cfg.tires.pressure_front/6894.757:.1f} / "
      f"{cfg.tires.pressure_rear/6894.757:.1f} psi (hot)")
gains = cfg.brakes.torque_gains()
print(f"brake torque per wheel: front {gains[0]*1e5:.2f}, rear {gains[1]*1e5:.2f} N*m/bar;  rear pressure = "
      f"{cfg.brakes.rear_pressure_ratio:.3f} x front + {cfg.brakes.rear_pressure_offset/1e5:.2f} bar")
td_rows = [(f.name, getattr(cfg.tire_dynamics, f.name), f.metadata.get("unit", ""), f.metadata.get("source", ""))
           for f in __import__("dataclasses").fields(cfg.tire_dynamics)]
display(pd.DataFrame(td_rows, columns=["parameter", "value", "unit", "source"]).set_index("parameter"))
""")
code(r"""
S = td.TireStructure(cfg); F = td.SteadyForces(veh)
rows = []
for p_psi in (8, 10, 12, 14):
    p = p_psi * 6894.757
    for fz in (300, 700, 1100, 1500, 2000):
        dz = S.deflection(fz, p); Rl, Re = S.radii(dz); a, w, area = S.patch(dz)
        Ck, Ca = F.stiffness(fz); sx, sy = S.relaxation(Ck, Ca, p)
        rows.append({"p_psi": p_psi, "Fz_N": fz, "dz_mm": 1e3*dz, "R_loaded_mm": 1e3*Rl, "R_eff_mm": 1e3*Re,
                     "patch_len_mm": 2e3*a, "contact_kPa": fz/area/1e3, "relax_x_m": sx, "relax_y_m": sy})
structure = pd.DataFrame(rows); display(structure.pivot(index="Fz_N", columns="p_psi",
                                       values=["dz_mm", "patch_len_mm", "contact_kPa"]).round(1))
save_table(structure, "tire_structure", index=False)
""")
code(r"""
fig, axs = plt.subplots(1, 3, figsize=(16, 4.5), constrained_layout=True)
cols = [BA.C_BLUE, BA.C_AQUA, BA.C_ORANGE, BA.C_YELLOW]
for fz, c in zip((400, 800, 1200, 1600), cols):
    k = np.linspace(-1, 1, 401); a_ = np.radians(np.linspace(-15, 15, 301))
    axs[0].plot(k, [F.forces(x, 0.0, fz, 0.0, None)[0] for x in k], color=c, lw=1.8, label=f"Fz {fz} N")
    axs[1].plot(np.degrees(a_), [F.forces(0.0, x, fz, 0.0, None)[1] for x in a_], color=c, lw=1.8, label=f"Fz {fz} N")
fz = 1000
for al, c in zip((0, 2, 4, 8), cols):
    k = np.linspace(-1, 0, 201)
    f = np.array([F.forces(x, np.radians(al), fz, 0.0, None) for x in k])
    axs[2].plot(-f[:, 0], f[:, 1], color=c, lw=1.8, label=f"slip angle {al} deg")
axs[0].set(xlabel="slip ratio [-]", ylabel="Fx [N]", title="longitudinal (falls to the locked-wheel level)")
axs[1].set(xlabel="slip angle [deg]", ylabel="Fy [N]", title="lateral")
axs[2].set(xlabel="braking force [N]", ylabel="Fy [N]", title=f"combined, Fz {fz} N, braking 0 -> locked")
for a in axs: BA._style(a); a.legend(fontsize=8, frameon=False)
save(fig, "force_curves");
""")
md("""
## 3. Inside the contact patch under braking (brush model)
Near the leading edge the tread sticks to the road and its deflection grows linearly; where the needed friction exceeds μ × contact pressure the tread slides. As braking slip grows the sliding zone moves forward until, at the peak of the force curve, it reaches the leading edge — beyond that (and when locked) the whole patch slides.
""")
code(r"""
save(TD.contact_patch(veh, OUT), "contact_patch");
""")

md("""
## 4. Braking simulator
`td.simulate_braking`: four dynamic corners, pitch and roll load transfer from the vehicle model, aero, wheel spin and lock-up, tire deformation and temperature. Driven by a pedal ramp (here) or a logged pressure trace (section 5).

### 4a. Pedal pressure sweep — where does it lock, and what does lock-up cost?
""")
code(r"""
sweep, fig = TD.braking_sweep(veh, OUT); save(fig, "braking_sweep")
q = sweep[~sweep["abs"]]
lock = q[(q.front_locked_s > 0) | (q.rear_locked_s > 0)]
if len(lock):
    print(f"first lock-up at {lock.p_bar.iloc[0]:.1f} bar front: "
          f"{'REAR' if lock.rear_locked_s.iloc[0] > 0 else 'FRONT'} axle first")
display(save_table(sweep.pivot(index="p_bar", columns="abs", values=["stop_distance_m", "peak_decel_g", "front_locked_s",
                                                         "rear_locked_s"]).round(2), "braking_sweep"))
""")
md("### 4b. One hard stop, straight line and trail braking — every tire's deformation")
code(r"""
r_str, fig = TD.braking_deformation(veh, OUT, v0=22.0, p=60e5, ay=0.0, name="braking_straight"); save(fig, "braking_straight")
r_trl, fig = TD.braking_deformation(veh, OUT, v0=22.0, p=60e5, ay=0.6*G0, name="braking_trail"); save(fig, "braking_trail")
r_abs, fig = TD.braking_deformation(veh, OUT, v0=22.0, p=60e5, ay=0.6*G0, ideal_abs=True, name="braking_trail_abs"); save(fig, "braking_trail_abs")
display(save_table(pd.DataFrame({"straight": r_str.summary, "trail 0.6 g": r_trl.summary, "trail 0.6 g, ideal ABS": r_abs.summary}).T.round(2), "braking_stops"))
for n in r_trl.notes: print("note:", n)
""")
md("""
* Under braking the **front tires squash and their patches lengthen**; the rears unload, so their patches shrink — the inside rear most of all when trail braking, which is why it locks first.
* **Carcass fore-aft deflection** is several mm; lateral carcass deflection in a corner is larger still. These are what the relaxation lengths come from.
* A **locked tire slides over its whole patch**: its tread surface heats far faster than a rolling tire's, and its lateral force collapses (the `lateral_shortfall_N` column: the car would run wide / rotate).
""")

md("""
### 4c. Brake test on the run-up (the `brake_test` file of the track set, `brake_test_runup_2026.csv` for `ic_2026`)
The car accelerates from rest along the brake-test run-up (gear by gear, full powertrain), then the driver stands on the brakes: the entry speed comes from the track file, not a guess.
""")
code(r"""
runup = TS.load("brake_test", cfg.sim.ds)        # the brake_test file of TRACK_SET
if runup is None:
    print("this track set has no brake_test file: section skipped")
else:
    with contextlib.redirect_stdout(io.StringIO()):
        _res0 = fp.run_events_pt(cfg, ptc, veh=veh, events=("acceleration",))
    acc = fp.lapsim_pt.solve_pt(runup, veh, _res0.tggv, _res0.tables, v0=0.0)
    v_entry = float(acc.v[-1])
    print(f"run-up {runup.length:.1f} m -> entry speed {3.6 * v_entry:.1f} km/h in {acc.time:.2f} s")
    bt = {}
    for abs_ in (False, True):
        for p in (40e5, 70e5):
            r = td.simulate_braking(veh, v_entry, p_max=p, ideal_abs=abs_, tire_temp_C=TIRE_TEMP_C)
            bt[f"{p/1e5:.0f} bar{', ideal ABS' if abs_ else ''}"] = r.summary
    display(save_table(pd.DataFrame(bt).T.round(2), "brake_test_runup"))
    r_bt, fig = TD.braking_deformation(veh, OUT, v0=v_entry, p=70e5, ay=0.0, name="brake_test_runup_stop")
    save(fig, "brake_test_runup_stop");
""")
md("""
## 5. Calibration and check against the logged stops
Brake torque per bar is fitted from the CT-16 log (deceleration vs pressure; the front/rear split is fixed by the 60 % force bias because the two pressures move together). Each hard stop is then replayed: the **logged pressures and lateral acceleration** drive the simulator from the logged entry speed, starting at brake application.

The vehicle is the CT-17 model while the log is CT-16, so offsets of a few percent are expected.
""")
code(r"""
fit = td.fit_brake_torque(ct16, veh)
display(pd.Series(fit["fit"]).to_frame("brake torque fit"))
cases, rows = [], []
for _, e in ev16.nlargest(5, "p_f_peak_bar").sort_values("event").iterrows():
    w, r = TB.replay(veh, ct16, e, engine_brake=max(fit["fit"]["c0_N"], 0.0), tire_temp_C=TIRE_TEMP_C)
    cases.append((e, w, r)); rows.append({"event": int(e.event), **TB.metrics(w, r)})
val = save_table(pd.DataFrame(rows).set_index("event"), "braking_validation")
display(val[["v0_kph", "dv_log_kph", "dv_sim_kph", "v_rms_err_kph", "peak_decel_log_g", "peak_decel_sim_g",
             "log_front_min_wheel_ratio", "sim_front_min_wheel_ratio", "peak_ay_log_g"]].round(2))
save(TB.plot(cases, OUT / "braking_validation.png", "Logged pressures -> dynamic tire model vs CT-16 log"), "braking_validation");
""")
md("""
Read the speed panels: dashed = simulation, thick gray = log, thin green = logged front wheels, orange = simulated inside front wheel. Most stops track the logged speed within a few km/h. Event 7 is the exception: the log decelerates harder at the same pressure and shows a front-wheel dip the flat-road model does not reproduce (bump / curb, or the speed glitch).
""")

md("""
## 6. Deformation and temperature along the quasi-steady laps
`td.lap_tire_channels(veh, lap, n_laps=3)`: per-tire loads and forces from the lap state, slips from the brush model, temperatures integrated over three laps. The lap time itself is not re-solved with temperature-dependent grip; `grip_T_*` shows how far each tire is from its window.
""")
code(r"""
with contextlib.redirect_stdout(io.StringIO()):
    res = fp.run_events_pt(cfg, ptc, veh=veh)
display(res.table().round(3))
lap_ch = {}
for e in ("autocross", "endurance"):
    if e in res.laps:
        ch, fig = TD.lap_tire(cfg, OUT, veh=veh, lap=res.laps[e], name=f"lap_tire_{e}")
        save(fig, f"lap_tire_{e}")
        save_table(ch, f"lap_tire_channels_{e}", sub="channels", index=False)
        lap_ch[e] = ch
""")
code(r"""
rows = []
for e, ch in lap_ch.items():
    for k in td.WHEELS:
        rows.append({"event": e, "tire": TD.WN[k], "max dz [mm]": ch[f"dz_mm_{k}"].max(),
                     "max |carcass y| [mm]": ch[f"carcass_y_mm_{k}"].abs().max(),
                     "max |carcass x| [mm]": ch[f"carcass_x_mm_{k}"].abs().max(),
                     "patch len min-max [mm]": f"{ch[f'patch_len_mm_{k}'].min():.0f}-{ch[f'patch_len_mm_{k}'].max():.0f}",
                     "mean sliding [%]": ch[f"slide_pct_{k}"].mean(),
                     "tread T end [C]": ch[f"T_surf_{k}"].iloc[-1], "grip_T end": ch[f"grip_T_{k}"].iloc[-1]})
display(save_table(pd.DataFrame(rows).set_index(["event", "tire"]).round(2), "lap_tire_summary"))
""")

md("### 6b. Every track in the track set\nOne lap of each track file (gear by gear), then the tire channels of each lap: how hard each track works the tires.")
code(r"""
laps_all = nu.laps_on_tracks(veh, res.tggv, TRACKS, solver="pt", tables=res.tables)
display(save_table(nu.lap_table(laps_all).round(2), "laps_every_track"))
rows = []
for name, lap_ in laps_all.items():
    ch = td.lap_tire_channels(veh, lap_, n_laps=1)
    W = td.WHEELS
    rows.append({"track": name, "lap_s": lap_.time,
                 "max dz [mm]": ch[[f"dz_mm_{k}" for k in W]].max().max(),
                 "max |carcass y| [mm]": ch[[f"carcass_y_mm_{k}" for k in W]].abs().max().max(),
                 "max |carcass x| [mm]": ch[[f"carcass_x_mm_{k}" for k in W]].abs().max().max(),
                 "mean sliding [%]": ch[[f"slide_pct_{k}" for k in W]].mean().mean(),
                 "front-outside tread T end [C]": ch["T_surf_fo"].iloc[-1]})
display(save_table(pd.DataFrame(rows).set_index("track").round(2), "tire_every_track"))
save(nu.plot_lap_speeds(laps_all), "laps_every_track");
""")
md("""
## 7. Transient multibody chassis with dynamic tires
`mb.Chassis(veh, dynamic_tires=True)`: the full pitch / roll / yaw model drives the autocross with the dynamic corners — slip relaxation in both directions, wheel spin, temperature. `ideal_abs=False` lets wheels lock under the driver's braking demand (traction limiting stays on: the driver model commands force, not throttle).
""")
code(r"""
if RUN_TRANSIENT:
    tracks = fp.make_tracks(cfg)
    lap = res.laps["autocross"]
    runs = {}
    for name, kw in (("fixed-relaxation tires", {}), ("dynamic tires, ideal ABS", {"dynamic_tires": True}),
                     ("dynamic tires, no ABS", {"dynamic_tires": True, "ideal_abs": False})):
        t0 = time.time()
        runs[name] = mb.Chassis(veh, driver_level=0.98, **kw).run(tracks["autocross"], lap, v0=1.0, name=name)
        print(f"{name:28s} {runs[name].summary['time_s']:7.2f} s  completed={runs[name].summary['completed']}  "
              f"max body slip {runs[name].summary['max_beta_deg']:.1f} deg   ({time.time() - t0:.0f} s wall)")
    print(f"quasi-steady lap: {lap.time:.2f} s")
""")
md("""
**Without ABS the car can spin.** With the CT-16 pressure split (rear = 0.575 × front + 0.84 bar) the rear wheels lock before the fronts (section 4a). When the driver model asks for its quasi-steady braking in a corner entry, an unloaded rear wheel locks, its lateral force collapses and the car rotates: if the run above did not complete, that is why. It is a setup finding, not a model failure: **move the bias forward (or check the CT-17 balance bar)**, then re-run. The plots below show the run up to that point.
""")
code(r"""
if RUN_TRANSIENT:
    names = ["dynamic tires, ideal ABS", "dynamic tires, no ABS"]
    wh = {"fl": BA.C_BLUE, "fr": BA.C_AQUA, "rl": BA.C_ORANGE, "rr": BA.C_YELLOW}
    keys = [("kappa_{}", "slip ratio"), ("alpha_deg_{}", "slip angle [deg]"), ("dz_mm_{}", "vertical defl. [mm]"),
            ("carcass_x_mm_{}", "carcass fore-aft [mm]"), ("carcass_y_mm_{}", "carcass lateral [mm]"),
            ("slide_pct_{}", "patch sliding [%]"), ("T_surf_{}", "tread temp [C]")]
    fig, axs = plt.subplots(len(keys) + 1, 2, figsize=(16, 2.2 * (len(keys) + 1)), sharex=True, constrained_layout=True)
    for j, n in enumerate(names):
        d = runs[n].df
        axs[0, j].plot(d.s, 3.6 * d.v, color=BA.C_INK2, lw=1.4); axs[0, j].set_title(n, loc="left", fontsize=10)
        axs[0, j].set_ylabel("speed [km/h]")
        for i, (k, lab) in enumerate(keys, start=1):
            for w, c in wh.items():
                axs[i, j].plot(d.s, d[k.format(w)], color=c, lw=1.0, label=w)
            axs[i, j].set_ylabel(lab)
        axs[1, j].legend(fontsize=7, frameon=False, ncol=4)
        axs[-1, j].set_xlabel("distance [m]")
    for a in axs.ravel(): BA._style(a)
    save(fig, "multibody_dynamic_tires");
""")
code(r"""
if RUN_TRANSIENT:
    for n, r in runs.items():
        if "kappa_fl" in r.df:
            lk = r.df[[f"locked_{w}" for w in ("fl", "fr", "rl", "rr")]].mean() * 100
            print(f"{n:28s} time locked [%]: " + "  ".join(f"{k[-2:]} {v:.1f}" for k, v in lk.items()))
            save_table(r.df, f"multibody_{n.replace(' ', '_').replace(',', '')}", sub="channels", index=False)
""")

md("""
## 8. What to measure next
1. **Brake hardware for the CT-17** — caliper piston areas, pad μ, rotor effective radii (`brakes.piston_area_*`, `pad_mu`, `rotor_radius_*`) — replaces the CT-16 fit (r² ≈ 0.6).
2. **A working rear pressure sensor and front wheel speeds on the CT-17** — the CT-17 logs cannot show bias or lock-up today.
3. **Tire temperatures** (IR sensors or a pyrometer after runs) to fit the thermal constants and the grip window (`optimum_temp_C`, `temp_window_C`, heat capacities, conductances).
4. **Relaxation lengths / carcass stiffness** (TTC transient data, or a step-steer log with wheel speeds) for `carcass_kx`, `carcass_ky`; **slip stiffness** from TTC drive/brake data for `slip_stiffness_per_load`.
5. **Wheel and driveline spin inertias** (`wheel_inertia_front/rear`) — the rear in gear also carries the engine.
6. **Contact patch size** at a few loads (ink or pressure film) to check `patch_length_factor`, `patch_width_fraction`.
""")
NC.finish(code)

nb = nbf.v4.new_notebook()
nb["cells"] = C
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = Path(__file__).resolve().parents[2] / "notebooks" / "tire_dynamics.ipynb"
nbf.write(nb, out)
print("wrote", out)
