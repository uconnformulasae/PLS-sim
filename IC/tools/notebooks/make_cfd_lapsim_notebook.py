"""Writes notebooks/cfd_lapsim.ipynb (run: python tools/notebooks/make_cfd_lapsim_notebook.py)."""
from pathlib import Path

import nbformat as nbf

C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# CT-17IC — CFD-coupled lap simulation
**The local full-car CFD (`fsae_cfd`) drives the lap simulation's aero model (`fsae_vd`), checked against CFD at the lap's own operating points.**

Chain: *CT17 geometry (CAD wings + binder hard points + 2026 photos) → CFD at straight running and one change of each attitude (heave, pitch, yaw) → per-component loads in lap-sim terms with 95 % confidence intervals → fitted component aero model → hold-out CFD at the lap's skidpad, fastest corner and hardest braking → the four events with each aero model, grip held at the baseline calibration.*

| piece | file |
|---|---|
| coupling (states, CFD runs, fit, modes, checks, laps, plots) | `fsae_vd/aero_cfd.py` |
| CFD solver and CT17 geometry | `fsae_cfd/` (`configs/ct17_cfd.yaml`) |
| command line (runs the CFD in the background) | `tools/cfd/cfd_lapsim.py` |
| tests | `tests/test_aero_cfd.py` |
| results | `results/cfd_lapsim/<date_time>/`; CFD runs cached in `results/cfd_lapsim/cfd_runs/` |

**Three ways to use the CFD in the lap sim** (`MODE`):

| mode | downforce / drag level | balance (CoP) | pitch, ride-height, yaw, side-force sensitivities |
|---|---|---|---|
| `sensitivities` (default) | coast-down (AB38) | binder (AB8) | **CFD**, where the CFD resolves them; the ASSUMED value otherwise |
| `calibrated` | coast-down | **CFD** | **CFD** |
| `absolute` | **CFD** | **CFD** | **CFD** |

At the `quick` / `coarse` grids the rear-wing flap gaps are smaller than a cell and the flaps stall (see `fsae_cfd/README.md`), so the CFD *level* and *split* are not yet trustworthy, while *changes with attitude* are more transferable — that is why `sensitivities` is the default. Use `calibrated` / `absolute` with `medium` / `fine` runs or CAD geometry.
""")
code(r"""
# --- 0. setup ------------------------------------------------------------------
import sys, pathlib, warnings, contextlib, io
ROOT = pathlib.Path.cwd().resolve()
if ROOT.name == "notebooks":
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, matplotlib.pyplot as plt
import fsae_vd as vd, fsae_pt as fp
from fsae_vd import aero_cfd as AC, aero_study as AS
pd.set_option("display.width", 220, "display.max_columns", 40, "display.precision", 4)

# ============================ SETTINGS: everything meant to be changed is in this cell ====================
RESOLUTION = "medium"     # CFD grid: quick (60 mm) / coarse (45 mm) / medium (32 mm) / fine (24 mm)
FIT_SPEED = 20.1          # m/s: 45 mph, the coast-down calibration speed
RUN_CFD = False           # True: run missing CFD states here (~25-35 min each at quick);
                          # False: use the cache (fill it with: python tools/cfd/cfd_lapsim.py --stage cfd)
MODE = "sensitivities"    # how the lap sim uses the CFD (table above)
TRACK_SET = "ic_2026"
CAR_LENGTHS, AVERAGE_FROM = 10.0, 4.0   # CFD run length and start of averaging, in flow passes over the car
CACHE = AC.CACHE                        # where the CFD runs are kept (results/cfd/runs)

OUT = AC.new_run_folder(RESOLUTION)
def save(fig, name):
    if fig is not None:
        fig.savefig(OUT / f"{name}.png", bbox_inches="tight", dpi=120)
    return fig
print("results ->", OUT)
""")

md("""
## 1. The CFD car: CAD wings, measured wing height, body from the binder and the 2026 photos
In `fsae_cfd/configs/ct17_cfd.yaml`:

* **both wings are the team's CAD** (`data/cad/Aerodynamic Elements/*.STL`, tag `CAD`): the hollow carbon skins are made solid from their outer sections, the front-wing half is mirrored, endplates / fences / swan necks are used as exported;
* **front wing at the measured 3.75 in ground clearance** (taken at the wing's lowest edge; the main plane is 20 mm higher);
* the wings' fore-aft positions and the rear wing's height are still ASSUMED / from the photos (the rear wing's swan necks and stay land on the model's main hoop and rear bulkhead to within a few cm);
* **one sidepod, on the driver's left** (radiator), a **blunt, wide nose** on the main plane (tag `PHOTO`); body, sidepod and driver shapes are still ASSUMED.

Frontal area: model vs the binder's AB22 1.098 m² below.
""")
code(r"""
cf = AC.cfd()
from fsae_cfd import post as cpost
car = cf.build_car(str(AC.CFD_CONFIG))
print(f"frontal area {car.frontal_area(0.003):.3f} m^2 (AB22: 1.098 m^2), {len(car.parts)} parts, all closed: "
      f"{all(p.mesh.is_watertight() for p in car.parts)}")
photos = sorted((ROOT / "data" / "photos").glob("*.png"))
fig = plt.figure(figsize=(14, 10 if photos else 5))
views = [(10, 180, "model: front"), (12, -150, "model: front 3/4 (right side)")]
n = 2 if photos else 1
for j, (el, az, t) in enumerate(views):
    ax = fig.add_subplot(n, 2, (2 * j + 2) if photos else (j + 1), projection="3d")
    cpost.render_car(car, ax, elev=el, azim=az, title=t)
for j, p in enumerate(photos[:2][::-1]):
    ax = fig.add_subplot(2, 2, 2 * j + 1); ax.imshow(plt.imread(p)); ax.set_title(f"photo: {p.stem}"); ax.axis("off")
fig.tight_layout(); save(fig, "geometry_vs_photos");
""")

md("""
## 2. The calibrated lap-sim car (baseline aero)
`fp.calibrate.build_car` identifies the powertrain from the Michigan logs and scales grip to the 5.092 s skidpad with the baseline aero in the loop. **Grip stays fixed from here on**: only the aero changes between models.
""")
code(r"""
kw = {}
try:
    from fsae_vd.track_sets import load_track_set
    kw = load_track_set(TRACK_SET).build_car_kwargs()
except Exception:
    kw = {"autocross_track": "data/tracks/ic_tracks2026/autocross_2026.csv",
          "endurance_track": "data/tracks/ic_tracks2026/endurance_2026_backstretch.csv"}
with contextlib.redirect_stdout(io.StringIO()):
    cfg, ptc, logs, info = fp.calibrate.build_car(ROOT, verbose=False, **kw)
veh0 = fp.PTVehicle(cfg, ptc)
base_events = AS.run(cfg, ptc)
print(f"grip lambda_mu = {cfg.tires.lambda_mu:.3f}; air density {veh0.rho:.4f} kg/m^3")
display(veh0.aero_model.table().round(3))
""")

md("""
## 3. CFD states
Four **fit** states at 45 mph — straight, 15 mm heave, 0.74° nose-down pitch, 5° body slip — and **check** states taken from the baseline lap: the skidpad (rotating frame, R = 9.125 m), the fastest autocross corner and the hardest braking point, each at the heave, pitch, roll and body slip the lap sim solved there. The fit never sees the check states.
""")
code(r"""
states = AC.fit_states(FIT_SPEED) + AC.check_states(veh0, base_events.laps)
S = {s.name: s for s in states}
for s in states:
    print(s.describe())
results = AC.run_states(states, resolution=RESOLUTION, only_cached=not RUN_CFD, cache=CACHE,
                       car_lengths=CAR_LENGTHS, average_from=AVERAGE_FROM)
missing = [s.name for s in states if s.name not in results]
if [m for m in missing if S[m].role == "fit"]:
    raise SystemExit(f"MISSING DATA: the CFD runs of the fit states are not in the cache {CACHE} (missing: {missing}). "
                     "Set RUN_CFD = True in the first code cell (about 30 min per state at RESOLUTION = 'quick'), "
                     "or fill the cache in the background: python tools/cfd/cfd_lapsim.py --stage cfd")
""")
code(r"""
rows = []
for n, r in results.items():
    s = r.summary()
    rows.append({"state": n, "role": S[n].role, "ClA": s["ClA_m2"][0], "+/-": s["ClA_m2"][1], "CdA": s["CdA_m2"][0],
                 "+/- ": s["CdA_m2"][1], "front balance": s["front_balance"][0], "side force [N]": s["side_N"][0],
                 "max |div u|": r.meta.get("max_div"), "cells": r.meta.get("cells"),
                 "run [min]": r.meta["timings"].get("run_s", np.nan) / 60})
cfd_tab = pd.DataFrame(rows).set_index("state"); cfd_tab.to_csv(OUT / "cfd_states.csv")
display(cfd_tab.round(4))
display(pd.concat({n: AC.component_loads(r, S[n].turn)[["F", "F_ci", "D", "D_ci", "F_front", "Fy", "Fy_ci"]]
                   for n, r in results.items()}, names=["state"]).round(4))
""")
md("""
**Per-run checks.** `max |div u|` is the continuity residual (should be ~1e-12 or less); `+/-` are 95 % statistical half-widths from batch means of the time history. The component loads are in lap-sim terms (coefficients = force / q): F downforce, D drag, F_front front-axle share incl. the drag moment, Fy side force toward the turn center.
""")

md("""
## 4. What each attitude does (CFD)
Change of each component's downforce and drag from the straight state. A change is **resolved** when it is larger than its 95 % confidence interval (CIs of both runs combined); only resolved sensitivities replace the ASSUMED values in `sensitivities` mode.
""")
code(r"""
ct = AC.change_table(results, S)
ct.to_csv(OUT / "cfd_changes.csv", index=False)
fig, axs = plt.subplots(1, 2, figsize=(15, 4))
AC.plot_changes(ct, "F", axs[0]); AC.plot_changes(ct, "D", axs[1]); fig.tight_layout(); save(fig, "cfd_changes")
display(ct[ct.quantity.isin(["F", "D"])].pivot_table(index=["state", "component"], columns="quantity",
        values=["change", "95% CI", "resolved"], aggfunc="first").round(4))
""")

md("## 5. The fit: lap-sim aero parameters from CFD")
code(r"""
fit = AC.fit_components({n: results[n] for n in ("base", "heave", "pitch", "yaw")}, S, veh0.L, veh0.a,
                        ground_effect=cfg.aero.ground_effect)
fit.save(OUT)
tab = fit.table()
basecomp = AC.model_for(cfg)
tab["baseline config"] = [getattr(basecomp.get(c), p if p != "ClA" else "ClA", np.nan) for c, p in tab.index]
display(tab.round(4))
tr = AC.trust(fit, cfg); tr.to_csv(OUT / "cfd_trust.csv")
display(tr[~tr.trusted])
""")
md("""
* `ClA`, `CdA`, `x`, `z` are the CFD level, center of pressure (from the front axle, + forward) and drag-line height; the baseline column shows the binder split *before* the coast-down scaling.
* `dClA_dh` [m²/m, + = more downforce lower], `dClA_dalpha` [m²/deg nose-down] are on top of the front wing's ground-effect curve; `yaw_loss_10deg` / `yaw_drag_10deg` are fractions at 10° local flow angle; `side_area` is CyA [m²/rad].
* `induced_drag` is fitted from the drag change that comes with the downforce change in heave and pitch (kept at the baseline when the downforce barely moves).
* **Resolved is not enough.** The second table lists sensitivities that are statistically resolved but not usable at this grid (`AC.trust`): a wing whose CFD downforce is far from the baseline is in a different flow state (the rear-wing flaps stall at quick / coarse), and the front wing's ride-height response needs the gap under it resolved by >= 4 cells. These keep their baseline value in `sensitivities` mode; they become usable at medium / fine grids.
""")

md("""
## 6. Into the lap sim, and the check against CFD
Every aero model (baseline and the three CFD modes) is evaluated at the attitude of every CFD state and compared with the CFD loads. Blue = fit states, red = **check states the fit never saw** (cornering in a rotating frame, roll, combined attitude). Error bars are the CFD's 95 % CI.
""")
code(r"""
cfgs = {"baseline (binder + ASSUMED)": cfg}
changes = {}
for m in AC.MODES:
    cfgs[f"CFD {m}"], changes[m] = AC.apply_fit(cfg, fit, m)
    changes[m].to_csv(OUT / f"changes_{m}.csv", index=False)
display(changes[MODE].round(4))
chk = []
for name, c in cfgs.items():
    d = AC.compare_model(AC.model_for(c) if "absolute" in name else fp.PTVehicle(c, ptc), results, S)
    d.insert(0, "aero model", name); chk.append(d)
chk = pd.concat(chk); chk.to_csv(OUT / "model_vs_cfd.csv", index=False)
fig, axs = plt.subplots(1, 4, figsize=(24, 6))
for ax, name in zip(axs, cfgs):
    AC.plot_check(chk, name, ax)
fig.tight_layout(); save(fig, "model_vs_cfd")
summ = (chk[chk.component == "total"].assign(abs_err=lambda d: d["model - CFD"].abs())
        .pivot_table(index=["aero model", "role"], columns="quantity", values="abs_err", aggfunc="mean"))
display(summ.round(4))
""")
md("""
How to read it: for the **absolute** model, the fit states lie on the diagonal by construction, and the check states test whether the model's *structure* (ground-effect curve, curved flow β + x·κ, two half-wings in roll, linear pitch/heave terms) carries the CFD to new attitudes. The calibrated / sensitivities models are scaled to the coast-down, so their offset from CFD is the CFD-vs-coast-down level difference, not a model error.
""")
code(r"""
check = chk[(chk.role == "check") & (chk["aero model"] == "CFD absolute") & (chk.component == "total")]
display(check[["state", "quantity", "CFD", "CFD 95% CI", "model", "model - CFD", "error / total ClA", "within CI"]].round(4))
""")

md("""
## 7. Lap simulation with the CFD aero
The four events gear by gear (`fsae_pt`) with each aero model; grip, powertrain and driver are identical.
""")
code(r"""
lap_tab, lap_res = AC.compare_laps(cfgs, ptc)
lap_tab.to_csv(OUT / "events.csv")
display(lap_tab.round(3))
aero_tab = AC.aero_summary(cfgs, ptc); aero_tab.to_csv(OUT / "aero_summary.csv")
display(aero_tab.round(3))
fig, ax = plt.subplots(figsize=(10, 4)); AC.plot_events(lap_tab, ax=ax); save(fig, "events_points")
""")
code(r"""
vehs = {n: fp.PTVehicle(c, ptc) for n, c in cfgs.items()}
save(AC.plot_lap_channels(vehs, lap_res, "autocross",
     ("v", "downforce", "drag", "front_share", "pitch_deg", "rear_wing_yaw_deg")), "autocross_channels");
display(pd.concat({n: AS.lap_summary(vehs[n], {"autocross": lap_res[n].laps["autocross"]}).T
                   for n in vehs}).round(3))
""")

md("""
## 8. What the numbers mean, and what would make them better
* **Use `sensitivities` results for set-up and design decisions at quick/coarse grids**: the coast-down fixes how much downforce and drag the car has; the CFD tells the lap sim how that changes with ride height, pitch, roll and yaw (previously ASSUMED).
* The CFD level (`absolute`) is below the coast-down at quick/coarse grids (rear-wing flaps stall: slot gaps < one cell) and the CoP is too far forward — do not use the `absolute` lap times as predictions until a `medium` or `fine` run (or CAD geometry) closes the gap to the coast-down.
* Sensitivities that are not **resolved** (change within the CFD's own confidence interval) keep their ASSUMED value; longer runs (`--car-lengths`), finer grids, or larger attitude steps resolve more of them.

**Needed from the team to tighten this:** the nose/body, sidepod and floor exported from the full-car assembly (one coordinate system, so parts land in place — the three loose files `MDF 2`, `Sidepod 4` and `ansys floors` have no position); two tape measurements — front axle to the front wing's leading edge, and ground to the rear wing endplate's top; whether the 3.75 in is to the endplates' lower edge or to the main plane; a coast-down or Fluent run at a second ride height to check the heave sensitivity.
""")

nb = nbf.v4.new_notebook()
nb["cells"] = C
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = Path(__file__).resolve().parents[2] / "notebooks" / "cfd_lapsim.ipynb"
nbf.write(nb, out)
print("wrote", out)
