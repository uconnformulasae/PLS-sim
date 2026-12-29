"""A suspension design through the lap simulation: the four events, the numbers that describe
the car, link loads, and comparisons / sweeps between designs.

    car = baseline_car(ROOT, TS)                  # the calibrated car as built (engine, grip, tracks)
    base = run(SuspensionDesign.from_config(car.cfg), car)
    new = run(D, car)
    compare({"as built": base, "mine": new})      # times, points and vehicle-dynamics numbers side by side

Grip (tires.lambda_mu) and the engine are calibrated once, on the car as built, and held for every
design: they belong to the tires and the engine, not to the suspension.
"""
from __future__ import annotations

import contextlib
import dataclasses as dc
from pathlib import Path
import io

import numpy as np
import pandas as pd

from fsae_vd.units import G0, LBF, INCH
from . import loads as SL
from .design import SuspensionDesign

EVENTS = ("acceleration", "skidpad", "autocross", "endurance")


@dc.dataclass
class Car:
    cfg: object            # fsae_vd CarConfig, as built
    ptc: object            # fsae_pt powertrain config (None -> simple fsae_vd powertrain)
    info: dict


def baseline_car(root, track_set=None, **kw) -> Car:
    """The car as built, calibrated the way the other notebooks do it (fsae_pt.calibrate.build_car)."""
    import fsae_pt as fp
    kw = dict(kw)
    if track_set is not None:
        kw.update(track_set.build_car_kwargs())
    with contextlib.redirect_stdout(io.StringIO()):
        cfg, ptc, logs, info = fp.calibrate.build_car(root, verbose=False, **kw)
    return Car(cfg, ptc, info)


def stored_car(root, track_set=None, vehicle="ct17_baseline.yaml", powertrain="ct17_powertrain.yaml") -> Car:
    """The car exactly as its config files store it: no engine refit to the logs on loading. This is the car the
    website solves (web/bridge/lapsim_web._load), so laps, points and saved laps agree between the two."""
    import fsae_pt as fp
    import fsae_vd as vd
    root = Path(root)
    cfg = vd.load_config(str(root / "configs" / vehicle))
    ptc = fp.load_pt_config(str(root / "configs" / powertrain))
    if track_set is not None:
        track_set.apply(cfg)
    return Car(cfg, ptc, {"source": "stored configs", "vehicle": vehicle, "powertrain": powertrain})


@dc.dataclass
class Result:
    name: str
    design: SuspensionDesign
    cfg: object
    res: object                 # event results (times, points, laps, vehicle)
    veh: object
    metrics: pd.Series
    kin: pd.DataFrame           # kinematic numbers, front / rear
    peaks: pd.DataFrame         # peak link loads over the events
    checks: list                # things to look at before trusting the run


def run(design: SuspensionDesign, car: Car, events=EVENTS, name=None) -> Result:
    """Lap-simulate a design. Returns times / points, vehicle-dynamics numbers and link loads."""
    from fsae_vd import aero_study as AS
    cfg = design.to_config(car.cfg)
    res = AS.run(cfg, car.ptc, events=events)
    veh = res.vehicle
    infl = {w: SL.Influence(design.axle(w).corner()) for w in ("front", "rear")}
    peaks = SL.peak_link_loads(veh, res.laps, infl, events)
    kin = kinematics_table(veh)
    m = metrics(res, design, peaks)
    return Result(name or design.name, design, cfg, res, veh, m, kin, peaks, check(design, veh, res))


def kinematics_table(veh) -> pd.DataFrame:
    """Geometry numbers of both axles from the solved linkage."""
    rows = {}
    for nm, A, R in (("front", veh.Af, veh.Rf), ("rear", veh.Ar, veh.Rr)):
        s, k = A.summary(), (A.k.static if A.k is not None else {})
        d = {"roll-center height [mm]": 1e3 * float(A.rc(0.0)),
             "front-view swing arm [mm]": 1e3 * A.fvsa,
             "static camber [deg]": float(s["static_camber_deg"]), "static toe [deg]": float(s["static_toe_deg"]),
             "camber gain [deg per 25 mm bump]": float(A.dcamber(0.025) - A.dcamber(0.0)),
             "bump steer [deg per 25 mm bump]": float(A.toe(0.025) - A.toe(0.0)),
             "track change [mm per mm bump, per side]": k.get("track_change_mm_per_mm", np.nan),
             "kingpin inclination [deg]": float(s["kpi_deg"]), "caster [deg]": float(s["caster_deg"]),
             "scrub radius [mm]": float(s["scrub_radius_mm"]), "mechanical trail [mm]": float(s["mech_trail_mm"]),
             "motion ratio wheel/damper": float(s.get("motion_ratio_wheel_per_damper", np.nan)),
             "rod angle from vertical [deg]": float(s.get("rod_angle_deg", np.nan)),
             "rod length [mm]": 1e3 * k.get("pull_rod_length", np.nan),
             "damper length at ride height [mm]": 1e3 * k.get("damper_length_static", np.nan),
             "wheel rate [N/mm]": R.wheel_rate / 1e3, "wheel rate [lbf/in]": R.wheel_rate / (LBF / INCH),
             "ride rate [N/mm]": R.ride_rate / 1e3, "ride frequency [Hz]": R.ride_frequency,
             "roll stiffness, springs [N*m/deg]": np.radians(R.roll_stiffness_springs),
             "roll stiffness, anti-roll bar [N*m/deg]": np.radians(R.roll_stiffness_arb),
             "roll stiffness incl. tires [N*m/deg]": np.radians(R.roll_stiffness),
             "anti-dive [%]": 100 * veh.anti["anti_dive"] if nm == "front" else np.nan,
             "anti-lift [%]": 100 * veh.anti["anti_lift"] if nm == "rear" else np.nan,
             "anti-squat [%]": 100 * veh.anti["anti_squat"] if nm == "rear" else np.nan,
             "unsprung mass per corner [kg]": veh.mu_f if nm == "front" else veh.mu_r}
        rows[nm] = d
    return pd.DataFrame(rows)


def metrics(res, design=None, peaks=None) -> pd.Series:
    """One column of numbers for a run: event times and points, then the vehicle-dynamics values."""
    veh, c = res.vehicle, res.vehicle.cfg
    d = {}
    for e in EVENTS:
        if e in res.times:
            d[f"{e} [s]"] = res.times[e]
    if "endurance" in res.laps:
        d["endurance lap [s]"] = res.laps["endurance"].time
    for e in list(EVENTS) + ["efficiency"]:
        if e in res.points:
            d[f"{e} [pts]"] = res.points[e]
    d["dynamic events total [pts]"] = float(np.nansum([res.points.get(e, np.nan) for e in list(EVENTS) + ["efficiency"]]))
    if "skidpad" in res.times:
        R = c.events.skidpad_radius
        d["skidpad lateral acceleration [g]"] = (2 * np.pi * R / res.times["skidpad"]) ** 2 / R / G0
    for v in (10, 20):
        aym, mf, mr = veh.limit_balance(np.array([float(v)]))
        d[f"cornering limit at {v} m/s [g]"] = float(aym[0] / G0)
        d[f"limit balance at {v} m/s"] = "front-limited (understeer)" if mf[0] < mr[0] else "rear-limited (oversteer)"
    st = veh.state(15.0, 0.0, G0)
    d["roll gradient [deg/g]"] = float(st["roll_deg"])
    d["front share of roll stiffness [%]"] = 100 * veh.Kf / (veh.Kf + veh.Kr)
    d["front share of lateral load transfer at 1 g [%]"] = float(100 * st["lt_front"] * veh.tf /
                                                                 (st["lt_front"] * veh.tf + st["lt_rear"] * veh.tr))
    try:
        ay = np.array([0.3, 0.8]) * G0
        us = veh.handling_curve(15.0, ay)
        d["understeer gradient 0.3-0.8 g [deg/g]"] = float((us[1] - us[0]) / 0.5)
    except Exception:
        pass
    sb = veh.state(15.0, -1.0 * G0, 0.0)
    d["pitch under 1 g braking [deg]"] = float(sb["pitch_deg"])
    lap = res.laps.get("autocross")
    if lap is not None:
        s = lap.state
        d["autocross peak lateral [g]"] = float(np.abs(lap.ay).max() / G0)
        d["autocross peak braking [g]"] = float(-lap.ax.min() / G0)
        d["autocross max roll [deg]"] = float(np.abs(s["roll_deg"]).max())
        d["autocross max pitch [deg]"] = float(np.abs(s["pitch_deg"]).max())
        for k, nm, ax in (("fo", "front", c.front), ("ro", "rear", c.rear)):
            d[f"autocross max {nm} wheel travel [mm]"] = 1e3 * float(max(np.abs(s["travel"][k]).max(), np.abs(s["travel"][k[0] + "i"]).max()))
            d[f"autocross max {nm} damper travel [mm]"] = 1e3 * float(max(np.abs(s["damper"][k]).max(), np.abs(s["damper"][k[0] + "i"]).max()))
            d[f"autocross lowest {nm} inside wheel load [N]"] = float(s["Fz"][k[0] + "i"].min())
            d[f"autocross outside {nm} camber at peak lateral [deg]"] = float(s["camber"][k][np.argmax(np.abs(lap.ay))])
    d["car mass with driver [kg]"] = c.mass.total
    d["CG height [mm]"] = 1e3 * veh.h
    d["front weight [%]"] = 100 * veh.ff
    d["unsprung mass front / rear [kg per corner]"] = f"{veh.mu_f:.2f} / {veh.mu_r:.2f}"
    if peaks is not None and len(peaks):
        for axle in ("front", "rear"):
            p = peaks.loc[axle]
            rod = p.loc["pull/push rod"]
            d[f"{axle} rod peak force [N]"] = float(rod["peak_tension_N"] if rod["peak_tension_N"] >= rod["peak_compression_N"]
                                                    else -rod["peak_compression_N"])
            d[f"{axle} damper peak force [N]"] = float(max(p.loc["damper", "peak_tension_N"], p.loc["damper", "peak_compression_N"]))
            arms = p.drop(index=["damper", "pull/push rod"])
            d[f"{axle} largest arm / tie-rod force [N]"] = float(arms[["peak_tension_N", "peak_compression_N"]].to_numpy().max())
    return pd.Series(d, dtype=object)


def check(design, veh, res=None) -> list:
    """Things that make a design's numbers suspect. Empty list = nothing found."""
    out = []
    for which, A in (("front", veh.Af), ("rear", veh.Ar)):
        ax = design.axle(which)
        c = ax.corner()
        for z in (-0.03, 0.03):
            p = c.solve(z)
            err = [abs(np.linalg.norm(p.UBJ - p.LBJ) - c.kbj), abs(np.linalg.norm(p.tie_upr - c.tie_ch0) - c.tie_len0),
                   abs(p.wc[2] - (c.wc0[2] + z)), abs(np.linalg.norm(p.rod_pnt - p.pp_upr) - c.rod_len0)]
            if max(err) > 1e-5:
                out.append(f"{which}: the linkage does not close at {1e3 * z:+.0f} mm wheel travel (error {1e3 * max(err):.2f} mm): "
                           "a link is too short for that travel, or the rocker goes over center")
                break
        if A.mr_d is not None and A.mr_d <= 0:
            out.append(f"{which}: the damper gets LONGER in bump ({A.mr_d:.2f} mm of damper per mm of wheel): check the rocker arms and damper mount")
        elif A.mr_d is not None and not 0.3 < A.mr_d < 1.6:
            out.append(f"{which}: {A.mr_d:.2f} mm of damper travel per mm of wheel travel is outside 0.3-1.6")
        t = SL.link_forces(c, c.solve(0.0), (0.0, 0.0, 1000.0))["pull/push rod"]
        actual = "pull" if t > 0 else "push"
        if actual != ax.rod_type:
            out.append(f"{which}: the rod is called a {ax.rod_type} rod but it is in {'tension' if t > 0 else 'compression'} "
                       f"under wheel load: it works as a {actual} rod. Set rod_type='{actual}' or check its points")
        k = A.k.static if A.k is not None else {}
        if abs(k.get("bump_steer_deg_per_mm", 0.0)) > 0.02:
            out.append(f"{which}: bump steer {25 * k['bump_steer_deg_per_mm']:+.2f} deg per 25 mm of travel - check the tie rod's points")
        rc = 1e3 * float(A.rc(0.0))
        if not -25 < rc < 150:
            out.append(f"{which}: roll center at {rc:.0f} mm is outside -25..150 mm")
        cax = getattr(veh.cfg, which)
        lap = res.laps.get("autocross") if res is not None else None
        if lap is not None and cax.damper_stroke_available:
            trav = max(np.abs(lap.state["damper"][which[0] + "o"]).max(), np.abs(lap.state["damper"][which[0] + "i"]).max())
            if trav > cax.damper_stroke_available / 2:
                out.append(f"{which}: damper travel {1e3 * trav:.0f} mm in the autocross is more than half the "
                           f"{1e3 * cax.damper_stroke_available:.0f} mm stroke")
        if cax.ride_height is not None and min(p[2] for p in ax.points.values()) < 0.02:
            out.append(f"{which}: a hard point is less than 20 mm above the ground")
    for w in getattr(veh, "warnings", []):
        if "hardpoint" in w.lower() or "arb" in w.lower():
            out.append(w)
    return out


def frame_check(design, tubes_car, limit=0.06) -> pd.DataFrame:
    """Distance from every frame-side point to the nearest frame tube centerline [mm]. A pickup
    further than a tab's reach from any tube has nothing to bolt to. tubes_car: fsae_frame tubes in
    car axes (fsae_frame.to_car(load_tubes(...)))."""
    A = np.array([t.p0 for t in tubes_car])
    B = np.array([t.p1 for t in tubes_car])
    rows = []
    for which in ("front", "rear"):
        for k, p in design.axle(which).points.items():
            if not k.startswith("CHAS_") or k == "CHAS_RocAxi":
                continue
            if k == "CHAS_TiePnt" and which == "front":
                continue                                   # the rack end, not a frame tab
            q = np.array([-p[0], -p[1], p[2]])             # OptimumK axes -> the frame's car axes
            d = B - A
            s = np.clip(((q - A) * d).sum(1) / (d * d).sum(1), 0, 1)
            dist = np.linalg.norm(A + s[:, None] * d - q, axis=1)
            j = int(dist.argmin())
            rows.append({"axle": which, "point": k, "distance_mm": 1e3 * dist[j], "nearest_tube": j,
                         "tube_od_mm": 1e3 * tubes_car[j].od, "ok": bool(dist[j] <= limit)})
    return pd.DataFrame(rows).set_index(["axle", "point"])


# ----------------------------------------------------------------------------- comparing
def compare(results: dict, reference=None) -> pd.DataFrame:
    """Metrics of several runs side by side, plus each one's change from the reference (first by default)."""
    names = list(results)
    reference = reference or names[0]
    df = pd.DataFrame({n: r.metrics for n, r in results.items()})
    for n in names:
        if n == reference:
            continue
        num = pd.to_numeric(df[n], errors="coerce") - pd.to_numeric(df[reference], errors="coerce")
        df[f"{n} - {reference}"] = num
    return df


def compare_kinematics(results: dict) -> pd.DataFrame:
    """Kinematic numbers of several runs: columns (axle, design)."""
    return pd.concat({n: r.kin for n, r in results.items()}, axis=1).swaplevel(axis=1).sort_index(axis=1, level=0, sort_remaining=False)


def sweep(design, car, change, values, label="value", events=EVENTS) -> pd.DataFrame:
    """Run one change over a list of values. ``change(D, value)`` edits a copy of the design, e.g.

        sweep(D, car, lambda d, v: d.move("front", "UPRI_UppPnt", dz=v), [-10, -5, 0, 5, 10], "front UBJ dz [mm]")

    One row per value: event times, points and the main vehicle-dynamics numbers. A value whose
    geometry cannot be built or run is kept as a row with the reason."""
    rows = []
    for v in values:
        d = design.copy()
        row = {label: v}
        try:
            change(d, v)
            r = run(d, car, events)
            row.update({k: x for k, x in r.metrics.items() if isinstance(x, (int, float, np.floating))})
            for ax in ("front", "rear"):
                for k in ("roll-center height [mm]", "camber gain [deg per 25 mm bump]", "motion ratio wheel/damper",
                          "ride frequency [Hz]"):
                    row[f"{ax} {k}"] = r.kin.loc[k, ax]
            row["checks"] = "; ".join(r.checks)
        except Exception as e:                       # a geometry that cannot be assembled
            row["checks"] = f"FAILED: {type(e).__name__}: {e}"
        rows.append(row)
    return pd.DataFrame(rows).set_index(label)


def tidy(df, sig=5):
    """A table for display: numbers to ``sig`` significant figures, text left alone, blanks for missing."""
    def f(x):
        if isinstance(x, (bool, np.bool_)) or isinstance(x, str):
            return x
        if x is None or (isinstance(x, (float, np.floating)) and not np.isfinite(x)):
            return "" if x is None or np.isnan(x) else ("inf" if x > 0 else "-inf")
        if isinstance(x, (int, float, np.integer, np.floating)):
            return float(f"{float(x):.{sig}g}")
        return x
    out = df.copy()
    for c in out.columns:
        out[c] = out[c].map(f)
    return out
