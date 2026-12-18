"""The extra outputs each subsystem cares about, for every run of a Comparison.

``detail(cmp, subsystem)`` returns a list of (title, table or figure). The panels show them in the "subsystem detail"
tab; in code, ``for t, x in FC.detail(cmp, "brakes"): display(x)``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from fsae_vd.units import G0

ROW_SETS = {
    "aero": ["ClA front [m^2]", "ClA rear [m^2]", "CdA [m^2]", "top speed [km/h]", "acceleration trap speed [km/h]",
             "cornering limit at 10 m/s [g]", "cornering limit at 20 m/s [g]", "limit balance at 20 m/s",
             "pitch under 1 g braking [deg]", "car mass with driver [kg]", "CG height [mm]", "front weight [%]"],
    "mass": ["car mass with driver [kg]", "CG height [mm]", "front weight [%]", "unsprung mass front / rear [kg per corner]",
             "roll gradient [deg/g]", "front share of lateral load transfer at 1 g [%]", "understeer gradient 0.3-0.8 g [deg/g]",
             "cornering limit at 10 m/s [g]", "cornering limit at 20 m/s [g]", "acceleration trap speed [km/h]"],
    "handling": ["skidpad lateral acceleration [g]", "cornering limit at 10 m/s [g]", "limit balance at 10 m/s",
                 "cornering limit at 20 m/s [g]", "limit balance at 20 m/s", "roll gradient [deg/g]",
                 "front share of roll stiffness [%]", "front share of lateral load transfer at 1 g [%]",
                 "understeer gradient 0.3-0.8 g [deg/g]", "pitch under 1 g braking [deg]", "autocross peak lateral [g]",
                 "autocross peak braking [g]", "autocross max roll [deg]", "autocross max pitch [deg]",
                 "autocross max front damper travel [mm]", "autocross max rear damper travel [mm]",
                 "autocross lowest front inside wheel load [N]", "autocross lowest rear inside wheel load [N]",
                 "autocross outside front camber at peak lateral [deg]", "autocross outside rear camber at peak lateral [deg]"],
    "powertrain": ["acceleration [s]", "acceleration trap speed [km/h]", "top speed [km/h]", "autocross [s]", "endurance lap [s]",
                   "endurance [s]", "endurance fuel [L]", "fuel left at the end [L]", "endurance hottest coolant [degC]",
                   "endurance largest derate [%]", "efficiency [pts]", "dynamic events total [pts]"],
    "loads": ["front rod peak force [N]", "rear rod peak force [N]", "front damper peak force [N]", "rear damper peak force [N]",
              "front largest arm / tie-rod force [N]", "rear largest arm / tie-rod force [N]", "car mass with driver [kg]",
              "unsprung mass front / rear [kg per corner]"],
}


def rows(cmp, which):
    t = cmp.table()
    r = [x for x in ROW_SETS[which] if x in t.index]
    return t.loc[r]


def _safe(fn, *a, **k):
    try:
        return fn(*a, **k)
    except Exception as e:                    # a detail that cannot be made for this car is reported, not fatal
        return pd.DataFrame({"not available": [f"{type(e).__name__}: {e}"]})


# ------------------------------------------------------------------------------------------------ per subsystem
def suspension(cmp):
    from fsae_susp import plots as SP
    out = [("geometry numbers (front / rear)", _safe(cmp.kinematics)),
           ("handling numbers", rows(cmp, "handling")),
           ("link loads and masses", rows(cmp, "loads"))]
    res = {n: r for n, r in cmp.results.items() if r.kin is not None and len(r.kin)}
    if res:
        out.append(("wheel motion over travel", _safe(SP.kinematic_curves, res)))
        out.append(("motion ratio and wheel rate over travel", _safe(SP.motion_ratio, res)))
        best = cmp.best() or cmp.reference
        if best in cmp.results and cmp.reference in cmp.results:
            out.append((f"drawing: '{best}' over '{cmp.reference}' (gray)",
                        _safe(SP.views, cmp.results[best].design, reference=cmp.results[cmp.reference].design)))
    ck = cmp.checks()
    out.append(("checks (things to look at before trusting a run)", ck if len(ck) else pd.DataFrame({"checks": ["none tripped"]})))
    return out


def mass(cmp):
    return [("mass, CG and what they do to the handling", rows(cmp, "mass")),
            ("roll over the autocross lap", _safe(cmp.plot_laps, "autocross", channels=("speed", "time gained", "roll")))]


def aero(cmp):
    out = [("aero coefficients and what they do", rows(cmp, "aero"))]
    out.append(("autocross: speed and lateral g", _safe(cmp.plot_laps, "autocross", channels=("speed", "time gained", "lateral g"))))
    out.append(("downforce and drag at speed", _safe(aero_table, cmp)))
    return out


def aero_table(cmp, speeds=(10, 15, 20, 25, 30)):
    rows_ = []
    for n, r in cmp.results.items():
        f, rr, d = r.veh.aero(np.asarray(speeds, float))
        for v, a, b, c in zip(speeds, f, rr, d):
            rows_.append({"run": n, "speed [m/s]": v, "front downforce [N]": a, "rear downforce [N]": b, "drag [N]": c,
                          "front share [%]": 100 * a / max(a + b, 1e-9)})
    return pd.DataFrame(rows_).pivot(index="speed [m/s]", columns="run")


def tires(cmp, event="autocross"):
    from fsae_vd import tire_dynamic as TD
    out = [("handling numbers", rows(cmp, "handling"))]

    def temps():
        rs = []
        for n, r in cmp.results.items():
            lap = r.res.laps.get(event)
            if lap is None:
                continue
            ch = TD.lap_tire_channels(r.veh, lap)
            row = {"run": n}
            for k in ("fo", "fi", "ro", "ri"):
                for c, nm in ((f"T_surf_{k}", "max tread [degC]"), (f"T_carc_{k}", "end carcass [degC]"), (f"grip_T_{k}", "min grip from temp")):
                    if c in ch:
                        v = ch[c]
                        row[f"{k} {nm}"] = float(v.max() if "max" in nm else v.iloc[-1] if "end" in nm else v.min())
            rs.append(row)
        return pd.DataFrame(rs).set_index("run").T
    out.append((f"tire temperatures over one {event} lap (tire_dynamic; does not feed back into the lap time)", _safe(temps)))
    out.append(("g-g used", _safe(cmp.plot_gg, event)))
    return out


def powertrain(cmp):
    out = [("powertrain numbers", rows(cmp, "powertrain")),
           ("autocross lap: fuel, gears, shifts, what limits the car", _safe(cmp.lap_summaries, "autocross")),
           ("acceleration run: speed, rpm, gear", _safe(cmp.plot_laps, "acceleration", channels=("speed", "rpm", "gear"))),
           ("autocross: speed, time gained, gear", _safe(cmp.plot_laps, "autocross", channels=("speed", "time gained", "gear")))]
    return out


def cooling(cmp):
    out = [("endurance numbers", rows(cmp, "powertrain")),
           ("endurance lap by lap", _safe(cmp.plot_endurance, cols=("lap_time_s", "coolant_end_C", "oil_end_C", "derate_%", "fan_on_%"))),
           ("battery and fuel lap by lap", _safe(cmp.plot_endurance, cols=("battery_soc", "fuel_left_L", "fuel_L")))]
    return out


def brakes(cmp, decel=(0.4, 0.8, 1.2, 1.6)):
    from fsae_vd import brakes as B

    def balance():
        rs = []
        for n, r in cmp.results.items():
            for row in B.balance_table(r.veh, decel):
                rs.append({"run": n, **row})
        return pd.DataFrame(rs).set_index(["decel_g", "run"]).unstack("run")

    def fade():
        rs = {}
        for n, r in cmp.results.items():
            _, peaks = B.repeated_stops(r.veh, 25.0, 8.0, n=10)
            rs[(n, "front rotor peak [degC]")] = peaks["T_front_C"]
            rs[(n, "rear rotor peak [degC]")] = peaks["T_rear_C"]
        df = pd.DataFrame(rs)
        df.index.name = "stop (25 -> 8 m/s at 1.2 g)"
        return df

    return [("brake balance: actual vs ideal front share, which axle locks first", _safe(balance)),
            ("rotor temperature over 10 hard stops (fade check)", _safe(fade)),
            ("braking along the autocross lap", _safe(cmp.plot_laps, "autocross", channels=("speed", "time gained", "longitudinal g"))),
            ("handling numbers", rows(cmp, "handling"))]


def frame(cmp):
    def share():
        rs = []
        for n, r in cmp.results.items():
            v = r.veh
            Kc = v.cfg.mass.chassis_torsional_stiffness
            rigid = v.Kf / (v.Kf + v.Kr)
            el = v.elastic_share_front()
            rs.append({"run": n, "frame stiffness [N*m/deg]": np.radians(Kc) if Kc else np.inf,
                       "front share of roll stiffness, rigid frame [%]": 100 * rigid,
                       "front share reaching the tires [%]": 100 * el,
                       "share by weight [%]": 100 * v.ff,
                       "roll authority (1 = rigid)": (el - v.ff) / (rigid - v.ff) if abs(rigid - v.ff) > 1e-9 else 1.0})
        return pd.DataFrame(rs).set_index("run").T
    return [("what the frame's twist does to the load-transfer split", _safe(share)),
            ("mass and handling", rows(cmp, "mass"))]


def steering(cmp):
    return [("handling numbers", rows(cmp, "handling")),
            ("autocross: speed, time gained, lateral g", _safe(cmp.plot_laps, "autocross", channels=("speed", "time gained", "lateral g")))]


def events(cmp):
    return [("endurance lap by lap", _safe(cmp.plot_endurance)),
            ("all event laps: autocross", _safe(cmp.plot_laps, "autocross")),
            ("all event laps: endurance", _safe(cmp.plot_laps, "endurance"))]


DETAILS = {
    "mass_cg": mass, "suspension_geometry": suspension, "rods_rockers": suspension, "springs_dampers_arb": suspension,
    "members": suspension, "tires": tires, "aero": aero, "engine": powertrain, "drivetrain": powertrain,
    "cooling_electrical": cooling, "brakes": brakes, "frame": frame, "steering_alignment": steering,
    "events_scoring": events,
}


def detail(cmp, subsystem):
    """[(title, DataFrame or Figure), ...] for one subsystem ('all' = every one)."""
    if subsystem == "all":
        seen, out = set(), []
        for fn in DETAILS.values():
            if fn in seen:
                continue
            seen.add(fn)
            out += fn(cmp)
        return out
    return DETAILS.get(subsystem, suspension)(cmp)
