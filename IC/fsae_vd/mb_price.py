"""What any change to the car is worth on the multibody lap, from one lap solved once (no quasi-steady lap anywhere).

A full multibody autocross takes hours to solve. Once it is solved, the change of the problem's Lagrangian when the car is
replaced by another one is, to first order, the change of the best lap time, with the driver already re-optimized
(``ocp.lap_sensitivity`` is the same thing for one value at a time). Here the other car is ANY car on the same course: a
spring, a suspension pickup, a wing, an engine map. It costs one rebuild of the problem, a few seconds.

    from fsae_vd import mb_price as MP
    b = MP.base(study, "autocross")                 # the stored lap of this car (data/mb/laps), checked against the code
    p = MP.price(b, other_study)                    # Priced(change [s], reliable, why, rough)
    r = MP.solve(b, other_study)                    # the other car's own lap, started from the base lap

What it cannot do: follow a step that moves. Where the clutch locks, the engine's inertia joins the driveline (0.03 to 1.9
kg m^2 at 76 rad/s of axle speed), and a gear ratio moves that speed - on the acceleration run two teeth off the rear sprocket
priced at -0.142 s and solved at +0.074 s. ``price`` compares the drive limit and the driveline inertia of the two cars where
the lap uses them and says ``reliable=False`` beyond ``MAX_TORQUE_SHIFT`` / ``MAX_INERTIA_SHIFT``: solve those. Short events are
always worth solving (a skidpad about 4 s, an acceleration under a minute).

It is also a straight line. On the autocross, changes up to 0.12 s priced within 0.0015 s of their solved laps; 5 % less grip
priced 5 % low (+0.675 against +0.708 s) and the car without wings 31 % low (+0.675 against +0.972 s);
four setup changes together priced at -0.224 s and solved at -0.084 s. A course price beyond
``MAX_COURSE_CHANGE`` of the lap is therefore marked ``rough``: the direction, not the size. On the
endurance lap (123.934 s) four changes priced within 0.015 s of their solved laps: +5 kg, a rear spring, a front pickup and 1 %
less grip (+0.444 against +0.448 s, 0.36 % of the lap). Two cars priced closer together than that are not ranked by it.

Stored laps carry their variables and multipliers. ``stored`` uses one only if it is still THE optimal lap of the car it is
asked for: feasible and stationary under the code as it is now. A car with more torque keeps the old lap feasible, so the
constraints alone would not notice.
"""
from __future__ import annotations

import copy
import dataclasses as dc
import json
from pathlib import Path

import numpy as np
import pandas as pd

FOLDER = Path("data") / "mb" / "laps"            # under the study's root (IC/)
MAX_VIOLATION = 1e-5                              # scaled constraint error a stored lap may show
MAX_STATIONARITY = 5e-4                           # scaled gradient of the Lagrangian (stored laps: 3e-5 to 8e-5)
MAX_TORQUE_SHIFT = 0.10                           # largest change of the drive limit where the lap leans on it
MAX_INERTIA_SHIFT = 0.25                          # largest change of the driveline inertia at the speeds of the lap
MAX_COURSE_CHANGE = 0.0035                        # of the lap: the largest course price that solving has confirmed (rough beyond)
# The solved lap is the car's limit with a perfect driver: quicker than the events' best times, so every setup would score the
# maximum. Points are given at the pace the car was driven at instead: these times, changed by the same fraction as the solved
# lap. Michigan 2026 [s]: best logged acceleration, skidpad (R/L mean) and autocross; the 22 km at the mean of the logged
# endurance laps (142.3 to 144.0 s on the 2159 m course), without the driver change
PACE = {"acceleration": 5.000, "skidpad": 5.092, "autocross": 41.533, "endurance": 10 * 143.15}
SOLVED = ("acceleration", "skidpad")              # quick enough to solve for every car


# =========================================================================== stored laps
def car_name(veh) -> str:
    return "ev" if hasattr(veh, "ep") else "ic"


def save_lap(path, res, **extra):
    """One file: variables, multipliers, the lap's table, and ``extra`` (numbers worth keeping with it)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df = res.df
    np.savez_compressed(path, w=res._w, lam_g=res._lam_g, lam_x=res._lam_x, x_mesh=res.x_mesh, u_mesh=res.u_mesh,
                        s_mesh=res.s_mesh, closed=res.closed, time=res.time, success=res.success, status=res.status,
                        iterations=res.iterations, solve_seconds=res.solve_seconds, viol=res.constr_viol,
                        columns=np.array(list(df.columns), dtype=str), table=df.to_numpy(np.float64),
                        extra=json.dumps({k: float(v) for k, v in extra.items()}))
    return path


def load_lap(path):
    """(OCPResult, extra) of a file written by ``save_lap``."""
    from .ocp import OCPResult
    with np.load(path, allow_pickle=False) as d:
        df = pd.DataFrame(d["table"], columns=[str(c) for c in d["columns"]])
        r = OCPResult(float(d["time"]), df, bool(d["success"]), str(d["status"]), int(d["iterations"]),
                      float(d["solve_seconds"]), 0.0, None, [])
        r._w, r._lam_g, r._lam_x = d["w"], d["lam_g"], d["lam_x"]
        r.x_mesh, r.u_mesh, r.s_mesh, r.closed = d["x_mesh"], d["u_mesh"], d["s_mesh"], bool(d["closed"])
        r.constr_viol, r.optimal = float(d["viol"]), r.success
        extra = json.loads(str(d["extra"]))
    return r, extra


def optimality(ocp, res):
    """(largest constraint error, largest stationarity error) of a lap under ``ocp``, both scaled."""
    import casadi as ca
    if len(res._w) != len(ocp.lbw) or len(res._lam_g) != ocp.nlp["g"].shape[0]:
        return np.inf, np.inf                                          # another mesh or another model
    x, f, g = ocp.nlp["x"], ocp.nlp["f"], ocp.nlp["g"]
    lam = ca.MX.sym("lam", g.shape[0])
    fun = ca.Function("kkt", [x, lam], [g, ca.gradient(f, x) + ca.jtimes(g, x, lam, True)])
    gv, d = (np.asarray(q).ravel() for q in fun(res._w, res._lam_g))
    row = np.maximum(np.maximum(gv - ocp.ubg, ocp.lbg - gv), 0.0)
    box = np.maximum(np.maximum(res._w - ocp.ubw, ocp.lbw - res._w), 0.0)
    v, s = float(max(row.max(), box.max())), float(np.max(np.abs(d + res._lam_x)))
    return (v if np.isfinite(v) else np.inf), (s if np.isfinite(s) else np.inf)


class NoStoredLap(RuntimeError):
    pass


def lap_file(study, event, settings, folder=None) -> Path:
    root = Path(folder) if folder is not None else Path(study.root) / FOLDER
    return root / f"{car_name(study.vehicle())}_{settings.model}_{event}.npz"


# =========================================================================== the lap everything is priced from
@dc.dataclass
class Base:
    event: str
    settings: object              # mb_study.MBSettings
    study: object                 # the car as this event runs it (EV endurance: its own power limit and charge)
    lap: object                   # ocp.OCPResult with multipliers (None for the skidpad: a steady circle has none)
    ocp: object                   # its problem, without the solver
    time: float
    extra: dict                   # endurance: standing [s lost per start], mass_price [s per lap and kg]

    @property
    def lagrangian(self):
        from .ocp import lagrangian
        if getattr(self, "_L", None) is None:
            self._L = lagrangian(self.ocp, self.lap)
        return self._L


def _event_study(study, event):
    if event == "endurance":
        from .mb_endurance import endurance_study
        return endurance_study(study)
    return study


def _problem(study, event, settings, solver=False):
    from .ocp import LapOCP
    return LapOCP(study.model(settings), study.track(event), dc.replace(study.ocp_options(event, settings), build_solver=solver))


def default_settings(event):
    from .mb_events import predictive_settings
    return dc.replace(predictive_settings(event), replay=False, compare_logs=False)


def base(study, event, settings=None, solve_missing=None, folder=None, say=None) -> Base:
    """The solved lap of ``study``'s own car. Short events are solved. A course comes from the stored laps; if there is none
    that fits this car and code, ``NoStoredLap`` says why, unless ``solve_missing`` (hours on the full car; then stored)."""
    say = say or (lambda _t: None)
    st = settings or default_settings(event)
    if solve_missing is None:
        solve_missing = event in SOLVED
    S = _event_study(study, event)
    if event == "skidpad" and st.skidpad_steady:
        r = _problem(S, event, st).solve_steady(None)
        if not r.success:
            raise RuntimeError(f"the steady circle did not solve ({r.status})")
        return Base(event, st, S, None, None, float(r.time), {})
    ocp = _problem(S, event, st)
    f = lap_file(study, event, st, folder)
    why = f"no stored lap {f.name}"
    if f.exists():
        lap, extra = load_lap(f)
        v, s = optimality(ocp, lap)
        if v <= MAX_VIOLATION and s <= MAX_STATIONARITY:
            return Base(event, st, S, lap, ocp, float(lap.time), extra)
        why = f"the stored lap {f.name} is not this car's best lap any more (constraints {v:.0e}, optimality {s:.0e})"
    if not solve_missing:
        raise NoStoredLap(f"{event}: {why}. Solve it once with solve_missing=True (hours for a course on the full car)")
    say(f"{event}: {why}; solving")
    r = S.run(event, dc.replace(st, replay=False, compare_logs=False))
    if not r.ocp.success:
        raise RuntimeError(f"{event} did not solve ({r.ocp.status}, violation {r.ocp.constr_viol:.0e})")
    if event not in SOLVED:
        save_lap(f, r.ocp)
    return Base(event, st, S, r.ocp, ocp, float(r.ocp.time), {})


# =========================================================================== another car on the same course
@dc.dataclass
class Priced:
    change: float                 # s, first order
    reliable: bool
    why: str = ""                 # why not
    torque_shift: float = 0.0     # largest change of the drive limit where the lap leans on it [-]
    rough: bool = False           # a course change too large for a straight line: solve it before choosing by it


def _limits(model):
    return getattr(getattr(model, "cm", model), "pt", None)            # the full model keeps the corner model inside


def torque_shift(b: Base, ocp) -> float:
    """How far the other car's drive limit is from the base car's, at the speeds where the lap is held by it."""
    from .ocp import torque_price
    p0, p1 = _limits(b.ocp.model), _limits(ocp.model)
    if p0 is None or p1 is None or getattr(b.ocp.model, "h_path", None) is None:
        return 0.0
    if getattr(b, "_price", None) is None:
        b._price = torque_price(b.ocp, b.lap)
    w, lam = b._price["w"], b._price["drive"]
    hi0, hi1 = np.asarray(p0.T_max(w), float), np.asarray(p1.T_max(w), float)
    used = lam > 1e-3 * (lam.max() or 1.0)
    big = np.maximum(np.maximum(np.abs(hi0), np.abs(hi1)), 0.02 * hi0.max())
    return float(np.max(np.abs(hi1 - hi0)[used] / big[used])) if used.any() else 0.0


def inertia_shift(b: Base, ocp) -> float:
    """How far the other car's driveline inertia is from the base car's at the axle speeds of the lap."""
    p0, p1 = _limits(b.ocp.model), _limits(ocp.model)
    if p0 is None or p1 is None or "omega_axle" not in b.lap.df:
        return 0.0
    w = b.lap.df["omega_axle"].to_numpy(float)
    w = np.linspace(w.min(), w.max(), 400)
    a, c = (np.broadcast_to(np.asarray(p.I_driveline(w), float).ravel(), w.shape) for p in (p0, p1))
    return float(np.max(np.abs(c - a) / np.maximum(np.maximum(np.abs(a), np.abs(c)), 1e-6 + 0.02 * np.abs(a).max())))


def same_course(a, b) -> bool:
    if a is b:
        return True
    return (len(a.s) == len(b.s) and a.closed == b.closed and np.allclose(a.s, b.s) and np.allclose(a.kappa, b.kappa))


def price(b: Base, study) -> Priced:
    """Change of the lap time with ``study``'s car in place of the base car."""
    from .ocp import lagrangian
    if b.lap is None:
        raise ValueError(f"{b.event}: a steady circle has no multipliers, solve it")
    S = _event_study(study, b.event)
    if not same_course(b.study.track(b.event), S.track(b.event)):
        return Priced(np.nan, False, "another course: solve it")
    ocp = _problem(S, b.event, b.settings)
    if ocp.nlp["x"].shape != b.ocp.nlp["x"].shape or ocp.nlp["g"].shape != b.ocp.nlp["g"].shape:
        return Priced(np.nan, False, "the model has other states or limits: solve it")
    change = lagrangian(ocp, b.lap) - b.lagrangian
    shift = torque_shift(b, ocp)
    if not np.isfinite(change):
        return Priced(np.nan, False, "the base lap cannot be evaluated on this car: solve it", shift)
    inertia = inertia_shift(b, ocp)
    if inertia > MAX_INERTIA_SHIFT:
        return Priced(change, False, f"the driveline inertia changes by up to {100 * inertia:.0f} % at speeds the lap uses "
                                     "(the clutch locks at another speed): solve it", shift)
    if shift > MAX_TORQUE_SHIFT:
        return Priced(change, False, f"the drive limit moves up to {100 * shift:.0f} % where the lap uses it: solve it", shift)
    return Priced(change, True, "", shift, b.event not in SOLVED and abs(change) > MAX_COURSE_CHANGE * b.time)


def solve(b: Base, study, progress=None):
    """``study``'s own best lap (ocp.OCPResult), started from the base lap: seconds on the short events, far less than a
    solve from nothing on a course."""
    S = _event_study(study, b.event)
    ocp = _problem(S, b.event, b.settings, solver=b.event != "skidpad" or not b.settings.skidpad_steady)
    if b.lap is None:
        r = ocp.solve_steady(None)
    elif same_course(b.study.track(b.event), S.track(b.event)):
        r = ocp.solve(guess=b.lap, progress=progress)
    else:
        from .driver_guess import plan_profile
        tr = S.track(b.event)
        r = ocp.solve(profile=plan_profile(ocp.model, tr, v0=None if ocp.closed else b.settings.v0), progress=progress)
    if not r.success:
        raise RuntimeError(f"{b.event} did not solve ({r.status}, violation {getattr(r, 'constr_viol', np.nan):.0e})")
    return r


def clearance(study, lap):
    """(front, rear) least ride height [m] at the axles over a solved lap (nan where no static ride height is recorded).
    Heave is positive down, pitch positive nose down; the tires' deflection is in the heave."""
    veh, d = study.vehicle(), lap.df
    c, L = veh.cfg, veh.cfg.geometry.wheelbase
    z, th = d["z"].to_numpy(float), d["theta"].to_numpy(float)
    low = np.max(z + (1.0 - veh.ff) * L * th), np.max(z - veh.ff * L * th)
    return tuple(float(a.ride_height - q) if a.ride_height is not None else np.nan for a, q in zip((c.front, c.rear), low))


def points_at_pace(events_cfg, event, time, reference):
    """Points of ``event`` at the driven pace when the solved time goes from ``reference`` to ``time`` (None: no best time)."""
    from . import scoring
    tmin = getattr(events_cfg, f"tmin_{'accel' if event == 'acceleration' else event}", None)
    return float(scoring.points(event, PACE[event] * time / reference, tmin)) if tmin and np.isfinite(time) else None


# =========================================================================== the whole endurance
def endurance_extra(b: Base, study) -> dict:
    """What the march needs besides the lap: seconds lost by a start from rest, seconds per lap and kg burned."""
    from . import mb_endurance as E
    if "standing" not in b.extra:
        b.extra["standing"] = float(E.standing_loss(b.study, b.settings, b.lap, b.event)[0])
    if "mass_price" not in b.extra:
        b.extra["mass_price"] = 0.0 if hasattr(b.study.vehicle(), "ep") else float(E.mass_price(b.study, b.settings, b.lap, b.event))
    return b.extra


def endurance(b: Base, study, lap_time=None, lap=None, distance=None):
    """The 22 km of ``study``'s car: its own heat, fuel or charge marched around its lap. ``lap``: its solved lap; else the
    base lap moved to ``lap_time`` (from ``price``). The two starts from rest lose what the base car loses."""
    from . import mb_endurance as E
    S = _event_study(study, "endurance")
    x = endurance_extra(b, study)
    if lap is None:
        k = float(lap_time) / b.lap.time
        lap = copy.copy(b.lap)
        df = b.lap.df.copy()
        df["t"] *= k
        for c in ("speed", "omega_axle"):
            df[c] /= k
        lap.df, lap.time = df, float(lap_time)
    ocp = _problem(S, "endurance", b.settings)
    return E.march(ocp, lap, S.vehicle(), distance or float(S.cfg0.events.endurance_distance), x["standing"], x["mass_price"],
                   start=E.store_for(study.vehicle()).start())
