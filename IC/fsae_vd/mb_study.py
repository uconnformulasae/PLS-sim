"""Multibody minimum-lap-time runs with robustness checks: the layer under the multibody panel.

    from fsae_vd import mb_study as MB
    S = MB.Study(car.cfg, car.ptc, TS)                    # the calibrated car (fsae_susp.baseline_car / build_car)
    S.set("front.spring_rate", "300 lbf/in")              # any car-config value; "pt:engine.torque_scale" for the engine
    r = S.run("autocross", MB.MBSettings(model="axle"))   # optimal lap + checks
    r.grade, r.checks                                     # how far to trust it
    r.summary()                                           # one row: times, robustness numbers
    df = S.sweep("skidpad", "rear.spring_rate", ["250 lbf/in", "300 lbf/in", "350 lbf/in"])

What a run does
    1. builds the vehicle with the setup changes (cached per setup), the chassis model ("corner": 31-state
       corner model, "axle": 15-state lumped axle model, "mbd": full-car multibody from fsae_mbd). No quasi-steady
       solver is involved; ``MBSettings.qss_check=True`` adds the archived one (legacy/qss) as a comparison
    2. builds the optimizer for the event and mesh (cached), warm-starts it from the last solution of the
       same event (any setup), else from the model's steady-state trims along its own speed plan
    3. solves (IPOPT), reporting progress every iteration; a stop request ends it cleanly
    4. checks the answer (``assess``): constraint violation, IPOPT optimality, a time-domain replay of the
       optimal lap by the model-predictive driver (``predictive_driver``: the drivability check), optionally the same lap on a mesh twice as fine and the independent numpy transient
       model, the time against the quasi-steady lap (``qss_check``), and the logged runs of the event

Grades
    A  dynamically consistent, optimal, the predictive driver's replay within 2 % and 0.3 m of the line (and
       the finer mesh within 0.5 % when run); ``MBSettings.replay_grades_mbd=False`` reports a multibody lap's
       replay without grading it
    B  consistent, with one warning
    C  consistent, with two or more warnings: read the checks before using the number
    F  not dynamically consistent (or no lap): do not use the number
"""
from __future__ import annotations

import dataclasses as dc
import hashlib
import math
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .units import G0, INCH, LBF

EVENTS = ("acceleration", "skidpad", "autocross", "endurance", "brake_test")
def corridor_half_width(track, settings, event=None):
    """Mean half width of the corridor the optimal lap is held in [m] (the track's own cone corridor if it has
    one, else settings.half_width; 5 cm on the center line)."""
    if settings.center_line:
        return 0.05
    if getattr(track, "has_boundaries", False):
        return float(np.mean(0.5 * (np.asarray(track.w_left, float) + np.asarray(track.w_right, float))))
    return min(settings.half_width, SKIDPAD_HALF_WIDTH) if event == "skidpad" else settings.half_width


# cone corridors of the events the tool builds itself (the track files carry their own w_left_m / w_right_m):
ACCEL_HALF_WIDTH = 4.9 / 2      # m, FSAE rules: acceleration course at least 4.9 m between the cone bases
SKIDPAD_HALF_WIDTH = 3.0 / 2    # m, FSAE rules: (21.25 - 15.25) / 2 m lane between the circles

# the car-setup values the panel offers: (label, config path, display unit in SI, step)
# a path starting with "pt:" is in the powertrain config (fsae_pt)
SETUP = [
    ("spring rate front [lbf/in]", "front.spring_rate", LBF / INCH, 25.0),
    ("spring rate rear [lbf/in]", "rear.spring_rate", LBF / INCH, 25.0),
    ("ARB blade length front [in]", "front.arb_blade_length", INCH, 0.1),
    ("ARB blade length rear [in]", "rear.arb_blade_length", INCH, 0.1),
    ("ARB tube OD front [in]", "front.arb_od", INCH, 0.0625),
    ("ARB tube OD rear [in]", "rear.arb_od", INCH, 0.0625),
    ("ARB tube wall front [in]", "front.arb_wall", INCH, 0.007),
    ("ARB tube wall rear [in]", "rear.arb_wall", INCH, 0.007),
    ("damping ratio bump front [-]", "front.damping_ratio_bump", 1.0, 0.05),
    ("damping ratio bump rear [-]", "rear.damping_ratio_bump", 1.0, 0.05),
    ("damping ratio rebound front [-]", "front.damping_ratio_rebound", 1.0, 0.05),
    ("damping ratio rebound rear [-]", "rear.damping_ratio_rebound", 1.0, 0.05),
    ("static camber front [deg]", "front.static_camber_deg", 1.0, 0.25),
    ("static camber rear [deg]", "rear.static_camber_deg", 1.0, 0.25),
    ("tire grip scale lambda_mu [-]", "tires.lambda_mu", 1.0, 0.02),
    ("vehicle mass without driver [kg]", "mass.mass_no_driver", 1.0, 1.0),
    ("driver mass [kg]", "mass.driver_mass", 1.0, 1.0),
    ("front weight fraction [-]", "mass.front_weight_fraction", 1.0, 0.01),
    ("CG height [mm]", "mass.cg_height", 1e-3, 5.0),
    ("yaw inertia [kg m^2]", "mass.yaw_inertia", 1.0, 5.0),
    ("brake bias front [-]", "brakes.front_bias", 1.0, 0.01),
    ("whole-car ClA [m^2]", "aero.calib_ClA", 1.0, 0.1),
    ("whole-car CdA [m^2]", "aero.calib_CdA", 1.0, 0.05),
    ("engine torque scale [-]", "pt:engine.torque_scale", 1.0, 0.01),
]
SETUP_BY_PATH = {p: (lab, unit, step) for lab, p, unit, step in SETUP}


@dc.dataclass
class MBSettings:
    model: str = "corner"            # "mbd" (full-car multibody, 31 states + 14 algebraic), "corner" (31 states)
                                     # or "axle" (15 states, ~5x faster)
    ds: float = 2.0                  # m per collocation interval
    half_width: float = 1.75         # m, center line to edge, only for a track without its own cone corridor
                                     # (every event track has one: see ACCEL_HALF_WIDTH, the track files' w_left_m)
    center_line: bool = False        # hold the car on the center line (|n| <= 5 cm): no racing line
    margin: float = 0.10             # m kept from the edge
    steer_rate: float = 2.0          # rad/s at the road wheels
    steer_max_deg: float = 25.0
    v0: float = 1.0                  # m/s at the start of an open track
    launch: str = "rolling"          # acceleration event, IC car: "rolling" = the lap starts at ``v0`` with the tires
                                     # gripping (the car's potential); "driven" = a standing start (see
                                     # ``launch_model``) as the drivers launch (clutch let go on the launch
                                     # limiter, rear tires spinning) until the tires have hooked up in 2nd gear, the
                                     # multibody car from there; "controlled" = the same with the slip held at the
                                     # tire's peak
    launch_model: str = "multibody"  # where a standing start runs: "multibody" = on this chassis model itself
                                     # (mb_launch: engine and clutch on its diff carrier, its own tires spinning, its
                                     # suspension moving the load; "mbd" and "corner"), "simulator" = on the launch
                                     # simulator (fsae_pt.dynamics: one mass, load transfer by formula). The lumped-axle
                                     # model has no wheel spin: always the simulator
    tire_temp_C: float | None = None # corner model tire temperature (None = optimum: warm tires)
    driveline: str = "rigid"         # "mbd" / "corner": "halfshafts" = split rear axle (carrier, side gears, two
                                     # torsional shafts, the Drexler between them); "rigid" = one axle speed
    max_iter: int = 3000
    replay: bool = True              # replay the optimal lap in the time domain (the drivability check)
    replay_driver: str = "predictive"  # "predictive": the standard - a model-predictive driver re-plans a 20 m
                                     # look-ahead on the car's own model every 0.05 s (predictive_driver); "simple":
                                     # the line / speed / wheel-slip feedback driver (quick, but it cannot hold a
                                     # lap that runs the tires on their peak through fast transients)
    replay_grades_mbd: bool = True   # False: on the full multibody model a replay that does not finish or is off
                                     # by more than 2 % is reported ("info") but does not lower the grade
    mesh_check: bool = False         # re-solve on a mesh twice as fine (doubles the time)
    independent_check: bool = False  # numpy transient model on the speed profile (center-line runs, skidpad)
    compare_logs: bool = True        # logged runs of the event (data/logs)
    skidpad_steady: bool = True      # skidpad = the steady grip limit on the driven circle, as it is driven; False: the
                                     # free minimum-time lap in the lane (pumps the throttle for ~4 %; drivers do not)
    qss_check: bool = False          # verification: also solve the archived quasi-steady lap (legacy/qss) and
                                     # compare; off, a run never touches it (except warm_start="trim")
    warm_start: str = "plan"         # "plan": the model's steady-state trims along its own speed plan
                                     # (driver_guess.plan_profile: no quasi-steady input); "driver": a lap driven
                                     # by the model itself on its own limits (driver_guess: no quasi-steady
                                     # input); "trim": the same trims along the quasi-steady lap (verification
                                     # against the quasi-steady sim); "last": the last solution of the event
                                     # with these settings, any setup (try it for small sweep steps)

    def key(self):
        return (self.model, self.ds, self.half_width, self.center_line, self.margin, self.steer_rate,
                self.steer_max_deg, self.v0, self.driveline, self.skidpad_steady, self.launch, self.launch_model)


@dc.dataclass
class MBResult:
    event: str
    settings: MBSettings
    setup: dict                   # setup changes from the car as built
    track: object
    ocp: object                   # ocp.OCPResult
    qss: object                   # quasi-steady LapResult (None unless MBSettings.qss_check)
    replay: object = None         # validate_mb.ReplayResult
    mesh_time: float | None = None
    independent: dict | None = None
    log: dict | None = None       # {"time": s, "what": str, "trace": DataFrame | None}
    checks: list = dc.field(default_factory=list)     # [(level, text)], level in ok / info / warn / fail
    grade: str = "?"
    elapsed: float = 0.0
    name: str = ""
    mass: float = float("nan")      # vehicle mass [kg] (for accelerations from forces)
    launch: dict | None = None      # standing start ahead of the lap (MBSettings.launch): {"mode", "time" [s], "s" [m],
                                    # "v" [m/s] at the hand-over, "t_20m", "trace": DataFrame t, s, v, ax, rpm, gear, slip}

    @property
    def time(self):
        """The event's time: the standing start, if one was run, and the optimal lap from its hand-over."""
        return self.ocp.time + (self.launch["time"] if self.launch else 0.0)

    @property
    def df(self):
        return self.ocp.df

    def summary(self) -> pd.Series:
        o, rp = self.ocp, self.replay
        d = {"event": self.event, "model": self.settings.model, "grade": self.grade,
             "lap time [s]": self.time, "quasi-steady [s]": float(self.qss.time) if self.qss is not None else np.nan,
             "logged [s]": (self.log or {}).get("time", np.nan),
             "consistent": o.success, "optimal": getattr(o, "optimal", False),
             "constraint violation": getattr(o, "constr_viol", np.nan), "IPOPT iterations": o.iterations,
             "replay [s]": rp.time if rp is not None else np.nan,
             "replay max offset [m]": rp.max_offset_error if rp is not None else np.nan,
             "replay max speed error [-]": rp.max_speed_error if rp is not None else np.nan,
             "finer mesh [s]": self.mesh_time if self.mesh_time is not None else np.nan,
             "mesh [m]": self.settings.ds,
             "half width [m]": corridor_half_width(self.track, self.settings, self.event),
             "wall time [s]": self.elapsed, "setup changes": len(self.setup)}
        return pd.Series(d, name=self.name or self.event)


def racing_line(track, s, n):
    """x, y of the car's path: the center line moved by n along its left normal."""
    tx, ty = np.asarray(track.x, float), np.asarray(track.y, float)
    hd = np.unwrap(np.arctan2(np.gradient(ty), np.gradient(tx)))
    per = track.length if track.closed else None
    xc = np.interp(s, track.s, tx, period=per)
    yc = np.interp(s, track.s, ty, period=per)
    h = np.interp(s, track.s, hd, period=per)
    return xc - n * np.sin(h), yc + n * np.cos(h)


# =========================================================================== assessment
def assess(r: MBResult) -> MBResult:
    """Fill ``r.checks`` and ``r.grade`` from what was run (see the module docstring)."""
    o, ch = r.ocp, []
    viol = getattr(o, "constr_viol", np.inf)
    if not (o.success and np.isfinite(o.time)):
        part = (f" (rows {o.constr_viol_rows:.1e}, bounds {o.constr_viol_bounds:.1e})"
                if hasattr(o, "constr_viol_rows") else "")
        ch.append(("fail", f"not dynamically consistent: constraint violation {viol:.1e}{part} (status {o.status}). "
                           "Do not use this lap time; try a coarser mesh, the axle model or a narrower track."))
    else:
        ch.append(("ok", f"dynamically consistent (largest scaled constraint violation {viol:.1e})"))
    if o.success and not getattr(o, "optimal", False):
        ch.append(("warn", f"IPOPT stopped with {o.status}: a valid lap, but not certified optimal "
                           "(the true optimum is this fast or faster)"))
    rp = r.replay
    if rp is not None:
        st = r.settings
        drv = getattr(st, "replay_driver", "simple")
        who = "predictive" if drv == "predictive" else "simple"
        # the user may keep a multibody lap's replay out of the grade (reported, not counted)
        bad = "info" if (st.model == "mbd" and not getattr(st, "replay_grades_mbd", True)) else "warn"
        if not rp.completed:
            ch.append((bad, f"time-domain replay ({who} driver) did not finish ({rp.error or 'left the track'}): "
                            + ("the lap may not be drivable - check the transient where it stopped"
                               if who == "predictive" else
                               "the simple driver could not follow the optimal inputs - usually a very aggressive "
                               "transient; the predictive driver is the standard check")))
        else:
            e = abs(rp.time / o.time - 1)
            lvl = "ok" if e <= 0.02 and rp.max_offset_error <= 0.3 else bad
            ch.append((lvl, f"time-domain replay ({who} driver) {rp.time:.3f} s ({100 * e:.1f} % from the optimum), "
                            f"max {rp.max_offset_error:.2f} m off the line"))
    if r.mesh_time is not None and np.isfinite(r.mesh_time):
        e = abs(r.mesh_time / o.time - 1)
        ch.append(("ok" if e <= 0.005 else "warn",
                   f"mesh {r.settings.ds / 2:g} m gives {r.mesh_time:.3f} s ({100 * e:.2f} % change)"))
    if r.qss is not None and np.isfinite(o.time):
        ratio = r.time / float(r.qss.time)
        if ratio < 0.85:
            own = getattr(r.track, "has_boundaries", False)
            ch.append(("warn", f"{100 * (1 - ratio):.0f} % faster than the quasi-steady lap: mostly the racing line"
                               + (" inside the track's cone corridor (the quasi-steady lap follows the center line)"
                                  if own else ". Check that the track half width matches the cones (slaloms!) "
                                              "before trusting it")))
        elif ratio > 1.05:
            ch.append(("warn", f"{100 * (ratio - 1):.0f} % slower than the quasi-steady lap: the multibody car has "
                               "less grip or power here than the quasi-steady one - compare the setups"))
        else:
            ch.append(("ok", f"{100 * (ratio - 1):+.1f} % against the quasi-steady lap"))
    if r.independent is not None:
        ind = r.independent
        ch.append(("ok" if ind.get("completed") else "warn",
                   f"independent numpy transient model {'drove' if ind.get('completed') else 'could not drive'} the "
                   f"speed profile ({ind.get('time', float('nan')):.3f} s)"))
    if r.log and np.isfinite(r.log.get("time", np.nan)):
        ch.append(("info", f"logged: {r.log['time']:.3f} s ({r.log.get('what', '')})"))
    fails = sum(1 for lv, _ in ch if lv == "fail")
    warns = sum(1 for lv, _ in ch if lv == "warn")
    r.checks = ch
    r.grade = "F" if fails else ("A" if warns == 0 else ("B" if warns == 1 else "C"))
    return r


# =========================================================================== study
class StopRequested(Exception):
    pass


class Study:
    """A car (calibrated config + powertrain) and its track set, with setup changes, caches and runs."""

    def __init__(self, cfg, ptc=None, track_set=None, root=None, logs=None, make_vehicle=None):
        """``ptc``: the powertrain config ("pt:" setup paths). ``make_vehicle(cfg, ptc)``: builds the vehicle when it
        is not the IC car (``fsae_ev.study_ev`` passes the EV's); default fsae_pt.PTVehicle."""
        self._make_vehicle = make_vehicle
        self.cfg0, self.ptc0 = cfg, ptc
        self.ts = track_set
        self.root = Path(root) if root is not None else Path(__file__).resolve().parents[1]
        self.overrides: dict = {}
        self._logs = logs
        self._veh = {}
        self._models = {}
        self._ocps = {}
        self._last = {}               # (event, settings.key()) -> last OCPResult (warm start)
        self._qss = {}
        self._tracks = {}
        self._launch = {}
        self.history: list = []       # every MBResult of this study

    # ------------------------------------------------------------------ setup
    @classmethod
    def from_car(cls, car, track_set=None, root=None):
        """From fsae_susp.baseline_car / anything with .cfg and .ptc."""
        return cls(car.cfg, getattr(car, "ptc", None), track_set, root)

    def value(self, path):
        """Present value of a setup path (SI), with the changes applied."""
        if path in self.overrides:
            v = self.overrides[path]
            if isinstance(v, str):
                from .units import parse_quantity
                v = parse_quantity(v)
            return v
        if path.startswith("pt:"):
            return self.ptc0.get(path[3:]) if self.ptc0 is not None else None
        return self.cfg0.get(path)

    def set(self, path, value):
        """Change one setup value: a car-config path ("front.spring_rate") or "pt:<powertrain path>";
        a number is SI, a string carries its unit ("300 lbf/in")."""
        if path.startswith("pt:"):
            if self.ptc0 is None:
                raise ValueError("this car has no fsae_pt powertrain config")
            self.ptc0.copy().set(path[3:], value)        # validates the path
        else:
            self.cfg0.copy().set(path, value)
        self.overrides[path] = value
        return self

    def reset(self, path=None):
        if path is None:
            self.overrides.clear()
        else:
            self.overrides.pop(path, None)

    def _setup_key(self):
        return hashlib.md5(repr(sorted((k, str(v)) for k, v in self.overrides.items())).encode()).hexdigest()[:10]

    def configs(self):
        cfg = self.cfg0.copy()
        ptc = self.ptc0.copy() if self.ptc0 is not None else None
        for p, v in self.overrides.items():
            if p.startswith("pt:"):
                ptc.set(p[3:], v)
            else:
                cfg.set(p, v)
        return cfg, ptc

    def vehicle(self):
        k = self._setup_key()
        if k not in self._veh:
            cfg, ptc = self.configs()
            if self._make_vehicle is not None:
                self._veh[k] = self._make_vehicle(cfg, ptc)
            elif ptc is not None:
                from fsae_pt.vehicle_pt import PTVehicle
                self._veh[k] = PTVehicle(cfg, ptc)
            else:
                from .vehicle import Vehicle
                self._veh[k] = Vehicle(cfg)
        return self._veh[k]

    def setup_table(self) -> pd.DataFrame:
        rows = []
        for lab, p, unit, _ in SETUP:
            if p.startswith("pt:") and self.ptc0 is None:
                continue
            base = self.cfg0.get(p) if not p.startswith("pt:") else self.ptc0.get(p[3:])
            now = self.value(p)
            f = lambda v: float(v) / unit if v is not None else np.nan
            rows.append({"setting": lab, "as built": f(base), "now": f(now), "changed": p in self.overrides})
        return pd.DataFrame(rows).set_index("setting")

    # ------------------------------------------------------------------ tracks and quasi-steady laps
    def track(self, event):
        if event in self._tracks:
            return self._tracks[event]
        from .track import circle, straight
        cfg = self.cfg0
        if event == "acceleration":     # FSAE rules: course at least 4.9 m wide between the edge cones
            tr = straight(cfg.events.accel_length, 0.5, name="acceleration").with_width(ACCEL_HALF_WIDTH)
        elif event == "skidpad":        # FSAE rules: 15.25 m inner / 21.25 m outer circles, a 3.0 m lane
            R0 = float(cfg.events.skidpad_radius)                              # lane center
            R = float(cfg.events.skidpad_driven_radius or R0)                  # the circle the drivers drive
            tr = circle(R, 0.25, name="skidpad").with_width(SKIDPAD_HALF_WIDTH - (R0 - R), SKIDPAD_HALF_WIDTH + (R0 - R))
        else:
            tr = None
            if self.ts is not None:
                from . import notebook_utils as nu
                tr = nu.event_tracks(0.5, self.ts).get(event)
            if tr is None:
                path = getattr(cfg.events, f"{event}_track", None)
                if path:
                    from .track import load_track
                    tr = load_track(path, 0.5)
            if tr is None:
                p = Path(str(event))
                if p.suffix.lower() in (".csv", ".xrk", ".xrz"):
                    from .track import load_track
                    tr = load_track(p if p.is_absolute() else self.root / p, 0.5)
            if tr is None:
                raise ValueError(f"no track for '{event}' in the track set (or as a file path)")
            if tr.x is None:
                raise ValueError(f"track '{event}' has no x, y coordinates (needed for the map and the replay)")
        self._tracks[event] = tr
        return tr

    def qss(self, event):
        """The event on the archived quasi-steady solver (legacy/qss): history and verification only."""
        k = (event, self._setup_key())
        if k in self._qss:
            return self._qss[k]
        veh, tr = self.vehicle(), self.track(event)
        closed = tr.closed
        if hasattr(veh, "tables0"):                                 # fsae_ev car (it has a ``ptc`` too: its own config)
            from fsae_ev.lapsim_ev import solve_ev
            lap = solve_ev(tr, veh, veh.traction_ggv(), veh.tables0, v0=None if closed else 0.0, flying=closed)
        elif hasattr(veh, "ptc"):
            from fsae_pt.lapsim_pt import solve_pt
            from fsae_pt.tables import PTTables
            tg, T = veh.traction_ggv(), PTTables(veh)
            lap = solve_pt(tr, veh, tg, T, v0=None if closed else 0.0, flying=closed)
        else:
            from .lapsim import solve
            lap = solve(tr, veh, veh.ggv(n_v=20, n_ay=10), v0=None if closed else 0.0, flying=closed)
        self._qss[k] = lap
        return lap

    # ------------------------------------------------------------------ models and optimizers
    def model(self, settings: MBSettings):
        k = (settings.model, settings.tire_temp_C, settings.driveline, self._setup_key())
        if k not in self._models:
            from .vehicle import for_model
            if settings.model == "mbd":                            # full multibody: its own ratio, else the corner's
                from .ocp import mbd_ratio_key
                veh = for_model(self.vehicle(), mbd_ratio_key(self.vehicle()))
            else:
                veh = for_model(self.vehicle(), settings.model)   # the model's own grip scaling
            if settings.model == "mbd":
                from fsae_mbd.car_sym import MBChassisModel
                m = MBChassisModel(veh, saturate_drive=False, tire_temp_C=settings.tire_temp_C,
                                   driveline=settings.driveline)
            elif settings.model == "corner":
                from .chassis_corner_sym import CornerChassisModel
                m = CornerChassisModel(veh, saturate_drive=False, tire_temp_C=settings.tire_temp_C,
                                       driveline=settings.driveline)
            elif settings.model == "axle":
                from .chassis_sym import ChassisModel
                from .ocp import drive_limit_for
                from .powertrain_sym import PowertrainSym
                m = ChassisModel(veh)
                pt = PowertrainSym.from_vehicle(veh)
                if pt is not None:
                    drive_limit_for(m, pt)
            else:
                raise ValueError("model must be 'mbd', 'corner' or 'axle'")
            self._models[k] = m
        return self._models[k]

    def ocp_options(self, event, settings: MBSettings, ds=None):
        from .ocp import OCPOptions
        tr = self.track(event)
        hw = settings.half_width if event != "skidpad" else min(settings.half_width, 1.5)
        if settings.center_line:
            hw = 0.0                                      # n bound falls to its 5 cm floor
        return OCPOptions(ds=ds or settings.ds, half_width=hw, margin=settings.margin, steer_rate=settings.steer_rate,
                          steer_max_deg=settings.steer_max_deg, v0=None if tr.closed else settings.v0,
                          max_iter=settings.max_iter, use_track_bounds=not settings.center_line)

    def optimizer(self, event, settings: MBSettings, ds=None, track=None):
        """``track``: another track than the event's own (the acceleration run after a standing start)."""
        from .ocp import LapOCP
        m = self.model(settings)
        k = (id(m), event, settings.key(), ds, None if track is None else round(float(track.length), 6))
        if k not in self._ocps:
            self._ocps[k] = LapOCP(m, track if track is not None else self.track(event), self.ocp_options(event, settings, ds))
        return self._ocps[k]

    def launch(self, mode="driven", settings: MBSettings | None = None, progress=None):
        """The standing start of the acceleration event up to the hand-over to the lap: the car in 2nd gear with the
        clutch closed and the rear tires gripping again. ``mode``: "driven" (as the drivers launch: clutch let go on
        the launch limiter, rear tires spinning) or "controlled" (slip held at the tire's peak).

        With ``settings`` for the "mbd" or "corner" model (and ``launch_model="multibody"``) it runs on that chassis
        model itself (``mb_launch``); else on the launch simulator (``fsae_pt.dynamics.DrivelineModel``).
        -> {"mode", "source", "time", "s", "v" (the hand-over), "t_20m", "shift_time", "run_time" (the same run on to
        the finish line, time domain), "x" / "x_names" (the chassis state at the hand-over; None from the simulator) and
        "trace"}; None for a car without that driveline (the EV)."""
        veh = self.vehicle()
        if hasattr(veh, "tables0") or not hasattr(veh, "ptc"):
            return None
        if mode not in ("driven", "controlled"):
            raise ValueError("launch must be 'rolling', 'driven' or 'controlled'")
        kind = settings.model if settings is not None and settings.launch_model == "multibody" else None
        if kind not in ("mbd", "corner"):
            kind = None
        if settings is not None and settings.launch_model not in ("multibody", "simulator"):
            raise ValueError("launch_model must be 'multibody' or 'simulator'")
        k = (mode, kind, settings.tire_temp_C if kind else None, self._setup_key())
        if k not in self._launch:
            from fsae_pt.dynamics import DrivelineModel
            dm = DrivelineModel(veh)
            length = float(self.cfg0.events.accel_length)
            if kind:
                from . import mb_launch as ML
                from .vehicle import for_model
                if kind == "mbd":
                    from .ocp import mbd_ratio_key
                    v = for_model(veh, mbd_ratio_key(veh))
                else:
                    v = for_model(veh, kind)
                run = ML.MBLaunch(ML.chassis(v, kind, settings.tire_temp_C), dm, kind).run(
                    8.0, distance=length, traction_control=(mode == "controlled"), progress=progress)
                d = run.trace
                i = ML.handover(run, dm.pt.gearbox.upshift_time)
                x, names = run.x, list(run.x_names)
            else:
                r = dm.launch_and_shifts(8.0, traction_control=(mode == "controlled"), distance=length)
                c = r.ch
                d = pd.DataFrame({"t": r.t, "s": c["s"], "v": c["v"], "ax": c["ax"], "rpm": c["rpm"], "gear": c["gear"],
                                  "slip": c["slip_L"]})
                up = np.flatnonzero(c["gear"] > 1)
                # hooked up: 2nd gear in, the torque back after the shift, the slip at a gripping tire's
                ok = np.flatnonzero((r.t >= r.t[up[0]] + dm.pt.gearbox.upshift_time + 0.10) & (np.abs(c["slip_L"]) < 0.08)) \
                    if up.size else up
                i = int(ok[0]) if ok.size else (len(r.t) - 1 if up.size else None)
                x = names = None
            if i is None:
                raise RuntimeError("the standing start did not reach 2nd gear on the acceleration course")
            up = d.index[d["gear"] > 1]
            self._launch[k] = {"mode": mode, "source": f"multibody ({kind})" if kind else "launch simulator",
                               "time": float(d["t"].iloc[i]), "s": float(d["s"].iloc[i]), "v": float(d["v"].iloc[i]),
                               "t_20m": float(np.interp(20.0, d["s"], d["t"])), "shift_time": float(d["t"].iloc[up[0]]),
                               "run_time": float(np.interp(length, d["s"], d["t"])) if d["s"].iloc[-1] >= length else None,
                               "x": None if x is None else x[i].copy(), "x_names": names, "run": d,
                               "trace": d.iloc[:i + 1]}
        return self._launch[k]

    @staticmethod
    def handover_state(model, launch):
        """The lap's first state from the launch's chassis state at the hand-over: the car as the standing start
        leaves it (squat and pitch, each wheel's speed and carcass slip, the halfshaft twist), on the center line.
        States are matched by name (the launch runs on the split rear axle, the lap usually on the rigid one); one
        the launch does not have stays as in the steady state at that speed. None without a launch state."""
        if launch is None or launch.get("x") is None or not hasattr(model, "static_state"):
            return None
        x = np.array(model.static_state(launch["v"]), float)
        have = dict(zip(launch["x_names"], launch["x"]))
        for j, nm in enumerate(model.x_names):
            if nm in have:
                x[j] = have[nm]
        return x

    def estimate_seconds(self, event, settings: MBSettings):
        """Rough wall time of a run on this machine (from the 2026 autocross / skidpad timings)."""
        L = self.track(event).length
        per_m = {"axle": 0.25, "corner": 2.5, "mbd": 3.0}[settings.model] * (2.0 / settings.ds) ** 1.3
        t = 15 + per_m * L
        if settings.mesh_check:
            t *= 2.5
        return t

    # ------------------------------------------------------------------ logs
    def logs(self):
        if self._logs is None:
            d = self.root / "data" / "logs"
            if any(d.glob("*.xrk")):
                import contextlib, io
                import fsae_pt.identify as idf
                with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                    self._logs = idf.load_logs(d)
            else:
                self._logs = {}
        return self._logs

    def log_comparison(self, event, track):
        from .validate_mb import log_accel_time, log_run_times
        logs = self.logs()
        if not logs:
            return None
        if event == "acceleration":
            t = [x for k, d in logs.items() if "accel" in k.lower() for x in log_accel_time(d)]
            return {"time": float(np.min(t)), "what": f"best of {len(t)} logged 75 m runs from launch"} if t else None
        if event == "skidpad":
            return {"time": 5.092, "what": "best CT-17 Michigan 2026 skidpad (R/L mean), the grip calibration"}
        if event == "autocross":
            full = []
            for k, d in logs.items():
                if "autox" not in k.lower():
                    continue
                for a, b, _dur in log_run_times(d):
                    seg = d[(d["t"] >= a) & (d["t"] <= b)]
                    sl = (seg["s"] - seg["s"].iloc[0]).to_numpy()
                    if sl[-1] < track.length:              # did not reach the finish line
                        continue
                    # launch to the finish line (the logged runs go on ~100 m past it, slowing to rest)
                    t_fin = float(np.interp(track.length, sl, seg["t"].to_numpy()))
                    full.append((t_fin - a, k, a, t_fin, float(sl[-1])))
            if not full:
                return None
            dur, k, a, b, dist = min(full)
            seg = logs[k][(logs[k]["t"] >= a) & (logs[k]["t"] <= b)]
            s = (seg["s"] - seg["s"].iloc[0]).to_numpy()
            trace = pd.DataFrame({"s": s, "v": seg["v_s"].to_numpy()})
            return {"time": float(dur), "trace": trace,
                    "what": f"fastest of {len(full)} full runs ({k}), launch to the finish line ({track.length:.0f} m; "
                            f"the log runs on to rest at {dist:.0f} m)"}
        return None

    # ------------------------------------------------------------------ run
    def run(self, event, settings: MBSettings | None = None, progress=None, stage=None, name=None) -> MBResult:
        """One event. ``progress(iteration, lap_time, violation) -> stop?`` every IPOPT iteration;
        ``stage(text)`` at each step. Raises StopRequested when stopped during the solve."""
        from .validate_mb import chassis_check, replay
        settings = settings or MBSettings()
        say = stage or (lambda _t: None)
        t0 = time.time()
        stop = {"v": False}

        def prog(k, f, v):
            if progress is not None and progress(k, f, v):
                stop["v"] = True
            return stop["v"]

        say("vehicle and track")
        tr = self.track(event)
        launch = other = None
        if event == "acceleration" and settings.launch != "rolling":
            say(f"standing start ({settings.launch})")
            launch = self.launch(settings.launch, settings)
            if launch is not None:
                say(f"standing start on the {launch['source']}")
            if launch is not None and launch["s"] < tr.length - 5.0:
                from .track import straight
                asked = settings
                other = tr = straight(tr.length - launch["s"], 0.5, name="acceleration").with_width(ACCEL_HALF_WIDTH)
                settings = dc.replace(settings, v0=launch["v"])
                say(f"hand-over at {launch['time']:.2f} s, {launch['s']:.1f} m, {launch['v']:.1f} m/s: the lap is the "
                    f"remaining {tr.length:.1f} m")
            else:
                launch = None
        qss = None
        if settings.qss_check or settings.warm_start == "trim":
            say("quasi-steady lap (legacy/qss, comparison)")
            qss = self.qss(event)
        say(f"chassis model ({settings.model})")
        self.model(settings)
        say(f"building the optimizer ({int(round(tr.length / settings.ds))} intervals)")
        ocp = self.optimizer(event, settings, track=other)
        key = (event, settings.key(), settings.tire_temp_C)
        same = self._last.get(key + (self._setup_key(),))
        if same is not None:
            say("same event, settings and setup as an earlier run: reusing its optimal lap")
            res = same
        elif event == "skidpad" and settings.skidpad_steady:
            say("steady grip limit on the driven circle")
            res = ocp.solve_steady(qss)
            self._last[key + (self._setup_key(),)] = res
        else:
            guess = self._last.get(key) if settings.warm_start == "last" else None
            if guess is not None:
                say("solving (warm start from the last run)")
            elif settings.warm_start == "driver":
                from .driver_guess import driver_guess
                guess = driver_guess(ocp.model, tr, v0=None if ocp.closed else settings.v0,
                                     steer_rate=settings.steer_rate, steer_max_deg=settings.steer_max_deg,
                                     say=lambda t: say("starting lap: " + t))
                say(f"solving from the driven lap ({guess.info['lap_time']:.2f} s at "
                    f"{guess.info['margin']:.0%} of the model's limits)")
            elif settings.warm_start != "plan":
                say("steady-state trims, then solving")
            profile = None
            if guess is None and settings.warm_start == "plan":
                from .driver_guess import plan_profile
                profile = plan_profile(ocp.model, tr, v0=None if ocp.closed else settings.v0,
                                       say=lambda t: say("speed plan: " + t))
                say(f"steady-state trims along the model's speed plan ({profile.time:.2f} s), then solving")
            x0 = self.handover_state(ocp.model, launch)          # the car as the standing start leaves it
            if x0 is not None:
                say("the lap starts from the launch's chassis state")
            res = ocp.solve(qss=None if launch else qss, guess=guess, x0=x0, progress=prog, profile=profile)
            if stop["v"]:
                raise StopRequested(f"stopped at iteration {res.iterations}")
            if res.success:
                self._last[key] = res
                self._last[key + (self._setup_key(),)] = res
        r = MBResult(event, asked if launch else settings, dict(self.overrides), tr, res, qss, name=name or event,
                     mass=float(self.vehicle().m), launch=launch)
        if os.environ.get("LAPSIM_SAVE") and res.success:          # keep the solved lap: hours of work, reusable
            res.save(Path(os.environ["LAPSIM_SAVE"]) / f"{type(self.vehicle()).__name__}_{settings.model}_{event}.npz")
        if res.success and settings.replay:
            say("time-domain replay")
            try:
                r.replay = replay(ocp.model, tr, res, dt=0.005, driver=settings.replay_driver)
            except Exception as e:                       # the check must not lose the result
                r.checks.append(("warn", f"replay error: {e}"))
        if res.success and settings.mesh_check:
            say(f"mesh check ({settings.ds / 2:g} m)")
            fine = self.optimizer(event, settings, ds=settings.ds / 2, track=other)
            rf = (fine.solve_steady() if event == "skidpad" and settings.skidpad_steady
                  else fine.solve(guess=res, progress=prog))
            if stop["v"]:
                raise StopRequested("stopped during the mesh check")
            r.mesh_time = rf.time if rf.success else np.nan
        if res.success and settings.independent_check and (settings.center_line or event == "skidpad"):
            say("independent numpy transient model")
            try:
                cc = chassis_check(self.vehicle(), tr, res)
                r.independent = {"completed": bool(cc.summary["completed"]), "time": float(cc.summary["time_s"]),
                                 "grip_scale_min": float(cc.summary["min_adaptive_grip_scale"])}
            except Exception as e:
                r.independent = {"completed": False, "time": np.nan, "error": str(e)}
        if settings.compare_logs:
            say("logged runs")
            try:
                r.log = self.log_comparison(event, tr)
            except Exception:
                r.log = None
        extra = list(r.checks)
        assess(r)
        r.checks = extra + r.checks
        r.elapsed = time.time() - t0
        self.history.append(r)
        say(f"done: {r.time:.3f} s, grade {r.grade}")
        return r

    def sweep(self, event, path, values, settings: MBSettings | None = None, progress=None, stage=None) -> pd.DataFrame:
        """Run the event for each value of one setup path (warm-started one from the next).
        Returns one row per value; the setup is put back afterwards."""
        settings = dc.replace(settings or MBSettings(), mesh_check=False, compare_logs=False)
        had = path in self.overrides
        old = self.overrides.get(path)
        rows = []
        try:
            for i, v in enumerate(values):
                if stage:
                    stage(f"sweep {i + 1}/{len(values)}: {path} = {v}")
                self.set(path, v)
                r = self.run(event, settings, progress=progress, name=f"{path}={v}")
                row = r.summary()
                row["value"] = v
                rows.append(row)
        finally:
            if had:
                self.overrides[path] = old
            else:
                self.overrides.pop(path, None)
        return pd.DataFrame(rows).set_index("value")

    def compare(self, results=None) -> pd.DataFrame:
        results = results if results is not None else self.history
        return pd.DataFrame([r.summary() for r in results])
