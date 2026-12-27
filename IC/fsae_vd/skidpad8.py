"""The whole skidpad event in the time domain: entry, two right laps, two left laps, exit.

``LapOCP.solve_steady`` gives the steady grip limit of one circle. This drives the event as the rules lay it out: the
car comes in on a straight between the circles, does two laps of the right circle and two of the left one, the second
lap of each is timed at the line through both centers, and the event time is their mean. It answers what the steady
circle cannot: whether the car has settled when the clock starts, what the change of direction costs, and whether the
left and right laps differ.

Path (``figure_eight``). Both circles are driven at ``radius`` (the GPS radius of the logged runs, 8.77 m) about centers
18.25 m apart, so neither touches the center line: it is 0.355 m away. The turn-in, the change of direction and the exit
are clothoids (curvature linear in distance, i.e. a steady steering rate). Their lengths follow from the geometry: 8.7 m
for the turn-in and the exit, 2 x 4.4 m for the change of direction, which crosses the middle at an angle.

Speed: the steady limit of the model on the circle x ``margin``, held from the entry to the exit. Not an optimal lap: a free optimization pumps throttle and steer for a time nobody drives.
The predictive driver (``validate_mb.replay``) then drives the plan on the full transient model.

    from fsae_vd import skidpad8
    r = skidpad8.run(study, MBSettings(model="mbd", driveline="halfshafts"))
    r.time, r.right, r.left, r.clearance
"""
from __future__ import annotations

import copy
import dataclasses as dc
import math
from types import SimpleNamespace

import numpy as np
import pandas as pd

from .track import Track

CENTERS = 18.25          # m between the circle centers (FSAE rules)
R_INNER = 15.25 / 2      # m, inner cones
R_OUTER = 21.25 / 2      # m, outer cones



def figure_eight(radius=8.77, entry=15.0, exit_=8.0, laps=2, ds=0.25) -> Track:
    """The driven line, curvature + left. ``entry`` / ``exit_``: straight driven before / after the timing line [m]
    (ASSUMED: the rules only place the start behind the timing line). ``track.info``: transition length, the lap count and
    the distances at which the line crosses the timing line (y = 0, heading up)."""
    if radius >= CENTERS / 2:
        raise ValueError(f"driven radius {radius} m: the two circles overlap (must be under {CENTERS / 2} m)")
    k = 1.0 / radius

    def circle_center(l):
        """Center of the circle a clothoid of length l runs into, from its straight end: (along, across)."""
        u = np.linspace(0.0, l, 2001)
        a = u ** 2 / (2 * radius * l)
        return (np.trapezoid(np.cos(a), u) - radius * math.sin(l / (2 * radius)),
                np.trapezoid(np.sin(a), u) + radius * math.cos(l / (2 * radius)))

    from scipy.optimize import brentq
    # turn-in and exit: straight end on the center line, heading along it
    l1 = brentq(lambda l: circle_center(l)[1] - CENTERS / 2, 1e-3, 2.5 * radius)
    along = circle_center(l1)[0]
    # change of direction: both clothoids meet at the middle of the figure, the car crossing it at the angle phi
    l2 = brentq(lambda l: math.hypot(*circle_center(l)) - CENTERS / 2, 1e-3, l1)
    phi = math.atan2(*circle_center(l2))
    arc = (2 * math.pi * laps - phi - (l1 + l2) / (2 * radius)) * radius
    if entry < along + 1.0:
        raise ValueError(f"entry {entry} m is shorter than the turn-in ({along:.1f} m)")
    seg = [(entry - along, 0.0, 0.0), (l1, 0.0, -k), (arc, -k, -k), (l2, -k, 0.0), (l2, 0.0, k), (arc, k, k), (l1, k, 0.0),
           (max(exit_ - along, 1.0), 0.0, 0.0)]
    ends = np.cumsum([0.0] + [a for a, _, _ in seg])
    kap = lambda s: np.interp(s, np.repeat(ends, 2)[1:-1] + np.tile([1e-9, -1e-9], len(seg)),
                              np.array([[a, b] for _, a, b in seg]).ravel())
    fine = np.linspace(0.0, ends[-1], int(ends[-1] / 0.005) + 1)
    kf = kap(fine)
    h = np.diff(fine)
    th = math.pi / 2 + np.r_[0.0, np.cumsum(0.5 * (kf[1:] + kf[:-1]) * h)]
    x = np.r_[0.0, np.cumsum(0.5 * (np.cos(th[1:]) + np.cos(th[:-1])) * h)]
    y = np.r_[0.0, np.cumsum(0.5 * (np.sin(th[1:]) + np.sin(th[:-1])) * h)] - entry
    up = np.flatnonzero((y[:-1] < 0) & (y[1:] >= 0) & (np.sin(th[:-1]) > 0) & (np.abs(x[:-1]) < 1.5))
    cross = fine[up] - y[up] * h[up] / (y[up + 1] - y[up])
    n = int(round(ends[-1] / ds))
    s = np.linspace(0.0, ends[-1], n + 1)
    tr = Track("skidpad figure-eight", s, kap(s), False, np.interp(s, fine, x), np.interp(s, fine, y))
    tr.info = {"radius": radius, "turn_in": l1, "change": 2 * l2, "cross_angle_deg": math.degrees(phi), "laps": laps, "crossings": cross}
    return tr


@dc.dataclass
class EightResult:
    time: float                  # event time: mean of the timed right and left laps [s]
    right: float                 # second right lap [s]
    left: float                  # second left lap [s]
    laps: list                   # every lap between crossings [s]: right 1, right 2, left 1, left 2
    steady: float                # the steady limit of the driven circle [s]
    margin: float                # share of the steady limit the plan was made for
    completed: bool
    max_offset: float            # largest distance off the driven line on the circles [m]
    clearance: float             # smallest gap between the car's body and a cone on the circles [m] (< 0: a cone down)
    df: pd.DataFrame             # the drive: t, s, states, inputs
    track: Track
    error: str = ""


def plan(model, track, margin=1.0, ds=1.0, v0=None):
    """Reference lap for the predictive driver: the model's steady state at every mesh point, at the planned speed.
    ``v0``: speed at the start of the entry straight (default: the planned circle speed)."""
    from .driver_guess import model_limits, speed_plan
    from .ocp import LapOCP, OCPOptions
    k = 1.0 / track.info["radius"]
    lim = model_limits(model, np.r_[np.geomspace(0.004, 0.9 * k, 8), k])
    # the corner speed at the driven radius from the fine continuation (model_limits stops within 0.125 m/s)
    from .track import circle
    st = LapOCP(model, circle(track.info["radius"], 0.25), OCPOptions(ds=1.0, half_width=0.0, build_solver=False)).solve_steady()
    lim["v_corner"][-1] = track.info["radius"] * 2 * math.pi / st.time
    lim["ay_corner"] = lim["v_corner"] ** 2 * lim["kappa"]
    v_c = margin * float(lim["v_corner"][-1])            # held on the entry and through the change of direction too: as
    v0 = v_c if v0 is None else v0                       # driven, no sprint and stab of brake on the straight bits
    p = speed_plan(track, lim, margin, v0=v0)
    p["v"] = np.minimum(p["v"], v_c)
    p["ax"] = np.gradient(0.5 * p["v"] ** 2, p["s"])
    prof = SimpleNamespace(s=p["s"].to_numpy(), v=p["v"].to_numpy(), ax=p["ax"].to_numpy(), limits=lim)
    # The trims take the forward speed for the path speed and leave the heading on the line. A car that slides at the
    # body slip angle beta follows the line only with its heading off by -beta: trim once for beta, then again at the forward
    # speed V cos(beta) and yaw rate V kappa, and set the heading. (Without it the plan drifts off its own line at v, 0.5 m/s
    # on the circle, and the driver sprints, brakes and slides to reconcile the two.)
    names = list(model.x_names)
    i_u, i_v, i_xi = names.index("u"), names.index("v"), names.index("xi")
    opts = OCPOptions(ds=ds, half_width=0.0, v0=v0, closed=False, build_solver=False)
    ocp = LapOCP(model, track, opts)
    Xk, U = ocp.trims(prof)
    cb = np.cos(np.arctan2(Xk[i_v], Xk[i_u]))
    slid = dc.replace(track, kappa=track.kappa / np.interp(track.s, ocp.s_mesh, cb))
    prof.v = prof.v * np.interp(prof.s, ocp.s_mesh, cb)
    Xk, U = LapOCP(model, slid, opts).trims(prof)
    Xk[i_xi] = -np.arctan2(Xk[i_v], Xk[i_u])
    v = np.hypot(Xk[i_u], Xk[i_v])
    t = np.r_[0.0, np.cumsum(np.diff(ocp.s_mesh) / (0.5 * (v[1:] + v[:-1])))]
    ref = SimpleNamespace(s_mesh=ocp.s_mesh.copy(), x_mesh=Xk, u_mesh=U, closed=False, time=float(t[-1]),
                          df=pd.DataFrame({"s": ocp.s_mesh[1:], "t": t[1:]}))
    return ref, st, p


def assess(df, track, veh, steady, margin, error=""):
    """Lap times between the crossings of the timing line, and the gap to the cones on the circles."""
    c = track.info["crossings"]
    R, n_laps = track.info["radius"], track.info["laps"]
    s, t = df["s"].to_numpy(), df["t"].to_numpy()
    done = s[-1] >= c[-1]
    tc = np.interp(c, s, t) if done else np.full(c.size, np.nan)
    laps = np.diff(tc)
    k = np.interp(s, track.s, track.kappa)
    on = np.abs(np.abs(k) - 1.0 / R) < 1e-6
    n = df["n"].to_numpy()[on]
    inward = np.sign(k[on]) * n                                # + toward the circle's center
    # the outermost point of the body: half the overall width at the axles (body slip is a few degrees)
    half = 0.5 * max(veh.cfg.geometry.track_front, veh.cfg.geometry.track_rear) + 0.5 * veh.cfg.tires.width
    gap = min(np.min(R - inward - half) - R_INNER, R_OUTER - np.max(R - inward + half)) if on.any() else np.nan
    right, left = (laps[n_laps - 1], laps[2 * n_laps - 1]) if done else (np.nan, np.nan)
    return EightResult(0.5 * (right + left), right, left, [float(v) for v in laps], steady, margin, bool(done),
                       float(np.max(np.abs(n))) if on.any() else np.nan, float(gap), df, track, error)


def run(study, settings=None, margin=1.0, entry=15.0, dt=0.005, ds=1.0, say=None) -> EightResult:
    """Drive the event with the predictive driver on the model of ``settings`` (default: full multibody, split axle)."""
    from .mb_events import predictive_settings
    from .validate_mb import replay
    say = say or (lambda _t: None)
    settings = settings or predictive_settings("skidpad")
    veh = study.vehicle()
    R = float(veh.cfg.events.skidpad_driven_radius or veh.cfg.events.skidpad_radius - 0.355)
    tr = figure_eight(R, entry=entry)
    model = study.model(settings)
    say("steady states along the figure")
    ref, st, p = plan(model, tr, margin, ds=ds)
    say(f"driving {tr.length:.0f} m with the predictive driver")
    r = replay(model, tr, ref, dt=dt, driver=settings.replay_driver, start_speed=0.0)
    out = assess(r.df, tr, veh, st.time, margin, r.error)
    out.plan = p
    return out
