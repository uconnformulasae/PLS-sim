"""Optimizer starting guess from a driven lap of the chassis model itself (no quasi-steady solver).

The minimum-time optimizer (``ocp.LapOCP``) needs a starting lap. It used to take the quasi-steady lap's
speed profile and put the model's steady-state trim at every point. This module makes the start from the
model alone, in two steps:

1. Speed plan (the driver's idea of the lap), from the model's own limits:
       corner speed   for each curvature, the highest speed at which the model still has a steady state
                      (``ocp.SteadyState``, a continuation in speed until Newton fails at the fold of the
                      handling curve), times ``margin``
       braking        the model's steady straight-line deceleration limit (same continuation in ax), shared
                      with the cornering load on an ellipse, times ``margin``
       drive          the powertrain's torque limit at each speed (the model's ``T_drive_max``) minus drag
   A backward / forward pass over the track gives the planned speed. This is a target for the driver, not
   a lap result: the driven lap below is what the optimizer starts from.

2. Driven lap: the model is integrated in time (IDAS, the full DAE) along the center line by a driver:
       steering   preview path follower with yaw damping (as ``replay_log``):
                  delta = L kappa(s + v T_p) - k_n n - k_xi xi + k_r (kappa v - r), rate / angle limited
       pedals     speed tracking of the plan: the force its acceleration takes against air, rolling, the front tires'
                  cornering drag and the wheels' inertia (``pedal_force``) + proportional; engine braking first, the
                  brakes for the rest (``pedals``); eased off when a wheel locks or a rear wheel spins
   If the model leaves the line (|n| > 1.5 m), spins or the integrator fails, the plan is redone at a lower
   margin. The lap is resampled in distance: states at the mesh points, inputs at interval midpoints,
   so ``LapOCP.solve(guess=...)`` uses it like an earlier result (``interpolate_guess``).

Every state of the start then comes from integrating the model's own equations: transients (load transfer,
tire lag, wheel speeds, halfshaft twist) are already there, where a trim is steady everywhere.

    g = driver_guess(model, track, v0=1.0)       # SimpleNamespace(s_mesh, x_mesh, u_mesh, plan, info)
    res = ocp.solve(guess=g)
"""
from __future__ import annotations

import math
from types import SimpleNamespace

import casadi as ca
import numpy as np
import pandas as pd

from .track import Track
from .units import G0

N_FAIL = 1.5            # m off the center line -> the driven lap failed (redo at a lower margin)
BETA_FAIL = 15.0        # deg body slip -> spun
KAPPA_LOCK = 0.10       # slip ratio past which the driver eases the brake
KAPPA_SPIN = 0.15       # rear slip ratio past which the driver eases the throttle
PEDAL_OFF, PEDAL_ON = 10.0, 4.0     # 1/s
# The CT-17 drivers in the 2026 endurance: shares of the car's corner speed, drive and braking limits (``pattern``), fitted to
# 1.5 km of the endurance logs with a working gyro, on the curvature the gyro measured. Neither the course nor a lap time was used;
# driven on ``driven_line`` they lap in 143.2 s, Finn's laps are 142.3 to 144.0 s
LOGGED_DRIVER = (0.848, 0.564, 0.591)
# m, the tightest line those drivers took (``driven_line``). The slowest 1 % of the logged laps is 9.3 m/s, 1 % of the gyro's
# distance is tighter than 8.5 m; 8 to 10 m give the same lap within 1 s
OPEN_RADIUS = 9.0


# =========================================================================== line
def driven_line(track, open_radius=OPEN_RADIUS, clearance=0.7):
    """The line the logged endurance drivers take: the center line of a closed course, left only to open corners tighter than
    ``open_radius`` [m], as far as the cones allow (``clearance``: half the car's width and a margin, from each edge). A Track
    of its own, with its own length, curvature and edges, at 0.5 m.

    Not a racing line: straightening the whole course to its full width laps 25 s faster than the drivers did, and curves
    less than their gyro says they did."""
    if not track.closed or track.x is None:
        raise ValueError(f"driven_line needs a closed track with x, y ('{track.name}')")
    L = float(track.s[-1])
    N = int(round(L))
    h = L / N
    s = np.arange(N) * h
    lo, hi = track.n_limits(s, clearance)
    kc = np.interp(s, track.s, track.kappa, period=L)
    if np.abs(kc).max() * open_radius <= 1.0:
        return track
    # offset n, heading to the course xi, the line's own curvature K; e = curvature beyond 1 / open_radius
    n, xi, K, e = (ca.MX.sym(c, N) for c in ("n", "xi", "K", "e"))
    nxt = lambda v: ca.vertcat(v[1:], v[0])
    km = 0.5 * (kc + np.roll(kc, -1))
    g = 1.0 - 0.5 * (n + nxt(n)) * km
    xm = 0.5 * (xi + nxt(xi))
    con = ca.vertcat(nxt(n) - n - h * g * ca.tan(xm), nxt(xi) - xi - (0.5 * (K + nxt(K)) * h * g / ca.cos(xm) - km * h), K - e, K + e)
    # open the corner; stay near the center line; steer smoothly; of two such lines the shorter (cut in at the apex, not round
    # the outside)
    cost = 1e3 * ca.sumsqr(e) + 0.02 * ca.sumsqr(n) + 2.0 * ca.sumsqr(nxt(K) - K) + 0.1 * ca.sum1(h * g / ca.cos(xm))
    nlp = ca.nlpsol("driven_line", "ipopt", {"x": ca.vertcat(n, xi, K, e), "f": cost, "g": con},
                    {"ipopt.print_level": 0, "print_time": 0, "ipopt.sb": "yes", "ipopt.max_iter": 500})
    z, k0, inf = np.zeros(N), 1.0 / open_radius, np.full(N, np.inf)
    r = nlp(x0=np.r_[z, z, kc, np.maximum(np.abs(kc) - k0, 0.0)], lbx=np.r_[lo, z - 1.2, z - 1.0, z], ubx=np.r_[hi, z + 1.2, z + 1.0, z + 1.0],
            lbg=np.r_[z, z, -inf, z - k0], ubg=np.r_[z, z, z + k0, inf])
    if not nlp.stats()["success"]:
        raise RuntimeError(f"driven_line on '{track.name}': {nlp.stats()['return_status']}")
    v = np.asarray(r["x"]).ravel()
    n, xi, K = v[:N], v[N:2 * N], v[2 * N:3 * N]
    ds = h * (1.0 - 0.5 * (n + np.roll(n, -1)) * km) / np.cos(0.5 * (xi + np.roll(xi, -1)))
    sl, sc = np.r_[0.0, np.cumsum(ds)], np.r_[s, L]                              # distance along the line and along the course
    q = np.linspace(0.0, sl[-1], int(round(sl[-1] / 0.5)) + 1)
    c = np.interp(q, sl, sc)
    wrap = lambda a: np.interp(q, sl, np.r_[a, a[0]])
    n, hd = wrap(n), np.interp(c, track.s, track.heading())
    out = {f: track.at(f, c) for f in ("z", "bank", "grip") if getattr(track, f) is not None}
    if track.has_boundaries:
        out.update(w_left=track.at("w_left", c) - n, w_right=track.at("w_right", c) + n)
    return Track(track.name + "_line", q, wrap(K), True, np.interp(c, track.s, track.x) - n * np.sin(hd),
                 np.interp(c, track.s, track.y) + n * np.cos(hd), **out)


# =========================================================================== speed plan
def model_limits(model, kappas, v_cap=40.0, dv=0.5):
    """The model's own steady limits: corner speed at each curvature, straight-line braking and the drive
    acceleration available at each speed. Returns dict(kappa, v_corner, ay_corner, a_brake, v_drive, a_drive)."""
    from .ocp import SteadyState
    ss = SteadyState(model)
    i_u, i_v = list(model.x_names).index("u"), list(model.x_names).index("v")

    def step_ok(prev, out, v, k):
        """Same branch: steer and body slip move little per step (Newton can land past the fold).
        A car that does not slide at all already has a body slip of about L/2 * curvature (0.2 rad on a 4 m radius)."""
        if out is None:
            return False
        beta = out[0][i_v] / v
        if not -0.15 < beta < 0.15 + 0.5 * model.veh.L * k:
            return False
        return prev is None or (abs(out[1][0] - prev[1][0]) < 0.03 and abs(beta - prev[0][i_v] / prev[0][i_u]) < 0.03)

    def climb(v0, v, k, y):
        """The steady state at v from the one at v0; in half steps where one step is too much for Newton, which happens
        below 5 m/s (tire_dynamic.V_CARCASS), where the carcass terms of a sliding tire are stiff."""
        out = ss.solve(v, k, 0.0, True, y)
        if out is None and v0 < 5.0:
            for w in np.arange(v0 + 0.5, v + 1e-9, 0.5):
                out = ss.solve(float(w), k, 0.0, True, y)
                if out is None:
                    break
                y = out[3]
        return out

    vmax = []
    for k in kappas:
        y, v_ok, prev = ss.initial_y(3.0, k), 0.0, None
        v = 3.0
        while v <= v_cap:
            out = climb(v_ok, v, k, y) if prev is not None else ss.solve(v, k, 0.0, True, y)
            if out is None and prev is None:         # a very tight corner: too much steer to find in one go, work up to it
                out = ss.solve(1.0, k, 0.0, True, ss.initial_y(1.0, k))
                if out is not None:
                    out = climb(1.0, v, k, out[3])
            if not step_ok(prev, out, v, k):
                break
            y, v_ok, prev = out[3], v, out
            v += dv if v_ok > 6.0 else 1.0
        if v_ok < v_cap and prev is not None:    # refine the fold
            for step in (dv / 2, dv / 4):
                out = ss.solve(v_ok + step, k, 0.0, True, y)
                if step_ok(prev, out, v_ok + step, k):
                    y, v_ok, prev = out[3], v_ok + step, out
        vmax.append(max(v_ok, 3.0))
    vmax = np.array(vmax)
    # braking at 15 m/s on the straight: continuation in deceleration until Newton fails (a wheel locks)
    v_b, a_ok = 15.0, 0.0
    y = ss.initial_y(v_b, 0.0)
    out = ss.solve(v_b, 0.0, 0.0, True, y)
    y = out[3] if out is not None else y
    for a in np.arange(-1.0, -30.0, -0.5):
        out = ss.solve(v_b, 0.0, float(a), False, y)
        if out is None:
            break
        y, a_ok = out[3], float(a)
    a_brake = max(-a_ok, 5.0)
    # drive: torque limit at the static wheel speeds, minus drag (traction is the driver's spin control)
    vd = np.arange(2.0, v_cap + 0.1, 2.0)
    ad = []
    R = model.veh.cfg.tires.tire_radius
    un = list(model.u_names)
    axle = not hasattr(model, "channels")          # axle model: the powertrain's torque curve and the car's drag
    if axle:
        from .powertrain_sym import PowertrainSym
        pt = PowertrainSym.from_vehicle(model.veh)
    for v in vd:
        if axle:
            lon = float(pt.T_max(float(v) / pt.r)) / pt.r if pt is not None else 3000.0
            ad.append(max((lon - float(model.veh.aero(float(v))[2])) / model.veh.m, 0.0))
            continue
        x = model.static_state(float(v))
        uu = np.zeros(model.nu)
        ch = model.channels(x, uu, None, 0.0)
        lon = float(ch["T_drive_max"][0]) / R if "T_drive" in un else float(ch.get("F_drive_max", [3000.0])[0])
        ad.append(max((lon - float(ch["drag"][0])) / model.veh.m, 0.0))
    return {"kappa": np.asarray(kappas, float), "v_corner": vmax, "ay_corner": vmax ** 2 * np.asarray(kappas),
            "a_brake": a_brake, "v_drive": vd, "a_drive": np.array(ad)}


def speed_plan(track, lim, margin=0.9, v0=None, ds=0.5, pattern=(1.0, 1.0, 1.0)):
    """Planned speed on the center line from ``model_limits``: corner speed x margin, then a backward
    (braking) and forward (drive) pass with the grip shared on an ellipse. ``v0``: start speed of an
    open track (None = flying / closed). ``pattern``: the driver's shares of the corner speed, the drive and the braking
    limit, each times margin (LOGGED_DRIVER: how the 2026 drivers spread theirs). Returns DataFrame(s, v, ax, kappa)."""
    m_drive, m_brake = margin * pattern[1], margin * pattern[2]
    margin = margin * pattern[0]
    L = float(track.s[-1])
    closed = bool(track.closed)
    s = np.arange(0.0, L + 1e-9, ds)
    k = np.abs(np.interp(s, track.s, track.kappa, period=L if closed else None))
    kk, vc = lim["kappa"], lim["v_corner"]
    v_lim = margin * np.interp(np.log(np.maximum(k, kk[0])), np.log(kk), vc)
    v_lim = np.where(k < kk[0], margin * vc[0], v_lim)
    order = np.argsort(vc)
    ay_cap = lambda v: float(np.interp(v, vc[order], lim["ay_corner"][order]))

    def share(v, kap, a_max):
        f = (v * v * kap) / max(margin * ay_cap(v), 1e-6)
        return a_max * math.sqrt(max(1.0 - min(f, 1.0) ** 2, 0.09))     # at least 30 % in a corner

    v = v_lim.copy()
    n = len(s)
    for _ in range(2 if closed else 1):                  # braking: backward
        for i in range(n - 1, -1, -1):
            j = (i + 1) % n if closed else i + 1
            if j >= n or (not closed and i == n - 1):
                continue
            a = share(v[j], k[j], m_brake * lim["a_brake"])
            v[i] = min(v[i], math.sqrt(v[j] ** 2 + 2.0 * a * ds))
    if not closed and v0 is not None:
        v[0] = min(v[0], max(v0, 0.5))
    for _ in range(2 if closed else 1):                  # drive: forward
        for i in range(1, n + (1 if closed else 0)):
            i0, i1 = (i - 1) % n, i % n
            ad = float(np.interp(v[i0], lim["v_drive"], lim["a_drive"]))
            a = share(v[i0], k[i0], m_drive * ad)
            v[i1] = min(v[i1], math.sqrt(v[i0] ** 2 + 2.0 * a * ds))
    ax = np.gradient(0.5 * v * v, s)
    return pd.DataFrame({"s": s, "v": v, "ax": ax, "kappa": np.interp(s, track.s, track.kappa)})


# =========================================================================== driven lap
def _stepper(model, dt):
    x = ca.SX.sym("x", model.nx)
    z = ca.SX.sym("z", model.nz)
    p = ca.SX.sym("p", model.nu + 1)
    xd, g = model.f_time(x, p[:model.nu], z, p[model.nu])
    return ca.integrator("guess_step", "idas", {"x": x, "z": z, "p": p, "ode": xd, "alg": g}, 0.0, dt,
                         {"abstol": 1e-6, "reltol": 1e-6, "max_num_steps": 20000, "calc_ic": False})


def pedal_data(model):
    """What ``pedal_force`` needs to know of the car: mass, equivalent mass of the spinning wheels and driveline, rolling
    resistance [N], and the front axle's share of the cornering force."""
    veh, cm = model.veh, getattr(model, "cm", model)
    R = veh.cfg.tires.tire_radius
    spin = sum(float(i) for i in getattr(cm, "inertia", ()))
    if getattr(cm, "pt", None) is not None and hasattr(cm.pt, "I_driveline"):
        spin += float(cm.pt.I_driveline(15.0 / R))                     # it changes little with the gear: the value at 15 m/s
    return SimpleNamespace(m=veh.m, m_spin=spin / R ** 2, roll=float(getattr(cm, "crr", 0.0)) * veh.m * G0, front=veh.b / veh.L)


def pedal_force(d, a, drag, u, v, r, steer):
    """Force [N] at the driven or braked wheels for the acceleration a [m/s^2] at speed u: also what it takes to turn, the front
    tires' side force pulling back through the steer angle and the car's own sideslip. Without these the car ran up to 1 m/s
    under the plan in corners."""
    return (d.m + d.m_spin) * a + drag + d.roll + d.m * r * (u * d.front * math.sin(steer) - v)


def pedals(T, T_lo, T_hi):
    """(drive, brake) torque for the axle torque T: the engine (or motor) brakes as far as it can (T_lo < 0) and the brakes do the
    rest. The brakes used to do all of it with the engine braking on top, 3 m/s^2 too much."""
    return float(np.clip(T, T_lo, T_hi)), max(T_lo - T, 0.0)


def drive_lap(model, track, plan, dt=0.01, v0=None, preview=0.35, k_n=0.08, k_xi=0.8, k_r=0.10, k_v=2.0,
              steer_rate=2.0, steer_max_deg=25.0, step=None):
    """Integrate the model around ``track`` following ``plan`` (see the module docstring). Returns
    (samples DataFrame with s, t and every state / input, error text or "")."""
    veh = model.veh
    xn, un = list(model.x_names), list(model.u_names)
    i_n, i_xi, i_u, i_v, i_r = (xn.index(c) for c in ("n", "xi", "u", "v", "r"))
    L = float(track.s[-1])
    closed = bool(track.closed)
    per = L if closed else None
    kap = lambda s: float(np.interp(s, track.s, track.kappa, period=per))
    ps, pv, pa = plan["s"].to_numpy(), plan["v"].to_numpy(), plan["ax"].to_numpy()
    vp = lambda s: float(np.interp(s, ps, pv, period=per))
    ap = lambda s: float(np.interp(s, ps, pa, period=per))
    R = veh.cfg.tires.tire_radius
    lon_t = "T_drive" in un
    i_d, i_dr, i_br = un.index("delta"), un.index("T_drive" if lon_t else "F_drive"), un.index("T_brake" if lon_t else "F_brake")
    step, car = step or _stepper(model, dt), pedal_data(model)
    v_start = max(vp(0.0) if v0 is None else v0, 3.0)
    x = model.static_state(v_start, kap(0.0))
    u = np.zeros(model.nu)
    delta = veh.L * kap(0.0)
    u[i_d] = delta
    z = model.solve_algebraic(x, u, kap(0.0))
    ch = model.channels(x, u, z, kap(0.0))
    s, t = 0.0, 0.0
    b_scale = d_scale = 1.0
    rows = [(s, t, x.copy(), u.copy())]
    s_end = L + (2.0 if closed else 0.0)
    t_end = 3.0 * L / max(float(np.mean(pv)), 1.0) + 10.0
    dmax = math.radians(steer_max_deg)
    while s < s_end and t < t_end:
        vx = max(float(x[i_u]), 0.5)
        d_cmd = (veh.L * kap(s + vx * preview) - k_n * x[i_n] - k_xi * x[i_xi] + k_r * (kap(s) * vx - x[i_r]))
        d_cmd = float(np.clip(d_cmd, -dmax, dmax))
        delta += float(np.clip(d_cmd - delta, -steer_rate * dt, steer_rate * dt))
        T_hi, T_lo = (float(ch["T_drive_max"][0]), float(ch["T_drive_min"][0])) if "T_drive_max" in ch else (3000.0, 0.0)
        a_cmd = ap(s) + k_v * (vp(s) - vx)
        F = pedal_force(car, a_cmd, float(ch["drag"][0]), vx, x[i_v], x[i_r], delta)
        T_d, T_b = pedals(F * (R if lon_t else 1.0), T_lo, T_hi)
        sr = np.asarray(ch["slip_ratio"]).ravel() if "slip_ratio" in ch else np.zeros(4)
        b_scale = (max(b_scale - PEDAL_OFF * dt, 0.0) if sr.min() < -KAPPA_LOCK and T_b > 0
                   else min(b_scale + PEDAL_ON * dt, 1.0))
        d_scale = (max(d_scale - PEDAL_OFF * dt, 0.0) if sr[2:].max() > KAPPA_SPIN and T_d > 0
                   else min(d_scale + PEDAL_ON * dt, 1.0))
        T_b *= b_scale
        if T_d > 0:
            T_d = max(T_d * d_scale, T_lo)
        u = np.zeros(model.nu)
        u[i_d], u[i_dr], u[i_br] = delta, T_d, T_b
        kc = kap(s)
        try:
            z = model.solve_algebraic(x, u, kc, z)
            r = step(x0=x, z0=z, p=np.r_[u, kc])
        except RuntimeError as e:
            return _frame(rows, xn, un), f"integrator failed at s = {s:.0f} m ({str(e).splitlines()[-1][:60]})"
        xn_, zn_ = np.asarray(r["xf"]).ravel(), np.asarray(r["zf"]).ravel()
        beta = math.degrees(math.atan2(xn_[i_v], max(abs(xn_[i_u]), 0.1)))
        if abs(xn_[i_n]) > N_FAIL:
            return _frame(rows, xn, un), f"left the line ({xn_[i_n]:+.1f} m) at s = {s:.0f} m"
        if abs(beta) > BETA_FAIL:
            return _frame(rows, xn, un), f"spun (body slip {beta:+.0f} deg) at s = {s:.0f} m"
        if xn_[i_u] < 1.0:
            return _frame(rows, xn, un), f"stopped at s = {s:.0f} m"
        x, z = xn_, zn_
        sd = float(ch["s_dot"][0])
        ch = model.channels(x, u, z, kc)
        s += 0.5 * (sd + float(ch["s_dot"][0])) * dt       # mean of the step's two ends: the end alone runs ahead under power
        t += dt
        rows.append((s, t, x.copy(), u.copy()))
    if s < s_end:
        return _frame(rows, xn, un), f"ran out of time at s = {s:.0f} m"
    return _frame(rows, xn, un), ""


def _frame(rows, xn, un):
    if not rows:
        return pd.DataFrame()
    S = np.array([r[0] for r in rows])
    T = np.array([r[1] for r in rows])
    X = np.vstack([r[2] for r in rows])
    U = np.vstack([r[3] for r in rows])
    df = pd.DataFrame(X, columns=xn)
    for j, nm in enumerate(un):
        df[nm] = U[:, j]
    df.insert(0, "t", T)
    df.insert(0, "s", S)
    return df


# =========================================================================== guess
def to_guess(model, track, lap, ds=0.5):
    """Driven lap -> mesh guess for ``LapOCP.interpolate_guess``: states at uniform s, inputs at midpoints."""
    L = float(track.s[-1])
    S = np.linspace(0.0, L, max(int(round(L / ds)), 2) + 1)
    s_lap = lap["s"].to_numpy()
    keep = np.r_[True, np.diff(s_lap) > 1e-9]
    s_lap = s_lap[keep]
    X = np.vstack([np.interp(S, s_lap, lap[nm].to_numpy()[keep]) for nm in model.x_names])
    mid = 0.5 * (S[:-1] + S[1:])
    U = np.vstack([np.interp(mid, s_lap, lap[nm].to_numpy()[keep]) for nm in model.u_names])
    return S, X, U


def driver_guess(model, track, v0=None, margins=(0.9, 0.82, 0.74, 0.66), dt=0.01, n_kappa=12,
                 steer_rate=2.0, steer_max_deg=25.0, say=None):
    """Starting guess for ``LapOCP.solve(guess=...)`` from a driven lap of ``model`` (module docstring).
    ``v0``: start speed of an open track. Returns SimpleNamespace(s_mesh, x_mesh, u_mesh, plan, lap, info),
    or raises RuntimeError when no margin gives a complete lap."""
    say = say or (lambda _t: None)
    L = float(track.s[-1])
    kabs = np.abs(np.asarray(track.kappa, float))
    k_hi = max(float(np.max(kabs)), 0.02)
    kappas = np.geomspace(0.004, k_hi * 1.05, n_kappa)
    say("model limits (steady-state continuation)")
    lim = model_limits(model, kappas)
    step = _stepper(model, dt)
    tries = []
    for mg in margins:
        plan = speed_plan(track, lim, mg, v0=None if track.closed else v0)
        say(f"driving the lap at {mg:.0%} of the model's limits")
        lap, err = drive_lap(model, track, plan, dt=dt, v0=None if track.closed else v0,
                             steer_rate=steer_rate, steer_max_deg=steer_max_deg, step=step)
        tries.append((mg, err))
        if not err:
            S, X, U = to_guess(model, track, lap)
            info = {"margin": mg, "lap_time": float(np.interp(L, lap["s"], lap["t"])), "tries": tries,
                    "a_brake": lim["a_brake"], "v_corner": dict(zip(np.round(kappas, 4), np.round(lim["v_corner"], 2))),
                    "n_max": float(np.max(np.abs(lap["n"])))}
            return SimpleNamespace(s_mesh=S, x_mesh=X, u_mesh=U, plan=plan, lap=lap, info=info, limits=lim)
    raise RuntimeError("driven lap failed at every margin: " + "; ".join(f"{m:.0%}: {e}" for m, e in tries))


def plan_profile(model, track, v0=None, margin=0.97, n_kappa=12, say=None):
    """The model's own speed plan (``speed_plan`` on ``model_limits``) as a speed profile for the optimizer's
    steady-state trims (``LapOCP.solve(profile=...)``): what the quasi-steady lap used to supply. ``margin`` 0.97:
    just under the model's limits. At 1.0 every corner trim sits on the fold of the steady states (steer
    changes fast with speed there) and the golden-car skidpad converged to a 2.8 % slower local optimum;
    0.97 and 0.95 reach the optimum of the quasi-steady start, 0.90 a slower one.
    Returns SimpleNamespace(s, v, ax, time, limits)."""
    (say or (lambda _t: None))("model limits (steady-state continuation)")
    k_hi = max(float(np.max(np.abs(np.asarray(track.kappa, float)))), 0.02)
    lim = model_limits(model, np.geomspace(0.004, k_hi * 1.05, n_kappa))
    plan = speed_plan(track, lim, margin, v0=None if track.closed else v0)
    s, v = plan["s"].to_numpy(), plan["v"].to_numpy()
    t = float(np.sum(np.diff(s) / np.maximum(0.5 * (v[1:] + v[:-1]), 0.1)))
    return SimpleNamespace(s=s, v=v, ax=plan["ax"].to_numpy(), time=t, limits=lim)
