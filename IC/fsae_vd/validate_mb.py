"""Validation of the multibody minimum-time laps (step 5).

Three independent checks of an ``ocp.OCPResult``:

``replay``          Integrates the same model forward in *time* (IDAS, small steps) with the
                    optimizer's inputs, plus a light path / speed feedback (as a driver would).
                    Measures the discretization error of the collocation: the replayed lap time
                    and how far the car drifts from the optimal line and speed.
``chassis_check``   Drives the optimal speed profile with the independent numpy transient model
                    (``multibody.Chassis``, its own driver, RK4 at 2 ms). Answers: can a car that
                    was not used in the optimization actually follow that speed profile?
``log_*`` /
``compare_events``  Logged runs (AiM .xrk, 2026 Michigan) against the quasi-steady and the
                    multibody laps: acceleration 75 m time, skidpad, autocross lap time and the speed
                    trace versus distance.
"""
from __future__ import annotations

import dataclasses as dc
import math

import casadi as ca
import numpy as np
import pandas as pd

from .units import G0


# =========================================================================== replay
@dc.dataclass
class ReplayResult:
    time: float                 # replayed lap time [s]
    ocp_time: float
    df: pd.DataFrame            # t, s, states, inputs, references
    max_offset_error: float     # max |n - n_ref| [m]
    max_speed_error: float      # max |u - u_ref| / u_ref
    completed: bool
    error: str = ""             # why the integration stopped early, if it did


def _path_stepper(model, dt, tol=1e-6, calc_ic=True):
    nx, nu, nz = model.nx, model.nu, model.nz
    x = ca.SX.sym("x", nx)
    s = ca.SX.sym("s")
    z = ca.SX.sym("z", nz)
    p = ca.SX.sym("p", nu + 4)                     # inputs, curvature, road (grade, bank, grip)
    if hasattr(model, "f_time_road"):
        xd, g = model.f_time_road(x, p[:nu], z, p[nu], p[nu + 1:])
    else:
        xd, g = model.f_time(x, p[:nu], z, p[nu])
    sdot = model.outputs(x, p[:nu], z, p[nu])[model.outputs.name_out().index("s_dot")]
    dae = {"x": ca.vertcat(x, s), "z": z, "p": p, "ode": ca.vertcat(xd, sdot), "alg": g}
    return ca.integrator("path_step", "idas", dae, 0.0, dt, {"abstol": tol, "reltol": tol, "calc_ic": calc_ic})


def replay(model, track, res, dt=0.01, feedback=True, k_n=0.2, k_xi=1.0, k_v=None, t_max=None, k_slip=3000.0,
           start_speed=None, driver="predictive", steer_max_deg=25.0, dt_ctrl=0.05, predictive=None):
    """Forward time simulation of ``res`` (an OCPResult of ``model`` on ``track``): the drivability check.

    ``driver="predictive"`` (the standard): ``predictive_driver.PredictiveDriver`` re-plans a 20 m look-ahead
    on the car's own model from its actual state every ``dt_ctrl`` seconds, tracking the optimal lap within
    the steering, brake and powertrain limits (``predictive``: its keyword arguments). It drives the 2026
    autocross on the full multibody model within 0.8 % of the optimum, where the simple driver spins at
    ~300 m. ``driver="simple"``: the feedback driver below (seconds instead of minutes; fine for the axle and
    corner models on a skidpad, not for a lap that runs the tires on their peak through fast transients).

    Inputs are the optimizer's piecewise-constant values at the current distance s; with
    ``feedback`` the steering gets  - k_n (n - n_ref) - k_xi (xi - xi_ref), the drive / brake get a
    proportional speed correction (k_v [N or N m per m/s], default from the input type) and, on the
    corner model, slip control: drive and brake torque are corrected by k_slip [N m per unit slip]
    times the difference between the optimal and the actual slip ratios (traction control / ABS).
    The optimum sits on the tire's force peak, where the wheel's spin mode is neutral, so without
    it any small error tips the wheel over the peak and it spins or locks.

    ``start_speed`` [m/s]: begin at the first mesh point at or above this speed (credited with the
    optimal time to reach it). Default: 5 m/s on an open track for the lumped-axle model, whose
    fixed-relaxation slip states are too stiff to integrate from a 1 m/s launch; 0 otherwise."""
    names = list(model.u_names)
    i_d = names.index("delta")
    torque = "T_drive" in names
    i_dr = names.index("T_drive" if torque else "F_drive")
    i_br = names.index("T_brake" if torque else "F_brake")
    k_v = k_v if k_v is not None else (150.0 if torque else 600.0)
    xn = list(model.x_names)
    i_n, i_xi, i_u = xn.index("n"), xn.index("xi"), xn.index("u")
    mpc = None
    if driver == "predictive":
        from .predictive_driver import PredictiveDriver
        mpc = PredictiveDriver(model, track, res, steer_max_deg=steer_max_deg, **(predictive or {}))
        u_hold, t_next = None, -1.0
    S, X, U = res.s_mesh, res.x_mesh, res.u_mesh
    L = float(S[-1])
    h = L / U.shape[1]
    closed = bool(getattr(res, "closed", track.closed))
    per = L if closed else None
    step = _path_stepper(model, dt)
    fine = loose = noic = None                       # fallback steppers, built on the first failed step
    u_last = None                                    # the input applied on the last step
    if start_speed is None:              # (the predictive driver: its 2 m look-ahead model is too coarse for the
        start_speed = 5.0 if (not closed and (not torque or driver == "predictive")) else 0.0   # 1 m/s launch)
    k0 = int(np.argmax(X[i_u] >= start_speed)) if np.any(X[i_u] >= start_speed) else 0
    x = X[:, k0].copy()
    s = float(S[k0])
    from .ocp import road_at
    on_road = hasattr(model, "f_time_road")          # the track's grade / banking / grip, as in the optimizer
    road = lambda s_: road_at(track, np.array([s_]))[:, 0] if on_road else np.array([0.0, 0.0, 1.0])
    z = model.solve_algebraic(x, U[:, min(k0, U.shape[1] - 1)], float(np.interp(s, track.s, track.kappa, period=per)),
                              **({"road": road(s)} if on_road else {}))
    t = float(np.interp(s, np.r_[0.0, res.df["s"].to_numpy()], np.r_[0.0, res.df["t"].to_numpy()])) if k0 else 0.0
    t_max = t_max or 2.0 * res.time + 5.0
    rows = []
    done = False
    err = ""
    oname = model.outputs.name_out()
    slip_ref = None
    if feedback and torque and "slip_ratio_rl" in res.df:
        slip_ref = np.c_[[res.df[f"slip_ratio_{c}"].to_numpy() for c in ("fl", "fr", "rl", "rr")]]
        s_df = res.df["s"].to_numpy()
    while t < t_max:
        k = min(int(s / h), U.shape[1] - 1)
        u = U[:, k].copy()
        n_ref = float(np.interp(s, S, X[i_n]))
        xi_ref = float(np.interp(s, S, X[i_xi]))
        u_ref = float(np.interp(s, S, X[i_u]))
        if mpc is not None:                               # predictive driver: re-plan every dt_ctrl, hold between
            if t >= t_next - 1e-9:
                u_hold = mpc(x, s, u if u_hold is None else u_hold)
                t_next = t + dt_ctrl
            u = u_hold.copy()
            if "T_drive_max" in oname:
                outs = model.outputs(x, u, z, 0.0)
                u[i_dr] = float(np.clip(u[i_dr], float(outs[oname.index("T_drive_min")]),
                                        float(outs[oname.index("T_drive_max")])))
        elif feedback:
            u[i_d] += -k_n * (x[i_n] - n_ref) - k_xi * (x[i_xi] - xi_ref)
            dv = u_ref - x[i_u]
            if dv > 0:
                u[i_dr] += k_v * dv
            else:
                u[i_br] = max(u[i_br] - 2 * k_v * dv, 0.0)
            if slip_ref is not None:                       # slip control toward the optimal slip
                outs = model.outputs(x, u, z, 0.0)
                kap_now = np.asarray(outs[oname.index("slip_ratio")]).ravel()
                kref = np.array([np.interp(s, s_df, slip_ref[c]) for c in range(4)])
                if u[i_dr] > 0:
                    u[i_dr] += k_slip * float(np.mean(kref[2:] - kap_now[2:]))
                if u[i_br] > 0:
                    u[i_br] = max(u[i_br] + k_slip * float(np.mean(kap_now - kref)), 0.0)
            if "T_drive_max" in oname:                       # never ask more than the powertrain has
                outs = model.outputs(x, u, z, 0.0)
                u[i_dr] = float(np.clip(u[i_dr], float(outs[oname.index("T_drive_min")]),
                                        float(outs[oname.index("T_drive_max")])))
        kap = float(np.interp(s, track.s, track.kappa, period=per))
        try:
            r = step(x0=np.r_[x, s], z0=z, p=np.r_[u, kap, road(s)])
        except RuntimeError as e:
            # an input change the integrator's own initialization cannot follow (IDACalcIC): re-solve the
            # algebraic states for the new input with the model's Newton solve, then retry once
            try:
                z = np.asarray(model.solve_algebraic(x, u, kap, **({"road": road(s)} if on_road else {}))).ravel()
                try:
                    r = step(x0=np.r_[x, s], z0=z, p=np.r_[u, kap, road(s)])
                except RuntimeError:
                    # z is now consistent, so skip IDAS's own initialization, which can fail where the step
                    # itself does not (the halfshafts' wheel speeds after a pedal change)
                    noic = noic or _path_stepper(model, dt, calc_ic=False)
                    r = noic(x0=np.r_[x, s], z0=z, p=np.r_[u, kap, road(s)])
            except Exception:
                # a stiffness spike inside the step (IDASolve error-test failures, e.g. the halfshafts' smoothed
                # differential lock): the same step in ten pieces, each one re-initialized, the input ramped
                # from the last one across them (a pedal step over 5 ms rather than at once)
                ua = u if u_last is None else u_last
                try:
                    fine = fine or _path_stepper(model, dt / 10)
                    xa_, za_ = np.r_[x, s], z
                    for j in range(10):
                        uj = ua + (j + 1) / 10 * (u - ua)
                        rr = fine(x0=xa_, z0=za_, p=np.r_[uj, kap, road(float(xa_[-1]))])
                        xa_, za_ = np.asarray(rr["xf"]).ravel(), np.asarray(rr["zf"]).ravel()
                    r = {"xf": xa_, "zf": za_}
                except Exception:
                    try:                                 # last resort: the ten pieces at looser tolerances
                        loose = loose or _path_stepper(model, dt / 10, tol=1e-4)
                        xa_, za_ = np.r_[x, s], z
                        for j in range(10):
                            uj = ua + (j + 1) / 10 * (u - ua)
                            rr = loose(x0=xa_, z0=za_, p=np.r_[uj, kap, road(float(xa_[-1]))])
                            xa_, za_ = np.asarray(rr["xf"]).ravel(), np.asarray(rr["zf"]).ravel()
                        r = {"xf": xa_, "zf": za_}
                    except Exception:
                        err = f"integration failed at t = {t:.3f} s, s = {s:.1f} m: {str(e).splitlines()[-1]}"
                        break
        xa = np.asarray(r["xf"]).ravel()
        z = np.asarray(r["zf"]).ravel()
        u_last = u.copy()
        s_new = float(xa[-1])
        if s_new >= L:                                       # crossed the line inside this step
            t += dt * (L - s) / max(s_new - s, 1e-9)
            x = xa[:-1]
            done = True
            rows.append({"t": t, "s": L, **{nm: x[j] for j, nm in enumerate(xn)}, "n_ref": n_ref, "u_ref": u_ref})
            break
        x, s = xa[:-1], s_new
        t += dt
        rows.append({"t": t, "s": s, **{nm: x[j] for j, nm in enumerate(xn)},
                     **{nm: u[j] for j, nm in enumerate(names)}, "n_ref": n_ref, "u_ref": u_ref})
        if abs(x[i_n]) > 10.0 or x[i_u] < 0.5:
            err = f"left the track or stopped at t = {t:.3f} s, s = {s:.1f} m"
            break
    df = pd.DataFrame(rows)
    en = float(np.max(np.abs(df["n"] - df["n_ref"]))) if len(df) else np.nan
    ev = float(np.max(np.abs(df["u"] - df["u_ref"]) / np.maximum(df["u_ref"], 1.0))) if len(df) else np.nan
    return ReplayResult(t if done else np.nan, res.time, df, en, ev, done, err)


# =========================================================================== independent transient model
def lap_from_ocp(veh, track, res):
    """The OCP speed profile as a quasi-steady ``LapResult`` (speed, ax, ay, t, and the quasi-static
    vehicle state along it), e.g. as the speed reference of ``multibody.Chassis``."""
    from .lapsim import LapResult
    S, X = res.s_mesh, res.x_mesh
    xn = list(res.df.columns)
    u = X[2]
    v = np.hypot(X[2], X[3])
    s = np.asarray(track.s, float)
    v_s = np.interp(s, S, v)
    ax = np.r_[np.diff(v_s ** 2) / (2 * np.diff(s)), 0.0]
    ay = v_s ** 2 * np.asarray(track.kappa, float)
    t = np.r_[0.0, np.cumsum(np.diff(s) / np.maximum(0.5 * (v_s[1:] + v_s[:-1]), 0.1))]
    st = veh.state(v_s, ax, ay)
    return LapResult(track, s, v_s, ax, ay, t, float(t[-1]), st, 0.0)


def chassis_check(veh, track, res, driver_level=1.0, dynamic_tires=False):
    """Drive the OCP speed profile on the center line with ``multibody.Chassis``. Use an OCP solved on
    the center line (small ``half_width``) so the path is the same. Returns the TransientResult."""
    from .multibody import Chassis
    lap = lap_from_ocp(veh, track, res)
    v0 = float(lap.v[0]) * driver_level if not track.closed else None
    return Chassis(veh, driver_level=driver_level, dynamic_tires=dynamic_tires).run(track, lap, v0=v0)


# =========================================================================== logs
def log_accel_time(df, length=75.0, v_launch=1.0, v_run=15.0, v_stop=0.15):
    """75 m times of the acceleration runs in a log. A run is a stretch where the speed passes
    ``v_run``; it starts at the launch: the last stationary sample (speed <= ``v_stop``) in the
    2 s before the car passed ``v_launch`` (after rolling up to the line) and ends ``length`` meters of the log's distance
    channel ``s`` later. Speed channel ``v_s``. Returns a list, one time per run."""
    t, v, s = df["t"].to_numpy(), df["v_s"].to_numpy(), df["s"].to_numpy()
    out = []
    i = 0
    n = len(t)
    while i < n:
        fast = np.flatnonzero(v[i:] > v_run)
        if not fast.size:
            break
        j = i + fast[0]
        slow = np.flatnonzero(v[i:j] < v_launch)
        if slow.size:
            k = i + slow[-1]
            w0 = max(i, int(np.searchsorted(t, t[k] - 2.0)))
            still = np.flatnonzero(v[w0:k + 1] <= v_stop)
            # the launch: the last stationary sample (sensor noise ~0.05 m/s) before the run,
            # else the latest speed minimum (rolling start)
            k = w0 + int(still[-1]) if still.size else k - int(np.argmin(v[w0:k + 1][::-1]))
            e = np.searchsorted(s, s[k] + length)
            if e < n:
                out.append(float(t[e] - t[k]))
        nxt = np.flatnonzero(v[j:] < v_launch)
        if not nxt.size:
            break
        i = j + nxt[0]
    return out


def log_run_times(df, v_move=3.0, min_len_s=20.0):
    """(start, end, duration) of each moving run in a log."""
    from fsae_pt.identify import find_runs
    return [(a, b, b - a) for a, b in find_runs(df, v_move, min_len_s)]


def speed_trace_error(res_s, res_v, log_s, log_v):
    """RMS and mean speed difference [m/s] of a simulated trace against a logged one on distance."""
    vv = np.interp(log_s, res_s, res_v)
    ok = (log_s >= res_s[0]) & (log_s <= res_s[-1])
    d = vv[ok] - log_v[ok]
    return {"rms": float(np.sqrt(np.mean(d ** 2))), "mean": float(np.mean(d))}
