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


LQR_WEIGHTS = {"n": 10.0, "xi": 10.0, "v": 5.0, "r": 5.0, "u": 1.0, "omega": 1.0}


LQR_FELT = ("n", "xi", "u", "v", "r", "omega")    # what a driver feels: line, heading, speed, slide, wheel spin


def lqr_gains(model, track, res, weights=None, rest=0.01, rho=1.0, ds_sub=0.1, felt=LQR_FELT):
    """Time-varying LQR gains along an optimal lap: for each mesh interval k, K[k] (nu x nx) such that
    u = u_opt - K[k] (x - x_opt) holds the car on the optimum. The dynamics dx/ds = f(x, u, z), g(x, u, z) = 0
    are linearized at each mesh point with the algebraic states eliminated (A = f_x - f_z g_z^-1 g_x, likewise
    B), discretized exactly over the interval (zero-order hold) in the optimizer's scaled units, and the
    finite-horizon Riccati recursion runs backward from the finish. ``weights``: state weight per name (or name
    prefix, e.g. "omega" for all four wheels; default ``LQR_WEIGHTS``), ``rest`` for every other state;
    ``rho``: input weight (scaled units; a number, or {input name: weight}); ``felt``: the states the
    feedback uses (names or prefixes; None: all) - the gains on the stiff internal states (suspension, tire
    relaxation, halfshaft twist) are dropped, as a driver does not react to them; ``ds_sub`` [m]: the recursion's step - the replay applies the gain
    continuously, so it is designed nearly continuous (each mesh interval's model held over its sub-steps)."""
    from scipy.linalg import expm
    from .ocp import _scale, road_at
    xn, un = list(model.x_names), list(model.u_names)
    nx, nu, nz = model.nx, model.nu, model.nz
    sx, su = _scale(xn), _scale(un)
    w = {**LQR_WEIGHTS, **(weights or {})}
    q = np.array([w.get(nm, w.get(nm.split("_")[0], rest)) for nm in xn])
    on_road = hasattr(model, "f_space_road")
    x, u, z = ca.SX.sym("x", nx), ca.SX.sym("u", nu), ca.SX.sym("z", nz)
    kap, rd = ca.SX.sym("kappa"), ca.SX.sym("road", 3)
    out = model.f_space_road(x, u, z, kap, rd) if on_road else model.f_space(x, u, z, kap)
    f, g = out[0], out[2]
    lin = ca.Function("lin", [x, u, z, kap, rd], [ca.jacobian(f, x), ca.jacobian(f, u), ca.jacobian(f, z),
                                                  ca.jacobian(g, x), ca.jacobian(g, u), ca.jacobian(g, z)])
    S, X, U = res.s_mesh, res.x_mesh, res.u_mesh
    N = U.shape[1]
    per = float(S[-1]) if getattr(res, "closed", track.closed) else None
    Dx, Du = np.diag(sx), np.diag(su)
    Ad, Bd = [], []
    for k in range(N):
        sk = float(S[k])
        kk = float(np.interp(sk, track.s, track.kappa, period=per))
        road = road_at(track, np.array([sk]))[:, 0] if on_road else np.array([0.0, 0.0, 1.0])
        zk = model.solve_algebraic(X[:, k], U[:, k], kk, **({"road": road} if on_road else {}))
        fx, fu, fz, gx, gu, gz = (np.asarray(m) for m in lin(X[:, k], U[:, k], zk, kk, road))
        A = fx - fz @ np.linalg.solve(gz, gx)
        B = fu - fz @ np.linalg.solve(gz, gu)
        As, Bs = np.linalg.solve(Dx, A @ Dx), np.linalg.solve(Dx, B @ Du)
        M = np.zeros((nx + nu, nx + nu))
        M[:nx, :nx], M[:nx, nx:] = As, Bs
        E = expm(M * min(ds_sub, float(S[k + 1] - sk)))
        if np.all(np.isfinite(E)) and np.max(np.abs(np.linalg.eigvals(E[:nx, :nx]))) < 1e3:
            Ad.append(E[:nx, :nx])
            Bd.append(E[:nx, nx:])
        else:
            # a stiff internal mode linearized where it is locally violently unstable (halfshafts: the
            # Drexler's smoothed lock in the 2026 slalom, growth ~1e38 over 2 m) - nothing a driver controls,
            # and it would blow the Riccati recursion up: the neighbouring interval's model stands in
            Ad.append(None)
            Bd.append(None)
    good = [k for k in range(N) if Ad[k] is not None]
    if not good:
        raise RuntimeError("lqr_gains: no interval with a usable linearization")
    for k in range(N):
        if Ad[k] is None:
            j = min(good, key=lambda g_: abs(g_ - k))
            Ad[k], Bd[k] = Ad[j], Bd[j]
    Q = np.diag(q)
    R = np.diag([rho.get(nm, 1.0) for nm in un]) if isinstance(rho, dict) else rho * np.eye(nu)
    keep = np.array([felt is None or nm in felt or nm.split("_")[0] in felt for nm in xn], float)
    P = Q.copy()
    K = [None] * N
    for k in range(N - 1, -1, -1):
        A, B = Ad[k], Bd[k]
        hk = float(S[k + 1] - S[k])
        ns = max(1, int(round(hk / min(ds_sub, hk))))
        for _ in range(ns):                              # costs per sub-step scaled to keep them per metre
            Ks = np.linalg.solve(R * (hk / ns) + B.T @ P @ B, B.T @ P @ A)
            P = Q * (hk / ns) + A.T @ P @ (A - B @ Ks)
            P = 0.5 * (P + P.T)
        K[k] = (Du @ Ks @ np.linalg.inv(Dx)) * keep      # physical units: du = -K dx
    return K


def replay(model, track, res, dt=0.01, feedback=True, k_n=0.2, k_xi=1.0, k_v=None, t_max=None, k_slip=3000.0,
           start_speed=None, k_r=0.0, driver="predictive", lqr=None, steer_max_deg=25.0, dt_ctrl=0.05,
           predictive=None, start_s=None, stop_s=None):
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

    ``driver="lqr"``: instead, every input gets the time-varying LQR feedback along the optimal lap
    (``lqr_gains``; ``lqr``: its keyword arguments): u = u_opt(s) - K(s) (x - x_opt(s)) on the full state,
    the way a driver holds a car at the limit by the slide, not only by the line. The simple driver's
    single-channel corrections cannot hold a lap that runs the rear tires on their peak through a fast
    weave (2026 autocross, mbd: the rear slip angle overshoots the peak and the car spins at ~300 m).

    ``start_speed`` [m/s]: begin at the first mesh point at or above this speed (credited with the
    optimal time to reach it). Default: 5 m/s on an open track for the lumped-axle model, whose
    fixed-relaxation slip states are too stiff to integrate from a 1 m/s launch; 0 otherwise.

    ``start_s`` / ``stop_s`` [m]: replay only that stretch, from the optimal state at ``start_s`` (to study one
    corner in minutes; the result is not a lap: ``completed`` is False)."""
    names = list(model.u_names)
    i_d = names.index("delta")
    torque = "T_drive" in names
    i_dr = names.index("T_drive" if torque else "F_drive")
    i_br = names.index("T_brake" if torque else "F_brake")
    k_v = k_v if k_v is not None else (150.0 if torque else 600.0)
    xn = list(model.x_names)
    i_n, i_xi, i_u = xn.index("n"), xn.index("xi"), xn.index("u")
    i_r = xn.index("r") if "r" in xn else None
    K = lqr_gains(model, track, res, **(lqr or {})) if driver in ("lqr", "lqr_steer") else None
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
    if start_s is not None:              # diagnosis: one stretch of the lap, started on the optimal state at start_s
        k0 = int(np.argmax(S >= start_s))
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
        elif K is not None and driver == "lqr_steer":     # LQR on the steering, the simple driver's pedals
            x_ref = np.array([np.interp(s, S, X[j]) for j in range(X.shape[0])])
            u[i_d] -= float(K[k][i_d] @ (x - x_ref))
            u[i_d] = float(np.clip(u[i_d], -np.radians(steer_max_deg), np.radians(steer_max_deg)))
        if K is not None and driver == "lqr":
            x_ref = np.array([np.interp(s, S, X[j]) for j in range(X.shape[0])])
            u -= K[k] @ (x - x_ref)
            u[i_br] = max(u[i_br], 0.0)
            u[i_d] = float(np.clip(u[i_d], -np.radians(steer_max_deg), np.radians(steer_max_deg)))
            if "T_drive_max" in oname:
                outs = model.outputs(x, u, z, 0.0)
                u[i_dr] = float(np.clip(u[i_dr], float(outs[oname.index("T_drive_min")]),
                                        float(outs[oname.index("T_drive_max")])))
        elif feedback and mpc is None:
            if K is None:
                u[i_d] += -k_n * (x[i_n] - n_ref) - k_xi * (x[i_xi] - xi_ref)
                if k_r and i_r is not None:
                    u[i_d] -= k_r * (x[i_r] - float(np.interp(s, S, X[i_r])))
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
        if stop_s is not None and s >= stop_s:
            err = f"stopped at stop_s = {stop_s:g} m (a stretch, not a lap)"
            break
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
    # speed by channel name: the state order differs between the models (the multibody car's third and
    # fourth states are heave and roll, not the two speeds)
    df = getattr(res, "df", None)
    if df is not None and {"s", "u", "v"} <= set(df.columns):
        S, v = df["s"].to_numpy(float), np.hypot(df["u"].to_numpy(float), df["v"].to_numpy(float))
    else:
        S, X = res.s_mesh, res.x_mesh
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
def log_accel_runs(df, length=75.0, v_launch=1.0, v_run=15.0, v_stop=0.15):
    """(launch index, finish index) of the acceleration runs in a log. A run is a stretch where the speed passes
    ``v_run``; it starts at the launch: the last stationary sample (speed <= ``v_stop``) in the
    2 s before the car passed ``v_launch`` (after rolling up to the line) and ends ``length`` meters of the log's distance
    channel ``s`` later. Speed channel ``v_s``."""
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
                out.append((int(k), int(e)))
        nxt = np.flatnonzero(v[j:] < v_launch)
        if not nxt.size:
            break
        i = j + nxt[0]
    return out


def log_accel_time(df, length=75.0, **kw):
    """75 m times of the acceleration runs in a log (``log_accel_runs``): a list, one time per run."""
    t = df["t"].to_numpy()
    return [float(t[e] - t[k]) for k, e in log_accel_runs(df, length, **kw)]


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
