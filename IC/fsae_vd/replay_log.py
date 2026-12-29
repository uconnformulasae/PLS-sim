"""Roadmap V01: replay a logged run through the corner model and measure how closely the model follows the car.

The model drives the logged run's own GPS line with the logged pedals; what it does is compared with what the car
did, on a common distance grid:

    run = load_run("data/logs/2026_MIS_AutoX_Jack_2540.xrk", 104.0, 160.0, cfg, ptc)
    model = CornerChassisModel(for_model(PTVehicle(cfg, ptc), "corner"), driveline="halfshafts")
    res = replay(model, run, mode="pedals")
    res.metrics                         # rms error / correlation of speed, ax, ay, yaw / roll / pitch rate, run time

Driver (the car has no steering sensor yet, roadmap D14 - so the steering is the model's, not the driver's):
    steering   preview path follower on the model's own path coordinates (lateral offset n, heading error xi)
               with yaw-rate damping (what a driver does on a car that starts to rotate):
               delta = L * kappa(s + v T_preview) - k_n n - k_xi xi + k_r (kappa(s) v - r),
               rate- and angle-limited as the optimizer
    pedals     mode "pedals": throttle open loop. Engine torque = T_min + f (T_max - T_min) at the model's axle
               speed, f = manifold pressure scaled between closed throttle and wide open (torque follows MAP
               closely on an IC engine; tps is the fallback), also while braking (blips, trail throttle).
               Brakes: the logged line pressure x torque_per_bar (rear pressure from brakes.rear_pressure_ratio,
               the CT-17 rear sensor is faulty) as feed-forward, plus a correction toward the logged speed
               (gain ``k_brake``): a driver brakes to a corner speed, not to a pressure at a distance, and open
               loop a small speed deficit at the brake point becomes a stop at the apex. The correction's share
               of the brake torque is reported (``brake_correction_pct``): large means the model's braking or its
               speed into the zone differs from the car's. Speed is an output of the throttle: the test of grip,
               power, drag and traction.
               mode "speed": the model tracks the logged speed (feed-forward of the logged acceleration + P);
               the torques it needed are compared with the pedals instead. Isolates the chassis response
               (ay, yaw, roll, pitch) from longitudinal drift.
    lock / spin the driver eases off the brake when a wheel locks (slip ratio below -KAPPA_LOCK) and off the
               throttle when a rear wheel spins (above KAPPA_SPIN), and comes back on at a pedal rate - what
               a driver does on the limit (the car has no ABS or traction control). How often this happens is
               reported (``brake_modulated_pct``, ``drive_modulated_pct``): where the model locks or spins
               a wheel that the real car did not, its brake balance or longitudinal grip is off.

Resets: where the model cannot do what the car did (it leaves the line by more than ``N_RESET`` m, spins past
``BETA_RESET`` deg of body slip, or the integrator fails), the spot and the reason are recorded and the model is
restarted on the line at the logged speed ``S_SKIP`` m further on, so every run reaches the end. The reset list is
the result: each one is a place where the model's grip, balance or power differs from the car's. Speeds and times
after a reset restart from the log, so compare ``time_err_pct`` only on runs without resets.

What it can test today: speed / time (pedals), lateral and longitudinal acceleration, yaw, roll and pitch rate
response along the run. What it cannot: steering gain or understeer (no steering sensor), the diff and halfshafts
(the 2026 wheel-speed channels read zero), rear brake balance (faulty rear sensor).
"""
from __future__ import annotations

import dataclasses as dc
import math

import casadi as ca
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

from .chassis_corner_sym import I_OM
from .driver_guess import pedal_data, pedal_force, pedals
from .units import G0

GPS_SIGMA = 1.0         # m: smoothing of the GPS line (10 Hz GPS noise)
DS = 0.5                # m: track resolution
V_START = 3.0           # m/s: the run starts once the car moves
KAPPA_LOCK = 0.10       # slip ratio past which the driver feels a wheel locking and eases the brake
KAPPA_SPIN = 0.15       # rear slip ratio past which the driver eases the throttle
PEDAL_OFF = 10.0        # 1/s: how fast the driver eases off (scale 1 -> 0 in 0.1 s)
PEDAL_ON = 4.0          # 1/s: how fast the driver gets back on
N_RESET = 2.5           # m: off the line by more than this -> reset (the cones are ~1.5 m either side)
BETA_RESET = 20.0       # deg: body slip past this -> the model has spun, reset
S_SKIP = 2.0            # m: a reset restarts this far past the spot
MAX_RESETS = 25


@dc.dataclass
class LoggedRun:
    name: str
    df: pd.DataFrame            # t, s, v, ax, ay [m/s^2], yaw_rate, roll_rate, pitch_rate [rad/s], throttle [0-1],
                                # p_front, p_rear [bar] on the log's own time base, s along ``track``
    track: object               # fsae_vd.track.Track of the run's own GPS line
    notes: list


@dc.dataclass
class ReplayResult:
    run: str
    mode: str
    df: pd.DataFrame            # common distance grid: s, *_log, *_model
    metrics: dict
    completed: bool
    notes: list
    error: str = ""
    events: pd.DataFrame = dc.field(default_factory=pd.DataFrame)   # resets: where the model could not follow


# =========================================================================== log
def load_run(path, t0, t1, cfg, ptc=None, fs=50.0) -> LoggedRun:
    """One run of an AiM log between logger times t0..t1 [s] (fsae_pt.identify.read_ecu: IMU on the car's axes)."""
    from fsae_pt.identify import read_ecu
    from .track import from_xy
    d = read_ecu(path, fs)
    notes = [f"IMU: {d.attrs.get('imu_orientation', 'n/a')}"]
    d = d[(d["t"] >= t0) & (d["t"] <= t1)].reset_index(drop=True)
    mov = np.flatnonzero(d["v_s"].to_numpy() > V_START)
    if mov.size == 0:
        raise ValueError(f"{path}: the car does not move between {t0} and {t1} s")
    d = d.iloc[mov[0]:mov[-1] + 1].reset_index(drop=True)
    lat, lon = d["lat"].to_numpy(), d["lon"].to_numpy()
    lat0, lon0 = np.nanmedian(lat), np.nanmedian(lon)
    x = np.radians(lon - lon0) * 6378137.0 * np.cos(np.radians(lat0))
    y = np.radians(lat - lat0) * 6378137.0
    # GPS (10 Hz, held between fixes on the 50 Hz base): keep moves, resample, smooth, build the line
    keep = np.r_[True, np.hypot(np.diff(x), np.diff(y)) > 1e-3]
    xs, ys = x[keep], y[keep]
    sg = np.r_[0.0, np.cumsum(np.hypot(np.diff(xs), np.diff(ys)))]
    u = np.arange(0.0, sg[-1], DS)
    cx = gaussian_filter1d(np.interp(u, sg, xs), GPS_SIGMA / DS, mode="nearest")
    cy = gaussian_filter1d(np.interp(u, sg, ys), GPS_SIGMA / DS, mode="nearest")
    tr = from_xy(cx, cy, DS, 0.02, name=f"{getattr(path, 'stem', str(path))} {t0:.0f}-{t1:.0f} s", closed=False)
    # distance of each log sample along the line: the logged speed integrated, scaled to the line's length
    s = d["s"].to_numpy() - d["s"].iloc[0]
    s = s * (tr.length / max(s[-1], 1.0))
    notes.append(f"line {tr.length:.0f} m from GPS (smoothed {GPS_SIGMA} m); integrated speed scaled by "
                 f"{tr.length / max(d['s'].iloc[-1] - d['s'].iloc[0], 1.0):.3f} to match it")
    # pedals
    if "map_bar" in d and d["map_bar"].notna().mean() > 0.9:
        mp = d["map_bar"].to_numpy()
        closed = np.nanpercentile(mp[d["tps"].to_numpy() < 12], 5) if (d["tps"] < 12).any() else np.nanmin(mp)
        wot = np.nanpercentile(mp[d["tps"].to_numpy() > 95], 50) if (d["tps"] > 95).any() else np.nanmax(mp)
        thr = np.clip((mp - closed) / max(wot - closed, 1e-3), 0.0, 1.0)
        notes.append(f"engine load from manifold pressure: closed {closed:.2f} bar, wide open {wot:.2f} bar")
    else:
        thr = np.clip(d["tps"].to_numpy() / 100.0, 0.0, 1.0)
        notes.append("engine load from throttle position (no MAP)")
    pf = np.clip(d["brake_f"].to_numpy(), 0.0, None) if "brake_f" in d else np.zeros(len(d))
    br = cfg.brakes
    ratio = float(br.rear_pressure_ratio or 1.0)
    offset = float(br.rear_pressure_offset or 0.0) / 1e5                 # config in Pa
    pr = np.where(pf > 0.5, ratio * pf + offset, 0.0)
    notes.append(f"rear line pressure = {ratio:.3f} x front + {offset:.2f} bar (rear sensor not used)")
    if ptc is not None and "gear_raw" in d:              # the driver's gear and the engine speed (logged gear option)
        from fsae_pt.identify import real_gear
        gear_log = real_gear(d, ptc).astype(float)
    else:
        gear_log = np.full(len(d), np.nan)
    out = pd.DataFrame({"t": d["t"].to_numpy() - d["t"].iloc[0], "s": s, "v": d["v_s"].to_numpy(),
                        "rpm": d["rpm"].to_numpy() if "rpm" in d else np.nan, "gear": gear_log,
                        "ax": d["ax_imu"].to_numpy() * G0 if "ax_imu" in d else np.nan,
                        "ay": d["ay_imu"].to_numpy() * G0 if "ay_imu" in d else np.nan,
                        "yaw_rate": d.get("yaw_rate", np.nan), "roll_rate": d.get("roll_rate", np.nan),
                        "pitch_rate": d.get("pitch_rate", np.nan), "throttle": thr, "p_front": pf, "p_rear": pr})
    return LoggedRun(tr.name, out, tr, notes)


# =========================================================================== replay
def _stepper(model, dt):
    x = ca.SX.sym("x", model.nx)
    z = ca.SX.sym("z", model.nz)
    p = ca.SX.sym("p", model.nu + 1)                        # inputs + path curvature
    xd, g = model.f_time(x, p[:model.nu], z, p[model.nu])
    return ca.integrator("replay_step", "idas", {"x": x, "z": z, "p": p, "ode": xd, "alg": g}, 0.0, dt,
                         {"abstol": 1e-6, "reltol": 1e-6, "max_num_steps": 20000})


def replay(model, run: LoggedRun, mode="pedals", dt=0.01, preview=0.35, k_n=0.08, k_xi=0.8, k_r=0.10,
           steer_rate=2.0, steer_max_deg=25.0, k_v=2.0, k_brake=1.0, t_max=None,
           resets=True, gear="model") -> ReplayResult:
    """Drive ``run`` with the corner model (see module docstring). Returns the comparison on a 1 m grid.

    ``gear``: "model" - the engine torque at the model's own best gear for its axle speed (the lap models'
    continuous best gear); "log" (pedals mode) - at the gear the driver had in (logged), the engine speed from
    the model's rear wheel speed in that gear: a driver a gear high gets the torque of the lower rpm, so the
    engine's torque at each rpm can be compared with the car's (``fit_track_torque_shape``). Build the model with
    ``saturate_drive=False`` for this: by default it clips the drive torque to its own best gear's, and a driver who
    holds a lower gear past the best shift point has more than that."""
    if mode not in ("pedals", "speed"):
        raise ValueError("mode is 'pedals' or 'speed'")
    if gear not in ("model", "log"):
        raise ValueError("gear is 'model' or 'log'")
    if gear == "log" and getattr(model, "saturate", False):
        raise ValueError('gear="log" needs a model built with saturate_drive=False (it clips to its best gear)')
    use_log_gear = (gear == "log" and mode == "pedals" and "gear" in run.df and run.df["gear"].notna().any()
                    and hasattr(model.veh, "dt") and hasattr(model.veh, "engine"))
    veh = model.veh
    L = veh.L
    tr = run.track
    log = run.df
    s_log = log["s"].to_numpy()
    kap = lambda s: float(np.interp(s, tr.s, tr.kappa))
    lg = lambda col, s: float(np.interp(s, s_log, log[col].to_numpy()))
    tpb = veh.cfg.brakes
    kf = float(tpb.torque_per_bar_front or 0.0) * 1e5           # config in N m/Pa; the log in bar
    kr = float(tpb.torque_per_bar_rear or 0.0) * 1e5
    a_log = np.gradient(log["v"].to_numpy(), log["t"].to_numpy())
    R = model.S.R0
    step, car = _stepper(model, dt), pedal_data(model)
    x = model.static_state(float(log["v"].iloc[0]), kap(0.0))
    u = np.zeros(model.nu)
    z = model.solve_algebraic(x, u, kap(0.0))
    ch = model.channels(x, u, z, kap(0.0))
    s, t, delta = 0.0, 0.0, L * kap(0.0)
    rows, err, notes, events = [], "", [], []
    t_end = t_max or 2.0 * float(log["t"].iloc[-1]) + 10.0
    i_n, i_xi = list(model.x_names).index("n"), list(model.x_names).index("xi")
    b_scale, d_scale = 1.0, 1.0                                 # driver's brake / throttle modulation
    dw_r = 0.0                                                  # rear axle spin-up [rad/s^2], smoothed over ~5 steps
    bc_num, bc_den = 0.0, 0.0                                   # brake correction vs the logged brake torque
    while s < tr.length - 1.0 and t < t_end:
        v = max(float(x[2]), 0.5)
        # steering: preview feed-forward + path feedback, rate and angle limited
        d_cmd = (L * kap(min(s + v * preview, tr.length)) - k_n * x[i_n] - k_xi * x[i_xi]
                 + k_r * (kap(s) * v - x[4]))
        d_cmd = float(np.clip(d_cmd, -math.radians(steer_max_deg), math.radians(steer_max_deg)))
        delta += float(np.clip(d_cmd - delta, -steer_rate * dt, steer_rate * dt))
        T_hi, T_lo = float(ch["T_drive_max"][0]), float(ch["T_drive_min"][0])
        rpm_m, g_now = np.nan, np.nan
        if use_log_gear:
            g_now = int(np.clip(round(lg("gear", s)), 1, veh.dt.n_gears))
            w_r = 0.5 * (float(x[I_OM + 2]) + float(x[I_OM + 3]))
            rpm_m = float(np.clip(veh.dt.rpm(np.array([w_r * R]), np.array([g_now]))[0],
                                  veh.ptc.engine.idle_rpm, veh.ptc.engine.rev_limit))
            T_hi = max(float(veh.dt.transmit(veh.dt.crank_torque_wot(np.array([rpm_m])), np.array([rpm_m]),
                                             np.array([g_now]))[0][0]), T_lo)      # net of the alternator
        if mode == "pedals":
            thr, pf, pr = lg("throttle", s), lg("p_front", s), lg("p_rear", s)
            T_b = T_b_log = 2.0 * (kf * pf + kr * pr)
            if pf >= 1.0:                                          # braking zone: brake toward the logged speed
                T_b = max(T_b_log + k_brake * veh.m * R * (float(x[2]) - lg("v", s)), 0.0)
                bc_num += abs(T_b - T_b_log)
                bc_den += T_b_log
            T_d = T_lo + thr * (T_hi - T_lo)
        else:
            a_cmd = float(np.interp(s, s_log, a_log)) + k_v * (lg("v", s) - float(x[2]))
            F = pedal_force(car, a_cmd, float(ch["drag"][0]), v, float(x[3]), float(x[4]), delta)
            T_d, T_b = pedals(F * R, T_lo, T_hi)
        sr = np.asarray(ch["slip_ratio"]).ravel()
        b_scale = (max(b_scale - PEDAL_OFF * dt, 0.0) if sr.min() < -KAPPA_LOCK and T_b > 0 else
                   min(b_scale + PEDAL_ON * dt, 1.0))
        d_scale = (max(d_scale - PEDAL_OFF * dt, 0.0) if sr[2:].max() > KAPPA_SPIN and T_d > 0 else
                   min(d_scale + PEDAL_ON * dt, 1.0))
        T_b *= b_scale
        if T_d > 0:
            T_d = max(T_d * d_scale, T_lo)
        T_eng = T_d
        if use_log_gear:                     # the model spins up its best gear's crank: correct to the logged gear's
            p_g = veh.dt.rotating_inertia_at_wheel(int(g_now))
            I_g = float(p_g["gearbox_output"] + p_g["clutch"] + p_g["crank"])
            I_m = float(np.asarray(model.pt.I_driveline(w_r)).ravel()[0])
            T_d = T_d - (I_g - I_m) * dw_r
        u = np.array([delta, T_d, T_b])
        kc = kap(s)
        reason = ""
        try:
            r = step(x0=x, z0=z, p=np.r_[u, kc])
            xn, zn = np.asarray(r["xf"]).ravel(), np.asarray(r["zf"]).ravel()
            beta = math.degrees(math.atan2(xn[3], max(abs(xn[2]), 0.1)))
            if abs(xn[i_n]) > N_RESET:
                reason = f"left the line ({xn[i_n]:+.1f} m)"
            elif abs(beta) > BETA_RESET:
                reason = f"spun (body slip {beta:+.0f} deg)"
            elif xn[2] < 1.0:
                reason = "stopped"
        except RuntimeError as e:
            reason = "integrator failed (" + str(e).splitlines()[-1].split("returned")[-1].strip()[:30] + ")"
        if reason:
            ev = {"s": round(s, 1), "t": round(t, 2), "reason": reason, "v_model": round(float(x[2]), 2),
                  "v_log": round(lg("v", s), 2), "ay_log_g": round(lg("ay", s) / G0, 2),
                  "throttle_log": round(lg("throttle", s), 2), "p_front_log": round(lg("p_front", s), 1),
                  "brake_modulated": b_scale < 0.99, "drive_modulated": d_scale < 0.99}
            events.append(ev)
            if not resets or len(events) > MAX_RESETS:
                err = f"{reason} at s = {s:.0f} m, t = {t:.2f} s" + (" (too many resets)" if resets else "")
                break
            s = min(s + S_SKIP, tr.length - 1.0)
            x = model.static_state(lg("v", s), kap(s))
            z = model.solve_algebraic(x, np.zeros(model.nu), kap(s))
            delta, b_scale, d_scale, dw_r = L * kap(s), 1.0, 1.0, 0.0
            ch = model.channels(x, np.zeros(model.nu), z, kap(s))
            continue
        dw_r += 0.2 * ((0.5 * (xn[I_OM + 2] + xn[I_OM + 3]) - 0.5 * (x[I_OM + 2] + x[I_OM + 3])) / dt - dw_r)
        x, z = xn, zn
        ch = model.channels(x, u, z, kc)
        s += float(ch["s_dot"][0]) * dt
        t += dt
        rows.append({"t": t, "s": s, "v": float(x[2]), "ax": float(ch["ax"][0]), "ay": float(ch["ay"][0]),
                     "yaw_rate": float(x[4]), "roll_rate": float(x[list(model.x_names).index("phid")]),
                     "pitch_rate": float(x[list(model.x_names).index("thetad")]), "n": float(x[i_n]),
                     "delta": delta, "T_drive": T_eng, "T_brake": T_b, "b_scale": b_scale, "d_scale": d_scale,
                     "T_hi": T_hi, "rpm_model": rpm_m, "gear_used": g_now,
                     "omega_rl": float(x[I_OM + 2]), "omega_rr": float(x[I_OM + 3])})
    m = pd.DataFrame(rows)
    completed = not err and len(m) and s >= tr.length - 1.5       # s: a reset in the last metres also ends the run
    if not completed and not err:
        err = f"ran out of time at s = {m['s'].iloc[-1] if len(m) else 0:.0f} m"
    grid = np.arange(0.0, (m["s"].iloc[-1] if len(m) else 0.0), 1.0)
    out = pd.DataFrame({"s": grid})
    for col in ("t", "v", "ax", "ay", "yaw_rate", "roll_rate", "pitch_rate"):
        out[f"{col}_log"] = np.interp(grid, s_log, log[col].to_numpy())
        out[f"{col}_model"] = np.interp(grid, m["s"], m[col]) if len(m) else np.nan
    for col in ("rpm", "gear"):
        out[f"{col}_log"] = np.interp(grid, s_log, log[col].to_numpy()) if col in log else np.nan
    for col in ("n", "delta", "T_drive", "T_brake", "b_scale", "d_scale", "T_hi", "rpm_model", "gear_used"):
        out[col] = np.interp(grid, m["s"], m[col]) if len(m) else np.nan
    out["throttle_log"] = np.interp(grid, s_log, log["throttle"].to_numpy())
    out["p_front_log"] = np.interp(grid, s_log, log["p_front"].to_numpy())
    met = metrics(out, completed, mode)
    met["resets"] = len(events)
    if mode == "pedals":
        met["brake_correction_pct"] = 100.0 * bc_num / max(bc_den, 1e-9)
    return ReplayResult(run.name, mode, out, met, bool(completed), run.notes + notes, err, pd.DataFrame(events))


def metrics(df, completed=True, mode="pedals") -> dict:
    """RMS error and correlation of each channel along the run, and the run time."""
    out = {"completed": bool(completed), "distance_m": float(df["s"].iloc[-1]) if len(df) else 0.0}
    for col, unit, scale in (("v", "m/s", 1.0), ("ax", "g", 1 / G0), ("ay", "g", 1 / G0),
                             ("yaw_rate", "deg/s", 180 / math.pi), ("roll_rate", "deg/s", 180 / math.pi),
                             ("pitch_rate", "deg/s", 180 / math.pi)):
        a, b = df[f"{col}_log"].to_numpy() * scale, df[f"{col}_model"].to_numpy() * scale
        ok = np.isfinite(a) & np.isfinite(b)
        if ok.sum() < 20:
            continue
        out[f"{col}_rms_{unit}"] = float(np.sqrt(np.mean((a[ok] - b[ok]) ** 2)))
        out[f"{col}_log_rms_{unit}"] = float(np.sqrt(np.mean(a[ok] ** 2)))
        out[f"{col}_corr"] = float(np.corrcoef(a[ok], b[ok])[0, 1]) if np.std(a[ok]) > 0 and np.std(b[ok]) > 0 else np.nan
    if completed and len(df):
        out["time_log_s"] = float(df["t_log"].iloc[-1])
        out["time_model_s"] = float(df["t_model"].iloc[-1])
        out["time_err_pct"] = 100.0 * (out["time_model_s"] / out["time_log_s"] - 1.0)
    out["max_path_offset_m"] = float(np.nanmax(np.abs(df["n"]))) if len(df) else np.nan
    for col, key in (("b_scale", "brake_modulated_pct"), ("d_scale", "drive_modulated_pct")):
        if col in df and len(df):
            out[key] = float(100.0 * np.mean(df[col] < 0.99))
    return out


# =========================================================================== grip envelope
def grip_envelope_check(run: LoggedRun, veh, tol_g=0.05, smooth_s=0.3, min_len_m=3.0, ggv=None):
    """Where did the logged car do more than the model's tires allow? Compares each logged (ax, ay) with the
    model's tire-limited g-g-V envelope (``veh.traction_ggv()``: the calibrated grip, aero and load transfer, no
    engine limit) at the logged speed:

        lat_excess_g   |ay| - ay_max(v)                                    (pure cornering grip)
        lon_excess_g   ax - ax_acc(v, ay) when driving, -ax - ax_brk(v, ay) when braking (combined grip)
        excess_g       the larger; > tol_g counts (IMU noise, the roll's gravity component, ~0.03 g)

    Returns (per-sample DataFrame on the run's distance, segments DataFrame: one row per stretch of at least
    ``min_len_m`` meters over the envelope, with where, how fast, how much and which way)."""
    d = run.df
    t = d["t"].to_numpy()
    fs = 1.0 / max(np.median(np.diff(t)), 1e-3)
    w = max(int(smooth_s * fs) | 1, 3)
    from scipy.signal import savgol_filter
    ax = savgol_filter(d["ax"].to_numpy(), w, 1)
    ay = savgol_filter(d["ay"].to_numpy(), w, 1)
    v = d["v"].to_numpy()
    g = ggv if ggv is not None else veh.traction_ggv(n_v=30, n_ay=21)
    aym = np.interp(np.clip(v, g.v[0], g.v[-1]), g.v, g.ay_max)
    ayc = np.minimum(np.abs(ay), aym * 0.999)
    acc = np.asarray(g._interp(g.ax_acc, v, ayc), float)
    brk = np.asarray(g._interp(g.ax_brk, v, ayc), float)
    lat = (np.abs(ay) - aym) / G0
    lon = np.where(ax >= 0, ax - acc, -ax - brk) / G0
    lon = np.where(np.abs(ay) > aym, np.nan, lon)                 # past the lateral limit the combined term is moot
    exc = np.fmax(lat, lon)
    out = pd.DataFrame({"s": d["s"], "t": t, "v": v, "ax_g": ax / G0, "ay_g": ay / G0, "ay_max_g": aym / G0,
                        "ax_cap_g": np.where(ax >= 0, acc, -brk) / G0, "lat_excess_g": lat, "lon_excess_g": lon,
                        "excess_g": exc})
    over = np.nan_to_num(exc, nan=-1.0) > tol_g
    segs = []
    edges = np.flatnonzero(np.diff(np.r_[0, over.astype(int), 0]))
    for a, b in zip(edges[::2], edges[1::2]):
        s0, s1 = float(out["s"].iloc[a]), float(out["s"].iloc[b - 1])
        if s1 - s0 < min_len_m:
            continue
        seg = out.iloc[a:b]
        k = int(np.nanargmax(seg["excess_g"].to_numpy()))
        pk = seg.iloc[k]
        lat_pk, lon_pk = pk["lat_excess_g"], pk["lon_excess_g"]
        kind = ("cornering" if not np.isfinite(lon_pk) or lat_pk >= lon_pk else
                ("cornering + drive" if pk["ax_g"] >= 0 else "cornering + braking") if abs(pk["ay_g"]) > 0.3 else
                ("drive" if pk["ax_g"] >= 0 else "braking"))
        segs.append({"s_from": s0, "s_to": s1, "length_m": s1 - s0, "v_mps": float(pk["v"]),
                     "ay_g": float(pk["ay_g"]), "ax_g": float(pk["ax_g"]), "ay_max_g": float(pk["ay_max_g"]),
                     "ax_cap_g": float(pk["ax_cap_g"]), "peak_excess_g": float(pk["excess_g"]), "kind": kind})
    return out, pd.DataFrame(segs)
