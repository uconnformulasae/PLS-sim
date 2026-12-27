"""Lap simulation with the powertrain stepped gear by gear.

Speed profile
    1. lateral speed limit and braking (backward) pass from the traction GGV
       (tires + differential + suspension: fsae_vd).
    2. forward pass with a powertrain state: current gear, shift timer, clutch.
       a = min( a_tire(v, ay),  (F_gear(v) - R(v)) / m_eq(gear) )
       Upshift at the shift rpm (optimal or configured): drive force is zero
       for upshift_time. Launch from rest with the clutch slipping at
       launch_rpm. Rev limiter in top gear. Downshifts happen in the braking
       zones (no time cost), to the gear that gives the best exit acceleration.
    3. every point is flagged with what limits it: braking, cornering,
       traction, power, shift or rev limit.
    Road (grade, banking, surface grip in the track): the tire envelope is scaled
    and gravity added as in ``fsae_vd.lapsim`` (``RoadEnvelope``); on the power
    branch gravity acts on the gear's equivalent mass. The powertrain channels use
    the tire accelerations (what the engine has to push against).

Powertrain outputs along the lap (``LapPT.pt``)
    gear, rpm, throttle, crank torque, MAP, air and fuel flow, BSFC, power
    lost in every driveline stage, chain tension, halfshaft torque and stress
    (left/right from the diff split), diff yaw moment, locking torque and
    plate slip power, electrical load / alternator / battery state, and the
    coolant and oil temperatures and fan state.

``LapPT.frame()`` returns the suspension channels of fsae_vd (loads, roll,
pitch, camber, damper travel) side by side with the powertrain channels.
"""
from __future__ import annotations

import dataclasses as dc

import numpy as np
import pandas as pd

from fsae_vd import scoring
from legacy.qss.lapsim import LapResult, RoadEnvelope, _tire_side, _v_lateral_limit, road_profile
from fsae_vd.track import Track, circle, load_track, straight
from fsae_vd.units import G0

from fsae_pt.fuel import co2_kg, efficiency_factor, efficiency_score
from fsae_pt.tables import PTTables
from fsae_pt.thermal import Thermal
from fsae_pt.vehicle_pt import PTVehicle

LIMITS = ("braking", "cornering", "traction", "power", "shift", "rev_limit", "coast")
LIMIT_COLORS = {"braking": "#e34948", "cornering": "#2a78d6", "traction": "#eb6834", "power": "#008300",
                "shift": "#6250d6", "rev_limit": "#eda100", "coast": "#a3a29b"}


# --------------------------------------------------------------------------- tables



# --------------------------------------------------------------------------- result
@dc.dataclass
class LapPT(LapResult):
    pt: dict = dc.field(default_factory=dict)
    limit: np.ndarray | None = None
    summary: dict = dc.field(default_factory=dict)

    def frame(self) -> pd.DataFrame:
        d = super().frame()
        for k, x in self.pt.items():
            if np.ndim(x) == 1 and len(x) == len(self.s):
                d[k] = x
        d["limit"] = self.limit
        return d


def _backward(s, k, vlim, tggv, v_end, env: RoadEnvelope | None = None):
    n = s.size
    ds = np.diff(s)
    v = np.empty(n)
    v[-1] = min(v_end, vlim[-1])
    for i in range(n - 1, 0, -1):
        d = env.brk(i, v[i], tggv) if env is not None else float(tggv.brk(v[i], v[i] ** 2 * k[i]))
        v[i - 1] = min(np.sqrt(max(v[i] ** 2 + 2 * d * ds[i - 1], 0.01)), vlim[i - 1])
    return v


def _forward(s, k, vlim, vb, tggv, T: PTTables, v0, gear0, launch, upshift_time, n_gears,
             env: RoadEnvelope | None = None, m=None):
    n = s.size
    ds = np.diff(s, append=s[-1])
    v = np.empty(n); gear = np.empty(n, int); lim = np.empty(n, object); shift = np.zeros(n, bool)
    v[0] = min(v0, vlim[0], vb[0])
    g = gear0
    timer = 0.0
    capped_prev = True
    for i in range(n - 1):
        vi = v[i]
        j = T.idx(vi)
        if capped_prev and timer <= 0:
            g = max(int(T.best[j]), 1) if vi > 0.5 else 1
        if env is not None:
            a_t = env.acc(i, vi, tggv)
            a_g = env.p["gt"][i] * m / T.meq_v[g - 1, j]          # gravity on the power branch
        else:
            a_t = float(tggv.acc(vi, vi * vi * k[i]))
            a_g = 0.0
        if timer > 0:
            a_p = -T.R[j] / T.meq[g - 1] + a_g
            code = "shift"
        else:
            a_p = T.A[g - 1, j] + a_g
            code = "power"
            if g == n_gears and vi >= T.vmax_gear[-1] * 0.999:
                a_p, code = min(a_p, 0.0), "rev_limit"
            elif g < n_gears and vi >= T.vmax_gear[g - 1] * 0.999:
                a_p, code = min(a_p, 0.0), "rev_limit"
        if a_t < a_p:
            a, code = a_t, ("traction" if code == "power" else code)
        else:
            a = a_p
        vn = np.sqrt(max(vi * vi + 2 * a * ds[i], 0.01))
        capped_prev = False
        if vn >= vb[i + 1]:
            vn = vb[i + 1]
            capped_prev = True
            if vb[i + 1] < vi:
                code = "braking"
        if vn >= vlim[i + 1] * 0.9999:
            vn = vlim[i + 1]
            capped_prev = capped_prev or code not in ("shift",)
            if code not in ("braking", "shift"):
                code = "cornering"
        lim[i] = code
        gear[i] = g
        shift[i] = timer > 0
        dt_ = ds[i] / max(0.5 * (vi + vn), 0.05)
        timer = max(timer - dt_, 0.0)
        v[i + 1] = vn
        # upshift
        if timer <= 0 and g < n_gears and vn >= T.v_shift[g - 1] * 0.997 and code != "braking":
            g += 1
            timer = upshift_time
        # lugging -> instant downshift
        while g > 1 and vn < T.v_min[g - 1] and timer <= 0:
            g -= 1
    lim[-1], gear[-1], shift[-1] = lim[-2], g, timer > 0
    return v, gear, lim, shift


def solve_pt(track: Track, veh: PTVehicle, tggv, tables: PTTables | None = None, v0: float | None = 0.0,
             flying=False, coolant_temp=None, fan_on=False, oil_temp=None, battery_soc=None) -> LapPT:
    T = tables or PTTables(veh, coolant_temp, fan_on)
    s, k = track.s, track.kappa
    prof = road_profile(track)
    if prof is None:
        env = None
        vtop = min(T.v_top, float(tggv.v[-1]))
        vlim = np.minimum(_v_lateral_limit(k, tggv, vtop), vtop)
    else:                                          # downhill the car can pass its flat-road top speed
        vtop = min(float(T.v[-1]), float(tggv.v[-1]))
        env = RoadEnvelope(track, veh, prof, vtop)
        vlim = np.minimum(env.v_lateral_limit(tggv, vtop), vtop)
    vb = _backward(s, k, vlim, tggv, vtop, env)
    up = veh.ptc.gearbox.upshift_time
    if flying:
        vs, gs = min(vlim[0], vb[0]), int(T.best[T.idx(vlim[0])])
        for _ in range(5):
            vb = _backward(s, k, vlim, tggv, vs, env)
            v, gear, lim, shift = _forward(s, k, vlim, vb, tggv, T, vs, gs, False, up, T.n, env, veh.m)
            if abs(v[-1] - vs) < 0.02:
                break
            vs, gs = v[-1], int(gear[-1])
    else:
        v, gear, lim, shift = _forward(s, k, vlim, vb, tggv, T, v0 if v0 is not None else vlim[0], 1, True, up, T.n,
                                       env, veh.m)
    vm = np.maximum(0.5 * (v[:-1] + v[1:]), 0.05)
    t = np.r_[0, np.cumsum(np.diff(s) / vm)]
    ax = np.r_[np.diff(v ** 2) / (2 * np.diff(s)), 0.0]
    ay = v ** 2 * k
    ax_t, ay_t, road = _tire_side(track, prof, v, ax, ay)       # what the tires and the engine supply
    lim = np.array([("coast" if (c == "power" and a < 0.02) else c) for c, a in zip(lim, ax_t)], dtype=object)
    lim[(ax_t < -0.3) & (lim != "shift")] = "braking"
    st = veh.state(v, ax_t, ay_t)
    pt = powertrain_channels(veh, T, v, ax_t, ay_t, k, t, gear, shift, lim, coolant_temp, fan_on)
    drive = np.maximum(veh.m * ax_t + veh.resist_state(st), 0.0)
    energy = float(np.sum((drive * v)[:-1] * np.diff(t)))
    lr = LapPT(track, s, v, ax, ay, t, float(t[-1]), st, energy, road, pt=pt, limit=lim)
    lr.summary = lap_summary(lr, veh)
    return lr


# --------------------------------------------------------------------------- channels
def powertrain_channels(veh: PTVehicle, T: PTTables, v, ax, ay, kappa, t, gear, shift, lim, coolant_temp=None,
                        fan_on=False):
    dt, eng, el = veh.dt, veh.engine, veh.elec
    pt = veh.ptc
    jv = np.clip(np.rint(v / T.dv).astype(int), 0, T.v.size - 1)
    meq = T.meq_v[gear - 1, jv]
    dstate = veh.diff_state(v, ax, ay)
    R = veh.resist_state(dstate["state"])        # drag at the solved attitude (pitch, roll, yaw, DRS)
    F_req = meq * ax + R                       # at the rear contact patches
    F_req = np.where(shift, 0.0, F_req)
    rpm = dt.rpm(v, gear)
    slip = (gear == 1) & (v < T.v_lock) & (F_req > 0)
    rpm_e = np.where(slip, pt.engine.launch_rpm, rpm)
    rpm_e = np.maximum(rpm_e, pt.engine.idle_rpm)
    # crank torque for the requested wheel torque: transmit() is affine in T
    T0, _ = dt.transmit(np.zeros_like(v), rpm, gear)
    T1, _ = dt.transmit(np.ones_like(v), rpm, gear)
    Tw_req = F_req * dt.r
    T_crank = np.where(F_req > 0, (Tw_req - T0) / np.maximum(T1 - T0, 1e-9), -eng.motoring_torque(rpm_e))
    p_load = el.load(fan_on)
    p_alt = el.output(rpm_e, p_load)
    T_alt = el.drag_torque(rpm_e, p_alt)
    T_brake = np.where(F_req > 0, T_crank + T_alt, T_crank)
    op = eng.operating_point(rpm_e, np.where(shift, 0.0, T_brake), coolant_temp)
    wot = eng.wot(rpm_e, coolant_temp)
    throttle = np.where(F_req > 0, op["throttle"], 0.0)
    throttle = np.where(np.isin(lim, ["power", "rev_limit"]), 1.0, throttle)
    m_fuel = np.where(shift, 0.0, op["m_fuel"])
    # driveline stage losses at the operating point (on power)
    Tc_pos = np.where(F_req > 0, T_crank, 0.0)
    T6, L = dt.transmit(Tc_pos, rpm, gear)
    losses = {k: np.where(F_req > 0, x, 0.0) for k, x in L.losses.items()}
    # countershaft torque & chain
    T_cs = Tc_pos * dt.primary * pt.gearbox.primary_efficiency * dt.gears[gear - 1] * pt.gearbox.mesh_efficiency
    chain = dt.chain_tension(T_cs)
    # diff split and yaw moment
    F_ri, F_ro = dstate["F_ri"], dstate["F_ro"]
    sgn = np.where(F_req > 0, 1.0, -1.0)
    hs_in, hs_out = sgn * F_ri * dt.r, sgn * F_ro * dt.r
    dw = np.abs(kappa) * veh.tr * v / dt.r                          # wheel-speed difference [rad/s]
    lockT = np.abs(F_ro - F_ri) * dt.r
    lock_cap = veh.diff.lock_torque(np.abs(F_req) * dt.r, coast=False)
    # the plates only slip (and dissipate dT * dw) once the torque difference reaches the lock torque; below it the
    # pack is locked, both wheels turn together and the speed difference is taken up as tire scrub instead
    slipping = np.isfinite(lock_cap) & (lockT >= 0.999 * lock_cap)
    plate_slip = np.where(slipping, lockT * dw, 0.0)
    plate_slip = np.where(veh.diff.type in ("open",), 0.0, plate_slip)
    # wheel slip ratio estimate from the tire's longitudinal stiffness
    k_s = pt.wheels.slip_stiffness_per_load
    Fz_ri, Fz_ro = dstate["state"]["Fz"]["ri"], dstate["state"]["Fz"]["ro"]
    slip_i = np.clip(np.where(F_req > 0, F_ri, -F_ri) / np.maximum(k_s * Fz_ri, 1.0), -0.3, 0.3)
    slip_o = np.clip(np.where(F_req > 0, F_ro, -F_ro) / np.maximum(k_s * Fz_ro, 1.0), -0.3, 0.3)
    out = {"gear": gear.astype(float), "rpm": rpm_e, "throttle": 100 * throttle, "shifting": shift.astype(float),
           "clutch_slip": slip.astype(float), "F_drive": F_req, "T_crank": T_brake, "T_crank_wot": wot["torque"],
           "P_engine_kW": np.maximum(T_brake, 0) * rpm_e * np.pi / 30 / 1e3, "map_kPa": np.where(F_req > 0, op["map"], 25.0) / 1e3,
           "m_air_g_s": 1e3 * np.where(F_req > 0, op["m_air"], 0.0), "m_fuel_g_s": 1e3 * m_fuel,
           "bsfc_g_kWh": np.where(F_req > 0, op["bsfc_g_kwh"], np.nan), "fuel_power_kW": m_fuel * eng.fuel.lhv / 1e3,
           "T_alternator": T_alt, "P_alternator": p_alt, "P_elec_load": np.full_like(v, float(p_load)),
           "T_countershaft": T_cs, "chain_tension": chain,
           "T_halfshaft_inner": hs_in, "T_halfshaft_outer": hs_out,
           "tau_halfshaft_MPa": dt.halfshaft_stress(np.maximum(np.abs(hs_in), np.abs(hs_out))) / 1e6,
           "diff_Mz": dstate["Mz"], "diff_dT": lockT, "diff_lock_cap": np.where(np.isfinite(lock_cap), lock_cap, np.nan),
           "diff_bias": np.where(np.minimum(np.abs(F_ri), np.abs(F_ro)) > 20,
                                 np.abs(F_ro) / np.maximum(np.abs(F_ri), 1e-6), np.nan),
           "diff_plate_slip_W": plate_slip, "slip_inner": slip_i, "slip_outer": slip_o,
           "F_rear_inner": F_ri, "F_rear_outer": F_ro}
    for k_, x in losses.items():
        out[f"loss_{k_}_W"] = x
    out["loss_total_W"] = sum(losses.values()) + plate_slip
    return out


def lap_summary(lr: LapPT, veh: PTVehicle):
    p, dt = lr.pt, np.diff(lr.t, append=lr.t[-1])
    T = max(lr.time, 1e-9)
    fuel_kg = float(np.sum(p["m_fuel_g_s"] * dt) / 1e3)
    fp = veh.engine.fuel
    vol = fuel_kg / fp.rho
    d = {"lap_time_s": lr.time, "fuel_L": vol * 1e3, "fuel_kg": fuel_kg, "co2_kg": co2_kg(vol, fp.name),
         "fuel_energy_MJ": fuel_kg * fp.lhv / 1e6, "avg_power_kW": float(np.sum(p["P_engine_kW"] * dt) / T),
         "driveline_loss_kJ": float(np.sum(p["loss_total_W"] * dt) / 1e3),
         "n_upshifts": int(np.sum(np.diff(p["gear"]) > 0)), "n_downshifts": int(np.sum(np.diff(p["gear"]) < 0)),
         "max_rpm": float(p["rpm"].max()), "peak_halfshaft_Nm": float(np.nanmax(np.abs([p["T_halfshaft_inner"], p["T_halfshaft_outer"]]))),
         "peak_chain_N": float(p["chain_tension"].max())}
    for c in LIMITS:
        d[f"time_{c}_%"] = 100 * float(dt[lr.limit == c].sum() / T)
    for g in range(1, veh.dt.n_gears + 1):
        d[f"time_gear{g}_%"] = 100 * float(dt[p["gear"] == g].sum() / T)
    return d


# --------------------------------------------------------------------------- events
@dc.dataclass
class PTEventResults:
    times: dict
    points: dict
    laps: dict
    endurance: pd.DataFrame | None
    tggv: object
    ggv: object
    vehicle: PTVehicle
    tables: PTTables
    notes: list

    def table(self):
        rows = []
        for e in ("acceleration", "skidpad", "autocross", "endurance", "efficiency"):
            if e in self.times or e in self.points:
                rows.append({"event": e, "time_s": self.times.get(e), "points": self.points.get(e)})
        return pd.DataFrame(rows).set_index("event")


def skidpad_time(veh, tggv, radius):
    """Steady circle: the highest speed with v^2/R inside the lateral limit (robust to diff
    types whose limit is not monotonic in speed). Returns (time per lap, speed)."""
    v = np.linspace(float(tggv.v[0]), float(tggv.v[-1]), 2000)
    ok = tggv.ay_lim(v) >= v ** 2 / radius
    if not ok.any():
        return np.nan, np.nan
    i = np.flatnonzero(ok)[-1]
    if i + 1 < v.size:
        from scipy.optimize import brentq
        f = lambda x: float(tggv.ay_lim(x)) - x ** 2 / radius
        vs = brentq(f, v[i], v[i + 1])
    else:
        vs = v[i]
    return 2 * np.pi * radius / vs, vs


ROLL_IN = 0.30     # FSAE: car staged 0.30 m behind the start line; timing starts at the line


def accel_run(veh, tggv, T=None, length=75.0):
    """Standing start; ``summary['fsae_time_s']`` is timed from the start line (0.30 m roll-in)."""
    r = solve_pt(straight(length + ROLL_IN, 0.1), veh, tggv, T, v0=0.0)
    t0 = float(np.interp(ROLL_IN, r.s, r.t))
    r.summary["fsae_time_s"] = r.time - t0
    r.summary["time_0_75m_s"] = float(np.interp(length, r.s, r.t))
    r.summary["trap_speed_kph"] = 3.6 * float(r.v[-1])
    r.summary["time_0_100kph_s"] = float(np.interp(100 / 3.6, r.v, r.t)) if r.v.max() > 100 / 3.6 else np.nan
    return r


def make_tracks(cfg, ds=0.5):
    tr = {}
    for e, f in (("autocross", cfg.events.autocross_track), ("endurance", cfg.events.endurance_track)):
        if f:
            tr[e] = load_track(f, ds)
    return tr


def run_events_pt(cfg, pt, tracks=None, events=("acceleration", "skidpad", "autocross", "endurance"),
                  tggv=None, veh=None, thermal=True, driver_change_s=180.0, verbose=False) -> PTEventResults:
    veh = veh or PTVehicle(cfg, pt)
    tggv = tggv or veh.traction_ggv()
    T = PTTables(veh)
    ev = cfg.events
    times, laps, notes = {}, {}, list(veh.warnings)
    tracks = dict(tracks or make_tracks(cfg, cfg.sim.ds))
    end_df = None
    if "acceleration" in events:
        r = accel_run(veh, tggv, T, ev.accel_length)
        times["acceleration"], laps["acceleration"] = r.summary["fsae_time_s"], r
    if "skidpad" in events:
        tl, vs = skidpad_time(veh, tggv, ev.skidpad_radius)
        times["skidpad"] = tl
        laps["skidpad"] = solve_pt(circle(ev.skidpad_radius), veh, tggv, T, flying=True)
    if "autocross" in events and "autocross" in tracks:
        r = solve_pt(tracks["autocross"], veh, tggv, T, v0=0.0)
        times["autocross"], laps["autocross"] = r.time, r
    elif "autocross" in events:
        notes.append("autocross: no track (events.autocross_track)")
    if "endurance" in events and "endurance" in tracks:
        end_df, end_laps = endurance(veh, tggv, tracks["endurance"], ev.endurance_distance, thermal=thermal,
                                     driver_change_s=driver_change_s, verbose=verbose)
        times["endurance"] = float(end_df["lap_time_s"].sum())
        laps["endurance"] = end_laps[1] if len(end_laps) > 1 else end_laps[0]
        laps["endurance_first"] = end_laps[0]
        laps["endurance_last"] = end_laps[-1]
        laps["endurance_all"] = end_laps
    elif "endurance" in events:
        notes.append("endurance: no track (events.endurance_track)")
    pts = {}
    dnf = end_df is not None and "dnf_lap" in end_df.attrs
    for e, tt in times.items():
        tmin = getattr(ev, f"tmin_{'accel' if e == 'acceleration' else e}")
        if tmin is not None:
            pts[e] = 0.0 if (e == "endurance" and dnf) else scoring.points(e, tt, tmin)
    if dnf:
        notes.append("endurance: not finished, so 0 endurance points and no efficiency score (FSAE rules)")
    if end_df is not None and not dnf:
        sc = pt.scoring
        n = len(end_df)
        t_lap = times["endurance"] / n
        co2_lap = float(end_df["co2_kg"].sum()) / n
        t_min_lap = sc.t_min_lap or (ev.tmin_endurance / n if ev.tmin_endurance else None)
        if t_min_lap:
            ef = efficiency_factor(t_lap, co2_lap, t_min_lap, sc.co2_min_per_lap)
            pts["efficiency"] = efficiency_score(ef, sc.ef_min, sc.ef_max)
            notes.append(f"efficiency factor {ef:.3f} (scoring constants from pt.scoring - check they match the competition)")
    return PTEventResults(times, pts, laps, end_df, tggv, None, veh, T, notes)


def endurance(veh: PTVehicle, tggv, track: Track, distance=22000.0, thermal=True, driver_change_s=180.0,
              verbose=False):
    """Lap-by-lap endurance: coolant/oil temperature carried from lap to lap, the engine derated
    when hot, fuel and battery state integrated, driver change at half distance (engine off)."""
    pt = veh.ptc
    n = max(1, int(round(distance / track.length)))
    th = Thermal(pt)
    s = th.init_state()
    soc = pt.electrical.start_soc
    fuel_left = pt.fuel.start_fill
    rows, laps = [], []
    t_total = 0.0
    for i in range(n):
        Tc = s.Tc if thermal else None
        T = PTTables(veh, coolant_temp=Tc, fan_on=s.fan)
        lr = solve_pt(track, veh, tggv, T, v0=0.0 if i in (0, n // 2) else None, flying=i not in (0, n // 2),
                      coolant_temp=Tc, fan_on=s.fan)
        p = lr.pt
        dtv = np.diff(lr.t, append=lr.t[-1])
        Tc_tr = np.empty_like(lr.t); To_tr = np.empty_like(lr.t); fan_tr = np.empty_like(lr.t)
        q_rad = np.empty_like(lr.t)
        for j in range(lr.t.size):
            if thermal:
                s, q = th.step(s, dtv[j], lr.v[j], p["rpm"][j], p["fuel_power_kW"][j] * 1e3)
                q_rad[j] = q["Q_rad"]
            Tc_tr[j], To_tr[j], fan_tr[j] = s.Tc, s.To, s.fan
            p_load = veh.elec.load(s.fan)
            p_alt = veh.elec.output(p["rpm"][j], p_load + (20.0 if soc < 0.98 else 0.0))
            soc = veh.elec.battery_step(soc, p_alt, p_load, dtv[j])
        p["coolant_C"], p["oil_C"], p["fan"] = Tc_tr, To_tr, fan_tr
        p["Q_radiator_kW"] = q_rad / 1e3
        p["t_endurance"] = t_total + lr.t
        lr.summary = lap_summary(lr, veh)
        fuel_left -= lr.summary["fuel_L"] / 1e3
        t_total += lr.time
        row = {"lap": i + 1, **lr.summary, "coolant_end_C": s.Tc, "oil_end_C": s.To, "fan_on_%": 100 * fan_tr.mean(),
               "derate_%": 100 * (1 - float(veh.engine.derate(Tc_tr.mean()))) if thermal else 0.0,
               "battery_soc": soc, "fuel_left_L": fuel_left * 1e3, "elapsed_s": t_total}
        rows.append(row)
        laps.append(lr)
        if verbose:
            print(f"lap {i + 1:2d}: {lr.time:6.2f} s  coolant {s.Tc:5.1f} C  fuel left {fuel_left * 1e3:4.2f} L")
        if i == n // 2 - 1 and driver_change_s and thermal:
            # engine off: heat soak, no pump, no fan
            for _ in range(int(driver_change_s)):
                s.Tc -= 4.0 * (s.Tc - th.T_amb) / pt.cooling.thermal_mass_coolant
                s.To += pt.cooling.oil_to_coolant_ua * 0.2 * (s.Tc - s.To) / pt.cooling.thermal_mass_oil
    df = pd.DataFrame(rows).set_index("lap")
    if (df["fuel_left_L"] < 0).any():
        df.attrs["out_of_fuel_lap"] = int(df.index[df["fuel_left_L"] < 0][0])
    return df, laps
