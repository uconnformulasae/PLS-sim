"""Endurance on the multibody model: heat, fuel and battery charge carried from lap to lap.

The endurance is 22 km of the same lap while the car underneath it changes slowly: the coolant heats up and the ECU takes
torque away, fuel burns off, the pack's voltage falls. Solving every lap again would take days. Instead:

1. one flying lap is solved on the transient model with the endurance powertrain (``endurance_study``): the EV at its
   endurance power limit and its mid-run charge (a full pack takes no regen: a lap solved with it has the wrong limits for
   every lap after the first), the IC car as set up (its endurance tune is part of the torque change below)
2. that lap's own multipliers say what a N m of axle torque is worth in seconds at every point of the track
   (``ocp.torque_price``) and what a kg of mass costs (``ocp.lap_sensitivity``). At an optimum these are the exact first
   derivatives of the lap time, whatever the driver would then do differently
3. the laps are marched: torque limits for the present temperatures and charge -> lap time -> the lap's fuel or
   accumulator power -> heat, fuel and charge at the end of the lap. Each lap is done twice, the second time with its
   mean state
4. the first lap and the one after the driver change start from rest: ``standing_loss`` solves the start on the same
   model and compares it with the flying lap at a corner both take at the same speed

    from fsae_vd import mb_endurance
    e = mb_endurance.run(study)              # study: mb_study.Study (IC) or fsae_ev.study_ev (EV)
    e.time, e.laps                           # s, one row per lap

No quasi-steady solver is involved. First order in the torque change: ``EnduranceResult.torque_change`` reports how large
it was. Checked against full re-solves (corner model, 168 m oval, 2026-12-26): torque x 0.973 costs 0.0141 s a lap here and
0.0152 s solved again, x 0.90 0.052 s and 0.060 s. Past about 10 % solve a second lap in the final state and compare.
"""
from __future__ import annotations

import copy
import dataclasses as dc

import numpy as np
import pandas as pd

from .powertrain_sym import PowertrainSym


# =========================================================================== energy stores
class ICStore:
    """Coolant and oil temperature, fuel in the tank."""

    kind = "ic"

    def __init__(self, veh, tune=True):
        from fsae_pt.thermal import Thermal
        self.veh, self.pt = veh, veh.ptc
        f = self.pt.fuel
        tune = tune and f.endurance_tune_used
        self.tune = float(f.endurance_tune_torque_scale) if tune else 1.0
        self.fuel_scale = float(f.endurance_tune_fuel_scale) if tune else 1.0
        self.th = Thermal(self.pt)
        self.rho, self.lhv = veh.engine.fuel.rho, veh.engine.fuel.lhv
        self._cache = {}

    def start(self):
        s = self.th.init_state()
        s.fuel = float(self.pt.fuel.start_fill)                       # m^3
        s.gear = 1
        return s

    def copy(self, s):
        return copy.copy(s)

    def mean(self, a, b):
        m = copy.copy(a)
        m.Tc = 0.5 * (a.Tc + b.Tc)
        return m

    def torque_factor(self, s):
        return self.tune * float(self.veh.engine.derate(s.Tc))

    def limits(self, s) -> PowertrainSym:
        """The powertrain with the torque the engine makes in state ``s``."""
        k = round(self.torque_factor(s), 4)
        if k not in self._cache:
            v = copy.copy(self.veh)
            v.engine = copy.copy(self.veh.engine)
            v.engine.e = copy.copy(self.veh.engine.e)
            v.engine.e.torque_scale = self.veh.engine.e.torque_scale * k
            v.dt = copy.copy(self.veh.dt)
            for nm, x in vars(self.veh.dt).items():                    # the driveline keeps its own engine reference
                if x is self.veh.engine:
                    setattr(v.dt, nm, v.engine)
            self._cache[k] = PowertrainSym.from_vehicle(v)
        return self._cache[k]

    def lap(self, s, pt, t, v, w, T, brake_rear):
        s = copy.copy(s)
        T = np.minimum(T, pt.T_max(w))
        gear = self.gears(pt, s, w, T)
        if gear is None:                                                 # no logged driver: the best gear, throttle shut or driving
            op = pt.operating_point(w, T)
            P, rpm = np.maximum(op["P_source"], 0.0) * self.fuel_scale, op["rpm"]
        else:
            m, rpm = self.fuel_in_gear(pt, gear, w, T)
            P = m * self.lhv * self.fuel_scale
            s.gear = int(gear[-1])
        dt = np.diff(t, prepend=0.0)
        Tmax, on = s.Tc, 0.0
        for i in range(t.size):
            s, _ = self.th.step(s, dt[i], v[i], rpm[i], P[i])
            Tmax, on = max(Tmax, s.Tc), on + dt[i] * s.fan
        fuel = float(np.sum(P * dt)) / self.lhv / self.rho
        s.fuel -= fuel
        return s, {"fuel_L": fuel * 1e3, "fuel_left_L": s.fuel * 1e3, "coolant_C": s.Tc, "coolant_max_C": Tmax, "oil_C": s.To,
                   "fan_%": 100 * on / t[-1], "torque_%": 100 * self.torque_factor(s), "mass_kg": -fuel * self.rho}

    def gears(self, pt, s, w, T):
        """The gear the logged drivers would hold at each sample (``pt.driver`` shift points): up above one engine speed, down
        below another, and down when the gear cannot make the torque asked. None without shift points in the config."""
        up, down = np.asarray(self.pt.driver.upshift_rpm, float), np.asarray(self.pt.driver.downshift_rpm, float)
        if not up.size:
            return None
        d, n = pt.drivetrain, pt.drivetrain.n_gears
        rpm = np.asarray(w, float) * d.r
        rpm = np.stack([d.rpm(rpm, g) for g in range(1, n + 1)])
        cap = np.stack([self.crank_to_axle(pt, g, rpm[g - 1], pt.engine.torque_wot(rpm[g - 1])) for g in range(1, n + 1)])
        out, g = np.empty(len(w), int), int(s.gear)
        for i in range(len(w)):
            while g < n and rpm[g - 1, i] > up[g - 1]:
                g += 1
            while g > 1 and rpm[g - 1, i] < down[g - 2]:
                g -= 1
            while g > 1 and T[i] > cap[g - 1, i] and cap[g - 2, i] > cap[g - 1, i]:
                g -= 1
            out[i] = g
        return out

    @staticmethod
    def crank_to_axle(pt, gear, rpm, T):
        d = pt.drivetrain
        return np.asarray(d.transmit(np.asarray(T, float), np.maximum(rpm, 1.0), np.full(np.shape(rpm), gear))[0], float)

    def fuel_in_gear(self, pt, gear, w, T):
        """Fuel flow [kg/s] and engine speed for the axle torque ``T`` in the given gears. Without drive the throttle is shut,
        or still open (``driver.trail_throttle``) and burning ``driver.trail_fuel``. Driving, the drivers burn more at part load
        than the engine does in a steady state (``driver.light_load_fuel``)."""
        d, eng, w, T = pt.drivetrain, pt.engine, np.asarray(w, float), np.asarray(T, float)
        rpm = np.maximum(d.rpm(w * d.r, gear), eng.e.idle_rpm)
        m, trail, drv, f0 = np.empty(w.size), float(self.pt.driver.trail_throttle), self.pt.driver, eng.e.fuel_zero_torque
        for g in np.unique(gear):
            k = gear == g
            lo, hi = (self.crank_to_axle(pt, g, rpm[k], np.full(k.sum(), x)) for x in (10.0, 40.0))
            a = (hi - lo) / 30.0                                         # axle torque is a + b x crank torque in a gear
            op = eng.operating_point(rpm[k], np.maximum(10.0 + (T[k] - lo) / a, 1e-6))
            m[k] = op["m_fuel"]
        full = eng.wot(rpm)["m_fuel"]
        idle = eng.operating_point(rpm, 1e-6)["m_fuel"] if drv.trail_fuel is None else float(drv.trail_fuel) * full
        if drv.light_load_fuel is not None and f0 is not None:           # the same line in torque, from a higher start
            m += (float(drv.light_load_fuel) - f0) / (1.0 - f0) * np.maximum(full - m, 0.0)
        return np.where(T > 0, m, (1 - trail) * eng.overrun_fuel(rpm) + trail * idle), rpm

    def rest(self, s, seconds):
        """Engine off at the driver change: no pump, no fan; the hot oil keeps heating the block."""
        s, c = copy.copy(s), self.pt.cooling
        for _ in range(int(seconds)):
            q = 0.2 * c.oil_to_coolant_ua * (s.To - s.Tc)
            s.Tc += (q - 4.0 * (s.Tc - self.th.T_amb)) / c.thermal_mass_coolant
            s.To -= q / c.thermal_mass_oil
        return s

    def flags(self, s, row):
        return {"out_of_fuel": s.fuel < 0}


class EVStore:
    """Accumulator charge, cell and motor temperature."""

    kind = "ev"

    def __init__(self, veh, tune=True):
        self.veh, self.ep, self.evc = veh, veh.ep, veh.evc
        if self.ep.hub:
            raise ValueError("endurance march: hub-motor layouts are not priced yet (one axle torque only)")
        self.p_limit = self.ep.power_limit(endurance=True)

    def start(self):
        return self.ep.initial_state()

    def copy(self, s):
        return s.copy()

    def mean(self, a, b):
        return type(a)(*(0.5 * (getattr(a, f.name) + getattr(b, f.name)) for f in dc.fields(a)))

    def limits(self, s) -> PowertrainSym:
        return PowertrainSym.from_vehicle(self.veh, ev_state=s, ev_power_limit=self.p_limit)

    def lap(self, s, pt, t, v, w, T, brake_rear):
        """``brake_rear``: friction torque asked of the rear axle; the motor takes the share it can (same wheel torque, so
        the lap does not change) and charges the pack."""
        ep, m = self.ep, self.ep.motor
        T = np.minimum(T, pt.T_max(w))
        regen = np.minimum(brake_rear * self.evc.regen.rear_brake_share + np.maximum(-T, 0.0), np.maximum(-pt.T_min(w), 0.0))
        T_ax = np.where((brake_rear > 1.0) | (T < 0), -regen, T)
        P = np.asarray(pt.P_source(w, T_ax), float)
        dt = np.diff(t, prepend=0.0)
        pk, end = ep.pack.simulate(t, P, s)
        T_m = np.where(T_ax >= 0, T_ax / (ep.G * ep.eta), T_ax * ep.eta / ep.G)
        cu, iron, _ = m.losses(T_m, w * ep.G * 30 / np.pi, s.motor_temp)
        mc, x = ep.mc, s.motor_temp
        for i in range(t.size):
            x += dt[i] * (cu[i] + iron[i] - mc.ua_coolant * (x - mc.coolant_temp)) / mc.thermal_mass
        end.motor_temp = float(x)
        E = float(np.sum(pk["V_pack"] * pk["I_pack"] * dt)) / 3.6e6
        return end, {"energy_kWh": E, "regen_kWh": float(np.sum(np.maximum(-P, 0) * dt)) / 3.6e6, "soc": end.soc, "cell_C": end.temp,
                     "motor_C": end.motor_temp, "min_cell_V": float(pk["V_cell"].min()),
                     "power_unmet_%": 100 * float(np.mean(pk["power_unmet"])), "mass_kg": 0.0}

    def rest(self, s, seconds):
        mc, r = self.ep.mc, self.ep.pack.rest(s, seconds)
        r.motor_temp = mc.coolant_temp + (s.motor_temp - mc.coolant_temp) * float(np.exp(-seconds * mc.ua_coolant / mc.thermal_mass))
        return r

    def flags(self, s, row):
        return {"out_of_energy": s.soc < self.evc.accumulator.soc_min, "over_temperature": s.temp >= self.ep.pack.lim.cell_t_max,
                "dnf": s.soc <= 0.0 or row["min_cell_V"] < self.ep.pack.v_min * 0.98}


def store_for(veh, tune=True):
    if hasattr(veh, "ep"):
        return EVStore(veh, tune)
    if hasattr(veh, "engine"):
        return ICStore(veh, tune)
    raise ValueError("endurance needs a car with an fsae_pt or fsae_ev powertrain")


# =========================================================================== the lap everything is measured from
def endurance_study(study):
    """The study's car as it runs the endurance: the EV with its endurance power limit, half way through its usable charge.
    Shares the tracks."""
    S = copy.copy(study)
    S.overrides = dict(study.overrides)
    S._veh, S._models, S._ocps, S._last, S._qss, S.history = {}, {}, {}, {}, {}, []
    veh = study.vehicle()
    if hasattr(veh, "ep"):
        S.overrides["pt:strategy.power_limit"] = float(veh.ep.power_limit(endurance=True))
        a = veh.evc.accumulator
        S.overrides["pt:accumulator.start_soc"] = 0.5 * (float(a.start_soc) + float(a.soc_min))
    return S


def standing_loss(study, settings, lap, event="endurance", min_length=60.0, tail=40.0, say=None):
    """Seconds a lap from rest loses to the flying one, and where they meet [m]. The start is solved on the same model from
    the line to ``tail`` past the slowest corner in the first stretch; both are compared at that corner."""
    from .driver_guess import plan_profile
    from .ocp import LapOCP
    from .track import Track
    s, v, t = (lap.df[c].to_numpy(float) for c in ("s", "speed", "t"))
    j = np.flatnonzero((s > min_length) & (s < min(min_length + 200.0, s[-1] - tail)))
    s_c = float(s[j[np.argmin(v[j])]])
    tr = study.track(event)
    k = tr.s <= s_c + tail
    sec = Track("standing start", tr.s[k], tr.kappa[k], False, tr.x[k], tr.y[k])
    if getattr(tr, "has_boundaries", False):
        sec = sec.with_width(np.asarray(tr.w_left)[k], np.asarray(tr.w_right)[k])
    m = study.model(settings)
    ocp = LapOCP(m, sec, dc.replace(study.ocp_options(event, settings), v0=settings.v0))
    if say:
        say(f"standing start: {sec.length:.0f} m from rest, compared at the corner {s_c:.0f} m in")
    r = ocp.solve(profile=plan_profile(m, sec, v0=settings.v0))
    if not r.success:
        raise RuntimeError(f"standing start did not solve ({r.status}, violation {r.constr_viol:.1e})")
    at = lambda q: float(np.interp(s_c, np.r_[0.0, q["s"]], np.r_[0.0, q["t"]]))
    return at(r.df) - at(lap.df), s_c


def mass_price(study, settings, lap, event="endurance", dm=2.0):
    """Seconds per lap and kg of car mass at the solved lap."""
    from .ocp import LapOCP, lap_sensitivity
    path = "mass.mass_no_driver"
    m0 = float(study.value(path))

    def make(d):
        S = copy.copy(study)
        S.overrides = {**study.overrides, path: m0 + d}
        S._veh, S._models, S._ocps = {}, {}, {}
        return LapOCP(S.model(settings), study.track(event), dc.replace(study.ocp_options(event, settings), build_solver=False))
    return lap_sensitivity(lap, make, dm)


# =========================================================================== march
@dc.dataclass
class EnduranceResult:
    time: float                 # s, all laps, driver change not counted (the clock stops)
    laps: pd.DataFrame          # one row per lap
    flying: object              # the solved lap (ocp.OCPResult or mb_study.MBResult)
    standing: float             # s lost by a start from rest
    mass_price: float           # s per lap and kg
    torque_change: float        # largest change of the available torque from the solved lap [-]
    flags: dict                 # {"out_of_fuel": first lap, ...}
    notes: list

    @property
    def finished(self):
        return not ({"dnf", "out_of_fuel", "out_of_energy"} & set(self.flags))


def march(ocp, lap, veh, distance=22000.0, standing=0.0, dT_dm=0.0, tune=True, driver_change_s=None, store=None,
          start=None) -> EnduranceResult:
    """The lap-to-lap march around a solved lap (``lap``: OCPResult of ``ocp``)."""
    from .ocp import torque_price
    st = store or store_for(veh, tune)
    price = torque_price(ocp, lap)
    cm = getattr(ocp.model, "cm", ocp.model)                           # the full multibody model keeps the corner model inside
    base = cm.pt                                                       # the limits the lap was solved with
    w_p = price["w"]
    hi0, lo0 = base.T_max(w_p), base.T_min(w_p)
    df = lap.df
    t0, v, w = (df[c].to_numpy(float) for c in ("t", "speed", "omega_axle"))
    T, brake_rear = df["T_drive"].to_numpy(float), df["T_brake"].to_numpy(float) * (1.0 - cm.bias)
    n = max(1, int(round(distance / ocp.L)))
    change = driver_change_s
    if change is None:
        change = float(getattr(getattr(veh, "evc", None), "endurance", None).driver_change_s) if st.kind == "ev" else 180.0
    s = start if start is not None else st.start()
    rows, flags, burned, worst, total = [], {}, 0.0, 0.0, 0.0
    big = hi0 > 0.05 * float(np.max(hi0))
    used = big & (price["drive"] > 1e-3 * float(np.max(price["drive"]) or 1.0))
    used_c = price["coast"] > 1e-3 * float(np.max(price["coast"]) or 1.0)    # where engine braking / regen is at its limit
    coast_laps = []                                                    # laps whose limit there is far from the solved lap's
    for i in range(n):
        rest = i == 0 or (i == n // 2 and n > 1)
        at = s
        for _ in range(2):                                             # with the start state, then the lap's mean state
            pt = st.limits(at)
            d_hi, d_lo = pt.T_max(w_p) - hi0, lo0 - pt.T_min(w_p)
            time = lap.time - float(price["drive"] @ d_hi) - float(price["coast"] @ d_lo) + dT_dm * burned
            end, row = st.lap(s, pt, t0 * time / lap.time, v * lap.time / time, w * lap.time / time, T, brake_rear)
            at = st.mean(s, end)
        if used.any():
            worst = max(worst, float(np.max(np.abs(d_hi[used]) / hi0[used])))
        if used_c.any():
            ref = np.maximum(np.maximum(np.abs(lo0), np.abs(lo0 - d_lo)), 1.0)
            if float(np.max(np.abs(d_lo[used_c]) / ref[used_c])) > 0.10 and abs(float(price["coast"] @ d_lo)) > 1e-3 * lap.time:
                coast_laps.append((i + 1, -float(price["coast"] @ d_lo)))
        burned += row.pop("mass_kg")
        time += standing if rest else 0.0
        total += time
        rows.append({"lap": i + 1, "time_s": time, "standing": rest, **row, "elapsed_s": total})
        s = end
        for k, bad in st.flags(s, row).items():
            if bad:
                flags.setdefault(k, i + 1)
        if "dnf" in flags:
            break
        if i == n // 2 - 1 and change:
            s = st.rest(s, change)
    notes = [f"endurance: {n} laps of {ocp.L:.0f} m marched around one solved lap ({lap.time:.3f} s); torque limits up to "
             f"{100 * worst:.1f} % from it"]
    if worst > 0.10:
        notes.append("endurance: the torque changed by more than 10 %: the first-order lap times are less sure, solve a second "
                     "lap in the final state")
    if coast_laps:
        notes.append(f"endurance: engine braking / regen is more than 10 % from the solved lap's on {len(coast_laps)} of {len(rows)} "
                     f"laps (first lap {coast_laps[0][0]}), worth {sum(x for _, x in coast_laps):+.2f} s here: first order, not reliable. "
                     "Solve the lap in the state most laps are run in")
    return EnduranceResult(total, pd.DataFrame(rows).set_index("lap"), lap, standing, dT_dm, worst, flags, notes)


def run(study, settings=None, flying=None, event="endurance", distance=None, standing=True, mass=True, tune=True,
        stage=None) -> EnduranceResult:
    """The whole endurance. ``flying``: an already solved flying lap of the endurance car (MBResult or OCPResult)."""
    from .mb_events import predictive_settings
    say = stage or (lambda _t: None)
    st = settings or predictive_settings("endurance")
    S = endurance_study(study)
    if flying is None:
        flying = S.run(event, st, stage=stage)
    lap = getattr(flying, "ocp", flying)
    if not lap.success:
        # say how the solver stopped: the lap takes hours and this message is all that is left of it
        raise RuntimeError("the flying lap is not dynamically consistent: no endurance from it "
                           f"({getattr(lap, 'time', float('nan')):.3f} s, IPOPT {getattr(lap, 'status', '?')} after "
                           f"{getattr(lap, 'iterations', -1)} iterations, constraint violation "
                           f"{getattr(lap, 'constr_viol', float('nan')):.1e} against the 1e-06 limit)")
    ocp = S.optimizer(event, st) if (id(S.model(st)), event, st.key(), None) in S._ocps else None
    if ocp is None:
        from .ocp import LapOCP
        ocp = LapOCP(S.model(st), S.track(event), dc.replace(S.ocp_options(event, st), build_solver=False))
    loss = 0.0
    if standing:
        loss, _ = standing_loss(S, st, lap, event, say=say)
    dT_dm = 0.0
    if mass and not hasattr(S.vehicle(), "ep"):                        # only the IC car gets lighter
        say("mass sensitivity")
        dT_dm = mass_price(S, st, lap, event)
    say("marching the laps")
    begin = store_for(study.vehicle(), tune).start()                   # the real start of the event, not the solved lap's state
    r = march(ocp, lap, S.vehicle(), distance or float(S.cfg0.events.endurance_distance), loss, dT_dm, tune, start=begin)
    r.flying = flying
    return r
