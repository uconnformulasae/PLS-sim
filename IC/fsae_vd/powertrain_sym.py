"""Smooth symbolic powertrain limits for the multibody lap simulation (step 3).

The corner model (``chassis_corner_sym``) takes the rear-axle drive torque as an input. This module
says what that torque can be and what it costs, as smooth functions of the rear-axle speed
omega [rad/s], so an optimizer can use them:

    T_max(omega)        largest drive torque at the axle (both rear wheels, after all driveline losses)
    T_min(omega)        most negative axle torque without the brakes: engine braking (IC, closed
                        throttle) or regen (EV); 0 for the simple powertrain
    I_driveline(omega)  rotating inertia reflected to the axle on top of the wheels
                        (IC: crank, clutch and gearbox output in the best gear; EV: rotor and reduction)
    P_source(omega, T)  power drawn from the energy store: fuel chemical power m_fuel * LHV (IC) or
                        accumulator terminal power (EV, negative while regenerating)

Built from the numpy powertrain models, so every limit they contain carries over:

    simple  fsae_vd.vehicle.Powertrain (max_power / max_drive_force / torque curve)
    IC      fsae_pt.PTVehicle: engine WOT torque (restrictor, VE, friction, alternator), clutch
            capacity, launch clutch slip, rev limit, every stage efficiency; best gear at each speed
            (largest force / equivalent mass, as fsae_pt's lap solver); fuel flow from the engine's
            part-load operating point
    EV      fsae_ev.EVVehicle: motor torque / power / field weakening, inverter current, pack
            voltage sag and current limits, the accumulator power limit (80 kW rule or strategy),
            regen limits, at the start-of-event SOC and temperatures; accumulator power from the
            motor and inverter loss equations

Speed-dependent curves are fitted with a smooth piecewise-linear basis (``SmoothPWL``) because
CasADi's B-spline interpolant cannot be used inside SX expressions. Gears are a continuous best-gear
envelope: shift time, gear choice by the optimizer and clutch dynamics are not modeled.
"""
from __future__ import annotations

import math

import casadi as ca
import numpy as np


# =========================================================================== smooth fitting
class SmoothPWL:
    """y(x) = c0 + c1 x + sum_k w_k * ramp(x - x_k), ramp(d) = (d + sqrt(d^2 + e^2)) / 2.

    A piecewise-linear curve with every corner rounded over about ``e``; linear least squares on
    fixed knots. Evaluates on numpy arrays or CasADi symbols with the same formula."""

    def __init__(self, x, y, knots=None, width=None, ridge=1e-9):
        x, y = np.asarray(x, float), np.asarray(y, float)
        if knots is None:
            knots = np.linspace(x.min(), x.max(), 60)[1:-1]
        self.knots = np.asarray(knots, float)
        self.e = float(width if width is not None else 0.5 * np.min(np.diff(np.r_[x.min(), self.knots, x.max()])))
        A = self._basis(x)
        AtA = A.T @ A + ridge * np.eye(A.shape[1]) * np.trace(A.T @ A) / A.shape[1]
        self.coef = np.linalg.solve(AtA, A.T @ y)
        self.max_err = float(np.max(np.abs(A @ self.coef - y)))
        self.x_range = (float(x.min()), float(x.max()))

    @classmethod
    def through(cls, x, y, knots, width):
        """The curve through the data at the knots (straight between them, corners rounded over ``width``) instead of
        a least-squares fit. A fit rings on both sides of a step and can leave the range of the data; this cannot."""
        x, y = np.asarray(x, float), np.asarray(y, float)
        f = cls.__new__(cls)
        f.knots, f.e = np.asarray(knots, float), float(width)
        xk = np.r_[x.min(), f.knots, x.max()]
        yk = np.interp(xk, x, y)
        slope = np.diff(yk) / np.diff(xk)
        f.coef = np.r_[0.0, slope[0], np.diff(slope)]
        # the rounded corners' tails do not vanish: put the mean error to zero
        f.coef[0] = float(np.mean(np.interp(x, xk, yk) - f._basis(x) @ f.coef))
        f.max_err = float(np.max(np.abs(f._basis(x) @ f.coef - y)))
        f.x_range = (float(x.min()), float(x.max()))
        return f

    def _basis(self, x):
        d = x[:, None] - self.knots[None, :]
        return np.column_stack([np.ones_like(x), x, 0.5 * (d + np.sqrt(d * d + self.e ** 2))])

    def __call__(self, x):
        if isinstance(x, (ca.SX, ca.MX, ca.DM)):
            out = float(self.coef[0]) + float(self.coef[1]) * x
            for k, w in zip(self.knots, self.coef[2:]):
                d = x - float(k)
                out = out + float(w) * 0.5 * (d + ca.sqrt(d * d + self.e ** 2))
            return out
        x = np.asarray(x, float)
        return (self._basis(np.atleast_1d(x)) @ self.coef).reshape(x.shape)


def _knots(x, y, n=40, half=1.0, rel_jump=0.03):
    """Uniform knots plus a pair at every step in y (gear change, clutch lock-up, rev limiter),
    ``half`` either side, so the smooth fit turns the step into a short ramp instead of a long wave."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    base = np.linspace(x.min(), x.max(), n)[1:-1]
    j = np.flatnonzero(np.abs(np.diff(y)) > rel_jump * max(np.max(np.abs(y)), 1e-9))
    xj = 0.5 * (x[j] + x[j + 1])
    pairs = np.r_[xj - half, xj + half]
    base = base[np.all(np.abs(base[:, None] - xj[None, :]) > 2 * half, axis=1)] if xj.size else base
    return np.unique(np.r_[base, pairs])


def _sigmoid(x, w):
    return 0.5 * (1 + ca.tanh(x / w)) if isinstance(x, (ca.SX, ca.MX, ca.DM)) else 0.5 * (1 + np.tanh(x / w))


# =========================================================================== powertrain
class PowertrainSym:
    """Smooth limits of one powertrain (see module docstring). Construct with ``from_vehicle``."""

    def __init__(self, kind, r, omega, T_max, T_min, I_dl, notes, store=None):
        self.kind, self.r = kind, float(r)
        self.omega = omega
        self.f_Tmax = SmoothPWL(omega, T_max, _knots(omega, T_max), width=0.5)
        self.f_Tmin = SmoothPWL(omega, T_min, _knots(omega, T_min), width=0.5)
        self.f_I = SmoothPWL.through(omega, I_dl, _knots(omega, I_dl), width=0.5) if np.ptp(I_dl) > 0 else None
        self.I_const = float(I_dl[0])
        self._I_floor = 0.1 * max(float(np.min(I_dl)), 1e-4)
        self.notes = notes
        self.store = store or {}
        self.data = {"omega": omega, "T_max": T_max, "T_min": T_min, "I_driveline": I_dl}

    # -------------------------------------------------------------- symbolic / numeric interface
    def T_max(self, w):
        return self.f_Tmax(w)

    def T_min(self, w):
        return self.f_Tmin(w)

    def I_driveline(self, w):
        """Reflected driveline inertia at axle speed w, floored smoothly at 10 % of the smallest tabulated value (a
        split-axle carrier has little inertia of its own). The curve runs through the table (``SmoothPWL.through``):
        a least-squares fit went to -0.14 kg m^2 below the clutch lock-up speed, where the truth is +0.03, and
        the floor then put a kink into the optimizer's equations."""
        if self.f_I is None:
            return self.I_const
        I = self.f_I(w)
        lo, e = self._I_floor, 0.2 * self._I_floor
        if isinstance(I, (ca.SX, ca.MX, ca.DM)):
            return 0.5 * (I + lo + ca.sqrt((I - lo) ** 2 + e * e))
        return 0.5 * (I + lo + np.sqrt((I - lo) ** 2 + e * e))

    def P_source(self, w, T):
        """Power from the energy store [W] at axle speed w and axle torque T."""
        if self.kind == "ic":
            return self._fuel_power(w, T)
        if self.kind == "ev":
            return self._acc_power(w, T)
        return T * w                                                     # simple: mechanical power

    def fit_errors(self, guard=1.5):
        """Largest fit error of each curve relative to its largest value, ignoring points within
        ``guard`` rad/s of a step (gear change, clutch lock-up, rev limiter), which the fit
        deliberately turns into a ramp about 2 rad/s wide."""
        out = {}
        w = self.omega
        for nm, f in (("T_max", self.f_Tmax), ("T_min", self.f_Tmin), ("I_driveline", self.f_I)):
            if f is not None:
                y = self.data[nm]
                scale = max(np.max(np.abs(y)), 1e-9)
                j = np.flatnonzero(np.abs(np.diff(y)) > 0.03 * scale)
                xj = 0.5 * (w[j] + w[j + 1])
                ok = np.all(np.abs(w[:, None] - xj[None, :]) > guard, axis=1) if xj.size else np.ones_like(w, bool)
                out[nm] = float(np.max(np.abs(f(w[ok]) - y[ok])) / scale)
        return out

    # -------------------------------------------------------------- IC fuel
    def _fuel_power(self, w, T):
        s = self.store
        a, b, c = s["fa"](w), s["fb"](w), s["fc"](w)
        on = _sigmoid(T - 1.0, 2.0)
        over = s["m_overrun"](w) if callable(s["m_overrun"]) else s["m_overrun"]
        m = on * (a + b * T + c * T * T) + (1 - on) * over
        return m * s["lhv"]

    # -------------------------------------------------------------- EV accumulator
    def _acc_power(self, w, T):
        s = self.store
        sq = (lambda v: ca.sqrt(v * v + 1e-6)) if isinstance(T, (ca.SX, ca.MX, ca.DM)) else (lambda v: np.sqrt(v * v + 1e-6))
        drive = _sigmoid(T, 0.5)
        n = s.get("n", 1)                                                 # motors sharing T equally (hub layouts)
        Tm = T / (n * s["G"]) * (drive / s["eta"] + (1 - drive) * s["eta"])   # one motor's shaft torque
        wm = w * s["G"]
        i_ph = sq(Tm) / s["kt"]
        p = Tm * wm + 3 * s["R"] * i_ph ** 2 + s["iron1"] * sq(wm) + s["iron2"] * wm ** 2 \
            + s["inv0"] + s["inv1"] * i_ph
        return n * p + s["p_aux"]

    # -------------------------------------------------------------- construction
    @classmethod
    def from_vehicle(cls, veh, v_max=40.0, n=400, ev_state=None, ev_power_limit=None):
        """Pick the powertrain from the vehicle type. Returns None (with no limit) when the simple
        powertrain has no data (``powertrain.available()`` is False). EV: ``ev_state`` (a
        fsae_ev PackState: SOC, temperatures) and ``ev_power_limit`` [W] override the start-of-event
        tables (e.g. SOC below regen.max_soc, where regen becomes available)."""
        if hasattr(veh, "ep") and hasattr(veh, "tables0"):
            return cls._ev(veh, v_max, n, ev_state, ev_power_limit)
        if hasattr(veh, "engine") and hasattr(veh, "dt") and hasattr(veh.dt, "forces_all_gears"):
            return cls._ic(veh, v_max, n)
        if hasattr(veh, "pt") and veh.pt.available():
            return cls._simple(veh, v_max, n)
        return None

    @classmethod
    def _simple(cls, veh, v_max, n):
        r = veh.cfg.tires.tire_radius
        v = np.linspace(0.0, v_max, n)
        F = np.minimum(np.asarray(veh.pt.force(np.maximum(v, 0.1)), float), 2.0 * veh.m * 9.81)
        return cls("simple", r, v / r, F * r, np.zeros_like(v), np.zeros_like(v),
                   ["powertrain: simple model (fsae_vd.Powertrain), no engine braking, no driveline inertia"])

    @classmethod
    def _ic(cls, veh, v_max, n):
        dt, eng = veh.dt, veh.engine
        r = dt.r
        v_top = float(np.max(dt.top_speed_in_gear()))
        v = np.linspace(0.0, min(v_max, 1.03 * v_top), n)
        w = v / r
        F = dt.forces_all_gears(v)                                   # (gears, n), launch slip included
        meq = np.array([dt.equivalent_mass(k, veh.m) for k in range(1, dt.n_gears + 1)])
        best = np.argmax(F / meq[:, None], axis=0)
        best = np.where((F.max(0) <= 0) & (v > 0.5 * v_top), dt.n_gears - 1, best)   # on the rev limit: top gear
        gear = best + 1
        T_max = F[best, np.arange(v.size)] * r
        # engine braking: closed-throttle motoring torque through the driveline in the best gear
        rpm = np.maximum(dt.rpm(v, gear), eng.e.idle_rpm if hasattr(eng.e, "idle_rpm") else 1500.0)
        T_mot = np.asarray(eng.motoring_torque(rpm), float)
        T6, _ = dt.transmit(-T_mot, rpm, gear)
        T_min = np.minimum(np.asarray(T6, float), 0.0)
        # reflected inertia above the wheels; crank and clutch free while the launch clutch slips
        I_dl = np.empty_like(v)
        v_lock = dt.launch_lockup_speed()
        for i, g in enumerate(gear):
            p = dt.rotating_inertia_at_wheel(int(g))
            free = v[i] < v_lock and g == 1
            I_dl[i] = p["gearbox_output"] + (0.0 if free else p["clutch"] + p["crank"])
        # fuel: per speed, mass flow vs axle torque fitted by a quadratic (Willans-type)
        coefs = np.zeros((v.size, 3))
        for i in range(v.size):
            if T_max[i] <= 1.0:
                continue
            g = int(gear[i])
            Tc_probe = np.array([10.0, 40.0])
            T6p, _ = dt.transmit(Tc_probe, np.full(2, rpm[i]), np.full(2, g))
            a_ = (T6p[1] - T6p[0]) / 30.0
            b_ = T6p[0] - a_ * 10.0
            Ta = np.linspace(0.03, 1.0, 12) * T_max[i]
            Tc = (Ta - b_) / a_
            op = eng.operating_point(np.full(Ta.size, rpm[i]), Tc)
            coefs[i] = np.polyfit(Ta, op["m_fuel"], 2)[::-1]
        ok = T_max > 1.0
        knots = np.linspace(w[ok].min(), w[ok].max(), 30)[1:-1]
        fa, fb, fc = (SmoothPWL(w[ok], coefs[ok, j], knots) for j in range(3))
        over = np.asarray(eng.overrun_fuel(rpm), float)                  # closed throttle, in the best gear
        if np.ptp(over) > 0:
            m_over = SmoothPWL.through(w, over, _knots(w, over), width=0.5)
        else:
            m_over = float(over[0])
        store = {"fa": fa, "fb": fb, "fc": fc, "lhv": float(eng.fuel.lhv),
                 "m_overrun": m_over, "gear": gear, "rpm": rpm,
                 "fuel_fit_rows": coefs}
        notes = ["powertrain: IC best-gear envelope (continuous gear, no shift time)",
                 "powertrain: fuel flow fitted per speed as a quadratic in axle torque"]
        obj = cls("ic", r, w, T_max, T_min, I_dl, notes, store)
        obj.engine = eng
        obj.drivetrain = dt
        return obj

    @classmethod
    def _ev(cls, veh, v_max, n, state=None, p_limit=None):
        ep = veh.ep
        T = veh.tables(state, p_limit) if (state is not None or p_limit is not None) else veh.tables0
        r = ep.r
        v = np.linspace(0.0, min(v_max, float(T.v[-1])), n)
        w = v / r
        T_max = np.interp(v, T.v, T.F) * r
        T_min = -np.interp(v, T.v, T.F_regen) * r
        m = ep.motor
        st = T.state
        R = m.c.phase_resistance * (1 + 0.00393 * ((m.c.start_temp if st.motor_temp is None else st.motor_temp) - 20.0))
        store = {"G": ep.G, "eta": ep.eta, "kt": m.c.kt, "R": R, "iron1": m.c.iron_loss_1, "iron2": m.c.iron_loss_2,
                 "inv0": m.inv.loss_const, "inv1": m.inv.loss_per_amp, "p_aux": ep.p_aux,
                 "p_limit": T.p_limit, "motor_temp": st.motor_temp, "n": ep.n}
        I_dl = np.full_like(v, ep.I_dl)
        lay = f"powertrain: EV layout {ep.layout}, {ep.n} motor(s); T_drive is the total over the driven wheels"
        notes = [lay, f"powertrain: EV limits at SOC {st.soc:.2f}, cells {st.temp:.0f} C, power limit {T.p_limit / 1e3:.0f} kW",
                 "powertrain: accumulator power from motor + inverter losses (pack sag not in P_source)"]
        obj = cls("ev", r, w, T_max, T_min, I_dl, notes, store)
        obj.ep = ep
        return obj

    # -------------------------------------------------------------- numeric post-processing
    def operating_point(self, w, T):
        """Numeric channels at axle speed w and torque T (arrays): gear, rpm, P_source and, for the
        IC car, the fuel flow; for the EV the motor speed and torque."""
        w, T = np.broadcast_arrays(np.asarray(w, float), np.asarray(T, float))
        out = {"P_source": np.asarray(self.P_source(w, T), float)}
        if self.kind == "ic":
            g = np.interp(w, self.omega, self.store["gear"]).round().astype(int)
            out["gear"] = g
            out["rpm"] = self.drivetrain.rpm(w * self.r, g)
            out["m_fuel"] = out["P_source"] / self.store["lhv"]
        elif self.kind == "ev":
            s = self.store
            out["rpm"] = w * s["G"] * 30 / math.pi
            out["motor_torque"] = np.where(T >= 0, T / (s["G"] * s["eta"]), T * s["eta"] / s["G"]) / s.get("n", 1)
        return out
