"""Crank-angle model of the restricted Yamaha R6: one engine cycle (720 deg) of all four cylinders.

Built on the mean-value model (engine.Engine), which sets the air each cylinder traps (restrictor,
plenum pressure, VE with the runner and titanium-primary tuning) and the indicated, friction and pumping torque that
the lap simulation uses. This model resolves the cycle under those means:

    geometry    slider-crank: bore 67, stroke 42.5, rod CONROD (ASSUMED), compression ratio from the config
    gas         intake stroke at plenum pressure, compression from IVC, Wiebe heat release from the spark,
                expansion, blow-down from EVO, exhaust stroke at the exhaust back pressure; single zone, one gamma
    calibration the fraction of the fuel's heat that does work (heat loss, incomplete burn) is fitted per rpm so that,
                at the BASE settings (config compression ratio, best spark, base burn), the gross indicated work equals
                the mean-value model's. Changing the spark, burn duration or compression ratio then moves the work
                through the cycle, not through a fitted map.
    knock       Livengood-Wu integral of the Douaud-Eyzat ignition delay in the unburned end gas; >= 1 means knock
    crank       gas torque of each cylinder (pressure x piston area x d(stroke)/d(angle)), the reciprocating inertia
                torque, firing order 1-2-4-3 on a flat-plane crank (1 and 4 up together)

Angles are crank degrees with 0 = firing TDC of cylinder 1: intake -360..-180, compression -180..0, power 0..180,
exhaust 180..360. Everything is vectorized over rpm.
"""
from __future__ import annotations

import dataclasses as dc

import numpy as np

from .engine import Engine, R_AIR, omega

DEG = np.pi / 180
_trap = getattr(np, "trapezoid", None) or np.trapz        # numpy 2 and the older numpy in the browser
FIRING = (1, 2, 4, 3)                                       # R6
FIRE_AT = {1: 0.0, 2: 180.0, 4: 360.0, 3: 540.0}            # crank angle of each cylinder's firing TDC
OCTANE = {"gasoline": 98.0, "e85": 108.0}                   # research octane (93 AKI pump fuel, PT8/PT43, is about 98 RON)


@dc.dataclass
class CycleSettings:
    """What the cycle model adds to the powertrain config. All ASSUMED unless noted: replace with team data."""
    conrod: float = 0.0851            # m, center to center (2017+ R6 class value)
    spark_btdc: float | None = None   # deg before firing TDC; None = best spark (MBT) for the burn
    burn_deg: float = 52.0            # Wiebe 0-99 % burn duration, crank deg
    wiebe_a: float = 5.0
    wiebe_m: float = 2.0
    compression_ratio: float | None = None   # None = the config's (13.1, R6)
    ivo_btdc: float = 38.0            # valve events, crank deg (typical 600 supersport cams)
    ivc_abdc: float = 62.0
    evo_bbdc: float = 52.0
    evc_atdc: float = 22.0
    lift_in: float = 0.0093           # m peak valve lift
    lift_ex: float = 0.0080
    gamma: float = 1.31               # mean of compression and expansion
    blowdown_deg: float = 14.0        # e-folding of the blow-down after EVO
    t_ivc_rise: float = 35.0          # K, charge heated by the residuals and the port above the plenum
    residual: float = 0.05            # residual gas fraction
    m_recip: float = 0.215            # kg per cylinder: piston, rings, pin, small end
    octane: float | None = None       # None = the fuel's (OCTANE)


class Cycle:
    def __init__(self, engine: Engine, settings: CycleSettings | None = None, step_deg: float = 1.0):
        self.E, self.s, self.d = engine, settings or CycleSettings(), step_deg
        e = engine.e
        self.B, self.L = e.bore, e.stroke
        self.r = self.L / 2
        self.Ap = np.pi * self.B ** 2 / 4
        self.Vs = engine.Vd / e.cylinders
        self.ncyl = int(e.cylinders)
        self.cr_base = float(e.compression_ratio)
        self.th = np.arange(-360.0, 360.0, step_deg)       # cylinder 1's cycle
        self._cal = {}
        self.burn_base = CycleSettings.burn_deg          # the calibration is at the base burn, spark and compression

    # ------------------------------------------------------------ geometry
    def stroke_pos(self, th):
        """Piston distance from TDC [m], and its first and second derivatives per radian."""
        a, r, l = th * DEG, self.r, self.s.conrod
        sa, ca = np.sin(a), np.cos(a)
        root = np.sqrt(l * l - (r * sa) ** 2)
        x = r + l - (r * ca + root)
        dx = r * sa * (1 + r * ca / root)
        ddx = r * ca + r * r * (ca * ca - sa * sa) / root + r ** 4 * sa * sa * ca * ca / root ** 3
        return x, dx, ddx

    def volume(self, th, cr):
        x, _, _ = self.stroke_pos(th)
        return self.Vs / (cr - 1) + self.Ap * x

    def lifts(self, th):
        """Intake and exhaust valve lift [m] of cylinder 1 (sine-squared profile over each event)."""
        s = self.s
        def ev(open_, close, peak):
            dur = (close - open_) % 720
            ph = (th - open_) % 720
            return np.where(ph < dur, peak * np.sin(np.pi * ph / dur) ** 2, 0.0)
        return ev(-360 - s.ivo_btdc, -180 + s.ivc_abdc, s.lift_in), ev(180 - s.evo_bbdc, 360 + s.evc_atdc, s.lift_ex)

    def wiebe(self, th, spark, burn=None):
        """Burned fraction; spark (deg BTDC) may be one per row, giving one row each."""
        s = self.s
        sp = np.asarray(spark, float)
        u = np.clip((th[None, :] + sp.reshape(-1, 1)) / (burn or s.burn_deg), 0, None)
        return 1 - np.exp(-s.wiebe_a * u ** (s.wiebe_m + 1))

    # ------------------------------------------------------------ the gas
    def _air(self, rpm, throttle):
        """Plenum pressure and air per cylinder per cycle at an rpm and throttle (air flow, fraction of WOT)."""
        E = self.E
        m_wot, pm_wot, choked = E.wot_air(rpm)
        m = np.clip(throttle, 0.02, 1.0) * m_wot
        pm = np.where(throttle >= 0.999, pm_wot, m / E.demand_coef(rpm))
        return m, pm, choked, m * 120.0 / (np.maximum(rpm, 1.0) * self.ncyl)

    def _pressure(self, rpm, pm, m_cyc, lam, spark, cr, heat_frac, want_knock=False, octane=98.0, burn=None):
        """Cylinder 1's pressure over the cycle (rows: rpm), its burned fraction, and the knock integral."""
        s, E = self.s, self.E
        th, n = self.th, rpm.size
        V = self.volume(th, cr)
        pex = E.e.exhaust_back_pressure
        afr = E.fuel.afr * lam
        Q = heat_frac * m_cyc / afr * E.fuel.lhv * np.minimum(1.0, 1.0 / lam)
        Q = Q * np.clip(1.0 - 0.9 * (lam - 0.90) ** 2, 0.7, 1.0)     # same lambda efficiency as the mean model
        xb = np.broadcast_to(self.wiebe(th, spark, burn), (n, th.size))
        ivc, evo = -180 + s.ivc_abdc, 180 - s.evo_bbdc
        P = np.empty((n, th.size))
        P[:, th < -180] = pm[:, None]                                   # intake stroke
        P[:, (th >= -180) & (th <= ivc)] = pm[:, None]                  # still filling until IVC
        k0 = int(np.searchsorted(th, ivc)); k1 = int(np.searchsorted(th, evo))
        p = pm.copy(); g = s.gamma
        T_ivc = E.Tm + s.t_ivc_rise
        knock = np.zeros(n); Tu = np.full(n, T_ivc)
        for k in range(k0, k1):
            V1, V2 = V[k], V[k + 1]
            dQ = Q * (xb[:, k + 1] - xb[:, k])
            # trapezoid on dp = (g-1)/V dQ - g p/V dV, written for p2
            Vm = 0.5 * (V1 + V2)
            p2 = (p * (1 - g * (V2 - V1) / (2 * Vm)) + (g - 1) * dQ / Vm) / (1 + g * (V2 - V1) / (2 * Vm))
            if want_knock:
                Tu = T_ivc * (np.maximum(p2, 1.0) / pm) ** ((g - 1) / g)
                tau_ms = 17.68 * (octane / 100) ** 3.402 * (p2 / 101325.0) ** -1.7 * np.exp(3800.0 / Tu)
                knock += np.where(xb[:, k] < 0.98, self.d / (6.0 * rpm) * 1e3 / tau_ms, 0.0)
            p = p2
            P[:, k + 1] = p
        evo_p = P[:, k1]
        tail = (th > evo) & (th < 180)
        P[:, tail] = pex + (evo_p[:, None] - pex) * np.exp(-(th[tail] - evo) / s.blowdown_deg)
        P[:, th >= 180] = pex                                           # exhaust stroke
        # valve overlap: the intake side sees exhaust pressure easing to plenum over the first 20 deg
        ov = th < -340
        P[:, ov] = pex + (pm[:, None] - pex) * ((th[ov] + 360) / 20.0)
        return P, V, xb, knock

    def _work(self, P, V, lo=-180.0, hi=180.0):
        sel = (self.th >= lo) & (self.th <= hi)
        Vs = V[sel]
        return _trap(P[:, sel], Vs, axis=1)

    def heat_fraction(self, rpm, pm, m_cyc, lam):
        """Fitted per rpm at the base settings so the gross work equals the mean-value model's."""
        rpm = np.atleast_1d(rpm)
        key = (tuple(np.round(rpm, 3)), tuple(np.round(pm, 1)), float(np.mean(lam)), self.cr_base, self.s.gamma)
        if key in self._cal:
            return self._cal[key]
        E = self.E
        m_flow = m_cyc * rpm * self.ncyl / 120.0
        target = E.indicated_torque(rpm, m_flow, lam) * 4 * np.pi / self.ncyl
        spark = self.mbt(self.cr_base, self.burn_base)
        P0, V, _, _ = self._pressure(rpm, pm, m_cyc, lam, spark, self.cr_base, 0.0, burn=self.burn_base)
        P1, _, _, _ = self._pressure(rpm, pm, m_cyc, lam, spark, self.cr_base, 1.0, burn=self.burn_base)
        W0, W1 = self._work(P0, V), self._work(P1, V)
        f = (target - W0) / np.maximum(W1 - W0, 1e-9)
        self._cal[key] = f
        return f

    def mbt(self, cr=None, burn=None, rpm=9000.0):
        """Best spark (most gross work) for the burn duration, by a sweep (one row per spark)."""
        cr, burn = cr or self.cr_base, burn or self.s.burn_deg
        key = ("mbt", cr, burn, self.s.wiebe_a, self.s.wiebe_m)
        if key not in self._cal:
            sp = np.arange(0.0, 71.0, 1.0)
            r = np.full(sp.size, rpm); m, pm, _, mc = self._air(r, 1.0)
            W = self._work(*self._pressure(r, pm, mc, np.ones(sp.size), sp, cr, 0.6, burn=burn)[:2])
            self._cal[key] = float(sp[int(np.argmax(W))])
        return self._cal[key]

    # ------------------------------------------------------------ results
    def run(self, rpm, throttle=1.0, lam=None, full=True, spark=None):
        """The cycle at each rpm (array). full=True adds the crank-angle traces of the first rpm.
        spark: one spark advance per rpm row, instead of the settings' (for sweeps)."""
        E, s = self.E, self.s
        rpm = np.atleast_1d(np.asarray(rpm, float))
        cr = s.compression_ratio or self.cr_base
        if lam is None:
            lam = E.e.lambda_wot if throttle >= 0.85 else E.e.lambda_part
        lamv = np.full(rpm.shape, float(lam))
        m, pm, choked, mc = self._air(rpm, throttle)
        f = self.heat_fraction(rpm, pm, mc, lamv)
        if spark is None:
            spark = s.spark_btdc if s.spark_btdc is not None else self.mbt(cr)
        octane = s.octane or OCTANE.get(E.fuel.name if hasattr(E.fuel, "name") else "gasoline", 93.0)
        P, V, xb, knock = self._pressure(rpm, pm, mc, lamv, spark, cr, f, want_knock=True, octane=octane)
        Wg = self._work(P, V)                                      # gross, per cylinder per cycle
        Wn = _trap(np.concatenate([P, P[:, :1]], axis=1), np.concatenate([V, V[:1]]), axis=1)     # net: the closed loop
        T_ind = Wg * self.ncyl / (4 * np.pi)
        T_net = Wn * self.ncyl / (4 * np.pi)
        T_fric = E.friction_torque(rpm)
        T_b = (T_net - T_fric) * E.e.torque_scale
        T_b = np.where(rpm > E.e.rev_limit * 1.002, 0.0, T_b)
        Pw = T_b * omega(rpm)
        mf = E.e.fuel_scale * m / (E.fuel.afr * lamv)
        m_tot = mc * (1 + 1 / (E.fuel.afr * lamv)) / (1 - s.residual)
        Tgas = P * V[None, :] / (m_tot[:, None] * R_AIR)
        ipk = np.argmax(P, axis=1)
        k_evo = int(np.searchsorted(self.th, 180 - s.evo_bbdc))
        egt = Tgas[:, k_evo] * (E.e.exhaust_back_pressure / P[:, k_evo]) ** ((s.gamma - 1) / s.gamma)
        out = {"rpm": rpm, "throttle": float(throttle), "lambda": lamv, "spark_btdc": np.asarray(spark, float) if np.ndim(spark) else float(spark), "mbt_btdc": self.mbt(cr),
               "compression_ratio": float(cr), "map": pm, "choked": choked, "m_air": m, "m_cyl_mg": mc * 1e6,
               "heat_fraction": f, "imep_gross_bar": Wg / self.Vs / 1e5, "imep_net_bar": Wn / self.Vs / 1e5,
               "bmep_bar": T_b * 4 * np.pi / E.Vd / 1e5, "fmep_bar": E.fmep(rpm) / 1e5,
               "torque": T_b, "T_ind": T_ind, "T_net": T_net, "T_fric": T_fric, "power": Pw, "power_hp": Pw / 745.7,
               "m_fuel": mf, "bsfc_g_kwh": np.where(Pw > 500, mf * 3.6e9 / np.maximum(Pw, 1.0), np.nan),
               "eta_brake": np.where(mf > 0, Pw / np.maximum(mf * E.fuel.lhv, 1e-9), np.nan),
               "p_max_bar": P.max(axis=1) / 1e5, "p_max_atdc": self.th[ipk], "T_max_K": Tgas.max(axis=1),
               "egt_K": egt, "knock": knock, "knocks": knock >= 1.0}
        if full:
            out.update(self.traces(rpm[0], P[0], V, xb[0], Tgas[0]))
        return out

    def traces(self, rpm, P, V, xb, Tg):
        """Crank-angle traces of cylinder 1, and the crank torque of all four."""
        th = self.th
        x, dx, ddx = self.stroke_pos(th)
        li, le = self.lifts(th)
        p0 = self.E.p0
        Tg1 = (P - p0) * self.Ap * dx                              # cylinder 1's gas torque [N m]
        w = float(omega(rpm))
        Ti1 = -self.s.m_recip * w * w * ddx * dx                   # its reciprocating inertia torque
        n = th.size
        shift = lambda a, deg: np.roll(a, int(round(deg / self.d)) % n)
        gas = sum(shift(Tg1, FIRE_AT[c]) for c in FIRING)
        inert = sum(shift(Ti1, FIRE_AT[c]) for c in FIRING)
        return {"theta": th, "p_bar": P / 1e5, "V_cc": V * 1e6, "x_mm": x * 1e3, "burned": xb, "T_gas_K": Tg,
                "lift_in_mm": li * 1e3, "lift_ex_mm": le * 1e3, "torque_gas_cyl1": Tg1, "torque_gas": gas,
                "torque_inertia": inert, "torque_shaft": gas + inert - float(self.E.friction_torque(rpm)),
                "fire_at": {str(c): FIRE_AT[c] for c in FIRING}, "firing_order": list(FIRING),
                "conrod_mm": self.s.conrod * 1e3, "bore_mm": self.B * 1e3, "stroke_mm": self.L * 1e3,
                "vc_cc": self.Vs / ((self.s.compression_ratio or self.cr_base) - 1) * 1e6}

    def spark_sweep(self, rpm, throttle=1.0, lam=None, sparks=np.arange(0.0, 56.0, 2.5)):
        """Brake torque and knock at one rpm against the spark advance."""
        sparks = np.asarray(sparks, float)
        r = self.run(np.full(sparks.size, float(rpm)), throttle, lam, full=False, spark=sparks)
        return {"spark": sparks, "torque": r["torque"], "knock": r["knock"]}
