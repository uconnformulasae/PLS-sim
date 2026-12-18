"""Smooth, symbolic (CasADi) chassis equations for minimum-lap-time optimal control.

Step 1 of moving the predictive lap simulation from quasi-steady states to a multibody
optimal-control problem. This is the same physics as ``multibody.Chassis`` (non-dynamic-tire
path) rewritten so a gradient-based NLP solver (IPOPT) can use it:

* **Path coordinates.** Position is the lateral offset ``n`` (+ left) and heading error ``xi``
  from the track centerline instead of world X, Y, psi, so the model can be integrated in
  distance ``s``: dx/ds = (dx/dt) / s_dot, lap time = integral of 1/s_dot ds.
* **No sharp corners.** Every ``max``, ``min``, ``abs``, sign switch and clamp of the original
  is replaced with a smooth stand-in (``_smax`` / ``_smin`` / ``tanh``), with widths set in
  ``Smoothing``. Where nothing is near a switch the result matches ``Chassis._rhs``.
* **Drive and brake are separate inputs** (``F_drive``, ``F_brake`` >= 0) instead of one signed
  ``Fx_cmd``, so the anti-squat / anti-dive switch is a smooth function of the inputs.
* **Load transfer is algebraic, not lagged.** ``Chassis`` uses the previous step's total Fx,
  ax, ay and front Fy for the wheel loads. Here those four values are algebraic variables
  ``z`` with residual ``g(x, u, z) = 0`` (an index-1 DAE); an OCP enforces g = 0 at every node,
  and ``solve_algebraic`` finds them for a given state.
* **Aero surrogate.** ``AeroModel.evaluate`` is numpy code with clips, so it is fitted once to a
  polynomial in ride heights, body slip, path curvature and roll (``aero_fit``), scaled by q.
  DRS (closed) and crosswind are not included yet.

Inputs ``u``: steer ``delta`` [rad], ``F_drive`` [N] (rear axle, shared by remaining grip as in
``Chassis``), ``F_brake`` [N] (fixed bias). Algebraic ``z``: ``Fx_sum, ax, ay, Fy_front``.
States ``x``: ``n, xi, u, v, r, z, zd, theta, thetad, phi, phid, alpha_fl, alpha_fr,
alpha_rl, alpha_rr`` (ISO 8855 signs, same as ``Chassis``).

Not yet included (later steps): unsprung heave DOFs, hardpoint kinematic maps, MF 6.1 combined
slip, torque-level powertrain, wheel spin. Tires: ``pacejka_simple`` with
``cornering_stiffness_per_load`` (the ``Chassis`` fast path) or MF 6.1 (pure-slip MF forces and peak
factors from ``mf61_sym``, friction ellipse for combined slip, as ``Chassis`` does).
"""
from __future__ import annotations

import dataclasses as dc
import itertools
import math

import casadi as ca
import numpy as np

from .units import G0

X_NAMES = ("n", "xi", "u", "v", "r", "z", "zd", "theta", "thetad", "phi", "phid",
           "alpha_fl", "alpha_fr", "alpha_rl", "alpha_rr")
U_NAMES = ("delta", "F_drive", "F_brake")
Z_NAMES = ("Fx_sum", "ax", "ay", "Fy_front")


@dc.dataclass
class Smoothing:
    """Widths of the smooth stand-ins. Smaller = closer to the sharp model, stiffer for the solver."""
    force: float = 5.0       # N: wheel-load floor, drive/brake split, |Fy|
    ratio: float = 1e-2      # -: friction-ellipse ratios and clamps
    angle: float = 1e-3      # rad: sign of the slip angle (camber side)
    speed: float = 0.05      # m/s: speed floors


def _smax(a, b, e):
    return 0.5 * (a + b + ca.sqrt((a - b) ** 2 + e * e))


def _smin(a, b, e):
    return 0.5 * (a + b - ca.sqrt((a - b) ** 2 + e * e))


def _sabs(x, e):
    return ca.sqrt(x * x + e * e)


def _sclip(x, lim, e):
    return _smin(_smax(x, -lim, e), lim, e)


# --------------------------------------------------------------------------- road
ROAD_NAMES = ("grade", "bank", "grip")
ROAD_FLAT = (0.0, 0.0, 1.0)


def road_gravity(road, xi):
    """Gravity in the car's road-plane axes for ``road`` = (grade dz/ds [+ uphill], bank [rad, + left
    edge lower], surface grip multiplier) and heading error ``xi``: (gx forward, gy left, gz into the
    road, grip). The road is a plane tilted by the local grade and banking; the change of slope along
    the lap (crests, dips, twist) is not modeled."""
    grade, bank = road[0], road[1]
    cg = 1.0 / ca.sqrt(1.0 + grade * grade)
    gt = -G0 * grade * cg                           # along the track
    gn = G0 * ca.sin(bank) * cg                     # across it, + left
    return (gt * ca.cos(xi) + gn * ca.sin(xi), -gt * ca.sin(xi) + gn * ca.cos(xi), G0 * ca.cos(bank) * cg, road[2])


def road_functions(model, x, u, z, k, road, exprs):
    """Attach the model's CasADi Functions: ``<name>_road(x, u, z, kappa, road)`` and the flat-road
    ``<name>(x, u, z, kappa)`` (road = ROAD_FLAT). ``exprs``: {name: (outputs, output names)}."""
    names = ["x", "u", "z", "kappa"]
    flat = ca.DM(ROAD_FLAT)
    for nm, (outs, onames) in exprs.items():
        f = ca.Function(nm + "_road", [x, u, z, k, road], outs, names + ["road"], onames)
        setattr(model, nm + "_road", f)
        res = f(x, u, z, k, flat)
        setattr(model, nm, ca.Function(nm, [x, u, z, k], list(res) if isinstance(res, (list, tuple)) else [res],
                                       names, onames))


# --------------------------------------------------------------------------- aero surrogate
_EVEN = ("1", "zf", "zr", "zf^2", "zf*zr", "zr^2", "beta^2", "beta*kappa", "kappa^2", "sat(zf)", "sat(zr)", "sat(pitch)")
_ODD = ("beta", "kappa", "phi")


def _even_feats(zf, zr, beta, kap, mod=np, sat=None):
    """Quadratic surface in the attitude, plus smooth saturating terms (s tanh(x / s)) on the ride heights and pitch
    when the aero model holds its CFD attitude map beyond the runs' range (sat = (drop scale, pitch scale, wheelbase))."""
    one = zf * 0 + 1
    f = [one, zf, zr, zf * zf, zf * zr, zr * zr, beta * beta, beta * kap, kap * kap]
    if sat:
        sz, sp, L = sat
        f += [sz * mod.tanh(zf / sz), sz * mod.tanh(zr / sz), sp * mod.tanh((zf - zr) / L / sp)]
    return f


def _odd_feats(beta, kap, phi):
    return [beta, kap, phi]


def fit_aero(chassis, v_ref=20.0, zf_range=0.03, zr_range=0.03, beta_deg=6.0, kappa_max=0.12, phi_deg=2.0, n=5):
    """Least-squares fit of the aero loads / q on a grid of attitudes, sampled through
    ``Chassis._aero`` so the signs and turn-relative handling are exactly the transient model's.

    Downforce F, drag D, pitching moment M_cg and drag moment Dz are even in (beta, kappa)
    (quadratic surface in zf, zr, beta, kappa); side force Fy, yaw moment Mz and roll moment Mx
    are odd (linear in beta, kappa, phi). Returns coefficients and the fit error."""
    q = 0.5 * chassis.veh.aero_model.rho * v_ref ** 2
    grid = itertools.product(np.linspace(-zf_range, zf_range, n), np.linspace(-zr_range, zr_range, n),
                             np.radians(np.linspace(-beta_deg, beta_deg, n)),
                             np.linspace(-kappa_max, kappa_max, n), np.radians(np.linspace(-phi_deg, phi_deg, 3)))
    rows = []
    for zf, zr, be, kap, ph in grid:
        u, vy = v_ref * math.cos(be), v_ref * math.sin(be)
        r = kap * u
        a, b = chassis.a, chassis.b
        th = (zf - zr) / (a + b)
        z = zf - a * th
        y = [0.0, 0.0, 0.0, u, vy, r, z, 0.0, th, 0.0, ph, 0.0, 0, 0, 0, 0]
        out, _, beta = chassis._aero(y, 0.0, 0.0)
        D, Fy, Mz, Mx, Mcg, Dz, Fa = out
        rows.append((zf, zr, beta, r / max(u, 0.5), ph, Fa / q, D / q, Mcg / q, Dz / q, Fy / q, Mz / q, Mx / q))
    R = np.array(rows)
    zf, zr, be, kap, ph = R[:, :5].T
    AM = chassis.veh.aero_model
    sat = (1.25 * AM.att_lim[0], 1.25 * AM.att_lim[1], chassis.a + chassis.b) if getattr(AM, "att", None) and AM.att_lim[0] > 0 else None
    Ae = np.column_stack(_even_feats(zf, zr, be, kap, np, sat))
    Ao = np.column_stack(_odd_feats(be, kap, ph))
    coef, err = {}, {}
    for j, name in enumerate(("F", "D", "M_cg", "Dz")):
        yv = R[:, 5 + j]
        c, *_ = np.linalg.lstsq(Ae, yv, rcond=None)
        coef[name] = c
        err[name] = float(np.max(np.abs(Ae @ c - yv)) / max(np.max(np.abs(yv)), 1e-9))
    for j, name in enumerate(("Fy", "Mz", "Mx")):
        yv = R[:, 9 + j]
        c, *_ = np.linalg.lstsq(Ao, yv, rcond=None)
        coef[name] = c
        err[name] = float(np.max(np.abs(Ao @ c - yv)) / max(np.max(np.abs(yv)), 1e-9))
    return {"coef": coef, "max_rel_err": err, "v_ref": v_ref, "even_terms": _EVEN if sat else _EVEN[:9], "odd_terms": _ODD,
            "sat": sat}


def aero_from_fit(fit, rho, u, v, r, zf, zr, ph, eps_speed=0.05):
    """Aero tuple (D, Fy, Mz, Mx, M_cg, Dz, F) from a ``fit_aero`` surrogate. zf, zr: body drop at
    the front / rear axle [m, + down]; ph roll [rad]. Mx is about the roll axis, as in ``Chassis``."""
    c = fit["coef"]
    us = _smax(u, 0.5, eps_speed)
    q = 0.5 * rho * (u * u + v * v)
    beta = ca.atan2(v, _smax(u, 0.1, eps_speed))
    kap = r / us
    fe = _even_feats(zf, zr, beta, kap, ca, fit.get("sat"))
    fo = _odd_feats(beta, kap, ph)
    ev = {nm: q * sum(float(ci) * f for ci, f in zip(c[nm], fe)) for nm in ("F", "D", "M_cg", "Dz")}
    od = {nm: q * sum(float(ci) * f for ci, f in zip(c[nm], fo)) for nm in ("Fy", "Mz", "Mx")}
    return [ev["D"], od["Fy"], od["Mz"], od["Mx"], ev["M_cg"], ev["Dz"], ev["F"]]


# --------------------------------------------------------------------------- model
class ChassisModel:
    """CasADi version of ``multibody.Chassis`` (see module docstring).

    Functions (all CasADi ``Function``, call with numbers or symbols):
        f_time(x, u, z, kappa)  -> (xdot, g)          time derivatives and algebraic residual
        f_space(x, u, z, kappa) -> (dxds, dtds, g)    the same per meter of centerline
        outputs(x, u, z, kappa) -> dict of Fz, Fx, Fy, util (4 each), s_dot, downforce, drag
        f_time_aero(x, u, z, kappa, aero) -> (xdot, g)  with the aero tuple supplied (for tests)
    ``kappa`` is the centerline curvature at the current s [1/m, + left]. These are on a flat road
    with grip 1; ``f_time_road``, ``f_space_road`` and ``outputs_road`` take a fifth argument
    ``road`` = (grade, bank, grip) at the current s (see ``road_gravity``)."""

    nx, nu, nz = len(X_NAMES), len(U_NAMES), len(Z_NAMES)
    x_names, u_names, z_names = X_NAMES, U_NAMES, Z_NAMES

    def __init__(self, veh, sigma=0.30, smoothing: Smoothing | None = None, chassis=None, aero_fit=None):
        from .multibody import Chassis
        self.ch = chassis if chassis is not None else Chassis(veh, sigma=sigma)
        self.veh = veh
        self.sm = smoothing or Smoothing()
        self._mf = None
        if not self.ch.fast:
            if not self.ch.mf:
                raise NotImplementedError("chassis_sym needs the pacejka_simple tire with "
                                          "cornering_stiffness_per_load set, or an MF 6.1 tire")
            from .mf61_sym import MF61TireSym
            self._mf = MF61TireSym(veh.tire, eps_sign=self.sm.angle, eps_ratio=self.sm.ratio)
            self._mf_lon = not veh.tire.no_longitudinal
            self._mux = veh.mux
        self.aero_fit = aero_fit or fit_aero(self.ch)
        self.notes = list(self.ch.notes) + ["chassis_sym: DRS closed, no crosswind in the aero surrogate"]
        x = ca.SX.sym("x", self.nx)
        u = ca.SX.sym("u", self.nu)
        z = ca.SX.sym("z", self.nz)
        k = ca.SX.sym("kappa")
        aero_in = ca.SX.sym("aero", 7)
        road = ca.SX.sym("road", 3)
        xd, g, out = self._equations(x, u, z, k, self._aero_sym(x), road)
        sdot = out["s_dot"]
        road_functions(self, x, u, z, k, road, {
            "f_time": ([xd, g], ["xdot", "g"]),
            "f_space": ([xd / sdot, 1 / sdot, g], ["dxds", "dtds", "g"]),
            "outputs": (list(out.values()), list(out))})
        xd2, g2, _ = self._equations(x, u, z, k, [aero_in[i] for i in range(7)], ca.DM(ROAD_FLAT))
        self.f_time_aero = ca.Function("f_time_aero", [x, u, z, k, aero_in], [xd2, g2])
        self._g_root = ca.Function("g_root", [z, ca.vertcat(x, u, k, road)], [g])
        self._root = ca.rootfinder("alg", "newton", self._g_root, {"abstol": 1e-8})

    # ------------------------------------------------------------------ helpers
    def solve_algebraic(self, x, u, kappa=0.0, z0=None, road=ROAD_FLAT):
        """Consistent algebraic values z (total Fx, ax, ay, front Fy) for a state and input."""
        if z0 is None:
            uu, rr = float(x[2]), float(x[4])
            z0 = [0.0, 0.0, uu * rr, self.ch.m * uu * rr * self.ch.b / self.ch.L]
        return np.asarray(self._root(z0, ca.vertcat(ca.DM(x), ca.DM(u), kappa, ca.DM(road)))).ravel()

    @staticmethod
    def x_from_chassis(y, n=0.0, xi=0.0):
        """Map a ``Chassis`` state (X, Y, psi, u, v, r, z, zd, th, thd, ph, phd, alpha x4) to x."""
        return np.r_[n, xi, np.asarray(y, float)[3:16]]

    def _aero_sym(self, x):
        """Aero tuple (D, Fy, Mz, Mx, M_cg, Dz, F) from the fitted surrogate."""
        zh, th = x[5], x[7]
        return aero_from_fit(self.aero_fit, self.veh.aero_model.rho, x[2], x[3], x[4],
                             zh + self.ch.a * th, zh - self.ch.b * th, x[9], self.sm.speed)

    def _tire(self, al, fz, gam, grip=1.0):
        """Smooth version of ``Chassis._fy`` + ``_fxmax`` for the simple tire: (pure lateral force, peak
        lateral force, peak longitudinal force). ``grip`` scales the friction (the cornering stiffness stays)."""
        lam, mu0, mufz, fz0, gopt, kg, cpl, mux = self.ch.tp
        e = self.sm.ratio
        mu = lam * (mu0 + mufz * (fz - fz0))
        if gopt is not None and kg is not None:
            mu = mu * _smax(1.0 - kg * (gam - gopt) ** 2, 0.3, e)
        mu = _smax(mu, 0.05, e) * grip
        C = 1.4
        B = cpl / (C * mu)
        D = mu * fz
        Dmax = _smax(D, 1.0, self.sm.force)
        return D * ca.sin(C * ca.atan(B * al)), Dmax, mux * Dmax

    def _tire_mf(self, al, fz, lean_deg, grip, p, side=1.0):
        """MF 6.1 (``mf61_sym``), as ``Chassis._fy_mf`` / ``_fxmax``: pure lateral force at the signed slip
        angle with the wheel's physical inclination (camber thrust follows the lean, continuous through
        alpha = 0; right-side tires mirrored, ``side`` = -1), peak |Dy|; longitudinal peak |Dx| (or mux_over_muy x |Dy| for a cornering-only .tir).
        Combined slip stays the friction ellipse of the axle model."""
        t, sm = self._mf, self.sm
        g = t.sK * t.thrust_sign * lean_deg * (math.pi / 180.0)
        fy0, py = t.m.fy0(side * al, fz, side * g, p, parts=True, mu_scale=grip)
        Dmax = _smax(_sabs(py["Dy"], 1.0), 1.0, sm.force)
        if self._mf_lon:
            _, px = t.m.fx0(0.0, fz, g, p, parts=True, mu_scale=grip)
            fxmax = _smax(_sabs(px["Dx"], 1.0), 1.0, sm.force)
        else:
            fxmax = self._mux * Dmax
        return side * t.sK * fy0, Dmax, fxmax

    # ------------------------------------------------------------------ equations
    def _equations(self, x, uin, zalg, kc, aero, road):
        ch, sm = self.ch, self.sm
        gx, gy, gz, grip = road_gravity(road, x[1])
        eF, eR = sm.force, sm.ratio
        n, xi, u, v, r = x[0], x[1], x[2], x[3], x[4]
        zh, zd, th, thd, ph, phd = x[5], x[6], x[7], x[8], x[9], x[10]
        al = [x[11 + i] for i in range(4)]
        delta, Fd, Fb = uin[0], uin[1], uin[2]
        Fx_sum, ax_a, ay_a, Fyf_a = zalg[0], zalg[1], zalg[2], zalg[3]
        a, b, tf, tr, L = ch.a, ch.b, ch.tf, ch.tr, ch.L
        us = _smax(u, 0.5, sm.speed)

        # suspension forces and roll moments (axle totals)
        zfb, zrb = zh + a * th, zh - b * th
        Sf = ch.Kf_ax * zfb + ch.Cf_ax * (zd + a * thd)
        Sr = ch.Kr_ax * zrb + ch.Cr_ax * (zd - b * thd)
        Mf = ch.Kphf * ph + ch.Cphf * phd
        Mr = ch.Kphr * ph + ch.Cphr * phd
        # anti jacking: drive / brake parts of the total longitudinal force, smoothly separated
        Fneg, Fpos = _smin(Fx_sum, 0.0, eF), _smax(Fx_sum, 0.0, eF)
        lt_b, lt_d = -Fneg * ch.h / L, -Fpos * ch.h / L
        Jf = ch.anti["anti_dive"] * lt_b
        Jr = -(ch.anti["anti_lift"] * lt_b + ch.anti["anti_squat"] * lt_d)
        dWu = 2 * (ch.muf + ch.mur) * ax_a * ch.hu / L
        Fyr_a = ch.m * ay_a - Fyf_a
        dLf = Mf / tf + Fyf_a * ch.rcf0 / tf + 2 * ch.muf * ay_a * ch.hu / tf
        dLr = Mr / tr + Fyr_a * ch.rcr0 / tr + 2 * ch.mur * ay_a * ch.hu / tr
        Wf = ch.Wf0 + Sf + Jf - dWu + 2 * ch.muf * (gz - G0)      # unsprung weight on a slope
        Wr = ch.Wr0 + Sr + Jr + dWu + 2 * ch.mur * (gz - G0)
        Fz = [_smax(Wf / 2 - dLf, 0.0, eF), _smax(Wf / 2 + dLf, 0.0, eF),
              _smax(Wr / 2 - dLr, 0.0, eF), _smax(Wr / 2 + dLr, 0.0, eF)]

        pos = ((a, tf / 2), (a, -tf / 2), (-b, tr / 2), (-b, -tr / 2))
        trav = (zfb - ph * tf / 2, zfb + ph * tf / 2, zrb - ph * tr / 2, zrb + ph * tr / 2)
        cd, sd = ca.cos(delta), ca.sin(delta)
        dal, w = [], []
        for i in range(4):
            xi_, yi = pos[i]
            vxw, vyw = us - r * yi, v + r * xi_
            front = i < 2
            if front:
                vxw, vyw = vxw * cd + vyw * sd, -vxw * sd + vyw * cd
            vxs = _smax(vxw, 0.5, sm.speed)
            ak = -ca.atan2(vyw, vxs)
            dal.append(vxs / ch.sigma * (ak - al[i]))
            cam = (ch.cf0 + ch.gcf * trav[i]) if front else (ch.cr0 + ch.gcr * trav[i])
            lean = (cam if yi > 0 else -cam) - ph * (180.0 / math.pi)
            sf = ca.tanh(al[i] / sm.angle)
            pr = self.veh.p_f if i < 2 else self.veh.p_r
            if self._mf is not None:
                fy0, Dmax, fxmax = self._tire_mf(al[i], Fz[i], lean, grip, pr, 1.0 if yi > 0 else -1.0)
            else:
                fy0, Dmax, fxmax = self._tire(al[i], Fz[i], -lean * sf, grip)
            rl = _smin(_sabs(fy0, eF) / Dmax, 1.0, eR)
            fx_lim = fxmax * _smax(ca.sqrt(_smax(1.0 - rl * rl, 0.0, eR)), 0.05, eR)
            w.append((fy0, Dmax, fxmax, fx_lim))
        # drive on the rear axle shared by the grip left; brakes by the fixed bias
        sh = w[2][3] / (w[2][3] + w[3][3])
        bias = ch.bias
        fx_d = (-Fb * bias / 2, -Fb * bias / 2, Fd * sh - Fb * (1 - bias) / 2, Fd * (1 - sh) - Fb * (1 - bias) / 2)
        Fxb = Fyb = Mz = Fy_front = 0
        Fx_w, Fy_w, util = [], [], []
        for i in range(4):
            xi_, yi = pos[i]
            fy0, Dmax, fxmax, fx_lim = w[i]
            fx = _sclip(fx_d[i], fx_lim, eF)
            uu = _smin(_sabs(fx, eF) / fxmax, 1.0, eR)
            cap = Dmax * ca.sqrt(_smax(1.0 - uu * uu, 0.0, eR))
            fy = fy0 * _smin(1.0, cap / _sabs(fy0, eF), eR)
            if i < 2:
                fbx, fby = fx * cd - fy * sd, fx * sd + fy * cd
                Fy_front = Fy_front + fby
            else:
                fbx, fby = fx, fy
            Fxb, Fyb = Fxb + fbx, Fyb + fby
            Mz = Mz + xi_ * fby - yi * fbx
            Fx_w.append(fx); Fy_w.append(fy)
            util.append(ca.sqrt((fx / fxmax) ** 2 + (fy / Dmax) ** 2))

        # body (same as Chassis._body)
        D, Fya, Mza, Mxa, Mcg, Dz, Fa = aero
        # gravity along (gx) and across (gy) the road moves the car; the loads and the roll moment see
        # the specific force (acceleration less gravity), which is what ax_a, ay_a hold
        RR = ch.crr * (ch.m * gz + Fa)
        du = (Fxb - D - RR) / ch.m + v * r + gx
        dv = (Fyb + Fya) / ch.m - us * r + gy
        dr = (Mz + Mza) / ch.Iz
        ay_s = dv + us * r - gy
        arm = ch.hs - ch.h_ra
        zdd = (Fa - Sf - Sr - Jf - Jr + ch.ms * (gz - G0)) / ch.ms
        thdd = (Mcg - (Dz - D * ch.hs) - (Fxb - RR) * ch.hs - (Sf + Jf) * a + (Sr + Jr) * b) / ch.Iy
        phdd = (ch.ms * ay_s * arm + ch.ms * gz * arm * ph - Mf - Mr + Mxa) / ch.Ix
        # path kinematics
        sdot = (u * ca.cos(xi) - v * ca.sin(xi)) / (1 - n * kc)
        dn = u * ca.sin(xi) + v * ca.cos(xi)
        dxi = r - kc * sdot
        xdot = ca.vertcat(dn, dxi, du, dv, dr, zd, zdd, thd, thdd, phd, phdd, *dal)
        g = ca.vertcat(Fx_sum - Fxb, ax_a - (du - v * r - gx), ay_a - ay_s, Fyf_a - Fy_front)
        out = {"Fz": ca.vertcat(*Fz), "Fx": ca.vertcat(*Fx_w), "Fy": ca.vertcat(*Fy_w),
               "util": ca.vertcat(*util), "s_dot": sdot, "downforce": Fa, "drag": D}
        return xdot, g, out
