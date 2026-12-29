"""Full-car multibody model: 6-DOF sprung body + four suspension corners, assembled by Kane's method.

Roadmap steps B4 (six-degree-of-freedom sprung body with the full rigid-body equations) and the
first part of B5/B6 (suspension as kinematic paths from the hard points, force elements at the
damper). It replaces the small-angle heave / pitch / roll of ``chassis_corner_sym`` with:

Generalized coordinates                                  Generalized speeds u (14)
    r        sprung CG position, world (3)                  v      sprung CG velocity, body axes (3)
    q        body attitude, unit quaternion (4)             w      body angular velocity, body axes (3)
    t_i      wheel travel of each corner, + bump (4)        t_i'   travel rates (4)
                                                            W_i    wheel spin relative to the upright (4)
plus the stretched-string carcass slip states u_x, u_y of each tire (8), as in the corner model.

Each corner's wheel center moves on a path fixed in the body, from the hard-point linkage solution
(``chassis_corner_sym.KinematicMaps``):
    lateral   dy/dt = side * h_rc(t) / (track / 2)     (the contact patch swings about the front-view
                                                        instant center, so the roll center is exact)
    vertical  dz/dt = 1
    longitudinal: the contact patch moves dx/dt = a_cp and the upright pitches beta' rad per meter,
    chosen so a braking force at the patch (outboard brakes) gives the configured anti-dive / anti-lift
    and a drive torque from the inboard differential gives the configured anti-squat.
The roll-center jacking, the anti forces and the unsprung inertia come out of Kane's equations through
the path slopes; none of them is imposed as a formula. Springs (with the motion ratio of the damper
length curve), dampers (dyno curve or bump / rebound coefficients), bump stops and anti-roll bars act
on the travel coordinates; tire forces act at the contact points; gravity acts on every mass; aero
acts on the sprung body.

Reused from the corner model so the two agree at small angles: mass split, inertias, kinematic maps,
spring preload, damping, tire vertical fit, carcass stiffness and relaxation, tire force model, aero
fit and powertrain limits.

Not yet modeled (next roadmap steps): wheel camber/steer inertia of the upright, steering system
compliance (B7), frame flexibility (B8), road profile (flat road only), tire temperature states.
"""
from __future__ import annotations

import dataclasses as dc
import math

import numpy as np

from fsae_vd.tire_dynamic import V_CAMBER, V_CARCASS, W_SLIDE

from .forces import AntiRollBar, BumpStop, Damper, Spring
from .kane import KaneSystem, Part
from .spatial import cross, euler_to_quat, quat_rate, quat_to_euler, quat_to_matrix, skew

G0 = 9.80665
CORNERS = ("fl", "fr", "rl", "rr")
EY = np.array([0.0, 1.0, 0.0])
EZ = np.array([0.0, 0.0, 1.0])
# state layout
I_R, I_Q, I_T, I_U, I_UX, I_UY = 0, 3, 7, 11, 25, 29
NX = 33
NU = 14
U_NAMES = ("delta", "T_drive", "T_brake")


def _sabs(x, e):
    return math.sqrt(x * x + e * e)


@dc.dataclass
class CornerGeom:
    name: str
    side: float                  # +1 left, -1 right
    front: bool
    p0: np.ndarray               # static wheel center in body axes, from the sprung CG
    half_track: float
    rc_int: np.ndarray           # polynomial: integral of rc(t) dt (for the lateral path)
    rc: np.ndarray               # polynomial rc(t)
    a_wc: float                  # longitudinal path slope of the wheel center
    beta: float                  # upright pitch per meter of travel [rad/m]
    mu: float                    # unsprung mass
    I_axle: float                # spin inertia (wheel + share of driveline)
    e_cg: np.ndarray = dc.field(default_factory=lambda: np.zeros(3))   # unsprung CG - wheel center

    def path(self, t):
        """Wheel-center offset d(t), slope d'(t) and curvature d''(t) in body axes."""
        k = self.side / self.half_track
        d = np.array([self.a_wc * t, k * np.polyval(self.rc_int, t), t])
        d1 = np.array([self.a_wc, k * np.polyval(self.rc, t), 1.0])
        d2 = np.array([0.0, k * np.polyval(np.polyder(self.rc), t), 0.0])
        return d, d1, d2


class MultibodyCar:
    """``MultibodyCar(veh)`` for an ``fsae_vd.Vehicle`` / ``fsae_pt.PTVehicle``.

    ``rates(x, u_in)`` -> dx/dt;  ``static_state(speed)`` -> state at the static ride;
    ``simulate(x0, controller, t_end, dt)`` -> (t, X, U, channels DataFrame).
    ``anti=False`` builds the paths without anti geometry (for comparisons)."""

    def __init__(self, veh, corner_model=None, anti=True, damper_curves=None, bump_stops=None, friction=1.0,
                 tire_damping=None, gyroscopic=True):
        from fsae_vd.chassis_corner_sym import CornerChassisModel
        from fsae_vd.tire_dynamic import SteadyForces
        cm = corner_model if corner_model is not None else CornerChassisModel(veh)
        self.cm, self.veh = cm, veh
        self.notes = list(cm.notes)
        self.friction = float(friction)
        self.gyroscopic = bool(gyroscopic)      # wheel spin couples into body roll / pitch / yaw
        self.tire = SteadyForces(veh)
        self.ms = cm.ms
        self.hs = cm.hs
        # sprung inertia: the corner model's Ix, Iy are sprung; its Iz is the whole car -> remove the
        # unsprung masses, which are now separate parts
        Iz_s = cm.Iz - sum(cm.mu[i] * (cm.pos[i][0] ** 2 + cm.pos[i][1] ** 2) for i in range(4))
        if Iz_s < 0.5 * cm.Iz:
            Iz_s = 0.5 * cm.Iz
            self.notes.append("mb car: sprung yaw inertia floored at half the whole-car value")
        self.I_s = np.diag([cm.Ix, cm.Iy, Iz_s])
        self.corners = []
        bias = cm.bias
        for i, nm in enumerate(CORNERS):
            front = i < 2
            km = cm.km[0 if front else 1]
            x_axle, y = cm.pos_s[i]
            R_l0 = cm.S.R0 - cm.dz0[i]
            if not anti:
                a_cp = a_wc = 0.0
            elif front:
                a_cp = cm.tan_dive                      # front: brakes outboard, not driven
                a_wc = a_cp
            else:
                a_cp = -cm.tan_lift                     # rear: brakes at the patch, drive from the chassis
                a_wc = -cm.tan_squat
            beta = (a_wc - a_cp) / R_l0
            self.corners.append(CornerGeom(
                nm, 1.0 if y > 0 else -1.0, front, np.array([x_axle, y, R_l0 - self.hs]), abs(y),
                np.polyint(km.coef["rc"]), km.coef["rc"].copy(), a_wc, beta, cm.mu[i], cm.inertia[i],
                np.array([0.0, 0.0, cm.hu - R_l0])))           # unsprung CG at the configured height
        # force elements per corner
        self.springs = [Spring(cm.k_spring[i // 2], cm.F_pre[i]) for i in range(4)]
        if damper_curves is not None:
            self.dampers = [damper_curves[i // 2] for i in range(4)]
        else:
            self.dampers = [Damper.linear(*cm.c_damp[i // 2]) for i in range(4)]
        self.bump = bump_stops if bump_stops is not None else [None] * 4
        self.arbs = [AntiRollBar(cm.k_arb[0]), AntiRollBar(cm.k_arb[1])]
        self.c_tire = cm.c_tire if tire_damping is None else float(tire_damping)
        self.notes += ["mb car: 6-DOF sprung body (quaternion attitude, gyroscopic terms), Kane's equations",
                       "mb car: wheel centers on hard-point paths; jacking and anti from the path slopes",
                       f"mb car: dampers {self.dampers[0].source}; bump stops "
                       f"{'none' if self.bump[0] is None else 'ASSUMED rates'}"]

    # ------------------------------------------------------------------ states
    def static_state(self, speed=0.0, yaw=0.0):
        x = np.zeros(NX)
        x[I_R:I_R + 3] = [0.0, 0.0, self.hs]
        x[I_Q:I_Q + 4] = euler_to_quat(0.0, 0.0, yaw)
        x[I_U] = speed
        for i in range(4):
            Re = self.cm.S.R0 - self.cm.rr_frac * self.cm.dz0[i]
            x[I_U + 10 + i] = speed / Re
        return x

    # ------------------------------------------------------------------ equations
    def _evaluate(self, x, u_in, want_channels=False):
        cm = self.cm
        r, q = x[I_R:I_R + 3], x[I_Q:I_Q + 4]
        q = q / np.linalg.norm(q)
        trav, uu = x[I_T:I_T + 4], x[I_U:I_U + NU]
        vb, w = uu[0:3], uu[3:6]
        td, Om = uu[6:10], uu[10:14]
        cux, cuy = x[I_UX:I_UX + 4], x[I_UY:I_UY + 4]
        delta, Td_in, Tb_in = float(u_in[0]), float(u_in[1]), float(u_in[2])
        R = quat_to_matrix(q)
        g_b = R.T @ np.array([0.0, 0.0, -G0])
        up_b = R.T @ EZ
        sysk = KaneSystem(NU)

        # ---- sprung body
        Jv = np.zeros((3, NU)); Jv[:, 0:3] = np.eye(3)
        Jw = np.zeros((3, NU)); Jw[:, 3:6] = np.eye(3)
        body = sysk.add(Part("sprung", self.ms, self.I_s, Jv, Jw, cross(w, vb), np.zeros(3), w,
                             force=self.ms * g_b))

        # ---- aero on the body (fit of the corner model; ride heights from the pose)
        phi, theta, psi = quat_to_euler(q)
        aero = self._aero(vb, w, r, R, phi)
        body.force = body.force + aero["F"]
        body.moment = aero["M"]

        # ---- powertrain limits and wheel torques
        bias = cm.bias
        Tb = [Tb_in * bias / 2] * 2 + [Tb_in * (1 - bias) / 2] * 2
        w_axle = 0.5 * (Om[2] + Om[3])
        if cm.pt is not None:
            w_pos = 0.5 * (w_axle + math.sqrt(w_axle ** 2 + cm.sm.wheel_speed ** 2))
            T_hi = float(cm.pt.T_max(w_pos))
            T_lo = float(cm.pt.T_min(w_pos)) * math.tanh(w_pos / 2.0)
            I_dl = float(cm.pt.I_driveline(w_pos))
            T_ax = min(max(Td_in, T_lo), T_hi)
        else:
            T_hi, T_lo, I_dl, T_ax = 1e5, -1e5, 0.0, Td_in

        Fz_all, ch = [], {k: [] for k in ("Fz", "Fx", "Fy", "travel", "camber", "slip_ratio", "slip_angle",
                                           "F_spring", "F_damper", "jack")}
        tire_out = []
        # first pass: vertical loads (needed for the diff split)
        geo = []
        for i, c in enumerate(self.corners):
            d, d1, d2 = c.path(trav[i])
            s = c.p0 + d                                         # wheel center, body axes
            v_wc = vb + cross(w, s) + d1 * td[i]               # body axes
            h_wc = r[2] + (R @ s)[2]
            hdot = (R @ v_wc)[2]
            dz = cm.S.R0 - h_wc / max(up_b[2], 0.5)
            fz_spring = float(np.polyval(cm.fz_coef[i], dz)) if dz > 0 else 0.0
            Fz = max(fz_spring - self.c_tire * hdot, 0.0) if dz > 0 else 0.0
            Fz_all.append(Fz)
            geo.append((d, d1, d2, s, v_wc, dz))
        if getattr(cm, "hub", None) is not None:         # a motor at each driven wheel (fsae_ev hub layouts)
            from fsae_vd.chassis_corner_sym import hub_torques
            Tdrv = hub_torques(cm.hub, T_ax, Fz_all)
        elif getattr(cm, "diff", None) is not None:      # the car's Drexler LSD on the spinning rear wheels
            from fsae_vd.chassis_corner_sym import drexler_torques
            Tdrv = drexler_torques(cm.diff, T_ax, Om[2], Om[3], math.sqrt, math.tanh)
        else:
            sh = Fz_all[2] / (Fz_all[2] + Fz_all[3] + 1.0) if cm.diff_load else 0.5
            Tdrv = [0.0, 0.0, T_ax * sh, T_ax * (1 - sh)]

        dux, duy = np.zeros(4), np.zeros(4)
        for i, c in enumerate(self.corners):
            d, d1, d2, s, v_wc, dz = geo[i]
            km = cm.km[0 if c.front else 1]
            t = trav[i]
            # ---- unsprung mass part (CG at the configured unsprung height, moving with the wheel center)
            su = s + c.e_cg
            Jv = np.zeros((3, NU)); Jv[:, 0:3] = np.eye(3); Jv[:, 3:6] = -skew(su); Jv[:, 6 + i] = d1
            av = (cross(w, vb) + cross(w, cross(w, su)) + 2 * cross(w, d1 * td[i]) + d2 * td[i] ** 2)
            sysk.add(Part(f"unsprung_{c.name}", c.mu, np.zeros((3, 3)), Jv, np.zeros((3, NU)), av,
                          np.zeros(3), w, force=c.mu * g_b))
            # ---- wheel spin part (inertia only; its mass is in the unsprung part)
            steer = (delta if c.front else 0.0) - c.side * math.radians(km.toe(t) - km.toe0)
            cs, ss = math.cos(steer), math.sin(steer)
            xw, yw = np.array([cs, ss, 0.0]), np.array([-ss, cs, 0.0])
            Iw = c.I_axle * np.outer(yw, yw) + 0.5 * c.I_axle * (np.eye(3) - np.outer(yw, yw))
            Jw = np.zeros((3, NU)); Jw[:, 6 + i] = c.beta * EY; Jw[:, 10 + i] = yw
            spin = c.beta * td[i] * EY + Om[i] * yw
            if self.gyroscopic:
                Jw[:, 3:6] = np.eye(3)
                sysk.add(Part(f"wheel_{c.name}", 0.0, Iw, np.zeros((3, NU)), Jw, np.zeros(3), cross(w, spin), w + spin))
            else:
                sysk.add(Part(f"wheel_{c.name}", 0.0, Iw, np.zeros((3, NU)), Jw, np.zeros(3), np.zeros(3), spin))
            if cm.dl_share[i] and I_dl:
                # driveline reflected inertia: adds to the spin only (the crank spins at another speed,
                # so its gyroscopic moment is not that of a wheel)
                sysk.M_add[10 + i, 10 + i] += I_dl * cm.dl_share[i]
            # ---- suspension force elements (generalized forces on the travel)
            L = km.damper_len(t)
            mr = km.mr(t)
            comp = km.L0 - L
            F_spr = self.springs[i].force(comp)
            if self.bump[i] is not None:
                F_spr += self.bump[i].force(comp)
            F_dmp = self.dampers[i].force(mr * td[i])
            sysk.Q[6 + i] -= (F_spr + F_dmp) * mr
            # ---- tire
            Fz = Fz_all[i]
            Rl = cm.S.R0 - max(dz, 0.0)
            Re = cm.S.R0 - cm.rr_frac * max(dz, 0.0)
            delta_c = -Rl * up_b                                   # wheel center -> contact point
            cpt = s + delta_c
            Jc = np.zeros((3, NU)); Jc[:, 0:3] = np.eye(3); Jc[:, 3:6] = -skew(cpt)
            Jc[:, 6 + i] = d1 + c.beta * cross(EY, delta_c)
            Jc[:, 10 + i] = cross(yw, delta_c)
            # ground-plane wheel axes (world), wheel-center velocity (world)
            xw_g = R @ xw; xw_g[2] = 0.0; xw_g /= max(np.linalg.norm(xw_g), 1e-9)
            yw_g = cross(EZ, xw_g)
            v_g = R @ v_wc
            vxw, vyw = float(v_g @ xw_g), float(v_g @ yw_g)
            Ck, Ca = self.tire.stiffness(max(Fz, 1.0))
            kx, ky = cm.kxy[i]
            sx = min(max(Ck / kx, cm.relax_min), 1.0)
            sy = min(max(Ca / ky, cm.relax_min), 1.5)
            avx = max(_sabs(vxw, cm.sm.speed), 1.5)
            dux[i] = Om[i] * Re - vxw - avx / sx * cux[i]
            low = max(1 - (vxw / V_CARCASS) ** 2, 0.0) ** 2                         # near standstill: slide back, carcass damping
            if cm.slip_max > 0:
                dux[i] -= low * W_SLIDE * (cux[i] - sx * min(max(cux[i] / sx, -cm.slip_max), cm.slip_max))
            kap = min(max(cux[i] / sx + low * cm.cx * dux[i] / Ck, -1.0), 3.0)
            alp = math.atan(cuy[i] / sy)
            lean = c.side * (cm.cam0[0 if c.front else 1] + km.camber(t)) - math.degrees(phi)
            if Fz > 1.0 and self.friction > 0:
                lean_r = lean * math.tanh((vxw / V_CAMBER) ** 2)                 # camber thrust needs rolling
                fx, fy = self.tire.forces_lean(kap, alp, Fz, lean_r, c.side, cm.p[i], cm.mu_T * self.friction)
            else:
                fx = fy = 0.0
            F_world = fx * xw_g + fy * yw_g + Fz * EZ
            sysk.add_point_force(Jc, R.T @ F_world)
            # wheel torques on the spin coordinate (drive also works on the travel through beta)
            wdir = math.tanh(Om[i] / cm.sm.wheel_speed)
            sysk.Q[10 + i] += Tdrv[i] - (Tb[i] + cm.crr * Fz * Rl) * wdir
            sysk.Q[6 + i] += Tdrv[i] * c.beta
            duy[i] = -vyw - avx / sy * cuy[i]
            if want_channels:
                for key, val in (("Fz", Fz), ("Fx", fx), ("Fy", fy), ("travel", t), ("camber", lean),
                                 ("slip_ratio", kap), ("slip_angle", alp), ("F_spring", F_spr * mr),
                                 ("F_damper", F_dmp * mr), ("jack", float(Jc[:, 6 + i] @ (R.T @ F_world)) - Fz)):
                    ch[key].append(val)
        # anti-roll bars
        for j, (il, ir) in enumerate(((0, 1), (2, 3))):
            fl, fr = self.arbs[j].forces(trav[il], trav[ir])
            sysk.Q[6 + il] -= fl
            sysk.Q[6 + ir] -= fr

        udot = sysk.solve()
        xdot = np.zeros(NX)
        xdot[I_R:I_R + 3] = R @ vb
        xdot[I_Q:I_Q + 4] = quat_rate(q, w) + 2.0 * (1.0 - q @ q) * q     # + drift correction to |q| = 1
        xdot[I_T:I_T + 4] = td
        xdot[I_U:I_U + NU] = udot
        xdot[I_UX:I_UX + 4] = dux
        xdot[I_UY:I_UY + 4] = duy
        if not want_channels:
            return xdot, None
        a_world = R @ (udot[0:3] + cross(w, vb))
        hdg = np.array([math.cos(psi), math.sin(psi), 0.0])
        lat = cross(EZ, hdg)
        out = {"roll_deg": math.degrees(phi), "pitch_deg": math.degrees(theta), "yaw_deg": math.degrees(psi),
               "heave_mm": (r[2] - self.hs) * 1e3, "speed": float(np.linalg.norm(R @ vb)),
               "ax": float(a_world @ hdg) / G0, "ay": float(a_world @ lat) / G0, "yaw_rate": float(w[2]),
               "T_drive": T_ax, "T_drive_max": T_hi, "downforce": -float(aero["F"] @ up_b), "drag": aero["D"]}
        for key, vals in ch.items():
            for c, val in zip(CORNERS, vals):
                out[f"{key}_{c}"] = val
        return xdot, out

    def _aero(self, vb, w, r, R, phi):
        cm = self.cm
        from fsae_vd.chassis_sym import aero_from_fit
        u, v, yr = float(vb[0]), float(vb[1]), float(w[2])
        # body drop at the front / rear axle [m, + down], relative to the static ride
        zf = -((R @ np.array([cm.a_s, 0.0, -self.hs]))[2] + r[2])
        zr = -((R @ np.array([-cm.b_s, 0.0, -self.hs]))[2] + r[2])
        D, Fy, Mz, Mx, Mcg, Dz, Fa = (float(val) for val in aero_from_fit(
            cm.aero_fit, cm.veh.aero_model.rho, u, v, yr, zf, zr, phi, cm.sm.speed))
        up_b = R.T @ EZ
        F = np.array([-D, Fy, 0.0]) - Fa * up_b
        M = np.array([Mx, Mcg - (Dz - D * self.hs), Mz])
        return {"F": F, "M": M, "D": D}

    def rates(self, x, u_in):
        return self._evaluate(x, u_in)[0]

    def channels(self, x, u_in):
        return self._evaluate(x, u_in, want_channels=True)[1]

    # ------------------------------------------------------------------ energy (for checks)
    def energy(self, x):
        """Kinetic + gravitational + spring + ARB + tire strain energy [J] (aero, tire friction and
        damping remove energy, so this is conserved only with them off)."""
        cm = self.cm
        r, q = x[I_R:I_R + 3], x[I_Q:I_Q + 4]
        R = quat_to_matrix(q / np.linalg.norm(q))
        trav, uu = x[I_T:I_T + 4], x[I_U:I_U + NU]
        vb, w, td, Om = uu[0:3], uu[3:6], uu[6:10], uu[10:14]
        E = 0.5 * self.ms * vb @ vb + 0.5 * w @ self.I_s @ w + self.ms * G0 * r[2]
        up_b = R.T @ EZ
        for i, c in enumerate(self.corners):
            km = cm.km[0 if c.front else 1]
            d, d1, _ = c.path(trav[i])
            s = c.p0 + d
            su = s + c.e_cg
            v = vb + cross(w, su) + d1 * td[i]
            E += 0.5 * c.mu * v @ v + c.mu * G0 * (r[2] + (R @ su)[2])
            yw = EY
            spin = w + c.beta * td[i] * EY + Om[i] * yw
            Iw = c.I_axle * np.outer(yw, yw) + 0.5 * c.I_axle * (np.eye(3) - np.outer(yw, yw))
            E += 0.5 * spin @ Iw @ spin
            # spring energy along the damper (preload included), exact for the polynomial length curve
            comp = km.L0 - km.damper_len(trav[i])
            E += self.springs[i].energy(comp)
            if self.bump[i] is not None:
                E += self.bump[i].energy(comp)
            dz = cm.S.R0 - (r[2] + (R @ s)[2]) / max(up_b[2], 0.5)
            if dz > 0:
                E += float(np.polyval(np.polyint(cm.fz_coef[i]), dz))
        for j, (il, ir) in enumerate(((0, 1), (2, 3))):
            E += self.arbs[j].energy(trav[il], trav[ir])
        return E

    # ------------------------------------------------------------------ time simulation
    def simulate(self, x0, controller, t_end, dt=1e-3, every=10):
        """Fixed-step RK4. ``controller(t, x, ch) -> (delta, T_drive, T_brake)`` is called every
        ``every`` steps with the latest channels. Returns (t, X, U, channels DataFrame)."""
        import pandas as pd
        x = np.asarray(x0, float).copy()
        u = np.zeros(3)
        ch = self.channels(x, u)
        ts, xs, us, rows = [], [], [], []
        n = int(round(t_end / dt))
        for k in range(n):
            t = k * dt
            if k % every == 0:
                u = np.asarray(controller(t, x, ch), float)
            f = lambda y: self.rates(y, u)
            k1 = f(x); k2 = f(x + 0.5 * dt * k1); k3 = f(x + 0.5 * dt * k2); k4 = f(x + dt * k3)
            x = x + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
            x[I_Q:I_Q + 4] /= np.linalg.norm(x[I_Q:I_Q + 4])
            if not np.all(np.isfinite(x)):
                raise RuntimeError(f"multibody car diverged at t = {t:.3f} s")
            if (k + 1) % every == 0:
                ch = self.channels(x, u)
                ts.append(t + dt); xs.append(x.copy()); us.append(u.copy()); rows.append(ch)
        return np.array(ts), np.array(xs), np.array(us), pd.DataFrame(rows, index=np.array(ts))
