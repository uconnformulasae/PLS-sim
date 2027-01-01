"""The full-car multibody model (``car.MultibodyCar``) as smooth CasADi equations in path coordinates,
so the minimum-lap-time optimizer can use it (roadmap F09).

``car.MultibodyCar`` is the numpy, time-domain version: 6-DOF sprung body with a quaternion attitude,
four unsprung masses on hard-point paths, spinning wheels with their gyroscopic moments, stretched-string
tire slip, all assembled by Kane's method. This module writes the same mechanics so IPOPT can use it:

* **Path coordinates.** The car's horizontal position is the lateral offset ``n`` and heading error ``xi``
  from the center line (as ``chassis_corner_sym``), so the equations integrate in distance s.
* **Frame.** Velocities live in the heading frame H (x along the car's heading in the road plane, y left,
  z up, turning with the yaw rate r about the road normal). The sprung body's attitude in H is pitch
  theta (+ nose down) then roll phi (+ right side down), exact, with no small-angle approximation; the
  attitude and position rates are the generalized speeds, so a steady turn is a steady state:
      positions   n, xi, z (body drop at the CG, + down), phi, theta, tr_<c> (wheel travel, + bump)
      speeds      u, v (CG velocity in H), zd, phid, thetad, r (heading rate), trd_<c>, omega_<c> (wheel spin)
      tire        ux_<c>, uy_<c> (carcass slip states, as the corner model)
* **Kane's equations as algebraic variables.** Every part (sprung body, unsprung masses, wheels with
  their spin inertia) gets its velocity and angular velocity symbolically; Jacobians and the velocity-
  product terms come from CasADi. The accelerations of the 14 speeds are algebraic variables ``z`` with
  the residual  g = sum_k Jv_k^T (m_k a_k - F_k) + Jw_k^T (I_k alpha_k + w_k x I_k w_k - T_k) - Q = 0
  (linear in z, an index-1 DAE), so the mass matrix is never inverted symbolically.
* **No imposed load transfer.** Roll-center jacking, anti-dive / lift / squat, unsprung inertia, the
  wheels' gyroscopic moments and spin-down inertia all come out of the equations, as in ``MultibodyCar``.

Reused from the corner model (``chassis_corner_sym.CornerChassisModel``) so the models agree: mass split,
inertias, kinematic maps from the hard points, spring preload, damping, tire vertical fit and damping,
carcass stiffness and relaxation, the smooth tire force model (MF 6.1 combined slip), aero fit,
powertrain limits, brake bias and the diff split.

* **Split rear axle** (``driveline="halfshafts"``, as the corner model): diff carrier and side gears as states,
  the Drexler LSD between the side gears, each side gear driving its wheel through a torsional halfshaft. The
  reflected engine / gearbox inertia sits on the carrier, not on the wheels. Appends ``X_DRIVELINE``.

Not modeled yet (later roadmap steps): steering system and Ackermann (F11), full linkages and compliance
(F10), flexible frame (F12), tire temperature / pressure states (F13), brake hydraulics (F14), engine speed
and shifts (F15), CFD aero map (F18), road profile beyond a tilted plane (M07).
"""
from __future__ import annotations

import math

import casadi as ca
import numpy as np

from fsae_vd.chassis_corner_sym import X_DRIVELINE, CornerChassisModel, _poly, _sabs, _sclip, _smax, _smin
from fsae_vd.chassis_sym import ROAD_FLAT, aero_from_fit, road_functions, road_gravity
from fsae_vd.tire_dynamic import V_CAMBER, V_CARCASS, W_SLIDE

CORNERS = ("fl", "fr", "rl", "rr")
POS_NAMES = ("n", "xi", "z", "phi", "theta") + tuple(f"tr_{c}" for c in CORNERS)
SPEED_NAMES = (("u", "v", "zd", "phid", "thetad", "r") + tuple(f"trd_{c}" for c in CORNERS)
               + tuple(f"omega_{c}" for c in CORNERS))
X_NAMES = POS_NAMES + SPEED_NAMES + tuple(f"ux_{c}" for c in CORNERS) + tuple(f"uy_{c}" for c in CORNERS)
U_NAMES = ("delta", "T_drive", "T_brake")
Z_NAMES = (("ud", "vd", "zdd", "phidd", "thetadd", "rd") + tuple(f"trdd_{c}" for c in CORNERS)
           + tuple(f"omegad_{c}" for c in CORNERS))
NP, NS = len(POS_NAMES), len(SPEED_NAMES)          # 9, 14
I_SPD = NP                                         # first speed in x
I_UX, I_UY = NP + NS, NP + NS + 4
I_DL = len(X_NAMES)                                # split-axle states (driveline="halfshafts") after X_NAMES
EZ = ca.DM([0.0, 0.0, 1.0])


def _cross(a, b):
    return ca.vertcat(a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _attitude(phi, theta):
    """Body -> heading-frame rotation: pitch theta about y (+ nose down), then roll phi about the new x
    (+ right side down)."""
    cp, sp, ct, st = ca.cos(phi), ca.sin(phi), ca.cos(theta), ca.sin(theta)
    Ry = ca.vertcat(ca.horzcat(ct, 0, st), ca.horzcat(0, 1, 0), ca.horzcat(-st, 0, ct))
    Rx = ca.vertcat(ca.horzcat(1, 0, 0), ca.horzcat(0, cp, -sp), ca.horzcat(0, sp, cp))
    return Ry @ Rx


class MBChassisModel:
    """Full-car multibody chassis for the optimizer. Same interface as ``CornerChassisModel``:
    ``f_time``, ``f_space``, ``outputs``, ``h_path``, ``energy_rate`` (and ``*_road`` twins),
    ``static_state``, ``solve_algebraic``, ``channels``, ``notes``, ``veh``.

    ``veh``: the vehicle with the grip scaling to use (``fsae_vd.for_model``). ``friction`` scales every
    tire force (0 for the suspension-only checks). Other arguments go to the corner model it reuses."""

    nx, nu, nz = len(X_NAMES), len(U_NAMES), len(Z_NAMES)
    x_names, u_names, z_names = X_NAMES, U_NAMES, Z_NAMES
    rate_pairs = {f"trd_{c}": f"tr_{c}" for c in CORNERS}    # speed -> position, for the steady-state trim
    ipopt_tol = 1e-5      # optimality tolerance for the optimizer: past this the lap time moves < 0.01 % (ocp.LapOCP)
    ocp_settle = (50, 1e-5)        # stop when the lap time moves < 0.001 % over 50 iterations (ocp.OCPOptions.settle):
                                   # on an autocross IPOPT otherwise spends hundreds of iterations polishing the duals
    ocp_expand = False             # the expanded NLP needs ~45 MB per interval (OOM on an autocross); the
                                   # function-call graph builds in seconds at a fraction of the memory

    def __init__(self, veh, corner_model=None, anti=True, gyroscopic=True, friction=1.0, saturate_drive=True,
                 contact_width=1e-3, driveline="rigid", **corner_kw):
        cm = corner_model if corner_model is not None else CornerChassisModel(
            veh, saturate_drive=saturate_drive, driveline=driveline, **corner_kw)
        self.cm, self.veh = cm, cm.veh
        self.driveline = cm.driveline                    # the corner model's (it holds the shaft data)
        self.split = self.driveline == "halfshafts"
        if self.split:
            self.x_names = X_NAMES + X_DRIVELINE
            self.nx = len(self.x_names)
        self.sm = cm.sm
        self.saturate = bool(saturate_drive) and cm.pt is not None
        self.friction = float(friction)
        self.gyroscopic = bool(gyroscopic)
        self.contact_width = contact_width    # m of tire deflection over which tire damping fades out (None: never)
        self.notes = [n for n in cm.notes if not n.startswith("corner model: aero")]
        self.ms, self.hs = cm.ms, cm.hs
        Iz_s = cm.Iz - sum(cm.mu[i] * (cm.pos[i][0] ** 2 + cm.pos[i][1] ** 2) for i in range(4))
        if Iz_s < 0.5 * cm.Iz:
            Iz_s = 0.5 * cm.Iz
            self.notes.append("mb model: sprung yaw inertia floored at half the whole-car value")
        self.I_s = np.diag([cm.Ix, cm.Iy, Iz_s])
        # corner geometry (as car.MultibodyCar)
        self.geo = []
        for i in range(4):
            front = i < 2
            km = cm.km[0 if front else 1]
            x_axle, y = cm.pos_s[i]
            R_l0 = cm.S.R0 - cm.dz0[i]
            if not anti:
                a_cp = a_wc = 0.0
            elif front:
                a_cp = a_wc = cm.tan_dive
            else:
                a_cp, a_wc = -cm.tan_lift, -cm.tan_squat
            self.geo.append(dict(km=km, side=1.0 if y > 0 else -1.0, front=front,
                                 p0=np.array([x_axle, y, R_l0 - self.hs]), half=abs(y),
                                 rc_int=np.polyint(km.coef["rc"]), a_wc=a_wc, beta=(a_wc - a_cp) / R_l0,
                                 e_cg=np.array([0.0, 0.0, cm.hu - R_l0]), mu=cm.mu[i], I_w=cm.inertia[i]))
        self.notes += ["mb model: 6-DOF sprung body (exact pitch / roll, gyroscopic terms), Kane's equations "
                       "as algebraic variables",
                       "mb model: wheel centers on hard-point paths; jacking, anti and unsprung inertia from "
                       "the dynamics, not formulas",
                       "mb model: aero DRS closed, no crosswind; one steer angle for both front wheels (no Ackermann)"]
        if self.friction != 1.0:
            self.notes.append(f"mb model: tire friction scaled by {self.friction:g}")
        # ---- functions
        x = ca.SX.sym("x", self.nx)
        u = ca.SX.sym("u", self.nu)
        z = ca.SX.sym("z", self.nz)
        k = ca.SX.sym("kappa")
        road = ca.SX.sym("road", 3)
        xd, g, out = self._equations(x, u, z, k, road)
        # scale each Kane row by its own generalized mass at the static state, so the residual is an
        # acceleration error (comparable across rows and with the optimizer's tolerances)
        Mfun = ca.Function("M", [x, u, k, road], [ca.jacobian(g, z)])
        Mdiag = np.diag(np.asarray(Mfun(self.static_state(10.0), [0.0, 0.0, 0.0], 0.0, ROAD_FLAT)))
        self.g_scale = np.where(np.abs(Mdiag) > 1e-9, np.abs(Mdiag), 1.0)
        g = g / ca.DM(self.g_scale)
        sdot = out["s_dot"]
        h = ca.vertcat(u[1] - out["T_drive_max"], out["T_drive_min"] - u[1])
        road_functions(self, x, u, z, k, road, {
            "f_time": ([xd, g], ["xdot", "g"]),
            "f_space": ([xd / sdot, 1 / sdot, g], ["dxds", "dtds", "g"]),
            "outputs": (list(out.values()), list(out)),
            "h_path": ([h], ["h"]),
            "energy_rate": ([out["P_source"], out["P_source"] / sdot], ["P_source", "dEds"])})
        # the residual is linear in z: one Newton step solves it exactly
        self._g = ca.Function("g", [z, ca.vertcat(x, u, k, road)], [g])
        self._root = ca.rootfinder("alg", "newton", self._g, {"abstol": 1e-9})

    # ------------------------------------------------------------------ helpers
    def static_state(self, u0, kappa=0.0):
        """Constant speed u0 on the static ride, free-rolling wheels, no slip."""
        cm = self.cm
        x = np.zeros(self.nx)
        x[X_NAMES.index("u")] = u0
        x[X_NAMES.index("r")] = u0 * kappa
        for i, c in enumerate(CORNERS):
            x[X_NAMES.index(f"omega_{c}")] = u0 / (cm.S.R0 - cm.rr_frac * cm.dz0[i])
        if self.split:                                    # carrier at the mean rear wheel speed, no twist
            wl, wr = x[X_NAMES.index("omega_rl")], x[X_NAMES.index("omega_rr")]
            x[I_DL], x[I_DL + 1] = 0.5 * (wl + wr), 0.5 * (wr - wl)
        return x

    def solve_algebraic(self, x, u, kappa=0.0, z0=None, road=ROAD_FLAT):
        z0 = np.zeros(self.nz) if z0 is None or len(z0) != self.nz else z0
        return np.asarray(self._root(list(z0), ca.vertcat(ca.DM(x), ca.DM(u), kappa, ca.DM(road)))).ravel()

    def channels(self, x, u, z=None, kappa=0.0, road=ROAD_FLAT):
        if z is None:
            z = self.solve_algebraic(x, u, kappa, road=road)
        vals = self.outputs_road(x, u, z, kappa, ca.DM(road))
        return {nm: np.asarray(v).ravel() for nm, v in zip(self.outputs.name_out(), vals)}

    # ------------------------------------------------------------------ equations
    def _equations(self, x, uin, zacc, kc, road):
        cm, sm = self.cm, self.sm
        eF = sm.force
        gx, gy, gz, grip = road_gravity(road, x[1])
        g_H = ca.vertcat(gx, gy, -gz)
        n, xi, zb, phi, theta = x[0], x[1], x[2], x[3], x[4]
        trav = [x[5 + i] for i in range(4)]
        S = x[I_SPD:I_SPD + NS]
        u, v, zd, phid, thetad, r = S[0], S[1], S[2], S[3], S[4], S[5]
        trd = [S[6 + i] for i in range(4)]
        om = [S[10 + i] for i in range(4)]
        cux = [x[I_UX + i] for i in range(4)]
        cuy = [x[I_UY + i] for i in range(4)]
        delta, Td_in, Tb_in = uin[0], uin[1], uin[2]
        us = _smax(u, 0.5, sm.speed)
        # configuration coordinates that the geometry depends on, and their rates
        q = ca.vertcat(zb, phi, theta, *trav)
        qd = ca.vertcat(zd, phid, thetad, *trd)
        R = _attitude(phi, theta)
        wz = ca.vertcat(0, 0, r)                              # the heading frame's own rotation
        V0 = ca.vertcat(u, v, 0)                              # H origin: under the CG, moving with it

        def point_velocity(P):
            return V0 + ca.jtimes(P, q, qd) + _cross(wz, P)

        def accel(V):
            """Inertial acceleration (in H) of a velocity V(q, S) that is linear in S."""
            return ca.jtimes(V, S, zacc) + ca.jtimes(V, q, qd) + _cross(wz, V)

        resid = ca.SX.zeros(NS)

        def add_mass(m, V, F):
            nonlocal resid
            resid = resid + ca.jacobian(V, S).T @ (m * accel(V) - F)

        def add_rot(I_H, W, T):
            nonlocal resid
            resid = resid + ca.jacobian(W, S).T @ (I_H @ accel(W) + _cross(W, I_H @ W) - T)

        def add_point_force(Vp, F):
            nonlocal resid
            resid = resid - ca.jacobian(Vp, S).T @ F

        Q = [0.0] * NS                                        # generalized forces of internal elements

        # ---- sprung body
        P_cg = ca.vertcat(0, 0, self.hs - zb)
        V_cg = point_velocity(P_cg)
        W_b = ca.vertcat(phid * ca.cos(theta), thetad, r - phid * ca.sin(theta))
        up_bz = ca.cos(phi) * ca.cos(theta)                   # body z axis . road normal
        # aero (fit of the corner model) at the body's ride heights, roll, body slip and yaw rate
        vb = R.T @ V_cg
        h_cg = self.hs - zb
        zf = -((R @ ca.DM([cm.a_s, 0.0, -self.hs]))[2] + h_cg)
        zr = -((R @ ca.DM([-cm.b_s, 0.0, -self.hs]))[2] + h_cg)
        D, Fya, Mza, Mxa, Mcg, Dz, Fa = aero_from_fit(cm.aero_fit, cm.veh.aero_model.rho, vb[0], vb[1], r,
                                                      zf, zr, phi, sm.speed)
        F_aero = R @ ca.vertcat(-D, Fya, 0) - Fa * EZ
        M_aero = R @ ca.vertcat(Mxa, Mcg - (Dz - D * self.hs), Mza)
        add_mass(self.ms, V_cg, self.ms * g_H + F_aero)
        add_rot(R @ ca.DM(self.I_s) @ R.T, W_b, M_aero)

        # ---- corners: geometry and tire vertical load first (the diff split needs all four)
        geo = []
        Fz = []
        for i, c in enumerate(self.geo):
            km, t = c["km"], trav[i]
            kk = c["side"] / c["half"]
            d = ca.vertcat(c["a_wc"] * t, kk * _poly(c["rc_int"], t), t)
            s_b = ca.DM(c["p0"]) + d                         # wheel center, body axes from the sprung CG
            P_wc = P_cg + R @ s_b
            V_wc = point_velocity(P_wc)
            dz = cm.S.R0 - P_wc[2] / up_bz
            dz_s = _smax(dz, 0.0, 1e-4)
            # tire spring (fitted load-deflection) + tire damping, only while the tire touches the road
            contact = 0.5 * (1 + ca.tanh(dz / self.contact_width)) if self.contact_width else 1.0
            fz = _smax(cm.tire_fz(i, dz_s) * contact - cm.c_tire * V_wc[2] * contact, 0.0, eF)
            Fz.append(fz)
            geo.append((t, s_b, P_wc, V_wc, dz_s))

        # ---- wheel torques, powertrain limits, diff split
        Tb = [Tb_in * cm.bias / 2, Tb_in * cm.bias / 2, Tb_in * (1 - cm.bias) / 2, Tb_in * (1 - cm.bias) / 2]
        w_axle = x[I_DL] if self.split else 0.5 * (om[2] + om[3])
        if cm.pt is not None:
            w_pos = _smax(w_axle, 0.0, sm.wheel_speed)
            T_hi = cm.pt.T_max(w_pos)
            T_lo = cm.pt.T_min(w_pos) * ca.tanh(w_pos / 2.0)
            I_dl = cm.pt.I_driveline(w_pos)
            T_ax = _smin(_smax(Td_in, T_lo, 1.0), T_hi, 1.0) if self.saturate else Td_in
            P_src = cm.pt.P_source(w_axle, T_ax)
        else:
            T_hi, T_lo, I_dl, T_ax = 1e5, -1e5, 0.0, Td_in
            P_src = T_ax * w_axle
        from fsae_vd.chassis_corner_sym import drexler_torques, sliding_tire
        if self.split:
            # as the corner model: carrier speed wa, half side-gear difference wd; the Drexler (or an open diff)
            # splits the carrier torque between the side gears, each drives its wheel through its halfshaft
            wa, wd = x[I_DL], x[I_DL + 1]
            wo = (wa - wd, wa + wd)
            if cm.diff is not None:
                _, _, TL, TR = drexler_torques(cm.diff, T_ax, wo[0], wo[1], ca.sqrt, ca.tanh)
            else:
                TL = TR = 0.5 * T_ax
            T_hs = [cm.hs_k * x[I_DL + 2 + j] + cm.hs_c * (wo[j] - om[2 + j]) for j in range(2)]
            Td = [0.0, 0.0, T_hs[0], T_hs[1]]
            d_dl = [(T_ax - T_hs[0] - T_hs[1]) / (cm.J_carrier + I_dl + 2 * cm.J_gear),
                    (-(TL - T_hs[0]) + (TR - T_hs[1])) / (2 * cm.J_gear),
                    wo[0] - om[2], wo[1] - om[3]]
        elif cm.hub is not None:                         # a motor at each driven wheel (fsae_ev hub layouts)
            from fsae_vd.chassis_corner_sym import hub_torques
            Td = hub_torques(cm.hub, T_ax, Fz)
            d_dl = []
        elif cm.diff is not None:                        # the car's Drexler LSD (smooth form)
            Td = drexler_torques(cm.diff, T_ax, om[2], om[3], ca.sqrt, ca.tanh)
            d_dl = []
        else:
            sh = Fz[2] / (Fz[2] + Fz[3] + 1.0) if cm.diff_load else 0.5
            Td = [0.0, 0.0, T_ax * sh, T_ax * (1 - sh)]
            d_dl = []

        ch = {k: [] for k in ("Fx", "Fy", "slip_ratio", "slip_angle", "lean", "util", "vxw", "vyw", "R_loaded",
                              "steer", "travel", "camber", "toe", "rc_height", "F_susp", "F_spring", "F_damper")}
        d_ux, d_uy = [], []
        for i, c in enumerate(self.geo):
            km = c["km"]
            t, s_b, P_wc, V_wc, dz_s = geo[i]
            # unsprung mass (point mass at the configured unsprung CG height, moving with the wheel center)
            P_u = P_wc + R @ ca.DM(c["e_cg"])
            add_mass(c["mu"], point_velocity(P_u), c["mu"] * g_H)
            # wheel spin (inertia only), with the upright's pitch per meter of travel (anti geometry)
            toe = km.toe(t) - km.toe0
            st = (delta if c["front"] else 0.0) - c["side"] * toe * (math.pi / 180.0)
            cs, ss = ca.cos(st), ca.sin(st)
            yw_b = ca.vertcat(-ss, cs, 0)
            Iw_b = c["I_w"] * (yw_b @ yw_b.T) + 0.5 * c["I_w"] * (ca.DM.eye(3) - yw_b @ yw_b.T)
            spin = R @ (c["beta"] * trd[i] * ca.DM([0.0, 1.0, 0.0]) + om[i] * yw_b)
            W_w = (W_b + spin) if self.gyroscopic else spin
            add_rot(R @ Iw_b @ R.T, W_w, ca.DM.zeros(3))
            if cm.dl_share[i] and not self.split:
                # driveline reflected inertia acts on the spin only (the crank turns at another speed,
                # so its gyroscopic moment is not that of a wheel), as in car.MultibodyCar
                e = ca.DM.zeros(NS); e[10 + i] = 1.0
                resid = resid + e * (I_dl * cm.dl_share[i]) * zacc[10 + i]
            # suspension force elements on the travel coordinate
            L = km.damper_len(t)
            mr = km.mr(t)
            F_spr = cm.F_pre[i] + cm.k_spring[i // 2] * (km.L0 - L)
            cb, cr = cm.c_damp[i // 2]
            w_b = 0.5 * (1 + ca.tanh(mr * trd[i] / sm.damper_speed))
            F_dmp = (cr + (cb - cr) * w_b) * mr * trd[i]
            Q[6 + i] = Q[6 + i] - (F_spr + F_dmp) * mr + Td[i] * c["beta"]
            # tire: contact point on the wheel, ground-plane wheel axes
            Rl = cm.S.R0 - dz_s
            Re = cm.S.R0 - cm.rr_frac * dz_s
            V_cp = V_wc + _cross(W_b + spin, -Rl * EZ)         # material point of the wheel at the contact
            xw_H = R @ ca.vertcat(cs, ss, 0)
            nrm = ca.sqrt(xw_H[0] ** 2 + xw_H[1] ** 2)
            xg = ca.vertcat(xw_H[0] / nrm, xw_H[1] / nrm, 0)
            yg = ca.vertcat(-xg[1], xg[0], 0)
            vxw, vyw = ca.dot(V_wc, xg), ca.dot(V_wc, yg)
            Ck, Ca = cm.tire.stiffness(Fz[i])
            sx_ = _sclip(Ck / cm.kxy[i][0], cm.relax_min, 1.0, 1e-3)
            sy_ = _sclip(Ca / cm.kxy[i][1], cm.relax_min, 1.5, 1e-3)
            avx = _smax(_sabs(vxw, sm.speed), 1.5, 0.05)
            dux = om[i] * Re - vxw - avx / sx_ * cux[i]
            low = ca.fmax(1 - (vxw / V_CARCASS) ** 2, 0.0) ** 2                  # near standstill: slide back, carcass damping
            if cm.slip_max > 0:
                dux = dux - low * W_SLIDE * (cux[i] - sx_ * _sclip(cux[i] / sx_, -cm.slip_max, cm.slip_max, sm.slip))
            kap = _sclip(cux[i] / sx_ + low * cm.cx * dux / Ck, -1.0, 3.0, sm.slip)
            alp = ca.atan(cuy[i] / sy_)
            cam = cm.cam0[i // 2] + km.camber(t)
            lean = c["side"] * cam - phi * (180.0 / math.pi)
            lean_r = lean * ca.tanh((vxw / V_CAMBER) ** 2)                    # camber thrust needs rolling
            kap_f, mu_i = sliding_tire(cm.slide, kap, om[i] * Re - vxw, cm.mu_T * grip * self.friction, sm)
            fx, fy, Dx, Dy, _, _ = cm.tire.forces_lean(kap_f, alp, Fz[i], lean_r, c["side"], cm.p[i], mu_i)
            add_point_force(V_cp, fx * xg + fy * yg + Fz[i] * EZ)
            wdir = ca.tanh(om[i] / sm.wheel_speed)
            Q[10 + i] = Q[10 + i] + Td[i] - (Tb[i] + cm.crr * Fz[i] * Rl) * wdir
            d_ux.append(dux)
            d_uy.append(-vyw - avx / sy_ * cuy[i])
            for key, val in (("Fx", fx), ("Fy", fy), ("slip_ratio", kap), ("slip_angle", alp), ("lean", lean),
                             ("util", ca.sqrt((fx / Dx) ** 2 + (fy / Dy) ** 2)), ("vxw", vxw), ("vyw", vyw),
                             ("R_loaded", Rl), ("steer", st), ("travel", t), ("camber", cam), ("toe", toe),
                             ("rc_height", km.rc(t)), ("F_susp", (F_spr + F_dmp) * mr), ("F_spring", F_spr * mr),
                             ("F_damper", F_dmp * mr)):
                ch[key].append(val)
        # anti-roll bars
        for j, (il, ir) in enumerate(((0, 1), (2, 3))):
            f_arb = cm.k_arb[j] * (trav[il] - trav[ir])
            Q[6 + il] = Q[6 + il] - f_arb
            Q[6 + ir] = Q[6 + ir] + f_arb
        g = resid - ca.vertcat(*Q)

        # ---- kinematics in path coordinates
        sdot = (u * ca.cos(xi) - v * ca.sin(xi)) / (1 - n * kc)
        dn = u * ca.sin(xi) + v * ca.cos(xi)
        dxi = r - kc * sdot
        xdot = ca.vertcat(dn, dxi, zd, phid, thetad, *trd, zacc, *d_ux, *d_uy, *d_dl)
        ax = zacc[0] - v * r
        ay = zacc[1] + us * r
        out = {"Fz": ca.vertcat(*Fz), **{k_: ca.vertcat(*v_) for k_, v_ in ch.items()},
               "s_dot": sdot, "downforce": Fa, "drag": D, "ax": ax, "ay": ay,
               "roll_deg": phi * 180 / math.pi, "pitch_deg": theta * 180 / math.pi,
               "omega_axle": w_axle, "T_drive": T_ax, "T_drive_max": T_hi, "T_drive_min": T_lo,
               "I_driveline": I_dl, "P_source": P_src,
               "T_halfshaft": ca.vertcat(Td[2], Td[3])}           # rear wheel drive torque (the shaft when split)
        return xdot, g, out
