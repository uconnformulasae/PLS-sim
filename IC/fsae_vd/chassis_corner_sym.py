"""Corner-level multibody chassis as smooth CasADi equations (step 2 of the multibody lap simulation).

``chassis_sym.ChassisModel`` (step 1) is the lumped-axle transient model: axle springs and roll
stiffnesses, fixed roll centers, linear camber gain and a fixed-relaxation lateral slip. This model
resolves each corner, so the load transfer comes out of the suspension instead of being imposed:

Sprung mass ``ms`` (heave z + down, pitch theta + nose down, roll phi + right side down), about its
own CG; the planar motion (u, v, r) is the whole car.

Per corner (fl, fr, rl, rr):
    unsprung heave   zu (+ down) and rate; mass ``mass.unsprung_mass_*``
    suspension       wheel travel t = (body drop at the corner) - zu, + bump
                     spring force at the wheel  (F_pre + k_spring (L0 - L(t))) * MR(t)
                     damper force  c(t_dot) MR(t)^2 t_dot  (bump / rebound blended smoothly)
                     anti-roll bar  K_arb / track^2 * (t_left - t_right)
                     L(t), MR(t) = -dL/dt, camber(t), toe(t) and roll-center height(t) are cubic
                     fits to the hardpoint linkage solution (``KinematicMaps``; falls back to the
                     config summary values when there is no hardpoint file)
    link forces      lateral: the tire's lateral force minus the unsprung inertia, acting at the
                     roll-center height, plus the jacking force -F_y h_rc(t) / y_i;
                     longitudinal: anti-dive / anti-lift / anti-squat jacking (blended on
                     drive / brake torque), equal in total to ``Chassis``'s axle anti forces
    tire vertical    F_z(tire deflection) fitted to the measured load-deflection table
                     (``TireStructure``), smooth lift-off at zero load, plus damping
    wheel spin       I w_dot = T_drive - F_x R_loaded - (T_brake + rolling resistance) tanh(w / w_eps)
    carcass slip     the stretched-string states of ``tire_dynamic.CornerTire``:
                     u_x_dot = w R_e - v_x - |v_x| / sigma_x u_x,  u_y_dot = -v_y - |v_x| / sigma_y u_y
                     kappa = u_x / sigma_x, alpha = atan(u_y / sigma_y)
    tire forces      combined slip: the similarity method of ``tire_dynamic.SteadyForces``
                     ('pacejka_simple'), or full MF 6.1 combined slip (``mf61_sym``) for 'mf61'

Inputs u: steer delta [rad] (bump steer from the toe curve is added per wheel), drive torque
T_drive [N m] at the rear axle (split by the diff: load-proportional or open; negative = engine
braking / regen), total brake torque T_brake [N m] (split by the fixed bias). The powertrain
(``powertrain_sym``, step 3) bounds T_drive between T_min(omega) and T_max(omega) of the rear-axle
speed, adds the driveline's reflected inertia to the rear wheels and gives the power drawn from
the fuel or the accumulator (``energy_rate``). Algebraic z: ax, ay (only the small unsprung-inertia
terms need them). States x: see ``X_NAMES``.

Not modeled (yet): tire temperature (fixed grip factor and pressure at ``tire_temp_C``), track
change / scrub velocity, compliance steer, anti variation with travel, Ackermann, DRS, crosswind,
road bumps, crests and dips (the road is a plane tilted by the local grade and banking); gear shifts
(continuous best gear), diff locking torque.
"""
from __future__ import annotations

import dataclasses as dc
import math

import casadi as ca
import numpy as np
from scipy import optimize

from .chassis_sym import ROAD_FLAT, aero_from_fit, fit_aero, road_functions, road_gravity
from .tire_dynamic import V_CAMBER, V_CARCASS, W_SLIDE
from .units import G0

CORNERS = ("fl", "fr", "rl", "rr")
X_NAMES = (("n", "xi", "u", "v", "r", "z", "zd", "theta", "thetad", "phi", "phid")
           + tuple(f"zu_{c}" for c in CORNERS) + tuple(f"zud_{c}" for c in CORNERS)
           + tuple(f"ux_{c}" for c in CORNERS) + tuple(f"uy_{c}" for c in CORNERS)
           + tuple(f"omega_{c}" for c in CORNERS))
U_NAMES = ("delta", "T_drive", "T_brake")
Z_NAMES = ("ax", "ay")
I_ZU, I_ZUD, I_UX, I_UY, I_OM = 11, 15, 19, 23, 27
# split-axle driveline (``driveline="halfshafts"``): appended after X_NAMES, so every index above is unchanged
#   omega_diff   diff carrier speed (= mean of the two side gears) [rad/s]
#   omegad_diff  half the side-gear speed difference, right - left [rad/s]
#   twist_rl/rr  halfshaft twist, side gear - wheel [rad]
X_DRIVELINE = ("omega_diff", "omegad_diff", "twist_rl", "twist_rr")
I_DL = len(X_NAMES)
SIDE_GEAR_INERTIA = 0.001      # kg m^2 per side gear, ASSUMED (Drexler V3 side gear + spline)



from .multibody import hub_torques  # noqa: E402,F401  (plain arithmetic: floats or CasADi symbols)


K_LOCK = 200.0   # N m/(rad/s): stands in for the plate pack's stiction. Against a pack that locks, yaw rate is within 3 % turning
                 # in and 1 % settled (60: up to 7 % and 3 %). Stiffer is closer still, but the lap optimizer then converges
                 # slowly (300), to a slower lap (400) or not at all (600)


SPOOL_LIMIT = 1.0e4   # N m: a torque difference no tire pair of this car can reach (they give under 1000 N m)


def drexler_torques(diff, T_ax, w_l, w_r, sqrt, tanh, k_couple=K_LOCK):
    """Rear wheel torques [0, 0, left, right] through a Drexler ramp-and-plate LSD, smooth so that CasADi can
    differentiate it (``sqrt``/``tanh`` from math or casadi). diff = (preload, L_drive, L_coast): the plate pack moves
    torque to the slower wheel, up to preload + L |T_ax| (L of the drive ramp on power, of the coast ramp off it);
    below that the pack acts as a stiff damper k_couple [N m/(rad/s)]."""
    p0, Ld, Lc = diff
    L = 0.5 * (Ld + Lc) + 0.5 * (Ld - Lc) * tanh(T_ax / 5.0)
    lim = p0 + L * sqrt(T_ax * T_ax + 1.0)
    dT = lim * tanh(k_couple * (w_r - w_l) / lim)
    return [0.0, 0.0, T_ax / 2 + dT / 2, T_ax / 2 - dT / 2]

@dc.dataclass
class CornerSmoothing:
    force: float = 5.0          # N: lift-off, |F|
    ratio: float = 1e-2         # -: clamps on ratios
    angle: float = 1e-3         # rad: sign of the slip angle
    speed: float = 0.05         # m/s: speed floors
    wheel_speed: float = 0.5    # rad/s: brake / rolling-resistance direction (Coulomb smoothing)
    damper_speed: float = 0.01  # m/s: bump / rebound blend
    slip: float = 1e-3          # -: combined-slip magnitude floor


def _smax(a, b, e):
    return 0.5 * (a + b + ca.sqrt((a - b) ** 2 + e * e))


def _smin(a, b, e):
    return 0.5 * (a + b - ca.sqrt((a - b) ** 2 + e * e))


def _sabs(x, e):
    return ca.sqrt(x * x + e * e)


def _sclip(x, lo, hi, e):
    return _smin(_smax(x, lo, e), hi, e)


def _poly(c, t):
    """Evaluate np.polyfit coefficients (highest power first) with Horner's rule (symbolic-safe)."""
    out = 0.0
    for ci in c:
        out = out * t + float(ci)
    return out


# =========================================================================== kinematic maps
class KinematicMaps:
    """Cubic fits versus wheel travel t [m, + bump, relative to static ride] for one axle:
    camber change [deg, + top outboard], toe [deg, + toe-in], roll-center height [m] and damper
    length [m] (motion ratio = -dL/dt). Built from ``vehicle.AxleModel`` so the hardpoint linkage
    solution (or the config summary values) is used exactly as in the quasi-steady model."""

    def __init__(self, axle, mr_static, t_range=0.045, deg=3):
        self.which = axle.which
        lo = -t_range - axle.z_static
        hi = t_range - axle.z_static
        t = np.linspace(lo, hi, 31)
        self.t_range = (lo, hi)
        cam = np.asarray(axle.dcamber(t), float)
        toe = np.broadcast_to(np.asarray(axle.toe(t), float), t.shape)
        rc = np.broadcast_to(np.asarray(axle.rc(t), float), t.shape)
        if axle.k is not None:
            dl = np.interp(axle.z_static + t, axle.k.travel, axle.k.damper_len)
        else:
            dl = 0.2 - mr_static * t          # nominal damper length; only differences matter
        self.source = "hardpoints" if axle.k is not None else "config"
        self.data = {"camber": cam, "toe": toe, "rc": rc, "damper_len": dl, "t": t}
        self.coef, self.err = {}, {}
        for key, y in (("camber", cam), ("toe", toe), ("rc", rc), ("damper_len", dl)):
            c = np.polyfit(t, y, deg)
            self.coef[key] = c
            span = max(float(np.ptp(y)), 1e-9)
            self.err[key] = float(np.max(np.abs(np.polyval(c, t) - y)) / span)
        # static values taken from the fits themselves, so t = 0 is exactly the static ride
        self.coef["camber"][-1] -= np.polyval(self.coef["camber"], 0.0)
        self.toe0 = float(np.polyval(self.coef["toe"], 0.0))
        self.L0 = float(np.polyval(self.coef["damper_len"], 0.0))
        self.coef["mr"] = -np.polyder(self.coef["damper_len"])
        self.mr0 = float(np.polyval(self.coef["mr"], 0.0))

    def camber(self, t):
        return _poly(self.coef["camber"], t)

    def toe(self, t):
        return _poly(self.coef["toe"], t)

    def rc(self, t):
        return _poly(self.coef["rc"], t)

    def damper_len(self, t):
        return _poly(self.coef["damper_len"], t)

    def mr(self, t):
        return _poly(self.coef["mr"], t)


# =========================================================================== tire forces
class _SimilarityTire:
    """Smooth version of ``tire_dynamic.SteadyForces`` for the simple tire (or an MF 6.1 tire fitted
    without a longitudinal curve, using its peak factors and stiffness)."""
    CX, CY = 1.65, 1.40

    def __init__(self, veh, sm: CornerSmoothing, mf=None):
        tp, td = veh.cfg.tires, veh.cfg.tire_dynamics
        self.sm = sm
        self.mf = mf
        self.r_slide = td.sliding_friction_ratio
        self.kpl = td.slip_stiffness_per_load
        if mf is None:
            self.cpl = tp.cornering_stiffness_per_load
            self.tp = (tp.lambda_mu, tp.mu0, tp.mu_fz, tp.fz0, tp.gamma_opt_deg, tp.k_gamma, tp.mux_over_muy)
        else:
            self.mux_over_muy = tp.mux_over_muy

    def _mu_y(self, fz, gam):
        lam, mu0, mufz, fz0, gopt, kg, _ = self.tp
        mu = lam * (mu0 + mufz * (fz - fz0))
        if gopt is not None and kg is not None:
            mu = mu * _smax(1.0 - kg * (gam - gopt) ** 2, 0.3, self.sm.ratio)
        return _smax(mu, 0.05, self.sm.ratio)

    def stiffness(self, fz):
        fz = _smax(fz, 1.0, 1.0)
        if self.mf is None:
            return self.kpl * fz, self.cpl * fz
        return self.kpl * fz, self.mf.m.stiffness(fz)[1]

    def peaks(self, fz, gam, p):
        fz = _smax(fz, 1.0, 1.0)
        if self.mf is None:
            dy = self._mu_y(fz, gam) * fz
            return self.tp[6] * dy, dy
        g = self.mf.gamma_mf(gam, 1.0)
        _, dy = self.mf.m.peaks(fz, g, p)
        return self.mux_over_muy * dy, dy

    def forces_lean(self, kappa, alpha, fz, lean, side, p, mu_s):
        """``forces`` with the wheel's physical inclination ``lean`` [deg, top toward +y] and ``side``
        (+1 left / -1 right). The similarity method has no camber thrust, so the lean only moves the peak:
        simple tire on the turn-relative camber; MF peaks at the mirrored inclination (right tires are the
        mirror image of the .tir, as the axle model)."""
        if self.mf is None:
            return self.forces(kappa, alpha, fz, -lean * ca.tanh(alpha / self.sm.angle), p, mu_s)
        g = side * self.mf.sK * self.mf.thrust_sign * lean * (math.pi / 180.0)
        _, dy = self.mf.m.peaks(_smax(fz, 1.0, 1.0), g, p)
        return self._similarity(kappa, alpha, fz, self.mux_over_muy * dy * mu_s, dy * mu_s)

    def forces(self, kappa, alpha, fz, gam, p, mu_s):
        Dx, Dy = self.peaks(fz, gam, p)
        return self._similarity(kappa, alpha, fz, Dx * mu_s, Dy * mu_s)

    def _similarity(self, kappa, alpha, fz, Dx, Dy):
        Ck, Ca = self.stiffness(fz)
        sx, sy = Ck * kappa / Dx, Ca * alpha / Dy
        e = self.sm.slip
        s2 = sx * sx + sy * sy + e * e
        s = ca.sqrt(s2)
        C = (self.CX * sx * sx + self.CY * sy * sy + 0.5 * (self.CX + self.CY) * e * e) / s2
        s_pk = C * ca.tan(math.pi / (2 * C))
        z = (s - s_pk) / s_pk
        f = ca.if_else(s <= s_pk, ca.sin(C * ca.atan(s / C)),
                       1.0 - (1.0 - self.r_slide) * (1.0 - ca.exp(-z * z)))
        return Dx * f * sx / s, Dy * f * sy / s, Dx, Dy, Ck, Ca


class _MFTire:
    """Full MF 6.1 combined slip (``mf61_sym``), scaled by the grip factor ``mu_s``."""

    def __init__(self, veh, sm: CornerSmoothing):
        from .mf61_sym import MF61TireSym
        self.t = MF61TireSym(veh.tire, eps_sign=sm.angle, eps_ratio=sm.ratio)
        self.sm = sm

    def forces(self, kappa, alpha, fz, gam, p, mu_s):
        fx, fy = self.t.forces(kappa, alpha, fz, gam, p)
        g = self.t.gamma_mf(gam, 1.0)
        Dx, Dy = self.t.m.peaks(fz, g, p)
        Ck, Ca = self.t.m.stiffness(fz, g, p)
        return mu_s * fx, mu_s * fy, mu_s * Dx, mu_s * Dy, Ck, Ca

    def forces_lean(self, kappa, alpha, fz, lean, side, p, mu_s):
        """Combined slip with the wheel's physical inclination ``lean`` [deg, top toward +y], so camber
        thrust follows the lean and is continuous through alpha = 0. ``side`` +1 left / -1 right: right
        tires are the mirror image of the .tir (Fx(k, a, g) -> Fx(k, -a, -g), Fy -> -Fy(k, -a, -g)), so the
        car is left/right symmetric (roadmap A12, the axle-model fix of A10)."""
        t = self.t
        g = side * t.sK * t.thrust_sign * lean * (math.pi / 180.0)
        a = side * alpha
        fx = t.m.fx(kappa, a, fz, g, p)
        fy = side * t.sK * t.m.fy(kappa, a, fz, g, p)
        Dx, Dy = t.m.peaks(fz, g, p)
        Ck, Ca = t.m.stiffness(fz, g, p)
        return mu_s * fx, mu_s * fy, mu_s * Dx, mu_s * Dy, Ck, Ca

    def stiffness(self, fz):
        return self.t.m.stiffness(fz)


def sliding_tire(slide, kap, v_slide, mu, sm):
    """(slip ratio to read the tire at, grip factor) of a tire that may be sliding far past its data: ``slide`` =
    (slip_data_max, sliding_speed_ref, sliding_speed_decay), see ``CornerChassisModel``. None: unchanged."""
    if slide is None:
        return kap, mu
    kd, v_ref, v_dec = slide
    if kd:
        kap = _sclip(kap, -kd, kd, sm.slip)
    if v_dec:
        mu = mu / (1.0 + _smax(_sabs(v_slide, sm.speed) - v_ref, 0.0, 0.05) / v_dec)
    return kap, mu


# =========================================================================== model
class CornerChassisModel:
    """Corner-level CasADi chassis (see module docstring).

    Functions (CasADi ``Function``; call with numbers or symbols):
        f_time(x, u, z, kappa)  -> (xdot, g)
        f_space(x, u, z, kappa) -> (dxds, dtds, g)
        outputs(x, u, z, kappa) -> named per-corner channels (Fz, Fx, Fy, slip_ratio, slip_angle, travel,
                                   lean, util, vxw, vyw, ...) plus s_dot, downforce, drag and the
                                   powertrain channels (omega_axle, T_drive, T_drive_max/min, P_source)
        h_path(x, u, z, kappa)  -> [T_drive - T_max, T_min - T_drive]  (<= 0 when within the powertrain)
        energy_rate(x, u, z, kappa) -> (P_source [W], dE/ds [J/m]) fuel or accumulator energy per meter
    ``kappa`` is the centerline curvature [1/m, + left]. These are on a flat road with grip 1; each
    has a ``<name>_road(x, u, z, kappa, road)`` twin with ``road`` = (grade dz/ds, bank [rad, + left
    edge lower], surface grip multiplier) at the current s (``chassis_sym.road_gravity``)."""

    nx, nu, nz = len(X_NAMES), len(U_NAMES), len(Z_NAMES)
    x_names, u_names, z_names = X_NAMES, U_NAMES, Z_NAMES

    def __init__(self, veh, smoothing: CornerSmoothing | None = None, tire_temp_C=None, tire_damping=150.0,
                 chassis=None, aero_fit=None, powertrain="auto", saturate_drive=True, driveline="rigid",
                 sliding_friction=None):
        """``tire_temp_C``: tire temperature for the (fixed) grip factor and hot pressure; default
        the optimum temperature (warm tires). ``tire_damping`` [N s/m] is ASSUMED.

        ``powertrain``: a ``powertrain_sym.PowertrainSym``, "auto" (built from the vehicle type:
        fsae_vd simple powertrain, fsae_pt IC car or fsae_ev EV) or None (no drive limit, no
        driveline inertia). ``saturate_drive``: the dynamics use the drive torque smoothly clipped
        to [T_min, T_max] (a forward simulation can never exceed the powertrain); an optimizer may
        instead set False and impose ``h_path(...) <= 0`` as a constraint.

        ``driveline``: "rigid" (the halfshafts are rigid: each rear wheel carries half the reflected driveline
        inertia and the diff acts on the wheel speeds) or "halfshafts" (the car's split rear axle: the diff carrier
        and side gears are states, each side gear drives its wheel through its own halfshaft, a torsional spring
        and damper; the engine / gearbox inertia sits on the carrier, so it resists the axle speed but not the
        speed difference between the wheels). Values from the powertrain config (``fsae_pt``: halfshaft,
        differential, final drive, wheels), else its defaults. Adds ``X_DRIVELINE`` to the states.

        ``sliding_friction``: (slip_data_max, sliding_speed_ref [m/s], sliding_speed_decay [m/s]) for a tire run far
        past its data, a standing start with the tires spinning (``mb_launch``; the numbers are ``launch`` of the
        powertrain config, as ``fsae_pt.dynamics``): the force is read at no more slip than slip_data_max (past it
        the fitted curve is an extrapolation) and falls with the sliding speed of the contact,
        x 1 / (1 + (v_slide - ref) / decay). None (the laps): the tire as fitted."""
        self.slide = tuple(sliding_friction) if sliding_friction is not None else None
        from .multibody import Chassis
        from .tire_dynamic import TireStructure, TireThermal
        self.veh = veh
        c = veh.cfg
        self.sm = sm = smoothing or CornerSmoothing()
        self.ch = ch = chassis if chassis is not None else Chassis(veh)
        self.aero_fit = aero_fit or fit_aero(ch)
        self.notes = list(ch.notes)
        # ---- mass properties
        self.m, self.ms = veh.m, veh.ms
        self.mu = (veh.mu_f, veh.mu_f, veh.mu_r, veh.mu_r)
        self.a, self.b, self.L = veh.a, veh.b, veh.L
        self.a_s = (veh.m * veh.a - 2 * veh.mu_r * veh.L) / veh.ms         # sprung CG from the front axle
        self.b_s = self.L - self.a_s
        self.hs, self.hu = veh.hs, veh.hu
        self.Iz, self.Ix, self.Iy = ch.Iz, ch.Ix, ch.Iy
        self.tf, self.tr = veh.tf, veh.tr
        self.pos = ((self.a, self.tf / 2), (self.a, -self.tf / 2), (-self.b, self.tr / 2), (-self.b, -self.tr / 2))
        self.pos_s = ((self.a_s, self.tf / 2), (self.a_s, -self.tf / 2), (-self.b_s, self.tr / 2), (-self.b_s, -self.tr / 2))
        # ---- suspension
        self.km = (KinematicMaps(veh.Af, veh.mrf), KinematicMaps(veh.Ar, veh.mrr))
        self.k_spring = (float(c.front.spring_rate), float(c.rear.spring_rate))
        self.cam0 = tuple(float(v) for v in veh.cam0)
        Ws_axle = (self.ms * G0 * self.b_s / self.L, self.ms * G0 * self.a_s / self.L)
        self.W_s = (Ws_axle[0] / 2, Ws_axle[0] / 2, Ws_axle[1] / 2, Ws_axle[1] / 2)
        self.F_pre = tuple(self.W_s[i] / self.km[i // 2].mr0 for i in range(4))     # spring preload at the damper
        self.k_arb = (veh.Rf.roll_stiffness_arb / self.tf ** 2, veh.Rr.roll_stiffness_arb / self.tr ** 2)
        self.c_damp = []
        for R, ax_ in ((veh.Rf, c.front), (veh.Rr, c.rear)):
            cb, cr = R.damping_bump, R.damping_rebound
            if cb is None or cr is None:
                mr = veh.mrf if ax_ is c.front else self.km[1].mr0
                crit = 2 * math.sqrt(R.ride_rate * R.sprung_corner_mass) / mr ** 2
                cb = cb if cb is not None else 0.7 * crit
                cr = cr if cr is not None else 0.7 * crit
                self.notes.append("corner model: damping ratio missing - 0.7 used")
            self.c_damp.append((float(cb), float(cr)))
        bias = ch.bias
        k_h = veh.h / self.L
        an = veh.anti
        self.tan_dive = an["anti_dive"] * k_h / bias
        self.tan_lift = an["anti_lift"] * k_h / max(1 - bias, 1e-6)
        self.tan_squat = an["anti_squat"] * k_h
        self.bias = bias
        self.diff_load = c.powertrain.diff == "load_proportional"
        # the car's own limited-slip diff (fsae_pt: Drexler, preload + ramp locking) for the wheel-spin models
        d = getattr(veh, "diff", None)
        # A spool (differential.type "spool") is the same plate pack with a limit it never reaches: the side gears are
        # held together by the stiff coupling of drexler_torques alone (K_LOCK), so only the tires limit the torque
        # that crosses the axle. Until 2026-12-30 a spool was read as an open differential here.
        self.diff_type = d.type if d is not None else None
        if d is not None and d.type == "drexler":
            self.diff = (float(d.c.preload), float(d.locking_coef(False)), float(d.locking_coef(True)))
        elif d is not None and d.type == "spool":
            self.diff = (SPOOL_LIMIT, 0.0, 0.0)
        else:
            self.diff = None
        # hub motors (fsae_ev layouts rear_hub / awd_hub): a motor at each driven wheel, no differential. The drive
        # torque is placed by hub_torques; each driven wheel carries its own motor's reflected inertia; the motor
        # reacts on the upright, so the rear drive force acts along the outboard (brake) force line, not the
        # inboard-differential anti-squat line.
        hd = getattr(veh, "hub_drive", None)
        self.hub = (hd["front_share"], hd["torque_vectoring"]) if hd else None
        self.dl_share = (0.0, 0.0, 0.5, 0.5)             # share of the reflected driveline inertia on each wheel
        if hd:
            n = hd["front_motors"] + hd["rear_motors"]
            self.dl_share = (hd["front_motors"] / 2 / n,) * 2 + (hd["rear_motors"] / 2 / n,) * 2
            self.tan_squat = self.tan_lift
            self.notes.append(f"corner model: hub motors ({hd['front_motors']} front, {hd['rear_motors']} rear), no differential; "
                              "drive reacted at the uprights (outboard force line)")
        # ---- tires
        td = c.tire_dynamics
        self.S = S = TireStructure(c)
        Th = TireThermal(td)
        T = td.optimum_temp_C if tire_temp_C is None else tire_temp_C
        self.tire_temp_C = T
        self.mu_T = float(Th.grip_factor(T))
        pf = Th.pressure(veh.p_f if veh.p_f is not None else S.p_nom, T)
        pr = Th.pressure(veh.p_r if veh.p_r is not None else S.p_nom, T)
        self.p = (pf, pf, pr, pr)
        from .wheel import spin_inertias
        I_f, I_r = spin_inertias(c, veh)
        self.inertia = (I_f, I_f, I_r, I_r)
        self.crr = veh.crr
        self.Fz0 = tuple(self.W_s[i] + self.mu[i] * G0 for i in range(4))
        self.dz0, self.fz_coef, self.fz_err = [], [], []
        for i in range(4):
            fz = np.linspace(0.0, 4 * self.Fz0[i], 60)
            dz = S.deflection_vec(fz, self.p[i])
            cf = np.polyfit(dz, fz, 3)
            cf[-1] = 0.0                                           # zero load at zero deflection
            self.fz_coef.append(cf)
            self.fz_err.append(float(np.max(np.abs(np.polyval(cf, dz) - fz)) / fz[-1]))
            # static deflection from the fit itself, so the static state is an exact equilibrium
            d_tab = float(S.deflection(self.Fz0[i], self.p[i]))
            self.dz0.append(float(optimize.brentq(lambda d: np.polyval(cf, d) - self.Fz0[i], 0.2 * d_tab, 3 * d_tab)))
        self.kt_static = tuple(float(np.polyval(np.polyder(self.fz_coef[i]), self.dz0[i])) for i in range(4))
        self.c_tire = float(tire_damping)
        self.kxy = tuple(S.carcass_stiffness(self.p[i]) for i in range(4))     # carcass (kx, ky) per corner
        self.relax_min = td.relaxation_min
        self.cx, self.slip_max = td.carcass_cx, td.carcass_slip_max
        self.rr_frac = td.rolling_radius_fraction
        if c.tires.model == "mf61":
            if getattr(veh.tire, "no_longitudinal", False):
                from .mf61_sym import MF61TireSym
                self.tire = _SimilarityTire(veh, sm, mf=MF61TireSym(veh.tire, sm.angle, sm.ratio))
                self.notes.append("corner model: .tir has no longitudinal curve - similarity method on MF peaks")
            else:
                self.tire = _MFTire(veh, sm)
        else:
            if c.tires.cornering_stiffness_per_load is None:
                raise NotImplementedError("pacejka_simple tire needs tires.cornering_stiffness_per_load")
            self.tire = _SimilarityTire(veh, sm)
        self.notes += [f"corner model: fixed tire grip factor {self.mu_T:.3f} at {T:.0f} C (no thermal states)",
                       f"corner model: tire damping {self.c_tire:.0f} N s/m ASSUMED",
                       "corner model: aero DRS closed, no crosswind; anti geometry fixed at static"]
        self.notes += [f"kinematics {km.which}: {km.source}" for km in self.km]
        # ---- powertrain
        if isinstance(powertrain, str) and powertrain == "auto":
            from .powertrain_sym import PowertrainSym
            powertrain = PowertrainSym.from_vehicle(veh)
            if powertrain is None:
                self.notes.append("corner model: no powertrain data - drive torque unlimited")
        self.pt = powertrain
        self.saturate = bool(saturate_drive) and powertrain is not None
        if powertrain is not None:
            self.notes += powertrain.notes
        # ---- driveline
        self._setup_driveline(driveline)
        # ---- functions
        x = ca.SX.sym("x", self.nx)
        u = ca.SX.sym("u", self.nu)
        z = ca.SX.sym("z", self.nz)
        k = ca.SX.sym("kappa")
        road = ca.SX.sym("road", 3)
        xd, g, out = self._equations(x, u, z, k, road)
        sdot = out["s_dot"]
        h = ca.vertcat(u[1] - out["T_drive_max"], out["T_drive_min"] - u[1])
        road_functions(self, x, u, z, k, road, {
            "f_time": ([xd, g], ["xdot", "g"]),
            "f_space": ([xd / sdot, 1 / sdot, g], ["dxds", "dtds", "g"]),
            "outputs": (list(out.values()), list(out)),
            "h_path": ([h], ["h"]),
            "energy_rate": ([out["P_source"], out["P_source"] / sdot], ["P_source", "dEds"])})
        self._g = ca.Function("g", [z, ca.vertcat(x, u, k, road)], [g])
        self._root = ca.rootfinder("alg", "newton", self._g, {"abstol": 1e-9})

    def _setup_driveline(self, driveline):
        if driveline not in ("rigid", "halfshafts"):
            raise ValueError(f"driveline must be 'rigid' or 'halfshafts', not {driveline!r}")
        if driveline == "halfshafts" and getattr(self, "hub", None) is not None:
            driveline = "rigid"
            self.notes.append("corner model: hub motors have no split axle - driveline='rigid' used")
        self.driveline = driveline
        if driveline == "rigid":
            return
        from fsae_pt.config import Differential, FinalDrive, Halfshaft, Wheels
        ptc = getattr(self.veh, "ptc", None)
        ev = hasattr(self.veh, "ep")                     # fsae_ev car: no shaft data of its own, the same part is assumed
        hs = getattr(ptc, "halfshaft", None) or Halfshaft()
        df = ptc.differential if ptc is not None else Differential()
        fd = getattr(ptc, "final_drive", None) or FinalDrive()
        wh = ptc.wheels if ptc is not None else Wheels()
        self.hs_k, self.hs_c = float(hs.torsional_stiffness), float(hs.damping)
        self.J_gear = SIDE_GEAR_INERTIA + 0.5 * float(hs.inertia)          # side gear + inboard half of the shaft
        if ev:       # its I_dl (drivetrain.inertia) already holds the sprocket, diff and halfshafts: take the parts below out
            self.J_carrier = -(2 * self.J_gear + float(hs.inertia))
        else:
            self.J_carrier = float(df.inertia) + float(fd.sprocket_inertia)    # + the reflected engine / gearbox (I_dl)
        from .wheel import pt_corner_inertia
        J_wr = pt_corner_inertia(self.veh.cfg, wh, front=False) + 0.5 * float(hs.inertia)   # wheel, hub, rotor + outboard half
        self.inertia = (self.inertia[0], self.inertia[1], J_wr, J_wr)
        self.x_names = X_NAMES + X_DRIVELINE
        self.nx = len(self.x_names)
        f_hs = math.sqrt(self.hs_k / J_wr) / (2 * math.pi)
        self.notes.append(
            f"corner model: split rear axle - halfshafts {self.hs_k:.0f} N m/rad, {self.hs_c:.1f} N m s/rad "
            f"(wheel-on-shaft mode ~{f_hs:.0f} Hz), side gears {self.J_gear:.4f} kg m^2, carrier "
            f"{'EV drivetrain' if ev else f'{self.J_carrier:.3f} kg m^2 + driveline'}, rear wheels {J_wr:.3f} kg m^2"
            + (" (halfshafts: the IC car's ASSUMED values)" if ev else
               "" if ptc is not None else " (fsae_pt defaults: no powertrain config)")
            + ("; spool: the side gears held together" if self.diff_type == "spool" else
               "; Drexler LSD between the side gears" if self.diff is not None else
               "; open diff: the side gears share the torque equally"))

    # ------------------------------------------------------------------ helpers
    def static_state(self, u0, kappa=0.0):
        """State at constant speed u0 on the static ride with free-rolling wheels (no slip)."""
        x = np.zeros(self.nx)
        x[2] = u0
        x[4] = u0 * kappa
        for i in range(4):
            Re = self.S.R0 - self.rr_frac * self.dz0[i]
            x[I_OM + i] = u0 / Re
        if self.driveline == "halfshafts":                  # carrier at the mean rear wheel speed, no twist
            x[I_DL] = 0.5 * (x[I_OM + 2] + x[I_OM + 3])
            x[I_DL + 1] = 0.5 * (x[I_OM + 3] - x[I_OM + 2])
        return x

    def solve_algebraic(self, x, u, kappa=0.0, z0=(0.0, 0.0), road=ROAD_FLAT):
        return np.asarray(self._root(list(z0), ca.vertcat(ca.DM(x), ca.DM(u), kappa, ca.DM(road)))).ravel()

    def tire_fz(self, i, dz):
        return _smax(_poly(self.fz_coef[i], dz), 0.0, self.sm.force)

    def channels(self, x, u, z=None, kappa=0.0, road=ROAD_FLAT):
        """Numeric outputs as a dict of numpy arrays."""
        if z is None:
            z = self.solve_algebraic(x, u, kappa, road=road)
        vals = self.outputs_road(x, u, z, kappa, ca.DM(road))
        return {nm: np.asarray(v).ravel() for nm, v in zip(self.outputs.name_out(), vals)}

    # ------------------------------------------------------------------ equations
    def _equations(self, x, uin, zalg, kc, road):
        sm = self.sm
        gx, gy, gz, grip = road_gravity(road, x[1])
        eF = sm.force
        n, xi, u, v, r = x[0], x[1], x[2], x[3], x[4]
        zh, zd, th, thd, ph, phd = x[5], x[6], x[7], x[8], x[9], x[10]
        zu = [x[I_ZU + i] for i in range(4)]
        zud = [x[I_ZUD + i] for i in range(4)]
        ux = [x[I_UX + i] for i in range(4)]
        uy = [x[I_UY + i] for i in range(4)]
        om = [x[I_OM + i] for i in range(4)]
        delta, Td_in, Tb_in = uin[0], uin[1], uin[2]
        ax_a, ay_a = zalg[0], zalg[1]
        us = _smax(u, 0.5, sm.speed)

        # ---- suspension travel and kinematics
        trav, travd, cam, toe, rc, mr = [], [], [], [], [], []
        for i in range(4):
            xs, ys = self.pos_s[i]
            zs = zh + xs * th - ys * ph
            zsd = zd + xs * thd - ys * phd
            km = self.km[i // 2]
            t = zs - zu[i]
            trav.append(t)
            travd.append(zsd - zud[i])
            cam.append(self.cam0[i // 2] + km.camber(t))
            toe.append(km.toe(t) - km.toe0)
            rc.append(km.rc(t))
            mr.append(km.mr(t))
        # suspension forces pushing the body up (spring + damper + ARB)
        F_up = []
        for i in range(4):
            km = self.km[i // 2]
            cb, cr = self.c_damp[i // 2]
            F_spr = (self.F_pre[i] + self.k_spring[i // 2] * (km.L0 - km.damper_len(trav[i]))) * mr[i]
            w_b = 0.5 * (1 + ca.tanh(travd[i] / sm.damper_speed))
            F_dmp = (cr + (cb - cr) * w_b) * mr[i] ** 2 * travd[i]
            F_up.append(F_spr + F_dmp)
        for j, (il, ir) in enumerate(((0, 1), (2, 3))):
            f_arb = self.k_arb[j] * (trav[il] - trav[ir])
            F_up[il] = F_up[il] + f_arb
            F_up[ir] = F_up[ir] - f_arb

        # ---- tire vertical load (deflection) + unsprung inertia moments (as Chassis)
        Fz_defl, Fz = [], []
        for i in range(4):
            dz = self.dz0[i] + zu[i]
            Fz_defl.append(self.tire_fz(i, dz) + self.c_tire * zud[i])
        dWu = 2 * (self.mu[0] + self.mu[2]) * ax_a * self.hu / self.L / 2
        for i in range(4):
            xi_, yi = self.pos[i]
            sgn_x = -1.0 if i < 2 else 1.0
            lat = self.mu[i] * ay_a * self.hu / yi
            Fz.append(_smax(Fz_defl[i] + sgn_x * dWu - lat, 0.0, eF))

        # ---- wheel torques
        Tb = [Tb_in * self.bias / 2, Tb_in * self.bias / 2, Tb_in * (1 - self.bias) / 2, Tb_in * (1 - self.bias) / 2]
        split = self.driveline == "halfshafts"
        w_axle = x[I_DL] if split else 0.5 * (om[2] + om[3])
        if self.pt is not None:
            w_pos = _smax(w_axle, 0.0, sm.wheel_speed)                # the fits hold for forward rotation
            T_hi = self.pt.T_max(w_pos)
            T_lo = self.pt.T_min(w_pos) * ca.tanh(w_pos / 2.0)       # no engine braking / regen at standstill
            I_dl = self.pt.I_driveline(w_pos)
            T_ax = _smin(_smax(Td_in, T_lo, 1.0), T_hi, 1.0) if self.saturate else Td_in
            P_src = self.pt.P_source(w_axle, T_ax)
        else:
            T_hi, T_lo, I_dl, T_ax = 1e5, -1e5, 0.0, Td_in
            P_src = T_ax * w_axle
        if split:
            # carrier speed wa and half difference wd: side gears wa -+ wd. The Drexler (or an open diff) splits
            # the carrier torque between the side gears; each side gear drives its wheel through its halfshaft
            wa, wd = x[I_DL], x[I_DL + 1]
            wo = (wa - wd, wa + wd)
            if self.diff is not None:
                _, _, TL, TR = drexler_torques(self.diff, T_ax, wo[0], wo[1], ca.sqrt, ca.tanh)
            else:
                TL = TR = 0.5 * T_ax
            T_hs = [self.hs_k * x[I_DL + 2 + j] + self.hs_c * (wo[j] - om[2 + j]) for j in range(2)]
            Td = [0.0, 0.0, T_hs[0], T_hs[1]]
            inertia = list(self.inertia)
            d_dl = [(T_ax - T_hs[0] - T_hs[1]) / (self.J_carrier + I_dl + 2 * self.J_gear),
                    (-(TL - T_hs[0]) + (TR - T_hs[1])) / (2 * self.J_gear),
                    wo[0] - om[2], wo[1] - om[3]]
        else:
            if self.hub is not None:
                Td = hub_torques(self.hub, T_ax, Fz)
            elif self.diff is not None:
                Td = drexler_torques(self.diff, T_ax, om[2], om[3], ca.sqrt, ca.tanh)
            else:
                sh = Fz[2] / (Fz[2] + Fz[3] + 1.0) if self.diff_load else 0.5
                Td = [0.0, 0.0, T_ax * sh, T_ax * (1 - sh)]
            inertia = [self.inertia[i] + I_dl * self.dl_share[i] for i in range(4)]
            d_dl = []

        # ---- tires: carcass slip, wheel spin, forces
        Fxb = Fyb = Mz = 0
        fxb_w, fyb_w = [], []
        d_ux, d_uy, d_om = [], [], []
        ch_out = {k: [] for k in ("Fx", "Fy", "slip_ratio", "slip_angle", "lean", "util", "vxw", "vyw", "R_loaded", "steer")}
        for i in range(4):
            xi_, yi = self.pos[i]
            side = 1.0 if yi > 0 else -1.0
            st = (delta if i < 2 else 0.0) - side * toe[i] * (math.pi / 180.0)
            cs, ss = ca.cos(st), ca.sin(st)
            vx0, vy0 = us - r * yi, v + r * xi_
            vxw, vyw = vx0 * cs + vy0 * ss, -vx0 * ss + vy0 * cs
            lean = (cam[i] if yi > 0 else -cam[i]) - ph * (180.0 / math.pi)
            dz = _smax(self.dz0[i] + zu[i], 0.0, 1e-4)
            Rl, Re = self.S.R0 - dz, self.S.R0 - self.rr_frac * dz
            Ck, Ca = self.tire.stiffness(Fz[i])
            sx_ = _sclip(Ck / self.kxy[i][0], self.relax_min, 1.0, 1e-3)
            sy_ = _sclip(Ca / self.kxy[i][1], self.relax_min, 1.5, 1e-3)
            avx = _smax(_sabs(vxw, sm.speed), 1.5, 0.05)
            dux = om[i] * Re - vxw - avx / sx_ * ux[i]
            low = ca.fmax(1 - (vxw / V_CARCASS) ** 2, 0.0) ** 2                  # near standstill: slide back; damping on the true speed
            if self.slip_max > 0:
                dux = dux - low * W_SLIDE * (ux[i] - sx_ * _sclip(ux[i] / sx_, -self.slip_max, self.slip_max, sm.slip))
            kap = _sclip(ux[i] / sx_ + low * self.cx * (dux + (us - u) * cs) / Ck, -1.0, 3.0, sm.slip)
            alp = ca.atan(uy[i] / sy_)
            # camber thrust needs rolling: faded on the true speed u (vxw is built on the floored speed us)
            lean_r = lean * ca.tanh(((u - r * yi) / V_CAMBER) ** 2)
            kap_f, mu_i = sliding_tire(self.slide, kap, om[i] * Re - vxw, self.mu_T * grip, sm)
            fx, fy, Dx, Dy, _, _ = self.tire.forces_lean(kap_f, alp, Fz[i], lean_r, side, self.p[i], mu_i)
            wdir = ca.tanh(om[i] / sm.wheel_speed)
            d_om.append((Td[i] - fx * Rl - (Tb[i] + self.crr * Fz[i] * Rl) * wdir) / inertia[i])
            d_ux.append(dux)
            d_uy.append(-vyw - avx / sy_ * uy[i])
            fbx, fby = fx * cs - fy * ss, fx * ss + fy * cs
            Fxb, Fyb = Fxb + fbx, Fyb + fby
            Mz = Mz + xi_ * fby - yi * fbx
            fxb_w.append(fbx); fyb_w.append(fby)
            for key, val in (("Fx", fx), ("Fy", fy), ("slip_ratio", kap), ("slip_angle", alp), ("lean", lean),
                             ("util", ca.sqrt((fx / Dx) ** 2 + (fy / Dy) ** 2)), ("vxw", vxw), ("vyw", vyw),
                             ("R_loaded", Rl), ("steer", st)):
                ch_out[key].append(val)

        # ---- link forces on the body
        Jy, Jx, Fy_link, Fx_link = [], [], [], []
        for i in range(4):
            xi_, yi = self.pos[i]
            fyl = fyb_w[i] - self.mu[i] * ay_a
            fxl = fxb_w[i] - self.mu[i] * ax_a
            Fy_link.append(fyl); Fx_link.append(fxl)
            Jy.append(-fyl * rc[i] / yi)                                   # lateral jacking (+ up on the body)
            if i < 2:
                Jx.append(-fxl * self.tan_dive)
            else:
                td_pos = _smax(Td[i], 0.0, 1.0)
                w_d = td_pos / (td_pos + Tb[i] + 1.0)                      # drive (inboard) vs brake (outboard)
                Jx.append(fxl * (w_d * self.tan_squat + (1 - w_d) * self.tan_lift))

        # ---- aero
        zf_ax = zh + self.a_s * th
        zr_ax = zh - self.b_s * th
        D, Fya, Mza, Mxa, Mcg, Dz, Fa = aero_from_fit(self.aero_fit, self.veh.aero_model.rho, u, v, r,
                                                      zf_ax, zr_ax, ph, sm.speed)
        rc_f = 0.5 * (rc[0] + rc[1])
        rc_r = 0.5 * (rc[2] + rc[3])
        h_ra = rc_f + (rc_r - rc_f) * self.a_s / self.L

        # ---- equations of motion
        # road slope: gravity along (gx) and across (gy) the road moves the car, and only gz presses it
        # on the road. ax_a, ay_a are the specific force (acceleration less gravity): what the unsprung
        # masses and the links carry
        du = (Fxb - D) / self.m + v * r + gx
        dv = (Fyb + Fya) / self.m - us * r + gy
        dr = (Mz + Mza) / self.Iz
        F_vert = [F_up[i] + Jy[i] + Jx[i] for i in range(4)]
        zdd = (self.ms * gz + Fa - sum(F_vert)) / self.ms
        thdd = (Mcg - (Dz - D * self.hs) - sum(Fx_link) * self.hs
                - sum(self.pos_s[i][0] * F_vert[i] for i in range(4))) / self.Iy
        phdd = (sum(Fy_link[i] * (self.hs - rc[i]) for i in range(4))
                + sum(self.pos_s[i][1] * (F_up[i] + Jx[i]) for i in range(4))
                + self.ms * gz * (self.hs - h_ra) * ph
                + Mxa + Fya * (self.hs - h_ra)) / self.Ix
        zudd = [(self.mu[i] * gz + F_up[i] + Jy[i] + Jx[i] - Fz_defl[i]) / self.mu[i] for i in range(4)]
        sdot = (u * ca.cos(xi) - v * ca.sin(xi)) / (1 - n * kc)
        dn = u * ca.sin(xi) + v * ca.cos(xi)
        dxi = r - kc * sdot
        xdot = ca.vertcat(dn, dxi, du, dv, dr, zd, zdd, thd, thdd, phd, phdd, *zud, *zudd, *d_ux, *d_uy, *d_om, *d_dl)
        g = ca.vertcat(ax_a - (du - v * r - gx), ay_a - (dv + us * r - gy))
        out = {"Fz": ca.vertcat(*Fz), "travel": ca.vertcat(*trav), "F_susp": ca.vertcat(*F_up),
               "rc_height": ca.vertcat(*rc), "camber": ca.vertcat(*cam), "toe": ca.vertcat(*toe),
               **{k: ca.vertcat(*v_) for k, v_ in ch_out.items()},
               "s_dot": sdot, "downforce": Fa, "drag": D, "ax": du - v * r, "ay": dv + us * r,
               "omega_axle": w_axle, "T_drive": T_ax, "T_drive_max": T_hi, "T_drive_min": T_lo,
               "I_driveline": I_dl, "P_source": P_src,
               "T_halfshaft": ca.vertcat(Td[2], Td[3])}           # rear wheel drive torque (the shaft when split)
        return xdot, g, out


# =========================================================================== time simulation
def make_stepper(model, dt=0.01, kappa=0.0, calc_ic=True):
    """CasADi IDAS integrator over one step dt with the inputs held: call
    ``step(x0=x, z0=z, p=u)`` -> dict with ``xf``, ``zf``. Stiff-safe (BDF). ``calc_ic=False`` when z0 is
    already consistent with x0 and u (``simulate`` solves it): IDAS's initial-condition line search can fail
    on a stiff start (the split axle's carrier spins up at ~5000 rad/s^2 before the shafts twist)."""
    x = ca.SX.sym("x", model.nx)
    z = ca.SX.sym("z", model.nz)
    p = ca.SX.sym("p", model.nu)
    xd, g = model.f_time(x, p, z, kappa)
    return ca.integrator("step", "idas", {"x": x, "z": z, "p": p, "ode": xd, "alg": g}, 0.0, dt,
                         {"abstol": 1e-6, "reltol": 1e-6, "calc_ic": bool(calc_ic)})


def simulate(model, x0, controller, t_end, dt=0.01, kappa=0.0):
    """Integrate the corner model in time. ``controller(t, x, ch) -> u`` is called every dt with
    the current state and the previous step's output channels. Returns (t, X, U, list of channels)."""
    step = make_stepper(model, dt, kappa, calc_ic=False)
    x = np.asarray(x0, float)
    z = model.solve_algebraic(x, [0.0, 0.0, 0.0], kappa)
    ch = model.channels(x, [0.0, 0.0, 0.0], z, kappa)
    ts, xs, us, chs = [], [], [], []
    for k in range(int(round(t_end / dt))):
        t = k * dt
        u = np.asarray(controller(t, x, ch), float)
        z = model.solve_algebraic(x, u, kappa, z0=z)       # consistent with the new input: IDAS's own initial-
        try:                                                # condition search fails on a step in the input
            r = step(x0=x, z0=z, p=u)
        except RuntimeError as e:
            iu = list(model.x_names).index("u")
            raise RuntimeError(f"integration failed at t = {t:.3f} s (u = {np.round(u, 3).tolist()}, "
                               f"speed {x[iu]:.2f} m/s): {str(e).splitlines()[-1]}") from e
        x, z = np.asarray(r["xf"]).ravel(), np.asarray(r["zf"]).ravel()
        ch = model.channels(x, u, z, kappa)
        ts.append(t + dt); xs.append(x); us.append(u); chs.append(ch)
    return np.array(ts), np.array(xs), np.array(us), chs
