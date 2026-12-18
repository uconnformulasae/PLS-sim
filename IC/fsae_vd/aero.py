"""Attitude-sensitive aerodynamics of the CT-17IC aero package.

The car is split into three aerodynamic components (front wing, rear wing,
body = chassis + sidepods + wheels + driver + radiator). Each has a downforce
and drag at the reference attitude (the binder's 3D CFD split, scaled to the
coast-down measurement), a center of pressure (x, z) and a span. At any
operating point the model takes the chassis attitude from the suspension model

    zf, zr   body drop at the front / rear axle (+ = lower), so heave and pitch
    phi      roll (+ = body leans to the outside of the turn)
    beta     body slip angle at the CG (+ = velocity points into the turn)
    kappa    path curvature (yaw rate / speed)

and returns the forces and moments on the car:

  * ground effect - the front wing works close to the ground; its downforce
    follows CL(h/c) (published single-element shape, Zerihan & Zhang 2000,
    replaceable by a CFD ride-height sweep). Heave and pitch move the wing.
  * pitch - nose-down pitch raises every wing's angle of attack
    (dClA/dalpha, saturating beyond alpha_lin as the elements stall).
  * roll - each wing is two halves at y = +/- span/4. Roll moves one half
    toward the ground and the other away (front wing in ground effect), and
    in a turn the outer half travels faster (v (1 + y kappa)): both shift
    downforce to the outside and give an aero rolling moment.
  * yaw - every component sees its own flow angle
    beta_i = beta + x_i kappa (x_i from the CG): the front wing sees the flow
    from inside the turn, the rear wing from outside (curved flow). Downforce
    falls and drag rises with the square of the local angle; endplates and
    body sides give a side force and an aero yaw moment.
  * drag - per component, with an induced part that follows the downforce,
    acting at its own height: the drag pitching moment unloads the front axle.
  * DRS (optional, not on CT-17) - rear wing flap opened on straights.

Attitude map (aero.attitude_map): the saved 3-D CFD runs of the car (straight line, 15 mm lower, nose 10 mm
down / tail 10 mm up) set each component's ride-height and pitch response. The CFD's change of each component's
downforce and drag between runs (scaled to the coast-down level) is what the model must reproduce; whatever the
physics above does not already give is added as a linear correction in the component's local drop and the pitch,
ClA_i += k_h z_i + k_p theta (and the same for CdA). Linear in between is smooth (no steps for the lap solver),
and the inputs are held at the edge of the runs' range (|z_i| <= the largest drop tested, |theta| <= the largest
pitch, then easing smoothly to a constant 25 % beyond), so a very soft setup cannot extrapolate to unbounded downforce
or negative drag, and the lap solver sees no kink. Yaw and roll stay the
model's (the yaw run gains downforce, which is likely grid noise on a 32 mm mesh).

The front/rear axle split includes the drag moment:
    F_front = (sum F_i (x_i + L) - sum D_i z_i) / L,   x_i from the front axle.

Everything is vectorized; ``AeroModel.evaluate`` is called inside the
vehicle state's fixed-point loop (aero <-> ride height <-> slip angle).
"""
from __future__ import annotations

import dataclasses as dc

import numpy as np
import pandas as pd

from .config import CarConfig, MissingDataError
from .units import G0, INCH, LBF

# Front wing CL / CL(max) versus ground clearance / chord. Shape after Zerihan & Zhang
# (2000), single-element wing in ground effect with a moving ground: downforce rises as the
# wing approaches the ground, peaks near h/c = 0.1 and drops below it (boundary-layer
# separation on the suction side). Replace with a CFD ride-height sweep when available
# (aero.ground_effect: [[h/c, factor], ...]).
GROUND_EFFECT_DEFAULT = np.array([
    [0.040, 0.70], [0.056, 0.77], [0.067, 0.84], [0.079, 0.91], [0.090, 0.96], [0.112, 1.00],
    [0.134, 0.99], [0.179, 0.94], [0.224, 0.88], [0.313, 0.80], [0.448, 0.71], [0.671, 0.63],
    [1.000, 0.58], [2.000, 0.54], [10.00, 0.52]])

COMPONENTS = ("front_wing", "rear_wing", "body")
DEG = np.pi / 180


@dc.dataclass
class Component:
    name: str
    ClA: float                 # downforce coefficient x area at the reference attitude [m^2] (+ = down)
    CdA: float                 # [m^2]
    x: float | None            # center of pressure, from the front axle, + forward [m]
    z: float                   # height of the drag / side-force line of action [m]
    span: float                # [m]
    chord: float | None = None              # main-element chord (ground effect) [m]
    ground_clearance: float | None = 0.0508 # static clearance of the lowest element [m]; None = no ground effect
    dClA_dalpha: float = 0.0                # per degree of nose-down pitch [m^2/deg]
    alpha_lin_deg: float = 3.0              # pitch range of the linear slope (saturates beyond)
    dClA_dh: float = 0.0                    # extra ride-height sensitivity [m^2/m], + = more downforce when lower
    yaw_loss_10deg: float = 0.0             # fraction of downforce lost at 10 deg local flow angle
    yaw_drag_10deg: float = 0.0             # fractional drag rise at 10 deg
    side_area: float = 0.0                  # side-force slope CyA [m^2/rad]
    induced_drag: float = 0.0               # fraction of CdA that scales with (ClA/ClA_ref)^2
    mass: float = 0.0                       # [kg] (wings-off comparisons, inertia)
    drs_cl_ratio: float | None = None       # ClA open / closed (rear wing only)
    drs_cd_ratio: float | None = None
    cfd_lift: float | None = None           # binder CFD split [N] (sets the shares before calibration)
    cfd_drag: float | None = None
    k_lift: float = 1.0                     # change of this part's ClA from the calibrated car (a wing design or angle
    k_drag: float = 1.0                     # change); applied after the calibration, so it moves the whole car's total

    @classmethod
    def from_dict(cls, name, d: dict):
        known = {f.name for f in dc.fields(cls)}
        bad = set(d) - known - {"cfd_downforce", "x_from_front_axle"}
        if bad:
            raise KeyError(f"aero.components.{name}: unknown keys {sorted(bad)}")
        kw = {k: v for k, v in d.items() if k in known}
        if "cfd_downforce" in d:
            kw["cfd_lift"] = d["cfd_downforce"]
        if "x_from_front_axle" in d:
            kw["x"] = d["x_from_front_axle"]
        kw.setdefault("ClA", 0.0)
        kw.setdefault("CdA", 0.0)
        kw.setdefault("z", 0.3)
        kw.setdefault("span", 1.0)
        kw.setdefault("x", None)
        return cls(name=name, **kw)


class AeroModel:
    """Component aero model. ``L`` wheelbase, ``a`` CG to front axle."""

    def __init__(self, comps: list[Component], L: float, a: float, rho: float, ground_effect=None,
                 drs: dict | None = None, constant: bool = False):
        self.comps = comps
        self.L, self.a, self.rho = L, a, rho
        ge = np.asarray(ground_effect if ground_effect is not None else GROUND_EFFECT_DEFAULT, float)
        self.ge_hc, self.ge_f = ge[:, 0], ge[:, 1]
        self.drs = dict(drs or {})
        self.constant = constant            # True: no attitude sensitivity (original model)
        self.notes = []
        self.dz0_front = 0.0                # static drop from the aero reference ride height [m] (+ = lower), added to heave
        self.dz0_rear = 0.0
        self.att = {}                       # attitude map: {component: (k_h, k_p) of ClA, CdA and the front-axle share of
                                            # the component's load (its center of pressure moving), [m^2/m, m^2/rad]
        self.att_lim = (0.0, 0.0)           # held beyond: largest |local drop| [m] and |pitch| [rad] of the CFD runs

    # ------------------------------------------------------------------ construction
    @classmethod
    def from_config(cls, cfg: CarConfig, L: float, a: float, defer_changes: bool = False):
        """``defer_changes``: keep the design changes (k_lift / k_drag, static ride height against the aero reference)
        for apply_changes(), so a caller that scales the model to a measurement (Vehicle) does it on the car as
        measured and the changes then move the result."""
        A = cfg.aero
        rho = A.density()
        comps = []
        if A.model == "constant" or not A.components:
            # original model: two point loads at the axles, drag at the CG height (no moment)
            cla = A.cla() or (0.0, 0.0)
            cda = A.CdA or 0.0
            comps = [Component("front_axle", cla[0], cda * 0.5, 0.0, cfg.mass.cg_height or 0.3, 1.0),
                     Component("rear_axle", cla[1], cda * 0.5, -L, cfg.mass.cg_height or 0.3, 1.0)]
            m = cls(comps, L, a, rho, constant=True)
            m.notes.append("aero: constant model (no ride-height / pitch / roll / yaw sensitivity)")
            return m
        for name, d in A.components.items():
            comps.append(Component.from_dict(name, d))
        m = cls(comps, L, a, rho, A.ground_effect, A.drs)
        # shares from the CFD split when ClA / CdA are not given directly
        if all(c.cfd_lift is not None for c in comps):
            tl = sum(c.cfd_lift for c in comps)
            td = sum(c.cfd_drag for c in comps)
            tgt_l = A.calib_ClA if A.calib_ClA is not None else tl
            tgt_d = A.calib_CdA if A.calib_CdA is not None else td
            for c in comps:
                c.ClA = c.cfd_lift / tl * tgt_l
                c.CdA = c.cfd_drag / td * tgt_d
        # center of pressure: solve the one unknown x (normally the body) from the measured balance
        unk = [c for c in comps if c.x is None]
        ks = [c for c in comps if c.k_lift != 1.0 or c.k_drag != 1.0]
        if len(unk) > 1:
            raise MissingDataError("aero.components: only one component may have x = null "
                                   f"(solved from calib_front_fraction); got {[c.name for c in unk]}")
        if unk:
            share = getattr(A, "calib_front_axle_share", None)
            if A.calib_front_fraction is None and share is None:
                raise MissingDataError(f"aero.components.{unk[0].name}.x is null: give it, or "
                                       "aero.calib_front_fraction / aero.calib_front_axle_share to solve it")
            c0 = unk[0]
            m._balance = ("cop" if A.calib_front_fraction is not None else "axle",
                          A.calib_front_fraction if A.calib_front_fraction is not None else share, c0.name)
            tot = sum(c.ClA for c in comps)
            known = sum(c.ClA * (c.x + L) for c in comps if c is not c0)
            if abs(c0.ClA) < 1e-9:
                raise MissingDataError(f"aero: cannot place {c0.name} (zero downforce)")
            if A.calib_front_fraction is not None:
                # center of pressure of the downforce alone
                c0.x = (A.calib_front_fraction * tot * L - known) / c0.ClA - L
                m.notes.append(f"aero: {c0.name} center of pressure solved at x = {c0.x:+.3f} m from the front axle "
                               f"to give {A.calib_front_fraction:.1%} front balance")
            else:
                # measured axle loads: drag at height z moves D z / L from the front axle to the rear,
                # so the downforce has to sit further forward than the measured split
                drag_moment = sum(c.CdA * c.z for c in comps)
                c0.x = (share * tot * L + drag_moment - known) / c0.ClA - L
                m.notes.append(f"aero: {c0.name} center of pressure solved at x = {c0.x:+.3f} m from the front axle "
                               f"to give {share:.1%} of the aero load on the front axle (drag transfer included; "
                               f"downforce center of pressure {(share * tot * L + drag_moment) / (tot * L):.1%})")
        if getattr(A, "attitude_map", None):
            m.fit_attitude_map(A.attitude_map)
        # design changes from the calibrated car (after the balance solve, so the body stays where the measurement put it)
        rf, rr = getattr(A, "reference_ride_height_front", None), getattr(A, "reference_ride_height_rear", None)
        m._changes = (ks, float(rf - cfg.front.ride_height) if rf is not None and cfg.front.ride_height is not None else 0.0,
                      float(rr - cfg.rear.ride_height) if rr is not None and cfg.rear.ride_height is not None else 0.0)
        if not defer_changes:
            m.apply_changes()
        return m

    def apply_changes(self):
        """Apply the design changes kept by from_config: each part's k_lift / k_drag and the static ride height against
        the aero reference (+ = car lower, as heave). Once."""
        ks, dzf, dzr = getattr(self, "_changes", ((), 0.0, 0.0))
        self._changes = ((), 0.0, 0.0)
        for c in ks:
            c.ClA *= c.k_lift
            c.dClA_dalpha *= c.k_lift
            c.dClA_dh *= c.k_lift
            c.CdA *= c.k_drag
            if c.name in self.att:
                kh, kp, dh, dp, mh, mp = self.att[c.name]
                self.att[c.name] = (kh * c.k_lift, kp * c.k_lift, dh * c.k_drag, dp * c.k_drag, mh * c.k_lift, mp * c.k_lift)
            self.notes.append(f"aero: {c.name} ClA x {c.k_lift:.3f}, CdA x {c.k_drag:.3f} from the calibrated car")
        self.dz0_front, self.dz0_rear = dzf, dzr
        if dzf or dzr:
            self.notes.append(f"aero: static ride height {1e3 * dzf:+.1f} mm front, {1e3 * dzr:+.1f} mm rear lower than the aero reference")

    def scale(self, k_lift=1.0, k_drag=1.0):
        for c in self.comps:
            c.ClA *= k_lift
            c.dClA_dalpha *= k_lift
            c.dClA_dh *= k_lift
            c.CdA *= k_drag
        self.att = {n: (a * k_lift, b * k_lift, c * k_drag, d * k_drag, e * k_lift, f * k_lift) for n, (a, b, c, d, e, f) in self.att.items()}

    def fit_attitude_map(self, path):
        """Fit the ride-height and pitch response of each component to the CFD attitude table (module docstring)."""
        tab = pd.read_csv(path, comment="#")
        runs = {st: g.set_index("component") for st, g in tab.groupby("state")}
        if "base" not in runs:
            raise MissingDataError(f"aero.attitude_map {path}: no 'base' run")
        B = runs["base"]
        use = [st for st in ("heave", "pitch") if st in runs]
        names = [c.name for c in self.comps if c.name in B.index]
        if not use or not names:
            self.notes.append(f"aero: attitude map {path} has no heave / pitch run for the model's components: not used")
            return
        sp = float(B["speed"].iloc[0])
        q_cfd = 0.5 * float(B["rho"].iloc[0]) * sp ** 2
        q = 0.5 * self.rho * sp ** 2
        self.att = {}
        m0 = self.evaluate(np.array([sp]), detail=True)
        sL = float(m0["F"][0]) / q / (B["downforce_N"].sum() / q_cfd)          # this model's level over the CFD's
        sD = float(m0["D"][0]) / q / (B["drag_N"].sum() / q_cfd)
        att = {st: (float(runs[st]["drop_front_m"].iloc[0]), float(runs[st]["drop_rear_m"].iloc[0])) for st in use}
        L = self.L
        geo = {}                                                                # per run: (local drop of each part, pitch)
        for st, (zf, zr) in att.items():
            geo[st] = ({c.name: zf + (zf - zr) * c.x / L for c in self.comps}, (zf - zr) / L)
        self.att_lim = (max(abs(z) for g, _ in geo.values() for z in g.values()), max(abs(t) for _, t in geo.values()))

        def solve(col, key, scale):
            ev = {st: self.evaluate(np.array([sp]), att[st][0], att[st][1], detail=True)["comps"] for st in use}
            e0 = self.evaluate(np.array([sp]), detail=True)["comps"]
            if key == "front":                                                  # the part's own front-axle load
                for e in list(ev.values()) + [e0]:
                    for c in self.comps:
                        if c.name in e:
                            e[c.name]["front"] = (e[c.name]["F"] * (c.x + L) - e[c.name]["D"] * c.z) / L + e[c.name]["Ff_map"]
            out = {}
            for n in names:
                r = {st: scale * (float(runs[st].loc[n, col]) - float(B.loc[n, col])) / q_cfd
                     - (float(ev[st][n][key][0]) - float(e0[n][key][0])) / q for st in use}      # what the model misses [m^2]
                kh = r["heave"] / geo["heave"][0][n] if "heave" in r and abs(geo["heave"][0][n]) > 1e-6 else 0.0
                kp = 0.0
                if "pitch" in r and abs(geo["pitch"][1]) > 1e-9:
                    kp = (r["pitch"] - kh * geo["pitch"][0][n]) / geo["pitch"][1]
                out[n] = (kh, kp)
            return out
        lift = solve("downforce_N", "F", sL)
        self.att = {n: (kh, kp, 0.0, 0.0, 0.0, 0.0) for n, (kh, kp) in lift.items()}
        drag = solve("drag_N", "D", sD)                                         # with the lift fit in (induced drag)
        self.att = {n: (lift[n][0], lift[n][1], drag[n][0], drag[n][1], 0.0, 0.0) for n in names}
        front = solve("front_axle_N", "front", sL)                              # then where each part's load acts
        self.att = {n: (lift[n][0], lift[n][1], drag[n][0], drag[n][1], front[n][0], front[n][1]) for n in names}
        self.notes.append(f"aero: ride-height / pitch map fitted to {len(use) + 1} CFD runs ({', '.join(['base'] + use)}); "
                          f"held beyond {1e3 * self.att_lim[0]:.0f} mm of drop and {np.degrees(self.att_lim[1]):.2f} deg of pitch")

    def get(self, name):
        for c in self.comps:
            if c.name == name:
                return c
        return None

    # ------------------------------------------------------------------ pieces
    def ground_factor(self, h, c: Component):
        """CL(h) / CL(h_static) for a component in ground effect."""
        if c.ground_clearance is None or not c.chord:
            return np.ones_like(np.asarray(h, float))
        hc = np.maximum(np.asarray(h, float), 1e-3) / c.chord
        f = np.where(hc < self.ge_hc[0], self.ge_f[0] * hc / self.ge_hc[0], np.interp(hc, self.ge_hc, self.ge_f))
        f0 = np.interp(c.ground_clearance / c.chord, self.ge_hc, self.ge_f)
        return f / f0

    @staticmethod
    def _hold(x, m):
        """The attitude map's input: x itself across the CFD runs' range (|x| <= m), then easing smoothly (same slope at
        m, no kink for the lap solver or the optimal-control surrogate) to a constant 1.25 m: held, never extrapolated."""
        if m <= 0:
            return np.zeros_like(np.asarray(x, float))
        x = np.asarray(x, float)
        ax = np.abs(x)
        k = 0.25 * m
        return np.where(ax <= m, x, np.sign(x) * (m + k * np.tanh((ax - m) / k)))

    @staticmethod
    def _sat(x, lim):
        return lim * np.tanh(x / lim) if lim > 0 else x

    def drs_open(self, ax, ay_abs):
        d = self.drs
        if not d.get("enabled"):
            return np.zeros(np.broadcast(ax, ay_abs).shape, bool)
        return (np.asarray(ax) > 0.05) & (np.asarray(ay_abs) < d.get("max_ay", 0.4 * G0))

    # ------------------------------------------------------------------ evaluation
    def evaluate(self, v, zf=0.0, zr=0.0, phi=0.0, beta=0.0, kappa=0.0, drs=False, detail=False):
        """Forces at speed v [m/s] and chassis attitude (turn-relative signs, arrays broadcast).

        Returns dict: F_front, F_rear (axle loads incl. drag moment), D, F (total downforce),
        Fy (side force, + toward the turn center), Mz (+ yaws into the turn), Mx (+ loads the
        outside wheels, about the centerline at the ground), Fy_z (sum Fy_i z_i), balance
        (downforce center of pressure, front fraction), comps (per component, if detail)."""
        v = np.asarray(v, float)
        shape = np.broadcast(v, zf, zr, phi, beta, kappa, drs).shape
        v, zf, zr, phi, beta, kappa, drs = (np.broadcast_to(np.asarray(x), shape) for x in
                                            (v, zf, zr, phi, beta, kappa, drs))
        q = 0.5 * self.rho * v ** 2
        L, a = self.L, self.a
        zf, zr = zf + self.dz0_front, zr + self.dz0_rear          # static ride height against the aero reference
        pitch = (zf - zr) / L                                 # rad, + nose down
        Ftot = np.zeros(shape); Mfront = np.zeros(shape); D = np.zeros(shape)
        Fy = np.zeros(shape); Mz = np.zeros(shape); Mx = np.zeros(shape); Fyz = np.zeros(shape)
        Dz = np.zeros(shape)
        per = {}
        for c in self.comps:
            if self.constant:
                Fi = c.ClA * q
                Di = c.CdA * q
                Ftot += Fi; Mfront += Fi * (c.x + L); D += Di
                if detail:
                    per[c.name] = {"F": Fi, "D": Di, "Fy": np.zeros(shape), "Mx": np.zeros(shape),
                                   "yaw_deg": np.zeros(shape), "clearance": np.full(shape, np.nan),
                                   "clearance_min": np.full(shape, np.nan)}
                continue
            xc = c.x + a                                      # from the CG, + forward
            z_loc = zf + (zf - zr) * c.x / L                  # body drop at the component
            dalpha = self._sat(np.degrees(pitch), c.alpha_lin_deg)
            cla = c.ClA + c.dClA_dalpha * dalpha + c.dClA_dh * np.clip(z_loc, -0.05, 0.05)
            cda = c.CdA
            dcop = 0.0
            if c.name in self.att:                            # CFD attitude map, held at the edge of the runs
                kh, kp, dh, dp, mh, mp = self.att[c.name]
                zz, pp = self._hold(z_loc, self.att_lim[0]), self._hold(pitch, self.att_lim[1])
                cla = cla + kh * zz + kp * pp
                cda = np.maximum(cda + dh * zz + dp * pp, 0.2 * c.CdA)
                dcop = mh * zz + mp * pp                      # extra front-axle share of this part's load [m^2]: its CoP moving
            if c.drs_cl_ratio is not None and np.any(drs):
                cla = np.where(drs, cla * c.drs_cl_ratio, cla)
                cda = np.where(drs, cda * (c.drs_cd_ratio if c.drs_cd_ratio is not None else 1.0), cda)
            # local flow angle (curved flow + body slip) and its downforce / drag effect
            b_i = beta + xc * kappa
            yr = (b_i / (10 * DEG)) ** 2
            f_yaw = np.clip(1.0 - c.yaw_loss_10deg * yr, 0.3, 1.0)
            # two halves: roll changes their ground clearance, yaw rate their speed
            yc = c.span / 4
            h0 = (c.ground_clearance if c.ground_clearance is not None else np.nan) - z_loc
            h_out, h_in = h0 - phi * yc, h0 + phi * yc
            q_out = q * (1 + yc * kappa) ** 2
            q_in = q * np.maximum(1 - yc * kappa, 0.0) ** 2
            g_out, g_in = self.ground_factor(h_out, c), self.ground_factor(h_in, c)
            F_out = 0.5 * cla * f_yaw * g_out * q_out
            F_in = 0.5 * cla * f_yaw * g_in * q_in
            Fi = F_out + F_in
            q_eff = 0.5 * (q_out + q_in)
            ratio = Fi / np.maximum(q_eff, 1e-9) / c.ClA if abs(c.ClA) > 1e-9 else 1.0
            Di = cda * (1 - c.induced_drag + c.induced_drag * ratio ** 2) * (1 + c.yaw_drag_10deg * yr) * q_eff
            Fyi = -c.side_area * b_i * q_eff
            Mxi = (F_out - F_in) * yc
            Ff_map = dcop * q_eff * f_yaw
            Ftot += Fi; Mfront += Fi * (c.x + L) + Ff_map * L; D += Di; Dz += Di * c.z
            Fy += Fyi; Mz += Fyi * xc; Mx += Mxi; Fyz += Fyi * c.z
            if detail:
                per[c.name] = {"F": Fi, "D": Di, "Fy": Fyi, "Mx": Mxi, "yaw_deg": np.degrees(b_i),
                               "clearance": h0, "clearance_min": np.minimum(h_out, h_in),
                               "F_out": F_out, "F_in": F_in, "cla": cla * f_yaw, "f_yaw": f_yaw, "Ff_map": Ff_map + 0 * Fi}
        if self.constant:
            Ff = Mfront / L                                    # original model: no drag moment
        else:
            Ff = (Mfront - Dz) / L
        out = {"F_front": Ff, "F_rear": Ftot - Ff, "F": Ftot, "D": D, "Fy": Fy, "Mz": Mz, "Mx": Mx,
               "Fy_z": Fyz, "balance": Mfront / L / np.where(np.abs(Ftot) > 1e-6, Ftot, np.nan),
               "q": q, "pitch_deg": np.degrees(pitch),
               "M_cg": Mfront - Ftot * (L - a),                 # downforce pitching moment about the CG (+ nose down)
               "Dz": Dz if not self.constant else D * 0.0,      # sum D_i z_i (drag moment about the ground)
               "cop_y": Mx / np.where(np.abs(Ftot) > 1e-6, Ftot, np.nan),   # lateral center of pressure of the downforce, + outside [m]
               "map_held": ((np.abs(zf) > self.att_lim[0]) | (np.abs(zr) > self.att_lim[0]) | (np.abs(pitch) > self.att_lim[1])) if self.att else np.zeros(shape, bool)}
        if detail:
            out["comps"] = per
        return out

    # ------------------------------------------------------------------ reporting
    def table(self) -> pd.DataFrame:
        rows = []
        for c in self.comps:
            rows.append({"component": c.name, "ClA [m^2]": c.ClA, "CdA [m^2]": c.CdA,
                         "L/D": c.ClA / c.CdA if c.CdA else np.nan,
                         "x from front axle [m]": c.x, "z [m]": c.z, "span [m]": c.span,
                         "clearance [mm]": None if c.ground_clearance is None else 1e3 * c.ground_clearance,
                         "dClA/dpitch [m^2/deg]": c.dClA_dalpha, "yaw loss @10 deg": c.yaw_loss_10deg,
                         "CyA [m^2/rad]": c.side_area, "mass [kg]": c.mass})
        df = pd.DataFrame(rows).set_index("component")
        tot = df[["ClA [m^2]", "CdA [m^2]", "mass [kg]"]].sum()
        df.loc["total", ["ClA [m^2]", "CdA [m^2]", "mass [kg]"]] = tot.values
        df.loc["total", "L/D"] = tot["ClA [m^2]"] / tot["CdA [m^2]"] if tot["CdA [m^2]"] else np.nan
        return df


# --------------------------------------------------------------------------- inertia estimates
def estimate_inertias(cfg: CarConfig, aero: AeroModel | None = None):
    """(Izz, Ixx_sprung, Iyy_sprung) [kg m^2]: configured values, otherwise estimated from the
    mass and wheelbase/track (radius of gyration 0.38 L in yaw, 0.30 x average track in roll),
    plus the wings as point masses at their centers of pressure. Returns (I, notes)."""
    m = cfg.mass.total
    L = cfg.geometry.wheelbase
    t = 0.5 * (cfg.geometry.track_front + cfg.geometry.track_rear)
    h = cfg.mass.cg_height
    a = L * (1 - cfg.mass.front_weight_fraction)
    notes = []
    wings = []
    if aero is not None and not aero.constant:
        wings = [(c.mass, c.x + a, c.z - h) for c in aero.comps if c.mass and c.name != "body"]
    mw = sum(w[0] for w in wings)
    Iz_w = sum(mm * x ** 2 for mm, x, _ in wings)
    Ix_w = sum(mm * z ** 2 for mm, _, z in wings)
    Iy_w = sum(mm * (x ** 2 + z ** 2) for mm, x, z in wings)
    Iz = cfg.mass.yaw_inertia
    if Iz is None:
        Iz = (m - mw) * (0.38 * L) ** 2 + Iz_w
        notes.append(f"mass.yaw_inertia ESTIMATED {Iz:.0f} kg m^2 (supply from CAD)")
    Ix = cfg.mass.roll_inertia
    if Ix is None:
        Ix = (m - mw) * (0.30 * t) ** 2 * 0.85 + Ix_w
        notes.append(f"mass.roll_inertia ESTIMATED {Ix:.1f} kg m^2 (supply from CAD)")
    Iy = cfg.mass.pitch_inertia
    if Iy is None:
        Iy = 0.9 * (m - mw) * (0.38 * L) ** 2 + Iy_w
        notes.append(f"mass.pitch_inertia ESTIMATED {Iy:.0f} kg m^2 (supply from CAD)")
    return (float(Iz), float(Ix), float(Iy)), notes


# --------------------------------------------------------------------------- binder reference data
BINDER = {
    # coast-down test, wings on / off (aero binder p.38); CL, CD on the full-car frontal area
    "coastdown_wings_on": {"CL": 1.81, "CD": 1.10, "speed_mph": 45.0},
    "coastdown_wings_off": {"CL": -0.104, "CD": 0.58, "speed_mph": 45.0},
    # full-car 3D CFD (p.22 / p.33)
    "cfd_full_car": {"CL": 1.8441, "CD": 1.1417, "area_m2": 1.098},
    # downforce split at 35 mph (p.8)
    "axle_split_35mph_lbf": (62.16, 48.84),
    # binder OptimumLap point-mass predictions (p.33) and testing-day results (p.39), s
    "optimumlap_3d": {"acceleration": 4.19, "skidpad": 5.143, "autocross": 45.13, "endurance_lap": 131.48},
    "testing_day": {"acceleration": 4.150, "skidpad": 5.100, "autocross": 45.214, "endurance_lap": 132.06},
    # wing mount design loads (p.29, p.30)
    "front_wing_design_downforce_lbf": 150.0, "front_wing_design_drag_lbf": 50.0,
}


def binder_reference(veh) -> pd.DataFrame:
    """The binder's measured / CFD aero numbers next to what the model gives at the same speed."""
    A = veh.aero_model
    area = veh.cfg.aero.reference_area or BINDER["cfd_full_car"]["area_m2"]
    rows = []
    v45 = 45 * 0.44704
    st = veh.state(v45, 0.0, 0.0)
    q45 = 0.5 * veh.rho * v45 ** 2
    rows.append({"quantity": "CL at 45 mph (straight, equilibrium ride height)", "binder": 1.81,
                 "model": float(st["downforce"] / q45 / area), "source": "coast-down p.38"})
    rows.append({"quantity": "CD at 45 mph", "binder": 1.10, "model": float(st["drag"] / q45 / area),
                 "source": "coast-down p.38"})
    rows.append({"quantity": "CL full-car 3D CFD", "binder": 1.8441, "model": float(st["downforce"] / q45 / area),
                 "source": "CFD p.33"})
    rows.append({"quantity": "CD full-car 3D CFD", "binder": 1.1417, "model": float(st["drag"] / q45 / area),
                 "source": "CFD p.33"})
    v35 = 35 * 0.44704
    st35 = veh.state(v35, 0.0, 0.0)
    rows.append({"quantity": "downforce CoP, front fraction", "binder": 62.16 / (62.16 + 48.84),
                 "model": float(np.ravel(st35["aero_balance"])[0]), "source": "p.8 (35 mph split)"})
    rows.append({"quantity": "front-axle share incl. drag moment", "binder": np.nan,
                 "model": float(st35["aero_front"] / st35["downforce"]), "source": "model"})
    rows.append({"quantity": "total downforce at 35 mph [lbf]", "binder": 62.16 + 48.84,
                 "model": float(st35["downforce"] / LBF), "source": "p.8 (CHECK: implies ClA 3.3 m^2)"})
    return pd.DataFrame(rows).set_index("quantity")
