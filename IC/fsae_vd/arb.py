"""Anti-roll bar cross sections: how the tube and blade sections set the bar's stiffness, mass and stress.

The roll stiffness an ARB gives at the wheels is set by three springs in series, all of them functions of a
cross section:

    torsion tube     k_t = G J / L_t                 J = pi (D^4 - d^4) / 32   (hollow round; d = 0 is solid)
    each blade       k_b = 3 E I_b / L_b             I_b = w t^3 / 12          (flat blade bent about its thin axis)
                     (cantilever tip deflection F L^3 / 3EI, read as a rotation at the bar: (F L^3/3EI) / L for a
                      torque F L, i.e. a rotational compliance L_b / (3 E I_b))

    1 / k_bar = 1 / k_t + 2 / k_b                    [N*m/rad, relative twist of the two blade roots]

and the roll stiffness at the wheels is K = k_bar * r^2 * t^2, with r the blade rotation per unit wheel travel and t
the track. A blade whose width / thickness are not recorded is treated as rigid (the bar's own k_t, as before).

The cross-sectional area A = pi (D^2 - d^2) / 4 is what the bar weighs (m = rho A L_t), and J grows with the fourth
power of the diameter while A grows with the second: a larger, thinner tube is stiffer for its mass, until the wall is
too thin to carry the shear stress tau = T D / (2 J) (or to make / weld). ``section_props`` gives every number,
``arb_report`` the bar on the car (stiffness split, how much of the tube's stiffness reaches the wheels, stress and
safety factor at a design roll angle), ``design_tube`` the lightest tube from a list of sizes (or a continuous range)
that meets a target roll stiffness and safety factor.
"""
from __future__ import annotations

import dataclasses as dc

import numpy as np
import pandas as pd

INCH = 0.0254

# common 4130 / 1020 DOM round tube in inch sizes (OD, wall): what the team can buy
STANDARD_TUBES_IN = [(od, w) for od in (0.375, 0.5, 0.625, 0.75, 0.875, 1.0)
                     for w in (0.028, 0.035, 0.049, 0.058, 0.065, 0.083, 0.095, 0.120) if w < od / 2 - 1e-9] + \
                    [(od, od / 2) for od in (0.375, 0.5, 0.625, 0.75)]           # solid bar (wall = radius)


# ------------------------------------------------------------------ cross sections
def tube_id(ax) -> float | None:
    """Inner diameter [m]: from arb_wall when it is set (it wins over arb_id), else arb_id, else solid (0)."""
    if ax.arb_od is None:
        return None
    wall = getattr(ax, "arb_wall", None)
    if wall is not None:
        return max(ax.arb_od - 2 * wall, 0.0)
    return ax.arb_id if ax.arb_id is not None else 0.0


@dc.dataclass
class Section:
    """Hollow round tube (solid when d = 0)."""
    D: float          # outer diameter [m]
    d: float = 0.0    # inner diameter [m]

    @property
    def wall(self):
        return (self.D - self.d) / 2

    @property
    def area(self):           # m^2
        return np.pi * (self.D ** 2 - self.d ** 2) / 4

    @property
    def J(self):              # polar second moment [m^4]
        return np.pi * (self.D ** 4 - self.d ** 4) / 32

    @property
    def I(self):              # bending second moment [m^4]
        return self.J / 2

    @property
    def Zp(self):             # torsional section modulus J / r_o [m^3]: tau_max = T / Zp
        return self.J / (self.D / 2)

    def valid(self):
        return self.D > 0 and 0 <= self.d < self.D


@dc.dataclass
class Blade:
    """Flat rectangular blade bent about its thin axis (blade 'flat' to the drop-link load)."""
    w: float          # width [m] (the dimension that does not resist the bending)
    t: float          # thickness [m] (in the load direction)

    @property
    def area(self):
        return self.w * self.t

    @property
    def I(self):
        return self.w * self.t ** 3 / 12

    @property
    def Z(self):              # bending section modulus [m^3]
        return self.I / (self.t / 2)


def section_of(ax) -> Section | None:
    d = tube_id(ax)
    return None if d is None else Section(ax.arb_od, d)


def blade_of(ax) -> Blade | None:
    w, t = getattr(ax, "arb_blade_width", None), getattr(ax, "arb_blade_thickness", None)
    return Blade(w, t) if w and t else None


# ------------------------------------------------------------------ stiffness
def torsion_rate(ax, sec: Section | None = None) -> float | None:
    """Tube torsional stiffness G J / L_t [N*m/rad]."""
    sec = sec or section_of(ax)
    if sec is None or ax.arb_torsion_length is None:
        return None
    return ax.arb_G * sec.J / ax.arb_torsion_length


def blade_rate(ax, Lb: float, blade: Blade | None = None) -> float | None:
    """One blade's bending stiffness as a rotation at the bar, 3 E I / L_b [N*m/rad]; None = rigid / not recorded."""
    blade = blade or blade_of(ax)
    if blade is None or not Lb:
        return None
    E = getattr(ax, "arb_blade_E", None) or ax.arb_E
    return 3 * E * blade.I / Lb


def bar_rate(ax, Lb: float, sec: Section | None = None, blade: Blade | None = None) -> float | None:
    """Rotational stiffness of the whole bar (tube + both blades in series) [N*m/rad]."""
    kt = torsion_rate(ax, sec)
    if kt is None:
        return None
    kb = blade_rate(ax, Lb, blade)
    return kt if kb is None else 1.0 / (1.0 / kt + 2.0 / kb)


def roll_stiffness(ax, rot_per_travel: float, Lb: float, track: float, sec=None, blade=None) -> float | None:
    """ARB roll stiffness at the wheels [N*m/rad] = k_bar r^2 t^2 (r = blade rotation per wheel travel)."""
    if Lb == 0:
        return 0.0                       # disconnected
    k = bar_rate(ax, Lb, sec, blade)
    return None if k is None else k * rot_per_travel ** 2 * track ** 2


def mass(ax, Lb: float | None = None, sec: Section | None = None, blade: Blade | None = None) -> float | None:
    """Tube mass rho A L_t, plus the two blades (w t L_b) when their section is recorded [kg]."""
    sec = sec or section_of(ax)
    if sec is None or ax.arb_torsion_length is None:
        return None
    m = ax.arb_density * sec.area * ax.arb_torsion_length
    blade = blade or blade_of(ax)
    if blade is not None and Lb:
        m += 2 * ax.arb_density * blade.area * Lb
    return m


# ------------------------------------------------------------------ the bar on the car
def arb_report(ax, rot_per_travel: float | None, Lb: float | None, track: float, roll_deg: float | None = None,
               sec: Section | None = None, blade: Blade | None = None) -> dict:
    """Section properties, stiffness split, mass and stress of one axle's ARB.

    rot_per_travel: blade rotation per unit wheel travel [rad/m] (from the hardpoints, or arb_motion_ratio / L_b).
    roll_deg: body roll for the stress check (default ax.arb_design_roll_deg)."""
    sec = sec or section_of(ax)
    blade = blade or blade_of(ax)
    out = {"section_ok": bool(sec is not None and sec.valid())}
    if sec is None:
        return out
    out.update({"od": sec.D, "id": sec.d, "wall": sec.wall, "area": sec.area, "J": sec.J, "Zp": sec.Zp,
                "solid": sec.d == 0})
    # a solid bar of the same OD: how much of its stiffness the tube keeps for how much of its mass
    solid = Section(sec.D, 0.0)
    out["J_frac_of_solid"] = sec.J / solid.J
    out["area_frac_of_solid"] = sec.area / solid.area
    kt = torsion_rate(ax, sec)
    out["k_torsion"] = kt
    out["mass"] = mass(ax, Lb, sec, blade)
    if blade is not None:
        out.update({"blade_w": blade.w, "blade_t": blade.t, "blade_area": blade.area, "blade_I": blade.I})
    if kt is None or not Lb:
        return out
    kb = blade_rate(ax, Lb, blade)
    kbar = bar_rate(ax, Lb, sec, blade)
    out.update({"k_blade": kb, "k_bar": kbar,
                # share of the tube's own stiffness that survives the blades' bending (1 = rigid blades)
                "effectiveness": kbar / kt,
                "blades_rigid": kb is None})
    if rot_per_travel is None:
        return out
    K = roll_stiffness(ax, rot_per_travel, Lb, track, sec, blade)
    out["roll_stiffness"] = K                                   # N*m/rad
    out["roll_stiffness_per_kg"] = K / out["mass"] if out["mass"] else None
    # stress at the design roll: opposite wheel travel z = phi t / 2, relative blade-root twist 2 r z
    phi = np.radians(ax.arb_design_roll_deg if roll_deg is None else roll_deg)
    twist = abs(2 * rot_per_travel * phi * track / 2)          # magnitude: the blade's sign convention is the side's
    T = kbar * twist                                            # torque through the bar [N*m]
    tau = T / sec.Zp
    out.update({"design_roll_deg": np.degrees(phi), "torque": T, "tube_twist_deg": np.degrees(T / kt),
                "tau_tube": tau})
    if ax.arb_yield_strength:
        out["sf_tube"] = (ax.arb_yield_strength / np.sqrt(3)) / tau if tau else np.inf   # von Mises shear yield
    if blade is not None:
        sig = T / blade.Z                                       # root bending moment = blade force x L_b = T
        out["sigma_blade"] = sig
        ys = getattr(ax, "arb_blade_yield_strength", None) or ax.arb_yield_strength
        if ys:
            out["sf_blade"] = ys / sig if sig else np.inf
    sfs = [out[k] for k in ("sf_tube", "sf_blade") if k in out]
    out["sf_min"] = min(sfs) if sfs else None
    return out


# ------------------------------------------------------------------ section design
def tube_table(ax, rot_per_travel: float, Lb: float, track: float, sizes_in=None, roll_deg=None) -> pd.DataFrame:
    """Every tube size (OD, wall in inches) with its area, J, mass, roll stiffness and safety factor on this axle."""
    rows = []
    for od, w in (sizes_in or STANDARD_TUBES_IN):
        D = od * INCH
        sec = Section(D, max(D - 2 * w * INCH, 0.0))
        r = arb_report(ax, rot_per_travel, Lb, track, roll_deg, sec=sec)
        rows.append({"od_in": od, "wall_in": w, "solid": sec.d == 0, "area_mm2": sec.area * 1e6, "J_mm4": sec.J * 1e12,
                     "mass_kg": r.get("mass"), "roll_stiffness_Nm_deg": (r.get("roll_stiffness") or np.nan) / np.degrees(1),
                     "effectiveness": r.get("effectiveness"), "tau_MPa": (r.get("tau_tube") or np.nan) / 1e6,
                     "sf_min": r.get("sf_min"),
                     "Nm_deg_per_kg": (r.get("roll_stiffness_per_kg") or np.nan) / np.degrees(1)})
    return pd.DataFrame(rows)


def design_tube(ax, rot_per_travel: float, Lb: float, track: float, target_Nm_deg: float, min_sf: float = 1.5,
                sizes_in=None, tol: float = 0.05, roll_deg=None, continuous: tuple | None = None) -> dict:
    """Lightest tube whose roll stiffness is within ``tol`` of (or above, when ``tol`` is None) the target, with a
    safety factor of at least ``min_sf`` at the design roll.

    continuous: ((od_lo, od_hi), (wall_lo, wall_hi)) in meters searches a continuous OD x wall range instead of
    ``sizes_in`` (minimize mass subject to the stiffness and stress constraints)."""
    if continuous is None:
        df = tube_table(ax, rot_per_travel, Lb, track, sizes_in, roll_deg)
        k = df["roll_stiffness_Nm_deg"]
        ok = (k >= target_Nm_deg * (1 - (tol or 0.0)))
        if tol is not None:
            ok &= k <= target_Nm_deg * (1 + tol)
        if ax.arb_yield_strength:
            ok &= df["sf_min"].fillna(0) >= min_sf
        cand = df[ok]
        if not len(cand):
            return {"found": False, "table": df, "reason": "no listed tube meets the stiffness and safety-factor targets"}
        best = cand.loc[cand["mass_kg"].idxmin()]
        return {"found": True, "od": best.od_in * INCH, "wall": best.wall_in * INCH, "row": best.to_dict(), "table": df}
    from scipy import optimize as so
    (dlo, dhi), (wlo, whi) = continuous
    target = target_Nm_deg * np.degrees(1)

    def rep(x):
        D, w = x
        return arb_report(ax, rot_per_travel, Lb, track, roll_deg, sec=Section(D, max(D - 2 * w, 0.0)))

    cons = [{"type": "ineq", "fun": lambda x: rep(x)["roll_stiffness"] / target - 1},
            {"type": "ineq", "fun": lambda x: x[0] / 2 - x[1]}]                 # wall no thicker than the radius
    if tol is not None:
        cons.append({"type": "ineq", "fun": lambda x: 1 + tol - rep(x)["roll_stiffness"] / target})
    if ax.arb_yield_strength:
        cons.append({"type": "ineq", "fun": lambda x: rep(x)["sf_min"] / min_sf - 1})
    best = None
    for D0 in np.linspace(dlo, dhi, 4):         # a few starts: the feasible set is not convex in (D, wall)
        for w0 in np.linspace(wlo, min(whi, D0 / 2), 3):
            r = so.minimize(lambda x: rep(x)["mass"], [D0, w0], method="SLSQP", bounds=[(dlo, dhi), (wlo, whi)],
                            constraints=cons, options={"ftol": 1e-10, "maxiter": 200})
            if r.success and all(c["fun"](r.x) > -1e-6 for c in cons) and (best is None or r.fun < best.fun):
                best = r
    if best is None:
        return {"found": False, "reason": "no OD x wall in the range meets the stiffness and safety-factor targets"}
    D, w = best.x
    return {"found": True, "od": float(D), "wall": float(w), "row": rep(best.x)}
