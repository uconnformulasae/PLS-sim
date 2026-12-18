"""Forces in the suspension links, and whether the tubes carry them.

The upright (with hub and wheel) is held by six links: the four legs of the two A-arms, the tie rod
and the pull / push rod. Six links, six equilibrium equations: for any force at the tire the link
forces follow from statics alone, with no stiffness needed.

    T = link_forces(corner, pose, F_patch, F_center)        # N, + = tension

``F_patch`` acts at the contact patch (cornering force, vertical load, braking: outboard brakes are
reacted by the upright). ``F_center`` acts at the wheel center (drive force: the torque goes down the
half-shaft, not into the upright). Left-corner axes: x forward, y outboard, z up.

When the rod's outboard end is on an A-arm instead of the upright, that arm also bends; the rod
force and what the upright sees stay exact, and the two leg forces of that arm are its in-plane
(axial) share only.

Lap loads are quasi-static: no curbs, bumps or impacts. ``LOAD_FACTOR`` in the notebooks scales
them for a design margin.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from fsae_vd.hardpoints import _rot_about_point
from .design import LINKS, MATERIALS, tube_area, tube_inertia

LINK_NAMES = list(LINKS)
CHANNELS = ("brake Fx at the patch", "Fy", "Fz", "drive Fx at the wheel center")


def _link_geometry(corner, pose):
    """[(point of application on the upright, force direction per unit link tension)] for the six links."""
    P = corner.P
    u = lambda a, b: (b - a) / np.linalg.norm(b - a)
    out = [(pose.LBJ, u(pose.LBJ, P["CHAS_LowFor"])), (pose.LBJ, u(pose.LBJ, P["CHAS_LowAft"])),
           (pose.UBJ, u(pose.UBJ, P["CHAS_UppFor"])), (pose.UBJ, u(pose.UBJ, P["CHAS_UppAft"])),
           (pose.tie_upr, u(pose.tie_upr, corner.tie_ch0))]
    ur = u(pose.pp_upr, pose.rod_pnt)
    if corner.rod_on == "upright":
        out.append((pose.pp_upr, ur))
    else:
        # rod on an A-arm: the arm turns about its frame axis, so the rod's moment about that axis
        # is balanced by a force at the ball joint normal to the arm's plane
        f, a, bj = ((P["CHAS_LowFor"], P["CHAS_LowAft"], pose.LBJ) if corner.rod_on == "lower"
                    else (P["CHAS_UppFor"], P["CHAS_UppAft"], pose.UBJ))
        e = (a - f) / np.linalg.norm(a - f)
        n = np.cross(f - bj, a - bj)
        n /= np.linalg.norm(n)
        c = (np.cross(pose.pp_upr - f, ur) @ e) / (np.cross(bj - f, n) @ e)
        out.append((bj, c * n))
    return out


def link_forces(corner, pose, F_patch=(0.0, 0.0, 0.0), F_center=(0.0, 0.0, 0.0)):
    """Axial force in each link [N], + = tension, for forces on the wheel at the contact patch and
    at the wheel center. Also 'damper' = force along the damper (+ = compressing it)."""
    A = np.zeros((6, 6))
    for j, (p, d) in enumerate(_link_geometry(corner, pose)):
        A[:3, j], A[3:, j] = d, np.cross(p, d)
    Fp, Fc = np.asarray(F_patch, float), np.asarray(F_center, float)
    b = -np.r_[Fp + Fc, np.cross(pose.cp, Fp) + np.cross(pose.wc, Fc)]
    T = np.linalg.solve(A, b)
    out = dict(zip(LINK_NAMES, T))
    out["damper"] = T[5] * rocker_ratio(corner, pose)
    return out


def rocker_ratio(corner, pose):
    """Damper force per unit rod tension (signed: + = the rod's tension compresses the damper)."""
    P = corner.P
    c, e = corner.rock_c, corner.rock_ax
    coil = _rot_about_point(P["ROCK_CoiPnt"], c, e, pose.rocker)
    ur = (pose.pp_upr - pose.rod_pnt) / np.linalg.norm(pose.pp_upr - pose.rod_pnt)      # tension pulls the rocker toward the wheel
    ud = (coil - P["CHAS_AttPnt"]) / np.linalg.norm(coil - P["CHAS_AttPnt"])            # damper pushes the rocker away from its mount
    return -float((np.cross(pose.rod_pnt - c, ur) @ e) / (np.cross(coil - c, ud) @ e))


class Influence:
    """Link forces per unit wheel force over wheel travel: T = M(z) @ [Fx_brake, Fy, Fz, Fx_drive].
    Rows: the six links then the damper. Built once per axle, then every lap point is a lookup."""

    def __init__(self, corner, travel=np.linspace(-0.03, 0.03, 13)):
        self.corner, self.travel = corner, np.asarray(travel, float)
        unit = [((1, 0, 0), (0, 0, 0)), ((0, 1, 0), (0, 0, 0)), ((0, 0, 1), (0, 0, 0)), ((0, 0, 0), (1, 0, 0))]
        M, guess = [], None
        order = np.argsort(np.abs(self.travel))
        poses = [None] * len(self.travel)
        for sgn in (1, -1):
            guess = None
            for i in order:
                if np.sign(self.travel[i]) in (sgn, 0):
                    poses[i] = corner.solve(self.travel[i], guess=guess)
                    guess = poses[i]._x
        for p in poses:
            cols = [link_forces(corner, p, fp, fc) for fp, fc in unit]
            M.append(np.array([[c[k] for c in cols] for k in LINK_NAMES + ["damper"]]))
        self.M = np.array(M)                                    # [travel, 7, 4]

    def at(self, z):
        """M at wheel travel z (array) -> [n, 7, 4] (clamped at the ends of the sweep)."""
        z = np.clip(np.atleast_1d(np.asarray(z, float)), self.travel[0], self.travel[-1])
        j = np.clip(np.searchsorted(self.travel, z) - 1, 0, len(self.travel) - 2)
        w = ((z - self.travel[j]) / (self.travel[j + 1] - self.travel[j]))[:, None, None]
        return self.M[j] * (1 - w) + self.M[j + 1] * w

    def forces(self, z, fx_brake, fy, fz, fx_drive=0.0):
        """Link forces [n, 7] for wheel travel z and wheel forces (left-corner axes, arrays)."""
        z, fx_brake, fy, fz, fx_drive = np.broadcast_arrays(*(np.atleast_1d(np.asarray(a, float))
                                                              for a in (z, fx_brake, fy, fz, fx_drive)))
        F = np.stack([fx_brake, fy, fz, fx_drive], axis=1)
        return np.einsum("nij,nj->ni", self.at(z), F)


def wheel_forces(veh, st):
    """Tire forces on each wheel for a solved vehicle state, in left-corner axes (y outboard):
    {wheel: (Fx_brake, Fy, Fz, Fx_drive)}. The axle's cornering force is shared between its wheels
    in proportion to their grip (mu x load)."""
    fx, drive, brk = veh._wheel_fx(st["v"], st["ax"], st)
    req_f, req_r = veh.axle_requirements(st)
    braking = np.asarray(brk) > 0
    out = {}
    for axle, req, (o, i) in (("f", req_f, ("fo", "fi")), ("r", req_r, ("ro", "ri"))):
        cap = {k: st["mu"][k] * st["Fz"][k] for k in (o, i)}
        tot = np.maximum(cap[o] + cap[i], 1e-9)
        for k, sign in ((o, -1.0), (i, 1.0)):                   # outside wheel: force toward the car (inboard)
            f = np.asarray(fx[k], float)
            out[k] = (np.where(braking, -f, 0.0), sign * req * cap[k] / tot, st["Fz"][k],
                      np.where(braking, 0.0, f) if axle == "r" else np.zeros_like(f))
    return out


def lap_link_loads(veh, lap, infl):
    """Link forces along a lap. infl: {"front": Influence, "rear": Influence}.
    Returns {wheel: array [n, 7]} (six links + damper), wheels fo / fi / ro / ri."""
    st = lap.state
    wf = wheel_forces(veh, st)
    out = {}
    for k, (fxb, fy, fz, fxd) in wf.items():
        out[k] = infl["front" if k[0] == "f" else "rear"].forces(st["travel"][k], fxb, fy, fz, fxd)
    return out


def peak_link_loads(veh, laps: dict, infl, events=("acceleration", "skidpad", "autocross", "endurance")):
    """Largest tension and compression of every link over the simulated events.
    One row per axle and link: peak_tension_N, peak_compression_N (>= 0) and where they happen."""
    best = {}
    for e in events:
        lap = laps.get(e)
        if lap is None or not hasattr(lap, "state"):
            continue
        for wheel, T in lap_link_loads(veh, lap, infl).items():
            axle = "front" if wheel[0] == "f" else "rear"
            for j, name in enumerate(LINK_NAMES + ["damper"]):
                r = best.setdefault((axle, name), {"peak_tension_N": 0.0, "tension_in": "", "peak_compression_N": 0.0,
                                                   "compression_in": ""})
                hi, lo = float(T[:, j].max()), float(T[:, j].min())
                where = f"{e}, {'outside' if wheel[1] == 'o' else 'inside'} wheel"
                if hi > r["peak_tension_N"]:
                    r["peak_tension_N"], r["tension_in"] = hi, where
                if -lo > r["peak_compression_N"]:
                    r["peak_compression_N"], r["compression_in"] = -lo, where
    df = pd.DataFrame([{"axle": a, "link": n, **r} for (a, n), r in best.items()])
    return df.set_index(["axle", "link"]) if len(df) else df


def member_check(design, peaks: pd.DataFrame, load_factor=1.0):
    """Stress and buckling of each link's tube under its peak lap loads x load_factor.
    yield SF = yield strength / axial stress; buckling SF = Euler load (pinned ends) / compression."""
    rows = []
    for axle in ("front", "rear"):
        ax = design.axle(axle)
        L, M = ax.link_lengths(), ax.link_masses()
        for name, (_, _, member) in LINKS.items():
            if (axle, name) not in peaks.index:
                continue
            s, mat = ax.members[member], MATERIALS[ax.members[member]["material"]]
            A, I = tube_area(s["od"], s["wall"]), tube_inertia(s["od"], s["wall"])
            pk = peaks.loc[(axle, name)]
            ten, comp = load_factor * pk["peak_tension_N"], load_factor * pk["peak_compression_N"]
            pcr = np.pi ** 2 * mat["E"] * I / L[name] ** 2
            worst = max(ten, comp)
            rows.append({"axle": axle, "link": name, "tube": f"{s['od'] * 1e3:.2f} x {s['wall'] * 1e3:.2f} mm {s['material']}",
                         "length_mm": 1e3 * L[name], "mass_g": 1e3 * M[name], "tension_N": ten, "compression_N": comp,
                         "stress_MPa": worst / A / 1e6, "yield_SF": mat["yield"] * A / worst if worst > 0 else np.inf,
                         "buckling_load_N": pcr, "buckling_SF": pcr / comp if comp > 1.0 else np.inf,
                         "stretch_mm": 1e3 * worst * L[name] / (mat["E"] * A), "size_source": s.get("source", "")})
    df = pd.DataFrame(rows).set_index(["axle", "link"])
    df["lowest_SF"] = df[["yield_SF", "buckling_SF"]].min(axis=1)
    return df


def load_case(design, axle, fx_brake=0.0, fy=0.0, fz=0.0, fx_drive=0.0, travel=0.0):
    """Link forces [N] for one hand-made load case on one wheel (left-corner axes: fy + = outboard,
    so a loaded outside wheel has fy < 0; braking fx_brake < 0)."""
    c = design.axle(axle).corner()
    return pd.Series(link_forces(c, c.solve(travel), (fx_brake, fy, fz), (fx_drive, 0.0, 0.0)))
