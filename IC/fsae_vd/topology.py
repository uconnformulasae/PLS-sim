"""Topology optimization of suspension parts, loaded by the lap simulation.

The lap tells us how hard each corner is pushed; this module turns that into the load cases of a part,
finds the lightest stiff shape for it, and puts the new part's mass back into the car.

    from fsae_vd import topology as topo
    cfg = vd.load_config("configs/ct17_baseline.yaml")
    study = topo.study(cfg, part="rocker", axle="front", volfrac=0.3, baseline_mass=0.32)
    study["design"].mass, study["lap"]                 # part mass, lap-time change

Pipeline
    1. loads      ``corner_loads(res, axle)``: per-corner contact-patch forces (Fx, Fy, Fz) along every lap of
                  the run, then ``load_cases`` picks the envelope: highest wheel load, hardest cornering,
                  hardest braking, hardest drive, combined, plus a bump case (static load x ``bump_factor``).
                  The QSS solver gives Fz per corner; Fy and Fx are split from m*ay and m*ax:
                    Fy  axle share from the yaw balance (front b/L, rear a/L), within the axle by Fz
                    Fx  braking: front_bias to the front axle; drive: rear axle only; within the axle by Fz
    2. part       ``rocker(...)``, ``upright(...)``: the part's pickups from the hard-point file, projected into
                  the part's plane (2-D, plane stress), and each load case turned into forces on them.
                    rocker        plane normal to the rocker axis. The coil-over force is the sprung wheel load /
                                  motion ratio (virtual work, motion ratio from the kinematics); the pull/push-rod
                                  force follows from moment balance about the pivot, which is the support.
                    upright       front view (y-z: Fy, Fz and the moment Fy*R about x) or side view (x-z: Fx, Fz
                                  and the brake / drive moment Fx*R about y), applied at the bearing bore; the
                                  ball joints are the supports.
    3. optimize   ``optimize(part, ...)``: SIMP (solid isotropic material with penalization), bilinear
                  plane-stress quads, density filter, optimality-criteria update, minimum summed compliance of
                  all load cases at a volume fraction. Bolt holes are void, a boss ring around each is solid.
    4. into the car  ``swap_part``: the mass difference of the new part against the current one (n per car)
                  moves the car's mass, CG and (uprights) unsprung mass; ``study`` re-runs the events.

Axes: the hard-point file's (mm in the file, m here): x forward, y to the left, z up, origin on the ground
under the front axle center. Only the left corner is designed; the right is its mirror image.

Limits: 2-D (a plate of constant thickness in one plane): out-of-plane loads (the rod's component along the
rocker axis, Fx on a front-view upright) go to the bearings and are not in the design. Stress is a linear
check of the thresholded design, not a fatigue analysis. The ARB drop link on the rocker carries no load here.
"""
from __future__ import annotations

import dataclasses as dc
import math

import numpy as np
from scipy import sparse
from scipy.sparse import linalg as spla

from .units import G0

CORNERS = ("fo", "fi", "ro", "ri")

MATERIALS = {   # E [Pa], nu, density [kg/m^3], yield [Pa]
    "al7075-t6": {"E": 71.7e9, "nu": 0.33, "rho": 2810.0, "yield": 503e6, "name": "Aluminum 7075-T6"},
    "al6061-t6": {"E": 68.9e9, "nu": 0.33, "rho": 2700.0, "yield": 276e6, "name": "Aluminum 6061-T6"},
    "steel4130": {"E": 205e9, "nu": 0.29, "rho": 7850.0, "yield": 435e6, "name": "Steel 4130 (normalized)"},
    "ti6al4v": {"E": 113.8e9, "nu": 0.34, "rho": 4430.0, "yield": 880e6, "name": "Titanium Ti-6Al-4V"},
    # Carbon laminates the team buys, as the voxel optimizer can use them: a quasi-isotropic layup (equal plies at 0, 45,
    # 90 and -45 degrees, a fabric laid at 0 and 45, or the 0/+60/-60 triaxial on its own) is close to isotropic in its
    # plane, so E is its in-plane modulus and "yield" a design allowable (compressive / first-ply strength).
    # Typical values for a hand / vacuum-bagged wet layup at about 45 % fiber volume (50 % resin by weight): put in your
    # own coupon or supplier values before you build. An isophthalic polyester matrix (Composite Envisions tooling
    # resin + MEKP) bonds to carbon less well than epoxy: expect the low end of these allowables, or below.
    # Through the thickness a laminate is far weaker than this, so these suit plate parts (Machined from plate:
    # cut from CF sheet) whose loads lie in the plate.
    "cf-primetex-qi": {"E": 40e9, "nu": 0.30, "rho": 1430.0, "yield": 290e6, "name": "Carbon spread-tow plain weave 12K 192 g/m² (Hexcel Primetex 48192), wet layup, quasi-isotropic"},
    "cf-8hs-qi": {"E": 41e9, "nu": 0.30, "rho": 1430.0, "yield": 300e6, "name": "Carbon 8-harness satin 3K 370 g/m² (Composite Envisions), wet layup, quasi-isotropic"},
    "cf-twill-qi": {"E": 39e9, "nu": 0.30, "rho": 1430.0, "yield": 280e6, "name": "Carbon 2x2 twill 3K 193 g/m², 50 in (Soller Composites), wet layup, quasi-isotropic"},
    "cf-triax": {"E": 37e9, "nu": 0.30, "rho": 1430.0, "yield": 260e6, "name": "Carbon 3K 0/+60/-60 triaxial twill (Soller Composites), wet layup"},
}

PARTS = ("rocker", "upright_front", "upright_side")


# =========================================================================== 1. loads from the lap
def corner_loads(res, axle="front", events=None):
    """Contact-patch forces of the axle's outer and inner wheel along every lap of ``res``.

    Returns {"outer": {...}, "inner": {...}}, each a dict of arrays Fx, Fy, Fz [N] (Fy + toward the turn
    center, Fx + forward) with the event name and distance s of every sample."""
    veh = res.vehicle
    cfg = veh.cfg
    m, a, b, L = veh.m, veh.a, veh.b, veh.L
    bias = cfg.brakes.front_bias if cfg.brakes.front_bias is not None else 0.6
    o, i = ("fo", "fi") if axle == "front" else ("ro", "ri")
    rows = {"outer": {k: [] for k in ("Fx", "Fy", "Fz")}, "inner": {k: [] for k in ("Fx", "Fy", "Fz")}}
    ev_col, s_col = [], []
    for ev, lr in res.laps.items():
        if ev == "endurance_all" or lr is None or (events and ev not in events) or not hasattr(lr, "state"):
            continue
        Fz = lr.state["Fz"]
        fo, fi = np.asarray(Fz[o], float), np.asarray(Fz[i], float)
        tot = np.maximum(fo + fi, 1e-6)
        ay, ax = np.abs(np.asarray(lr.ay, float)), np.asarray(lr.ax, float)
        fy_axle = m * ay * (b / L if axle == "front" else a / L)
        brake = np.where(ax < 0, -m * ax, 0.0)
        drive = np.where(ax > 0, m * ax, 0.0)
        fx_axle = -brake * (bias if axle == "front" else 1 - bias) + (drive if axle == "rear" else 0.0)
        for side, fz in (("outer", fo), ("inner", fi)):
            share = fz / tot
            rows[side]["Fz"].append(fz)
            rows[side]["Fy"].append(fy_axle * share)
            rows[side]["Fx"].append(fx_axle * share)
        ev_col += [ev] * len(fo)
        s_col.append(np.asarray(lr.s, float))
    if not s_col:
        raise ValueError("the run has no laps to take loads from")
    out = {side: {k: np.concatenate(v) for k, v in d.items()} for side, d in rows.items()}
    for side in out:
        out[side]["event"] = np.array(ev_col)
        out[side]["s"] = np.concatenate(s_col)
    out["static_Fz"] = float(m * G0 * (b / L if axle == "front" else a / L) / 2)
    return out


def load_cases(loads, bump_factor=2.5, margin=1.0):
    """The envelope of ``corner_loads`` as a short list of load cases, in the left corner's axes.

    Each case: {name, Fx, Fy, Fz [N] at the contact patch (x forward, y left, z up), event, s, why}.
    The left wheel is the outer one in a right-hand turn (Fy inboard, -y) and the inner one in a left-hand
    turn (Fy outboard, +y). ``margin`` scales every case (a design factor on the lap loads)."""
    cases = []

    def add(name, side, idx, why):
        d = loads[side]
        fy = -d["Fy"][idx] if side == "outer" else d["Fy"][idx]
        cases.append({"name": name, "Fx": margin * float(d["Fx"][idx]), "Fy": margin * float(fy),
                      "Fz": margin * float(d["Fz"][idx]), "event": str(d["event"][idx]), "s": float(d["s"][idx]),
                      "wheel": side, "why": why})

    o = loads["outer"]
    add("peak wheel load", "outer", int(np.argmax(o["Fz"])), "highest vertical load on the outer wheel")
    add("hardest cornering", "outer", int(np.argmax(np.abs(o["Fy"]))), "highest lateral force")
    if np.min(o["Fx"]) < -1.0:
        add("hardest braking", "outer", int(np.argmin(o["Fx"])), "highest braking force")
    if np.max(o["Fx"]) > 1.0:
        add("hardest drive", "outer", int(np.argmax(o["Fx"])), "highest drive force")
    comb = np.hypot(o["Fx"], o["Fy"])
    k = int(np.argmax(comb * (np.abs(o["Fx"]) > 0.2 * comb)))
    if comb[k] > 0 and abs(o["Fx"][k]) > 0.2 * comb[k]:
        add("combined", "outer", k, "largest horizontal force while braking or driving and turning")
    fz_b = margin * bump_factor * loads["static_Fz"]
    cases.append({"name": "bump", "Fx": 0.0, "Fy": 0.0, "Fz": fz_b, "event": "design rule", "s": float("nan"),
                  "wheel": "-", "why": f"static corner load x {bump_factor:g}"})
    # drop duplicates (the same lap sample picked twice)
    seen, out = set(), []
    for c in cases:
        key = (round(c["Fx"]), round(c["Fy"]), round(c["Fz"]))
        if key not in seen:
            seen.add(key)
            out.append(c)
    return out


# =========================================================================== 2. parts
@dc.dataclass
class Pickup:
    name: str
    xy: np.ndarray            # position in the part's plane [m]
    hole: float               # bolt-hole radius [m] (void)
    boss: float               # outer radius of the solid ring [m]
    fixed: bool = False       # support


@dc.dataclass
class Part:
    """A 2-D design problem: pickups in the part's plane, and per load case the in-plane forces on them."""
    name: str
    pickups: list
    cases: list               # [{"name", "forces": {pickup: (Fu, Fv)}, "moments": {pickup: M}}]
    axes: tuple               # names of the plane's two axes, for plots
    origin: np.ndarray        # 3-D point of the plane's (0, 0) [m]
    basis: np.ndarray         # 2 x 3: the plane's unit axes in car axes
    count: int = 2            # parts per car
    sprung: bool = True       # rocker on the chassis / upright unsprung
    notes: list = dc.field(default_factory=list)

    def bbox(self, pad=0.012):
        P = np.array([p.xy for p in self.pickups])
        r = max(p.boss for p in self.pickups)
        return P.min(0) - r - pad, P.max(0) + r + pad


def _hp_corner(cfg, axle):
    from . import hardpoints as hp
    ax = cfg.front if axle == "front" else cfg.rear
    if not ax.hardpoint_file:
        raise ValueError(f"{axle} axle has no hard-point file: the part's geometry comes from it")
    return hp.Corner(hp.load_optimumk_csv(ax.hardpoint_file), axle == "front")


def _plane(origin, normal, hint):
    n = normal / np.linalg.norm(normal)
    u = hint - (hint @ n) * n
    u /= np.linalg.norm(u)
    return np.array([u, np.cross(n, u)])


def _motion_ratio(c):
    """Damper shortening per unit wheel bump at static (from the kinematics)."""
    h = 1e-3
    return float(-(c.solve(h).damper_len - c.solve(-h).damper_len) / (2 * h))


def rocker(cfg, cases, axle="front", hole=0.004, boss=0.010):
    """The rocker (bell crank) of the axle: pivot, rod and coil-over pickups in the rocker's plane."""
    c = _hp_corner(cfg, axle)
    P = {k: v * 1.0 for k, v in c.P.items()}
    piv, rod, coil = P["CHAS_RocPiv"], P["ROCK_RodPnt"], P["ROCK_CoiPnt"]
    basis = _plane(piv, c.rock_ax, rod - piv)
    to2 = lambda p: basis @ (p - piv)
    picks = [Pickup("pivot", to2(piv), hole * 1.6, boss * 1.5, fixed=True),
             Pickup("rod", to2(rod), hole, boss), Pickup("coil-over", to2(coil), hole, boss)]
    notes = []
    if "NSMA_UBarAttPnt" in P and np.linalg.norm(P["NSMA_UBarAttPnt"] - piv) < 0.25:
        picks.append(Pickup("ARB link", to2(P["NSMA_UBarAttPnt"]), hole * 0.8, boss * 0.8))
        notes.append("the ARB drop-link pickup is kept as a boss but carries no load")
    mr = _motion_ratio(c)
    m_us = (cfg.mass.unsprung_mass_front if axle == "front" else cfg.mass.unsprung_mass_rear) or 0.0
    e_rod = (P["NSMA_PPAttPnt"] - rod) / np.linalg.norm(P["NSMA_PPAttPnt"] - rod)      # rod pulls/pushes along its line
    e_coil = (P["CHAS_AttPnt"] - coil) / np.linalg.norm(P["CHAS_AttPnt"] - coil)
    ax = c.rock_ax
    arm = lambda r, e: float(np.cross(r - piv, e) @ ax)          # moment about the rocker axis per unit force
    out = []
    for lc in cases:
        f_wheel = max(lc["Fz"] - m_us * G0, 0.0)                  # sprung share goes through the spring
        F_coil = f_wheel / max(abs(mr), 1e-3)                    # virtual work: F_coil * d_damper = F_wheel * d_wheel
        Fc = -F_coil * e_coil                                    # the compressed coil-over pushes the rocker away from its mount
        F_rod = -arm(coil, Fc) / arm(rod, e_rod)                 # moment balance about the pivot
        Fr = F_rod * e_rod
        out.append({"name": lc["name"], "forces": {"rod": basis @ Fr, "coil-over": basis @ Fc}, "moments": {},
                    "info": {"coil_N": F_coil, "rod_N": F_rod, "out_of_plane_N": float(abs((Fr + Fc) @ ax))}})
    notes.append(f"motion ratio (damper / wheel) {mr:.3f} from the hard points")
    return Part(f"rocker ({axle})", picks, out, ("in-plane u [mm]", "in-plane v [mm]"), piv, basis,
                count=2, sprung=True, notes=notes)


def upright(cfg, cases, axle="front", view="front", hole=0.005, boss=0.011, bore=0.026):
    """The upright of the axle in front view (y-z) or side view (x-z): ball joints held, the wheel's
    contact-patch forces brought to the bearing bore as a force and a moment."""
    c = _hp_corner(cfg, axle)
    P = c.P
    wc = c.wc0
    R = c.R
    if view == "front":
        basis = np.array([[0, 1.0, 0], [0, 0, 1.0]])            # u = y (left, outboard), v = z
        axes = ("y outboard [mm]", "z up [mm]")
    else:
        basis = np.array([[1.0, 0, 0], [0, 0, 1.0]])            # u = x (forward), v = z
        axes = ("x forward [mm]", "z up [mm]")
    to2 = lambda p: basis @ (p - wc)
    picks = [Pickup("bearing bore", to2(wc), bore, bore + 0.009),
             Pickup("lower ball joint", to2(P["UPRI_LowPnt"]), hole, boss, fixed=True),
             Pickup("upper ball joint", to2(P["UPRI_UppPnt"]), hole, boss, fixed=True)]
    if "UPRI_TiePnt" in P:
        picks.append(Pickup("toe link", to2(P["UPRI_TiePnt"]), hole * 0.8, boss * 0.85))
    out = []
    for lc in cases:
        # the contact-patch force acts R below the hub: at the bore it is the force and the moment F_u * R
        fu = lc["Fy"] if view == "front" else lc["Fx"]
        F = np.array([fu, lc["Fz"]])
        M = fu * R
        out.append({"name": lc["name"], "forces": {"bearing bore": F}, "moments": {"bearing bore": M}, "info": {}})
    notes = ["the toe-link pickup is kept as a boss but carries no load (steering moment is out of plane)"]
    if view == "front":
        notes.append("front view: Fx (braking, drive) is out of this plane; use the side view for it")
    return Part(f"upright {view} view ({axle})", picks, out, axes, wc, basis, count=2, sprung=False, notes=notes)


def make_part(cfg, cases, part="rocker", axle="front", **kw):
    if part == "rocker":
        return rocker(cfg, cases, axle, **kw)
    if part in ("upright_front", "upright_side"):
        return upright(cfg, cases, axle, view=part.split("_")[1], **kw)
    raise ValueError(f"part must be one of {PARTS}")


# =========================================================================== 3. SIMP
def _ke(nu):
    """Element stiffness of a unit-E, unit-thickness square bilinear plane-stress quad (8 x 8)."""
    k = np.array([1 / 2 - nu / 6, 1 / 8 + nu / 8, -1 / 4 - nu / 12, -1 / 8 + 3 * nu / 8,
                  -1 / 4 + nu / 12, -1 / 8 - nu / 8, nu / 6, 1 / 8 - 3 * nu / 8])
    i = [[0, 1, 2, 3, 4, 5, 6, 7], [1, 0, 7, 6, 5, 4, 3, 2], [2, 7, 0, 5, 6, 3, 4, 1], [3, 6, 5, 0, 7, 2, 1, 4],
         [4, 5, 6, 7, 0, 1, 2, 3], [5, 4, 3, 2, 1, 0, 7, 6], [6, 3, 4, 1, 2, 7, 0, 5], [7, 2, 1, 4, 3, 6, 5, 0]]
    return 1 / (1 - nu ** 2) * k[np.array(i)]


@dc.dataclass
class Design:
    part: Part
    x: np.ndarray             # element density (ny, nx), 0 void .. 1 solid
    xc: np.ndarray            # element center coordinates along u [m] (nx,)
    yc: np.ndarray            # ... along v [m] (ny,)
    h: float                  # element size [m]
    thickness: float
    material: dict
    volfrac: float
    history: list             # [{"it", "compliance", "volume", "change"}]
    compliance: list          # per load case [J]
    stress: list              # per load case: max / p99 von Mises in the solid part [Pa]
    mass: float               # thresholded (x > 0.5) design [kg]
    mass_gray: float          # sum of densities [kg]
    converged: bool
    seconds: float

    @property
    def safety_factor(self):
        smax = max((s["p99"] for s in self.stress), default=0.0)
        return self.material["yield"] / smax if smax > 0 else float("inf")

    def summary(self):
        return {"part": self.part.name, "material": self.material["name"], "thickness_mm": self.thickness * 1e3,
                "volume_fraction": self.volfrac, "mass_kg": self.mass, "mass_gray_kg": self.mass_gray,
                "elements": int(self.x.size), "element_mm": self.h * 1e3, "iterations": len(self.history),
                "converged": self.converged, "seconds": self.seconds,
                "max_von_mises_MPa": max((s["max"] for s in self.stress), default=0.0) / 1e6,
                "p99_von_mises_MPa": max((s["p99"] for s in self.stress), default=0.0) / 1e6,
                "safety_factor_p99": self.safety_factor}


def optimize(part: Part, volfrac=0.3, thickness=0.00635, material="al7075-t6", resolution=80, penal=3.0,
             rmin=1.6, maxiter=80, tol=0.01, move=0.2, progress=None):
    """Minimum summed compliance of the part's load cases at ``volfrac`` of the design box (SIMP).

    resolution  elements along the longer side of the box (the other side follows)
    rmin        density-filter radius in elements (also sets the smallest member width)
    thickness   plate thickness [m]; material a key of MATERIALS or a dict like its values."""
    import time
    t0 = time.perf_counter()
    mat = MATERIALS[material] if isinstance(material, str) else material
    lo, hi = part.bbox()
    span = hi - lo
    h = float(max(span) / resolution)
    nx, ny = int(math.ceil(span[0] / h)), int(math.ceil(span[1] / h))
    xc = lo[0] + h * (np.arange(nx) + 0.5)
    yc = lo[1] + h * (np.arange(ny) + 0.5)
    XC, YC = np.meshgrid(xc, yc)                                  # (ny, nx)
    # nodes: (ny+1) x (nx+1); node (j, i) at (lo + i h, lo + j h); dofs 2n, 2n+1; element (j, i)
    nid = np.arange((ny + 1) * (nx + 1)).reshape(ny + 1, nx + 1)
    XN, YN = lo[0] + h * np.arange(nx + 1), lo[1] + h * np.arange(ny + 1)
    XN, YN = np.meshgrid(XN, YN)
    n0 = nid[:-1, :-1].ravel()                                     # lower-left node of each element
    en = np.stack([n0, n0 + 1, n0 + nx + 2, n0 + nx + 1], 1)       # counter-clockwise from lower left
    edof = np.repeat(en, 2, axis=1) * 2 + np.tile([0, 1], 4)
    ndof = 2 * nid.size
    KE = _ke(mat["nu"])
    iK = np.kron(edof, np.ones((8, 1), int)).ravel()
    jK = np.kron(edof, np.ones((1, 8), int)).ravel()

    # passive regions: hole void, boss solid
    void = np.zeros((ny, nx), bool)
    solid = np.zeros((ny, nx), bool)
    for p in part.pickups:
        r = np.hypot(XC - p.xy[0], YC - p.xy[1])
        void |= r < p.hole
        solid |= (r >= p.hole) & (r <= p.boss)
    solid &= ~void

    # supports and loads on the nodes of each hole's rim (first ring of boss nodes)
    def rim(p):
        r = np.hypot(XN - p.xy[0], YN - p.xy[1]).ravel()
        sel = np.where((r >= p.hole - 1e-9) & (r <= p.hole + 1.5 * h))[0]
        if not len(sel):
            sel = np.array([int(np.argmin(np.abs(r - p.hole)))])
        return sel
    rims = {p.name: rim(p) for p in part.pickups}
    fixed = np.unique(np.concatenate([np.r_[2 * rims[p.name], 2 * rims[p.name] + 1] for p in part.pickups if p.fixed]))
    free = np.setdiff1d(np.arange(ndof), fixed)
    F = np.zeros((ndof, len(part.cases)))
    for k, lc in enumerate(part.cases):
        for name, f in lc["forces"].items():
            nodes = rims[name]
            F[2 * nodes, k] += f[0] / len(nodes)
            F[2 * nodes + 1, k] += f[1] / len(nodes)
        for name, M in lc.get("moments", {}).items():
            p = next(q for q in part.pickups if q.name == name)
            nodes = rims[name]
            dx, dy = XN.ravel()[nodes] - p.xy[0], YN.ravel()[nodes] - p.xy[1]
            r2 = (dx ** 2 + dy ** 2).sum()
            F[2 * nodes, k] += -M * dy / r2                          # tangential forces: sum(r x f) = M
            F[2 * nodes + 1, k] += M * dx / r2

    # density filter (weights by distance, within rmin elements)
    ri = int(math.ceil(rmin)) - 1
    rows, cols, vals = [], [], []
    J, I = np.meshgrid(np.arange(ny), np.arange(nx), indexing="ij")
    for dj in range(-ri, ri + 1):
        for di in range(-ri, ri + 1):
            w = rmin - math.hypot(di, dj)
            if w <= 0:
                continue
            j2, i2 = J + dj, I + di
            ok = (j2 >= 0) & (j2 < ny) & (i2 >= 0) & (i2 < nx)
            rows.append((J * nx + I)[ok])
            cols.append((j2 * nx + i2)[ok])
            vals.append(np.full(ok.sum(), w))
    H = sparse.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(nx * ny,) * 2)
    Hs = np.asarray(H.sum(1)).ravel()

    active = ~(void | solid).ravel()
    n_act = active.sum()
    # volume target over the whole box; the passive solid counts toward it
    v_target = volfrac * nx * ny
    x = np.where(void.ravel(), 0.0, np.where(solid.ravel(), 1.0, 0.0))
    x[active] = max(min((v_target - solid.sum()) / max(n_act, 1), 1.0), 0.05)
    xphys = x.copy()
    E0, Emin = 1.0, 1e-9
    history, U = [], None
    plateau = False
    change, it = 1.0, 0
    while change > tol and it < maxiter:
        it += 1
        sK = (KE.ravel()[None, :] * (Emin + xphys[:, None] ** penal * (E0 - Emin))).ravel()
        K = sparse.coo_matrix((sK, (iK, jK)), shape=(ndof, ndof)).tocsc()
        K = K[free][:, free]
        U = np.zeros_like(F)
        U[free] = spla.splu(K, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0,
                             options={"SymmetricMode": True}).solve(F[free])
        ce = np.zeros(nx * ny)
        for k in range(F.shape[1]):
            ue = U[edof, k]
            ce += np.einsum("ij,jk,ik->i", ue, KE, ue)
        c = float(((Emin + xphys ** penal * (E0 - Emin)) * ce).sum())
        dc_ = -penal * xphys ** (penal - 1) * (E0 - Emin) * ce
        dc_ = np.asarray(H @ (dc_ / Hs)).ravel()
        dv = np.asarray(H @ (np.ones(nx * ny) / Hs)).ravel()
        # optimality criteria on the active elements, bisection on the volume multiplier
        l1, l2 = 1e-12, 1e12
        xa, dca, dva = x[active], dc_[active], dv[active]
        while (l2 - l1) / (l1 + l2) > 1e-4:
            lm = 0.5 * (l1 + l2)
            xn = np.clip(xa * np.sqrt(np.maximum(-dca, 0) / (dva * lm)), np.maximum(0, xa - move), np.minimum(1, xa + move))
            xnew = x.copy()
            xnew[active] = xn
            xp = np.asarray(H @ xnew).ravel() / Hs
            xp[void.ravel()], xp[solid.ravel()] = 0.0, 1.0
            if xp.sum() > v_target:
                l1 = lm
            else:
                l2 = lm
        change = float(np.abs(xnew - x).max())
        x, xphys = xnew, xp
        history.append({"it": it, "compliance": c / (mat["E"] * thickness), "volume": float(xphys.mean()), "change": change})
        if progress:
            progress(it, c, change)
        if it >= 30:                                             # compliance flat over the last 8 iterations
            cs = [hh["compliance"] for hh in history[-8:]]
            if (max(cs) - min(cs)) / cs[-1] < 2e-3 and change < 5 * tol:
                plateau = True
                break

    # results: compliance per case [J], stress of the thresholded design (E of the material)
    E, t = mat["E"], thickness
    comp = [float(F[:, k] @ U[:, k]) / (E * t) for k in range(F.shape[1])]
    nu = mat["nu"]
    D = E / (1 - nu ** 2) * np.array([[1, nu, 0], [nu, 1, 0], [0, 0, (1 - nu) / 2]])
    B = 0.5 / h * np.array([[-1, 0, 1, 0, 1, 0, -1, 0], [0, -1, 0, -1, 0, 1, 0, 1],
                            [-1, -1, -1, 1, 1, 1, 1, -1]])           # strain at the element center
    keep = xphys > 0.5
    # boss elements next to a loaded or held rim see the contact load spread over a few nodes: not in the check
    near = np.zeros(nx * ny, bool)
    for p in part.pickups:
        near |= (np.hypot(XC - p.xy[0], YC - p.xy[1]).ravel() < p.hole + 2.5 * h)
    stress = []
    for k in range(F.shape[1]):
        u = U[edof, k] / (E * t)                                     # real displacement [m]
        sg = (D @ (B @ u.T)).T
        vm = np.sqrt(sg[:, 0] ** 2 - sg[:, 0] * sg[:, 1] + sg[:, 1] ** 2 + 3 * sg[:, 2] ** 2)
        sel = vm[keep & ~near]
        stress.append({"max": float(sel.max()) if len(sel) else 0.0,
                       "p99": float(np.percentile(sel, 99)) if len(sel) else 0.0, "field": np.where(keep, vm, 0.0)})
    cell = h * h * t * mat["rho"]
    return Design(part, xphys.reshape(ny, nx), xc, yc, h, t, mat, volfrac, history, comp, stress,
                  float(keep.sum() * cell), float(xphys.sum() * cell), change <= tol or plateau, time.perf_counter() - t0)


# =========================================================================== 4. into the car
def part_position(part: Part):
    """Where the part sits in the car (x rearward from the front axle, z up) [m], from the hard-point origin."""
    o = part.origin
    return np.array([-o[0], 0.0, o[2]])


def swap_part(cfg, part: Part, new_mass, old_mass):
    """Copy of the car config with ``part.count`` parts of ``old_mass`` replaced by ``new_mass`` [kg each].
    Moves the total mass, the CG (x, height) and, for unsprung parts, the unsprung mass per corner."""
    c = cfg.copy()
    dm_each = new_mass - old_mass
    dm = dm_each * part.count
    L = c.geometry.wheelbase
    m0 = c.mass.total
    m1 = m0 + dm
    pos = part_position(part)
    x0 = (1 - c.mass.front_weight_fraction) * L
    c.mass.front_weight_fraction = 1 - (m0 * x0 + dm * pos[0]) / m1 / L
    c.mass.cg_height = (m0 * c.mass.cg_height + dm * pos[2]) / m1
    c.mass.mass_no_driver += dm
    if not part.sprung:
        front = pos[0] < L / 2
        attr = "unsprung_mass_front" if front else "unsprung_mass_rear"
        if getattr(c.mass, attr) is not None:
            setattr(c.mass, attr, getattr(c.mass, attr) + dm_each)
    return c


def default_runner(cfg, events):
    """The fsae_vd quasi-steady events (simple powertrain envelope). Pass a fsae_pt / fsae_ev runner to
    ``study`` for the geared IC car or the EV."""
    from .lapsim import run_events
    return run_events(cfg, events=tuple(events))


def study(cfg, part="rocker", axle="front", volfrac=0.3, thickness=0.00635, material="al7075-t6",
          resolution=80, baseline_mass=None, bump_factor=2.5, margin=1.0, events=("acceleration", "skidpad", "autocross"),
          res=None, lap_effect=True, progress=None, runner=None, **opt):
    """Loads from the lap -> load cases -> part -> optimized design -> the car with the new part.

    ``cfg`` is a CarConfig; ``runner(cfg, events)`` returns an EventResults (default: ``default_runner``, the
    fsae_vd QSS). ``baseline_mass`` [kg each] is the current part; without it the lap effect is reported per
    kilogram (both parts of the axle 1 kg lighter). Returns a dict: loads, cases, part, design, lap.
    Ported from PLS main (lapsim.studies.topology, 2026-11-21); there it takes a lapsim Car."""
    runner = runner or default_runner
    if res is None:
        res = runner(cfg, events)
    loads = corner_loads(res, axle, events)
    cases = load_cases(loads, bump_factor=bump_factor, margin=margin)
    p = make_part(cfg, cases, part, axle)
    d = optimize(p, volfrac=volfrac, thickness=thickness, material=material, resolution=resolution, progress=progress, **opt)
    out = {"loads": loads, "cases": cases, "part": p, "design": d, "lap": None}
    if lap_effect:
        base_t = {e: res.times.get(e) for e in events}
        base_p = {e: res.points.get(e) for e in events}
        old = baseline_mass if baseline_mass is not None else d.mass + 1.0 / p.count
        r2 = runner(swap_part(cfg, p, d.mass, old), events)
        t, pts = r2.times, r2.points
        out["lap"] = {"baseline_mass_kg": baseline_mass, "new_mass_kg": d.mass, "count": p.count,
                      "mass_change_kg": (d.mass - old) * p.count, "per_kg": baseline_mass is None,
                      "events": {e: {"time_s": t.get(e), "baseline_s": base_t.get(e),
                                     "delta_s": (t[e] - base_t[e]) if t.get(e) is not None and base_t.get(e) is not None else None,
                                     "points": pts.get(e), "baseline_points": base_p.get(e)} for e in events}}
    return out


# =========================================================================== 5. 3-D parts (for a 3-D design space)
"""The 3-D version of steps 1-2, for an optimizer that works on a voxel design space (the website's Topology
workspace: a CAD body or a box around the pickups, hex elements, SIMP). Every part gets its pickups as 3-D points in
car axes, a local frame (origin + three unit axes) to lay the voxel grid along, and per load case the 3-D forces and
moments on its pickups.

Corner statics: the upright assembly is held by six two-force links (lower wishbone fore and aft, upper wishbone
fore and aft, toe link, push / pull rod), solved at static ride height for the contact-patch force of each load case
less the unsprung weight. Drive torque comes in through the halfshaft, so a drive force acts at the hub; braking
(outboard brakes) acts at the contact patch. A rod bolted to a wishbone (the file's Attachment row) is carried by that
wishbone: its force goes on the wishbone at the rod mount and comes off the ball joint."""

LINKS = (("lower fore", "UPRI_LowPnt", "CHAS_LowFor"), ("lower aft", "UPRI_LowPnt", "CHAS_LowAft"),
         ("upper fore", "UPRI_UppPnt", "CHAS_UppFor"), ("upper aft", "UPRI_UppPnt", "CHAS_UppAft"),
         ("toe link", "UPRI_TiePnt", "CHAS_TiePnt"), ("rod", "NSMA_PPAttPnt", "ROCK_RodPnt"))
PARTS3D = ("rocker", "upright", "lower_wishbone", "upper_wishbone", "caliper_bracket", "front_wing_mount", "rear_wing_mount", "brake_pedal",
           "tab_chas_lowfor", "tab_chas_lowaft", "tab_chas_uppfor", "tab_chas_uppaft", "tab_chas_tiepnt", "tab_chas_rocpiv", "tab_chas_attpnt")


def link_forces(c, F, at_hub=False, m_us=0.0):
    """Tension [N] in the six links (LINKS order) for a contact-patch force F (x forward, y left, z up) on the
    left corner ``c`` (hardpoints.Corner). at_hub: F acts at the wheel center (drive through the halfshaft)."""
    P = c.P
    wc, cp = c.wc0, c.cp0
    E, r = [], []
    for _, out, inn in LINKS:
        e = P[inn] - P[out]
        E.append(e / np.linalg.norm(e))
        r.append(P[out] - wc)
    A = np.zeros((6, 6))
    for k, (e, rk) in enumerate(zip(E, r)):
        A[:3, k] = e
        A[3:, k] = np.cross(rk, e)
    F = np.asarray(F, float) - np.array([0.0, 0.0, m_us * G0])
    arm = np.zeros(3) if at_hub else cp - wc
    b = -np.concatenate([F, np.cross(arm, F)])
    T = np.linalg.lstsq(A, b, rcond=None)[0]
    return T, E


def _frame(origin, u, w):
    w = w / np.linalg.norm(w)
    u = u - (u @ w) * w
    u /= np.linalg.norm(u)
    return {"origin": origin, "axes": np.array([u, np.cross(w, u), w])}


def parts3d(cfg, cases, axle="front", res=None, bump_factor=2.5):
    """{part: {"name", "count", "sprung", "frame", "pickups", "cases", "notes", "design"}} for the axle's left corner.

    design: the optimizer's starting point for the part (plate thickness [mm], volume fraction, material key) - a
    welded tab is thin steel, a swan neck a thin plate in a large space, a rocker a thick one.
    res (the lap's results) adds the wings' swan necks; without it the parts that need only the corner are made.

    pickups: [{"name", "p" (3,) m car axes, "hole", "boss" m, "role": "support" | "load" | "boss"}]
    cases:   [{"name", "loads": {pickup: {"F": (3,) N, "M": (3,) N m}}}] in the order of ``cases``."""
    c = _hp_corner(cfg, axle)
    P = c.P
    m_us = (cfg.mass.unsprung_mass_front if axle == "front" else cfg.mass.unsprung_mass_rear) or 0.0
    rod_on = getattr(c, "rod_on", "upright")
    rear_drive = axle == "rear"
    solved = []
    for lc in cases:
        F = np.array([lc["Fx"], lc["Fy"], lc["Fz"]])
        at_hub = rear_drive and lc["Fx"] > 0
        T, E = link_forces(c, F, at_hub=at_hub, m_us=m_us)
        solved.append((lc, F, at_hub, T, E))
    pk = lambda name, key, role, hole=0.004, boss=0.010: {"name": name, "p": np.asarray(P[key], float), "hole": hole, "boss": boss, "role": role}
    out = {}
    # ---- rocker: pivot held, rod and coil-over loaded (coil-over force from moment balance about the rocker axis)
    piv, rodp, coil = P["CHAS_RocPiv"], P["ROCK_RodPnt"], P["ROCK_CoiPnt"]
    ax = c.rock_ax / np.linalg.norm(c.rock_ax)
    e_coil = (P["CHAS_AttPnt"] - coil) / np.linalg.norm(P["CHAS_AttPnt"] - coil)
    picks = [pk("pivot", "CHAS_RocPiv", "support", 0.0064, 0.015), pk("rod", "ROCK_RodPnt", "load"), pk("coil-over", "ROCK_CoiPnt", "load")]
    notes = []
    if "NSMA_UBarAttPnt" in P and np.linalg.norm(P["NSMA_UBarAttPnt"] - piv) < 0.25:
        picks.append(pk("ARB link", "NSMA_UBarAttPnt", "boss", 0.0032, 0.008))
        notes.append("the ARB drop-link pickup is kept as a boss but carries no load")
    rc = []
    for lc, F, at_hub, T, E in solved:
        Fr = -T[5] * E[5]                                         # the rod on the rocker (tension pulls it toward the wheel)
        arm_r, arm_c = float(np.cross(rodp - piv, Fr) @ ax), float(np.cross(coil - piv, e_coil) @ ax)
        Cc = -arm_r / arm_c if abs(arm_c) > 1e-9 else 0.0
        rc.append({"name": lc["name"], "loads": {"rod": {"F": Fr, "M": np.zeros(3)}, "coil-over": {"F": Cc * e_coil, "M": np.zeros(3)}},
                   "info": {"rod_N": float(T[5]), "coil_N": float(-Cc)}})
    out["rocker"] = {"name": f"rocker ({axle})", "count": 2, "sprung": True, "frame": _frame(piv, rodp - piv, ax), "pickups": picks, "cases": rc,
                     "notes": notes + ["coil-over force from moment balance about the rocker axis; the pivot bore is held"]}
    # ---- upright: the wheel's force and moment at the bearing bore, ball joints and toe link held
    wc = c.wc0
    picks = [{"name": "bearing bore", "p": np.asarray(wc, float), "hole": 0.026, "boss": 0.036, "role": "load"},
             pk("lower ball joint", "UPRI_LowPnt", "support", 0.005, 0.012), pk("upper ball joint", "UPRI_UppPnt", "support", 0.005, 0.012),
             pk("toe link", "UPRI_TiePnt", "support", 0.004, 0.010)]
    if rod_on == "upright":
        picks.append(pk("rod mount", "NSMA_PPAttPnt", "load"))
    uc = []
    for lc, F, at_hub, T, E in solved:
        Fe = F - np.array([0.0, 0.0, m_us * G0])
        M = np.zeros(3) if at_hub else np.cross(c.cp0 - wc, Fe)
        loads = {"bearing bore": {"F": Fe, "M": M}}
        if rod_on == "upright":
            # the rod is not a support here: its pull is a load, so the ball joints and toe link carry the rest
            loads["rod mount"] = {"F": T[5] * E[5], "M": np.zeros(3)}
        uc.append({"name": lc["name"], "loads": loads, "info": {}})
    out["upright"] = {"name": f"upright ({axle})", "count": 2, "sprung": False, "frame": _frame(wc, np.array([1.0, 0, 0]), np.array([0, 1.0, 0])),
                      "pickups": picks, "cases": uc,
                      "notes": ["brake torque acts through the bearing bore (the hard-point file has no caliper mounts)",
                                "the ball joints and the toe link are held; the wheel's load goes in at the bearing bore"]}
    # ---- wishbones: chassis pickups held, ball joint (and the rod mount, if the rod is bolted to it) loaded
    for arm, bj, fore, aft, kf, ka in (("lower", "UPRI_LowPnt", "CHAS_LowFor", "CHAS_LowAft", 0, 1), ("upper", "UPRI_UppPnt", "CHAS_UppFor", "CHAS_UppAft", 2, 3)):
        picks = [pk("ball joint", bj, "load", 0.005, 0.012), pk("front pivot", fore, "support", 0.005, 0.011), pk("rear pivot", aft, "support", 0.005, 0.011)]
        carries = rod_on == arm
        if carries:
            picks.append(pk("rod mount", "NSMA_PPAttPnt", "load"))
        wcs = []
        for lc, F, at_hub, T, E in solved:
            B = T[kf] * E[kf] + T[ka] * E[ka]                     # what the two links put on the upright
            R = T[5] * E[5] if carries else np.zeros(3)
            loads = {"ball joint": {"F": -(B + R), "M": np.zeros(3)}}
            if carries:
                loads["rod mount"] = {"F": R, "M": np.zeros(3)}
            wcs.append({"name": lc["name"], "loads": loads, "info": {"front_link_N": float(T[kf]), "rear_link_N": float(T[ka])}})
        mid = 0.5 * (P[fore] + P[aft])
        n = np.cross(P[fore] - P[aft], P[bj] - mid)
        out[f"{arm}_wishbone"] = {"name": f"{arm} wishbone ({axle})", "count": 2, "sprung": False,
                                   "frame": _frame(mid, P[bj] - mid, n), "pickups": picks, "cases": wcs,
                                   "notes": ["the two chassis pivots are held"] + (["the push / pull rod is bolted to this wishbone"] if carries else [])}
    for p in out.values():
        p["notes"].append("links solved at static ride height for each load case (six two-force members)")
    out["rocker"]["design"] = {"plate_mm": 12.7, "volfrac": 0.25}
    out["upright"]["design"] = {"volfrac": 0.25}
    for k in ("lower_wishbone", "upper_wishbone"):
        out[k]["design"] = {"plate_mm": 9.5, "volfrac": 0.2}
    out.update(_frame_brackets(c, solved, rc, axle))
    out.update(_caliper_bracket(cfg, c, solved, axle))
    wing = "front_wing" if axle == "front" else "rear_wing"
    if res is not None:
        try:
            out.update(_wing_mount(cfg, res, wing, bump_factor))
        except Exception as e:  # noqa: BLE001 - a car without that wing (or without aero) has no wing mount
            pass
    if axle == "front":
        out.update(_brake_pedal(cfg))
    return out


# --------------------------------------------------------------------------- more parts: brackets, mounts, the pedal
# Positions the hard-point file does not hold (the wing mounts, the caliper's place on the rotor, the pedal box) are
# ASSUMED below: change them here, or move the pickups in the workspace's Topology tab.
WING_MOUNT = {   # ASSUMED: swan necks, one each side, bolted to the main element's upper surface and to the frame
    # frame_dz: +1 the neck hangs from frame nodes above the bolts (front bulkhead), -1 stands on nodes below (rear
    # frame); clear: how far past the bolts' height a frame node must be [m] (the front bulkhead's foot is level with
    # the wing, so its lower corner counts); ahead: keep the bolts ahead of the frame mounts (a wing in front of the nose)
    "front_wing": {"chord": None, "bolt_pitch": 0.5, "above": 0.03, "frame_dz": +1, "clear": -0.06, "ahead": True},
    "rear_wing": {"chord": 0.30, "bolt_pitch": 0.5, "above": 0.03, "frame_dz": -1, "clear": 0.04, "ahead": False},
}
CALIPER = {"angle_deg": 180.0, "bolt_out": 0.025, "bolt_half": 0.040, "upright_r": 0.058, "upright_deg": 40.0, "inboard": 0.030}   # ASSUMED
PEDAL = {"x": 0.42, "y": 0.06, "z": 0.10, "length": 0.21, "lean_deg": 20.0, "ratio": 4.5, "force": 2000.0}   # ASSUMED geometry; 2000 N: FSAE brake pedal rule
FRAME_TUBES = None


def _frame_tubes():
    """The space frame's tubes as (A, B) arrays of their ends, car axes [m] (data/frame/ct17_spaceframe_tubes.csv,
    from the CAD: x across, y up, z forward there). None when the table is not there."""
    global FRAME_TUBES
    if FRAME_TUBES is None:
        import csv
        from pathlib import Path
        f = Path(__file__).resolve().parents[1] / "data" / "frame" / "ct17_spaceframe_tubes.csv"
        if not f.exists():
            FRAME_TUBES = False
        else:
            rows = [r for r in csv.reader(open(f)) if r and not r[0].startswith("#")][1:]
            A = np.array([[float(v) for v in r[0:3]] for r in rows]); B = np.array([[float(v) for v in r[3:6]] for r in rows])
            cv = lambda P: np.c_[P[:, 2], P[:, 0], P[:, 1]]
            FRAME_TUBES = (cv(A), cv(B))
    return FRAME_TUBES or None


def _pk(name, p, role, hole=0.005, boss=0.010):
    return {"name": name, "p": np.asarray(p, float), "hole": hole, "boss": boss, "role": role}


def _frame_brackets(c, solved, rocker_cases, axle):
    """A welded tab for each chassis pickup: the bolt (loaded with what the link puts on the chassis) and two weld
    spots on the nearest frame tube (held). The tab lies in the plane of the tube and the bolt."""
    tubes = _frame_tubes()
    if tubes is None:
        return {}
    A, B = tubes
    P = c.P
    out = {}
    spec = [("lower front", "CHAS_LowFor", 0), ("lower rear", "CHAS_LowAft", 1), ("upper front", "CHAS_UppFor", 2),
            ("upper rear", "CHAS_UppAft", 3), ("toe link", "CHAS_TiePnt", 4)]
    loads = {key: [] for _, key, _ in spec}
    for lc, F, at_hub, T, E in solved:
        for _, key, k in spec:
            loads[key].append(-T[k] * E[k])                  # tension pulls the chassis pickup toward the wheel
    # the rocker pivot carries the rod and the coil-over; the coil-over's frame end the coil-over's force
    loads["CHAS_RocPiv"] = [rc["loads"]["rod"]["F"] + rc["loads"]["coil-over"]["F"] for rc in rocker_cases]
    loads["CHAS_AttPnt"] = [-rc["loads"]["coil-over"]["F"] for rc in rocker_cases]
    spec += [("rocker pivot", "CHAS_RocPiv", None), ("coil-over", "CHAS_AttPnt", None)]
    for label, key, _ in spec:
        if key not in P:
            continue
        p = np.asarray(P[key], float)
        d = B - A
        t = np.clip(((p - A) * d).sum(1) / (d * d).sum(1), 0, 1)
        foot = A + t[:, None] * d
        dist = np.linalg.norm(foot - p, axis=1)
        i = int(dist.argmin())
        if dist[i] < 0.008:
            continue                                         # on the tube: no tab to design
        e = d[i] / np.linalg.norm(d[i])
        half = max(0.02, 0.8 * dist[i])
        L = np.linalg.norm(d[i])
        s0 = float(np.clip(t[i] * L - half, 0, L)); s1 = float(np.clip(t[i] * L + half, 0, L))
        w1, w2 = A[i] + e * s0, A[i] + e * s1
        n = np.cross(e, p - foot[i])
        boss = 0.011 if key == "CHAS_RocPiv" else 0.010
        hole = 0.0064 if key == "CHAS_RocPiv" else 0.005
        picks = [_pk("bolt", p, "load", hole, boss), _pk("weld A", w1, "support", 0.0, 0.006), _pk("weld B", w2, "support", 0.0, 0.006)]
        # one plate of a double-shear clevis: half the pickup's force (two plates a pickup, two corners an axle)
        cases = [{"name": lc["name"], "loads": {"bolt": {"F": 0.5 * np.asarray(f, float), "M": np.zeros(3)}}, "info": {"bolt_N": float(np.linalg.norm(f)), "plate_N": 0.5 * float(np.linalg.norm(f))}}
                 for (lc, *_), f in zip(solved, loads[key])]
        out["tab_" + key.lower()] = {"name": f"frame tab: {label} ({axle})", "count": 4, "sprung": True, "group": "frame tabs",
                                    "design": {"plate_mm": 4.8, "volfrac": 0.5, "material": "steel4130"},
                                    "frame": _frame(foot[i], p - foot[i], n), "pickups": picks, "cases": cases,
                                    "notes": [f"welded to the nearest frame tube ({dist[i] * 1e3:.0f} mm from the pickup); the two weld spots are held",
                                              "one plate of a double-shear clevis (two a pickup), in the plane of the tube and the bolt: half the pickup's force"]}
    return out


def _caliper_bracket(cfg, c, solved, axle):
    """The brake caliper's bracket on the upright: the caliper's two bolts take the brake force (the rotor's torque
    over the effective radius), the bracket's two bolts to the upright are held. Braking cases only."""
    br = cfg.brakes
    r_eff = (br.rotor_radius_front if axle == "front" else br.rotor_radius_rear) or br.rotor_radius_front
    if not r_eff:
        return {}
    wc = np.asarray(c.wc0, float)
    R = float(wc[2])                                         # wheel center height ~ loaded radius
    th = np.radians(CALIPER["angle_deg"])                    # 180: behind the axle, at its height
    rad = np.array([np.cos(th), 0.0, np.sin(th)])
    tan = np.cross([0.0, 1.0, 0.0], rad)                     # the rotor's direction of travel there (forward rolling)
    y = wc[1] - CALIPER["inboard"]
    base = wc.copy(); base[1] = y
    pad = base + r_eff * rad
    cb = base + (r_eff + CALIPER["bolt_out"]) * rad
    c1, c2 = cb + CALIPER["bolt_half"] * tan, cb - CALIPER["bolt_half"] * tan
    ups = []
    for sgn in (1, -1):
        a = th + sgn * np.radians(CALIPER["upright_deg"])
        ups.append(base + CALIPER["upright_r"] * np.array([np.cos(a), 0.0, np.sin(a)]))
    picks = [_pk("caliper bolt 1", c1, "load", 0.008, 0.012), _pk("caliper bolt 2", c2, "load", 0.008, 0.012),
             _pk("upright bolt 1", ups[0], "support", 0.008, 0.012), _pk("upright bolt 2", ups[1], "support", 0.008, 0.012)]
    cases = []
    for lc, F, *_ in solved:
        if F[0] >= 0:
            continue
        Ft = -F[0] * R / r_eff                               # brake torque / effective radius
        Fv = Ft * tan                                        # the rotor drags the caliper along with it
        M = np.cross(pad - 0.5 * (c1 + c2), Fv) / 2
        cases.append({"name": lc["name"], "loads": {"caliper bolt 1": {"F": Fv / 2, "M": M}, "caliper bolt 2": {"F": Fv / 2, "M": M}},
                      "info": {"brake_N": float(Ft)}})
    if not cases:
        return {}
    notes = [f"caliper on the rotor's {r_eff * 1e3:.1f} mm effective radius, behind the axle; the bracket's place and bolt pattern are ASSUMED (topology.CALIPER)"]
    if axle == "rear" and not br.rotor_radius_rear:
        notes.append("the rear rotor's radius is MISSING: the front rotor's is used")
    return {"caliper_bracket": {"name": f"caliper bracket ({axle})", "count": 2, "sprung": False, "group": "brakes", "design": {"plate_mm": 8.0, "volfrac": 0.3},
                                "frame": _frame(base, c1 - base, np.array([0.0, 1.0, 0.0])), "pickups": picks, "cases": cases, "notes": notes}}


def _wing_mount(cfg, res, wing, bump_factor=2.5):
    """A swan neck for the wing: two bolts on the main element's upper surface (loaded with half the wing's downforce,
    drag and inertia) and two to the frame (held). The neck lies in a side-view plane through the frame mounts."""
    tubes = _frame_tubes()
    veh = res.vehicle
    comp = next(k for k in veh.aero_model.comps if k.name == wing)
    if tubes is None or not comp.mass and not comp.ClA:
        return {}
    G = WING_MOUNT[wing]
    A, B = tubes
    nodes = np.unique(np.round(np.r_[A, B], 4), axis=0)
    xw, zw = float(comp.x), float(comp.z)
    chord = G["chord"] or comp.chord or 0.3
    # the bolts on top of the main element: a wing in ground effect from its lowest edge up, else above its drag line
    zb = (comp.ground_clearance + G["above"] + 0.03) if wing == "front_wing" and comp.ground_clearance else zw + G["above"]
    # frame mounts: the two left frame nodes nearest the wing within 0.3 m fore-aft, on the side the neck comes from
    # (above the bolts for a hanging front wing, below them for the rear wing), 120 mm apart or more
    cand = nodes[(nodes[:, 1] > 0.05) & (np.abs(nodes[:, 0] - xw) < 0.3) & ((nodes[:, 2] - zb) * G["frame_dz"] > G["clear"])]
    if len(cand) < 2:
        return {}
    dw = np.hypot(cand[:, 0] - xw, cand[:, 2] - zw)
    order = np.argsort(dw)
    f1 = cand[order[0]]
    f2 = next((cand[j] for j in order[1:] if np.hypot(*(cand[j][[0, 2]] - f1[[0, 2]])) > 0.12), None)
    if f2 is None:
        return {}
    yn = 0.5 * (f1[1] + f2[1])
    f1, f2 = np.array([f1[0], yn, f1[2]]), np.array([f2[0], yn, f2[2]])
    xb = max(xw, max(f1[0], f2[0]) + G["bolt_pitch"] * chord / 2 + 0.02) if G["ahead"] else xw
    b1 = np.array([xb + G["bolt_pitch"] * chord / 2, yn, zb]); b2 = np.array([xb - G["bolt_pitch"] * chord / 2, yn, zb])
    cop = np.array([xw, yn, zw])
    # load cases: the wing at the lap's top speed, and with the hardest braking, cornering and a bump on top
    vmax, axmin, aymax = 0.0, 0.0, 0.0
    for ev, lr in res.laps.items():
        if lr is None or not hasattr(lr, "v"):
            continue
        vmax = max(vmax, float(np.max(lr.v))); axmin = min(axmin, float(np.min(lr.ax))); aymax = max(aymax, float(np.max(np.abs(lr.ay))))
    ev = veh.aero_model.evaluate(vmax, detail=True)["comps"][wing]
    Fd, D = float(ev["F"]), float(ev["D"])
    m = float(comp.mass or 0.0)
    g = G0
    cases = []
    def case(name, why, Fcar):
        Fn = np.asarray(Fcar, float) / 2                    # two necks
        M = np.cross(cop - 0.5 * (b1 + b2), Fn) / 2
        cases.append({"name": name, "why": why, "loads": {"wing bolt front": {"F": Fn / 2, "M": M}, "wing bolt rear": {"F": Fn / 2, "M": M}},
                      "info": {"downforce_N": float(Fd), "drag_N": float(D), "speed_kmh": float(vmax * 3.6)}})
    case("top speed", f"downforce {Fd:.0f} N and drag {D:.0f} N at {vmax * 3.6:.0f} km/h, the lap's top speed", [-D, 0, -Fd - m * g])
    case("bump at top speed", f"plus the wing's {m:.1f} kg at {bump_factor:g} g", [-D, 0, -Fd - m * g * (1 + bump_factor)])
    case("hardest braking", f"plus the wing's mass at {-axmin / g:.2f} g of braking", [-D + m * -axmin, 0, -Fd - m * g])
    case("hardest cornering", f"plus the wing's mass at {aymax / g:.2f} g sideways", [-D, m * aymax, -Fd - m * g])
    if wing == "front_wing":
        from .aero import BINDER
        lbf = 4.4482216
        case("design load (aero binder)", "150 lbf down and 50 lbf drag: the team's front wing mount design load (aero binder p. 29-30)",
             [-BINDER["front_wing_design_drag_lbf"] * lbf, 0, -BINDER["front_wing_design_downforce_lbf"] * lbf - m * g])
    picks = [_pk("wing bolt front", b1, "load", 0.005, 0.014), _pk("wing bolt rear", b2, "load", 0.005, 0.014),
             _pk("frame mount 1", f1, "support", 0.0064, 0.012), _pk("frame mount 2", f2, "support", 0.0064, 0.012)]
    label = "front" if wing == "front_wing" else "rear"
    return {f"{label}_wing_mount": {"name": f"{label} wing swan neck", "count": 2, "sprung": True, "group": "aero", "design": {"plate_mm": 6.35, "volfrac": 0.12},
                                     "frame": _frame(f1, 0.5 * (b1 + b2) - f1, np.array([0.0, 1.0, 0.0])), "pickups": picks, "cases": cases,
                                     "notes": [f"one of two necks, {yn * 1e3:.0f} mm off the center line; each carries half the wing",
                                               "bolt positions on the main element and the frame nodes it bolts to are ASSUMED (topology.WING_MOUNT): move them to your design"]}}


def _brake_pedal(cfg):
    """The brake pedal: the driver's foot (2000 N, the FSAE brake-pedal rule) on the pad, the pivot and the master
    cylinder's clevis (at the pedal ratio) held. A side-view plate."""
    P = PEDAL
    ratio = cfg.brakes.pedal_ratio or P["ratio"]
    piv = np.array([P["x"], P["y"], P["z"]])
    lean = np.radians(P["lean_deg"])
    up = np.array([-np.sin(lean), 0.0, np.cos(lean)])         # along the pedal, leaning back toward the driver
    push = np.array([np.cos(lean), 0.0, np.sin(lean)])        # the foot pushes square to it
    pad = piv + P["length"] * up
    mc = piv + P["length"] / ratio * up
    picks = [_pk("pivot", piv, "support", 0.008, 0.014), _pk("master cylinder", mc, "support", 0.006, 0.011), _pk("pedal pad", pad, "load", 0.0, 0.018)]
    # in the pedal's plane: a profiled plate cannot take the foot pushing sideways (a real pedal is boxed or braced for that)
    cases = [{"name": "2000 N on the pedal", "why": "FSAE rules: the brake pedal and its mounting must take 2000 N", "loads": {"pedal pad": {"F": P["force"] * push, "M": np.zeros(3)}}, "info": {}},
             {"name": "2000 N, 20 deg up the pedal", "why": "the foot pushing up the pad as well as into it", "loads": {"pedal pad": {"F": P["force"] * (np.cos(np.radians(20)) * push + np.sin(np.radians(20)) * up), "M": np.zeros(3)}}, "info": {}}]
    return {"brake_pedal": {"name": "brake pedal", "count": 1, "sprung": True, "group": "controls", "design": {"plate_mm": 9.5, "volfrac": 0.3},
                            "frame": _frame(piv, pad - piv, np.array([0.0, 1.0, 0.0])), "pickups": picks, "cases": cases,
                            "notes": [f"pedal ratio {ratio:g}{'' if cfg.brakes.pedal_ratio else ' (ASSUMED: brakes.pedal_ratio is MISSING)'}; the pedal box geometry is ASSUMED (topology.PEDAL)"]}}
