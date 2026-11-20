"""Topology optimisation of suspension parts, loaded by the lap simulation.

The lap tells us how hard each corner is pushed; this module turns that into the load cases of a part,
finds the lightest stiff shape for it, and puts the new part's mass back into the car.

    from lapsim.studies import topology as topo
    car = lapsim.load_car("ct17_ic")
    study = topo.study(car, part="rocker", axle="front", volfrac=0.3, baseline_mass=0.32)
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
    3. optimise   ``optimise(part, ...)``: SIMP (solid isotropic material with penalisation), bilinear
                  plane-stress quads, density filter, optimality-criteria update, minimum summed compliance of
                  all load cases at a volume fraction. Bolt holes are void, a boss ring around each is solid.
    4. into the car  ``swap_part``: the mass difference of the new part against the current one (n per car)
                  moves the car's mass, CG and (uprights) unsprung mass; ``study`` re-runs the events.

Axes: the hard-point file's (mm in the file, m here): x forward, y to the left, z up, origin on the ground
under the front axle centre. Only the left corner is designed; the right is its mirror image.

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

from lapsim.config.units import G0

CORNERS = ("fo", "fi", "ro", "ri")

MATERIALS = {   # E [Pa], nu, density [kg/m^3], yield [Pa]
    "al7075-t6": {"E": 71.7e9, "nu": 0.33, "rho": 2810.0, "yield": 503e6, "name": "Aluminium 7075-T6"},
    "al6061-t6": {"E": 68.9e9, "nu": 0.33, "rho": 2700.0, "yield": 276e6, "name": "Aluminium 6061-T6"},
    "steel4130": {"E": 205e9, "nu": 0.29, "rho": 7850.0, "yield": 435e6, "name": "Steel 4130 (normalised)"},
    "ti6al4v": {"E": 113.8e9, "nu": 0.34, "rho": 4430.0, "yield": 880e6, "name": "Titanium Ti-6Al-4V"},
}

PARTS = ("rocker", "upright_front", "upright_side")


# =========================================================================== 1. loads from the lap
def corner_loads(res, axle="front", events=None):
    """Contact-patch forces of the axle's outer and inner wheel along every lap of ``res``.

    Returns {"outer": {...}, "inner": {...}}, each a dict of arrays Fx, Fy, Fz [N] (Fy + toward the turn
    centre, Fx + forward) with the event name and distance s of every sample."""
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
    from lapsim.subsystems import hardpoints as hp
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
    xc: np.ndarray            # element centre coordinates along u [m] (nx,)
    yc: np.ndarray            # ... along v [m] (ny,)
    h: float                  # element size [m]
    thickness: float
    material: dict
    volfrac: float
    history: list             # [{"it", "compliance", "volume", "change"}]
    compliance: list          # per load case [J]
    stress: list              # per load case: max / p99 von Mises in the solid part [Pa]
    mass: float               # thresholded (x > 0.5) design [kg]
    mass_grey: float          # sum of densities [kg]
    converged: bool
    seconds: float

    @property
    def safety_factor(self):
        smax = max((s["p99"] for s in self.stress), default=0.0)
        return self.material["yield"] / smax if smax > 0 else float("inf")

    def summary(self):
        return {"part": self.part.name, "material": self.material["name"], "thickness_mm": self.thickness * 1e3,
                "volume_fraction": self.volfrac, "mass_kg": self.mass, "mass_grey_kg": self.mass_grey,
                "elements": int(self.x.size), "element_mm": self.h * 1e3, "iterations": len(self.history),
                "converged": self.converged, "seconds": self.seconds,
                "max_von_mises_MPa": max((s["max"] for s in self.stress), default=0.0) / 1e6,
                "p99_von_mises_MPa": max((s["p99"] for s in self.stress), default=0.0) / 1e6,
                "safety_factor_p99": self.safety_factor}


def optimise(part: Part, volfrac=0.3, thickness=0.00635, material="al7075-t6", resolution=80, penal=3.0,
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
                            [-1, -1, -1, 1, 1, 1, 1, -1]])           # strain at the element centre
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


def _times(cfg, power, pack, events, kind):
    if kind == "ic":
        from lapsim.solvers import qss_ic
        r = qss_ic.run_events(cfg, power, events=events)
    else:
        from lapsim.solvers import qss_ev
        r = qss_ev.run_events(cfg, power, pack, events=events)
    return r.times, r.points


def study(car, part="rocker", axle="front", volfrac=0.3, thickness=0.00635, material="al7075-t6",
          resolution=80, baseline_mass=None, bump_factor=2.5, margin=1.0, events=("acceleration", "skidpad", "autocross"),
          res=None, lap_effect=True, progress=None, **opt):
    """Loads from the lap -> load cases -> part -> optimised design -> the car with the new part.

    ``car`` is a config.loader.Car. ``baseline_mass`` [kg each] is the current part; without it the lap effect is
    reported per kilogram (both parts of the axle 1 kg lighter). Returns a dict: loads, cases, part, design, lap."""
    if res is None:
        res = car.run(events)
    loads = corner_loads(res, axle, events)
    cases = load_cases(loads, bump_factor=bump_factor, margin=margin)
    p = make_part(car.vehicle, cases, part, axle)
    d = optimise(p, volfrac=volfrac, thickness=thickness, material=material, resolution=resolution, progress=progress, **opt)
    out = {"loads": loads, "cases": cases, "part": p, "design": d, "lap": None}
    if lap_effect:
        base_t = {e: res.times.get(e) for e in events}
        base_p = {e: res.points.get(e) for e in events}
        old = baseline_mass if baseline_mass is not None else d.mass + 1.0 / p.count
        cfg = swap_part(car.vehicle, p, d.mass, old)
        t, pts = _times(cfg, car.power, car.pack, events, car.kind)
        out["lap"] = {"baseline_mass_kg": baseline_mass, "new_mass_kg": d.mass, "count": p.count,
                      "mass_change_kg": (d.mass - old) * p.count, "per_kg": baseline_mass is None,
                      "events": {e: {"time_s": t.get(e), "baseline_s": base_t.get(e),
                                     "delta_s": (t[e] - base_t[e]) if t.get(e) is not None and base_t.get(e) is not None else None,
                                     "points": pts.get(e), "baseline_points": base_p.get(e)} for e in events}}
    return out
