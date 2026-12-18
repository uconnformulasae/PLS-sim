"""Verification and validation cases.

Every case returns a ``Result`` with the measured quantity, the reference (exact solution or
literature), the acceptance band and pass/fail. ``level='quick'`` uses coarser grids (unit tests,
a few seconds to a minute each); ``level='full'`` is what the verification notebook runs.

Code verification (is the maths implemented right?)
    poisson_exact, projection_divergence, taylor_green_order, kovasznay_order, poiseuille_order,
    tvd_boundedness, rotating_frame_exact, momentum_budget, wall_law, axle_load_algebra,
    gci_procedure, sdf_sphere, ib_geometry, car_geometry
Validation (is it the right physics?)
    cavity_re100, taylor_couette, cylinder_re40, cylinder_re100, sphere_re100, naca0012,
    flat_plate, ground_effect_trend, ahmed_body
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from ..geometry import mesh as M
from ..geometry.airfoils import naca4, place_element
from ..geometry.sdf import voxelize
from ..solver import kernels as K
from ..solver.boundary import Boundary
from ..solver.grid import Grid, stretched_faces, uniform_faces
from ..solver.ib import ImmersedBoundary, PorousZone
from ..solver.ns import Solver
from ..solver.poisson import PoissonSolver
from . import reference_data as R
from .gci import gci_three_grids, observed_order


@dataclass
class Result:
    name: str
    category: str                     # "code verification" / "validation"
    quantity: str
    value: float
    reference: str
    passed: bool
    criterion: str
    details: dict = field(default_factory=dict)
    runtime_s: float = 0.0

    def row(self):
        return {"case": self.name, "category": self.category, "quantity": self.quantity,
                "value": self.value, "reference": self.reference, "criterion": self.criterion,
                "pass": "PASS" if self.passed else "FAIL", "time [s]": round(self.runtime_s, 1)}


def _timed(fn):
    def wrap(*a, **k):
        t0 = time.perf_counter()
        r = fn(*a, **k)
        rs = r if isinstance(r, list) else [r]
        for x in rs:
            x.runtime_s = (time.perf_counter() - t0) / len(rs)
        return r
    wrap.__name__ = fn.__name__
    wrap.__doc__ = fn.__doc__
    return wrap


def _slab_y():
    return np.array([0.0, 1.0])


def _mean_window(s: Solver, frac=0.4, label=None):
    t, F, Mo, Ff = s.force_history()
    m = t >= t[-1] * (1 - frac)
    Fsel = F[m].sum(axis=1) if label is None else F[m][:, label]
    return Fsel.mean(axis=0), t[m], Fsel


# =============================================================================== code verification
@_timed
def poisson_exact(level="quick"):
    """Direct pressure solver on a 3D grid stretched in x, y and z: D G phi = r solved to round-off."""
    g = Grid(stretched_faces(-3, 5, 0.4, [(-0.5, 1.0, 0.05)], 1.12), stretched_faces(-2, 2, 0.4, [(-0.4, 0.4, 0.05)], 1.12),
             stretched_faces(0, 3, 0.4, [(0, 0.3, 0.02)], 1.12))
    ps = PoissonSolver(g)
    phi = np.random.default_rng(3).standard_normal(g.shape)
    rhs = ps.apply(phi)
    sol = ps.solve(rhs)
    res = np.abs(ps.apply(sol) - rhs).max() / np.abs(rhs).max()
    return Result("Poisson solver exactness", "code verification", "max relative residual", res, "0 (direct solver)",
                  res < 1e-11, "< 1e-11", {"grid": g.summary()})


@_timed
def projection_divergence(level="quick"):
    """Face velocities after a projection are divergence free to round-off (car-like flow with a body)."""
    g = Grid(stretched_faces(-4, 8, 0.4, [(-1, 2, 0.05)], 1.1), stretched_faces(-3, 3, 0.4, [(-0.6, 0.6, 0.05)], 1.1),
             stretched_faces(0, 3, 0.4, [(0, 0.4, 0.02)], 1.1))
    X, Y, Z = g.mesh()
    sdf = np.sqrt((X / 0.8) ** 2 + (Y / 0.3) ** 2 + ((Z - 0.35) / 0.25) ** 2) * 0.25 - 0.25
    ib = ImmersedBoundary.from_sdf(g, sdf)
    bc = Boundary(g)
    for s in ("xlo", "xhi", "ylo", "yhi", "zhi"):
        bc.set(s, "farfield", (10.0, 0, 0))
    bc.set("zlo", "wall", (10.0, 0, 0))
    s = Solver(g, 1.5e-5, bc, ib=ib)
    s.initialize((10.0, 0, 0))
    s.run(steps=20, cfl=0.8, progress=0)
    d = max(s.history["div"])
    scale = 10.0 / min(g.dxs.min(), g.dzs.min())
    return Result("Projection: discrete continuity", "code verification", "max |div u| / (U / h_min)", d / scale,
                  "0", d / scale < 1e-10, "< 1e-10", {"max_div": d})


def _tgv(n, lim, nu=0.05, T=1.0):
    g = Grid(uniform_faces(0, np.pi, n), uniform_faces(0, np.pi, n), _slab_y())
    s = Solver(g, nu, Boundary(g).set("all", "slip"), limiter=lim, sgs=None)
    s.initialize(lambda X, Y, Z: (np.sin(X) * np.cos(Y), -np.cos(X) * np.sin(Y), 0 * X))
    s.run(t_end=T, dt=0.125 * np.pi / n, progress=0)
    X, Y, Z = g.mesh()
    ue = np.sin(X) * np.cos(Y) * np.exp(-2 * nu * T)
    ve = -np.cos(X) * np.sin(Y) * np.exp(-2 * nu * T)
    return np.sqrt(np.mean((s.interior(s.u) - ue) ** 2 + (s.interior(s.v) - ve) ** 2))


@_timed
def taylor_green_order(level="quick"):
    """Decaying Taylor-Green vortex (exact unsteady Navier-Stokes solution), space and time refined together."""
    ns = [16, 32, 64] if level == "full" else [16, 32]
    out = []
    for lim, target in (("central", 1.9), ("koren", 1.9)):
        e = [_tgv(n, lim) for n in ns]
        p, pairs = observed_order(e, np.pi / np.array(ns))
        out.append(Result(f"Taylor-Green vortex ({lim})", "code verification", "observed order of accuracy", p,
                          "2 (formal)", p > target, f"> {target}", {"n": ns, "errors": e, "pairwise": pairs.tolist()}))
    return out


def _kovasznay(g, lim):
    Re = 40.0
    lam = Re / 2 - np.sqrt(Re ** 2 / 4 + 4 * np.pi ** 2)
    ex = lambda X, Y, Z: (1 - np.exp(lam * X) * np.cos(2 * np.pi * Y), lam / (2 * np.pi) * np.exp(lam * X) * np.sin(2 * np.pi * Y), 0 * X)
    bc = Boundary(g)
    for s_ in ("xlo", "xhi", "ylo", "yhi"):
        bc.set(s_, "dirichlet", ex)
    bc.set("zlo", "slip")
    bc.set("zhi", "slip")
    s = Solver(g, 1 / Re, bc, limiter=lim, sgs=None)
    s.initialize((1.0, 0, 0))
    s.run(t_end=6.0, cfl=0.5, progress=0)
    X, Y, Z = g.mesh()
    ue, ve, _ = ex(X, Y, Z)
    V = g.volumes()
    return np.sqrt((((s.interior(s.u) - ue) ** 2 + (s.interior(s.v) - ve) ** 2) * V).sum() / V.sum())


@_timed
def kovasznay_order(level="quick"):
    """Kovasznay flow (exact steady nonlinear Navier-Stokes solution) on grids stretched in x and y."""
    base = Grid(stretched_faces(-0.5, 1.0, 0.03, [(-0.5, -0.3, 0.012)], 1.05),
                stretched_faces(-0.5, 1.5, 0.03, [(0.4, 0.6, 0.012)], 1.05), _slab_y())
    factors = (4, 2, 1) if level == "full" else (4, 2)
    grids = [base.coarsened(f) if f > 1 else base for f in factors]
    e = [_kovasznay(g, "central") for g in grids]
    h = [np.sqrt(g.volumes().mean()) for g in grids]
    p, pairs = observed_order(e, h)
    return Result("Kovasznay flow, stretched grid", "code verification", "observed order of accuracy", p,
                  "2 (formal)", p > 1.85, "> 1.85", {"errors": e, "h": h, "pairwise": pairs.tolist()})


@_timed
def poiseuille_order(level="quick"):
    """Plane Poiseuille flow between no-slip walls on a stretched wall-normal grid."""
    fine = Grid(np.array([0, 1.0]), np.array([0, 1.0]), stretched_faces(0, 1, 0.04, [(0, 0, 0.005)], 1.08))
    factors = (8, 4, 2, 1) if level == "full" else (8, 4, 2)
    e, h = [], []
    for f in factors:
        g = fine.coarsened(f) if f > 1 else fine
        bc = Boundary(g)
        bc.set("xlo", "outflow"); bc.set("xhi", "outflow"); bc.set("ylo", "slip"); bc.set("yhi", "slip")
        bc.set("zlo", "wall"); bc.set("zhi", "wall")
        s = Solver(g, 0.1, bc, sgs=None, body_force=(1.0, 0, 0))
        s.initialize((0, 0, 0))
        s.run(t_end=12.0, cfl=0.5, progress=0)
        ue = 1.0 / (2 * 0.1) * g.zc * (1 - g.zc)
        e.append(np.sqrt(np.mean((s.interior(s.u)[0, 0] - ue) ** 2)) / ue.max())
        h.append(g.dzs.max())
    p, pairs = observed_order(e, h)
    return Result("Poiseuille flow, stretched grid", "code verification", "observed order of accuracy", p, "2",
                  p > 1.85, "> 1.85", {"errors": e, "h": h})


@_timed
def tvd_boundedness(level="quick"):
    """Advection of a square wave: the limited schemes create no new extrema; central does."""
    n = 200
    g = Grid(uniform_faces(0, 1, n), np.array([0, 1.0]), np.array([0, 1.0]))
    out = []
    for lim in ("koren", "vanleer", "minmod", "superbee", "limited_central", "central"):
        q = np.zeros(g.padded_shape)
        x = g.xc
        q[2:-2, 2, 2] = np.where((x > 0.1) & (x < 0.3), 1.0, 0.0)
        U = np.ones((n + 1, 1, 1))
        nu = np.zeros(g.padded_shape)
        fx = np.zeros((n + 1, 1, 1))
        fy = np.zeros((n, 2, 1))
        fz = np.zeros((n, 1, 2))
        r = np.zeros(g.shape)
        dt = 0.5 / n
        code = K.LIMITERS[lim]
        for _ in range(int(0.4 / dt)):
            q0 = q.copy()
            for stage in range(2):
                q[0:2, 2, 2] = 0.0
                q[-2:, 2, 2] = q[-3, 2, 2]
                K.flux_x(q, U, nu, g.xcp, g.xf, code, fx)
                K.flux_divergence(fx, fy, fz, g.dxs, g.dys, g.dzs, r)
                q[2:-2, 2:3, 2:3] += dt * r
            q[2:-2] = 0.5 * (q0[2:-2] + q[2:-2])
        qi = q[2:-2, 2, 2]
        over = max(qi.max() - 1.0, -qi.min(), 0.0)
        bounded = over < 1e-12
        expect = lim != "central"
        out.append(Result(f"TVD boundedness ({lim})", "code verification", "max overshoot", over,
                          "0 for TVD limiters" if expect else "> 0 expected (unbounded scheme)",
                          bounded == expect, "< 1e-12" if expect else "> 0", {"profile": qi.tolist()}))
    return out


@_timed
def rotating_frame_exact(level="quick"):
    """Still air seen from a car turning a corner: the rigid-rotation far field
    w = -Omega x (x - x_c) must be preserved exactly by advection + Coriolis + centrifugal terms."""
    g = Grid(stretched_faces(-6, 10, 0.5, [(-1, 2, 0.08)], 1.1), stretched_faces(-5, 5, 0.5, [(-1, 1, 0.08)], 1.1),
             stretched_faces(0, 3, 0.5, [(0, 0.5, 0.05)], 1.1))
    om, xc, yc = 1.6, 0.7, -9.0          # 15 m/s on a 9.4 m radius, turn center to the left
    fs = lambda X, Y, Z: (om * (Y - yc), -om * (X - xc), 0 * X)
    bc = Boundary(g)
    for s_ in ("xlo", "xhi", "ylo", "yhi", "zhi"):
        bc.set(s_, "farfield", fs)
    bc.set("zlo", "wall", fs)
    s = Solver(g, 1.5e-5, bc, omega=om, rot_center=(xc, yc))
    s.initialize(fs)
    s.run(steps=30, cfl=0.8, progress=0)
    X, Y, Z = g.mesh()
    ue, ve, _ = fs(X, Y, Z)
    err = max(np.abs(s.interior(s.u) - ue).max(), np.abs(s.interior(s.v) - ve).max(), np.abs(s.interior(s.w)).max())
    rel = err / np.abs(ue).max()
    return Result("Rotating frame: rigid-rotation far field", "code verification", "max relative velocity error",
                  rel, "0 (exact steady solution)", rel < 1e-9, "< 1e-9", {"omega": om})


@_timed
def momentum_budget(level="quick"):
    """Discrete momentum conservation: change of domain momentum = boundary fluxes + pressure +
    body forces + immersed-body, porous and rotating-frame forces, to round-off. This is what makes
    the aerodynamic force (taken from the immersed-body term) exact and consistent."""
    g = Grid(stretched_faces(-3, 6, 0.3, [(-0.8, 1.5, 0.04)], 1.1), stretched_faces(-2, 2, 0.3, [(-0.5, 0.5, 0.04)], 1.1),
             stretched_faces(0, 2, 0.3, [(0, 0.4, 0.02)], 1.1))
    X, Y, Z = g.mesh()
    sdf = np.sqrt(X ** 2 + Y ** 2 + (Z - 0.3) ** 2) - 0.2
    ib = ImmersedBoundary.from_sdf(g, sdf, wall_model=True)
    pz = PorousZone.from_mask(g, (np.abs(X - 0.8) < 0.06) & (np.abs(Y) < 0.2) & (Z < 0.4), (1, 0, 0), 10.0, 0.12)
    om, xr, yr = 0.8, 0.5, -12.0
    fs = lambda X, Y, Z: (om * (Y - yr), -om * (X - xr), 0 * X)
    bc = Boundary(g)
    for s_ in ("xlo", "xhi", "ylo", "yhi", "zhi"):
        bc.set(s_, "farfield", fs)
    bc.set("zlo", "wall", fs)
    s = Solver(g, 1.5e-5, bc, ib=ib, porous=[pz], omega=om, rot_center=(xr, yr), body_force=(0.3, 0, -0.2),
               track_budget=True)
    s.initialize(fs)
    s.run(steps=25, cfl=0.8, progress=0)
    worst = 0.0
    for b in s.budget[5:]:
        terms = b["advection_diffusion"] + b["pressure"] + b["body"] + b["volume_force"] + b["frame"]
        scale = sum(np.abs(v) for k, v in b.items() if k != "dM").max()
        worst = max(worst, np.abs(b["dM"] - terms).max() / scale)
    return Result("Discrete momentum conservation", "code verification", "max |imbalance| / largest term", worst,
                  "0", worst < 1e-10, "< 1e-10", {"last": {k: v.tolist() for k, v in s.budget[-1].items()}})


@_timed
def wall_law(level="quick"):
    """Spalding's law of the wall: u_tau from (U, y) and u+ from y+ are inverses; log-law limit."""
    nu = 1.5e-5
    errs = []
    for U, y in ((15.0, 0.01), (3.0, 1e-4), (30.0, 0.05), (0.5, 0.02)):
        ut = K.spalding_utau(U, y, nu, 0.41, 5.2)
        up = K.spalding_uplus(y * ut / nu, 0.41, 5.2)
        errs.append(abs(up * ut - U) / U)
    up_log = K.spalding_uplus(1e4, 0.41, 5.2)
    err_log = abs(up_log - (np.log(1e4) / 0.41 + 5.2))
    up_lin = K.spalding_uplus(1.0, 0.41, 5.2)
    ok = max(errs) < 1e-8 and err_log < 0.01 and abs(up_lin - 1.0) < 0.01
    return Result("Wall function (Spalding)", "code verification", "max round-trip error", max(errs),
                  "0; u+ = ln(y+)/0.41 + 5.2 (log layer); u+ = y+ (sublayer)", ok, "< 1e-8, limits < 0.01",
                  {"log_layer_error": err_log, "sublayer_u+(1)": up_lin})


@_timed
def axle_load_algebra(level="quick"):
    """Front/rear aero load split from force and moment (pure downforce at x = a; drag at height h)."""
    from ..forces import axle_loads
    L, a, F, D, hgt = 1.55, 0.6, 500.0, 200.0, 0.5
    r = np.array([a, 0, hgt])
    f = np.array([D, 0.0, -F])
    m = np.cross(r, f)
    fr, rr = axle_loads(f, m, L)
    # hand calculation: rear = (F a + D h) / L, front = F - rear
    rear_ex = (F * a + D * hgt) / L
    err = max(abs(rr - rear_ex), abs(fr - (F - rear_ex)))
    return Result("Axle-load decomposition", "code verification", "abs error [N]", err, "hand calculation",
                  err < 1e-9, "< 1e-9", {"front": fr, "rear": rr})


@_timed
def gci_procedure(level="quick"):
    """GCI implementation on a manufactured sequence phi = 1 + 0.3 h^2 (p = 2, phi_exact = 1)."""
    h = np.array([0.1, 0.2, 0.4])
    g = gci_three_grids(1 + 0.3 * h ** 2, h)
    ok = abs(g["p"] - 2) < 1e-6 and abs(g["phi_ext"] - 1) < 1e-9
    return Result("GCI procedure (Celik et al. 2008)", "code verification", "recovered order", g["p"],
                  "2, extrapolated value 1", ok, "|p - 2| < 1e-6", g)


@_timed
def sdf_sphere(level="quick"):
    """Mesh -> signed distance: sphere mesh on a stretched grid vs the exact distance."""
    s = M.uv_sphere((0, 0, 0), 0.5, 48, 96)
    g = Grid(stretched_faces(-1, 1, 0.05, [(-0.6, 0.6, 0.02)], 1.1), stretched_faces(-1, 1, 0.05, [(-0.6, 0.6, 0.02)], 1.1),
             stretched_faces(-1, 1, 0.05, [(-0.6, 0.6, 0.01)], 1.1))
    sdf, _, info = voxelize(g, [s])
    X, Y, Z = g.mesh()
    ex = np.sqrt(X ** 2 + Y ** 2 + Z ** 2) - 0.5
    band = np.abs(ex) < 0.06
    err = np.abs(sdf[band] - ex[band]).max()
    facet = 0.5 * (1 - np.cos(np.pi / 48))
    sign_bad = ((sdf < 0) != (ex < 0)) & (np.abs(ex) > facet)
    ok = err < 1.5 * facet and not sign_bad.any() and s.is_watertight()
    return Result("Signed distance from a mesh", "code verification", "max |d - d_exact| near surface [m]", err,
                  f"mesh facet depth {facet:.2e} m", ok, "< 1.5 x facet depth, no sign errors",
                  {"voxel_volume": info[0]["voxel_volume_m3"], "exact_volume": 4 / 3 * np.pi * 0.125})


@_timed
def ib_geometry(level="quick"):
    """Immersed-boundary volume and wall-model surface area of a sphere vs exact."""
    g = Grid(stretched_faces(-1, 1, 0.05, [(-0.6, 0.6, 0.025)], 1.1), stretched_faces(-1, 1, 0.05, [(-0.6, 0.6, 0.025)], 1.1),
             stretched_faces(-1, 1, 0.05, [(-0.6, 0.6, 0.0125)], 1.1))
    X, Y, Z = g.mesh()
    sdf = np.sqrt(X ** 2 + Y ** 2 + Z ** 2) - 0.5
    ib = ImmersedBoundary.from_sdf(g, sdf, wall_model=True)
    ve = 4 / 3 * np.pi * 0.125
    ae = np.pi
    ev = abs(ib.info["volume_m3"] / ve - 1)
    ea = abs(ib.info["area_m2"] / ae - 1)
    return Result("Immersed body volume and area (sphere)", "code verification", "volume error / area error",
                  ev, f"V = {ve:.4f} m^3, A = {ae:.4f} m^2", ev < 0.01 and ea < 0.10,
                  "volume < 1 %, area < 10 %", {"area_error": ea, "info": ib.info})


@_timed
def car_geometry(config, level="quick"):
    """Full-car geometry: closed parts, positive volumes, frontal area vs the aero binder (AB22)."""
    from ..geometry.car import build_car
    car = build_car(config)
    bad = [p.name for p in car.parts if not p.mesh.is_watertight() or p.mesh.volume() <= 0]
    A = car.frontal_area(0.003)
    Aref = float(car.reference["area"])
    err = A / Aref - 1
    return Result("Car geometry vs binder frontal area", "code verification", "frontal area error",
                  err, f"AB22 {Aref:.3f} m^2", (not bad) and abs(err) < 0.10, "closed parts, |error| < 10 %",
                  {"frontal_area": A, "open_parts": bad})


# =============================================================================== validation
@_timed
def cavity_re100(level="quick"):
    """Lid-driven cavity, Re = 100, centerline velocities vs Ghia, Ghia & Shin (1982)."""
    n = 96 if level == "full" else 48
    g = Grid(uniform_faces(0, 1, n), uniform_faces(0, 1, n), _slab_y())
    bc = Boundary(g)
    bc.set(("xlo", "xhi", "ylo"), "wall")
    bc.set("yhi", "wall", (1.0, 0, 0))
    bc.set("zlo", "slip"); bc.set("zhi", "slip")
    s = Solver(g, 0.01, bc, sgs=None, limiter="central")
    s.initialize((0, 0, 0))
    s.run(t_end=30.0, cfl=0.5, progress=0)
    u = s.interior(s.u)[:, :, 0]
    v = s.interior(s.v)[:, :, 0]
    from scipy.interpolate import RegularGridInterpolator
    fu = RegularGridInterpolator((g.xc, g.yc), u, bounds_error=False, fill_value=None)
    fv = RegularGridInterpolator((g.xc, g.yc), v, bounds_error=False, fill_value=None)
    yu, uref = R.GHIA_RE100_U[1:-1, 0], R.GHIA_RE100_U[1:-1, 1]
    xv, vref = R.GHIA_RE100_V[1:-1, 0], R.GHIA_RE100_V[1:-1, 1]
    us = fu(np.stack([np.full_like(yu, 0.5), yu], 1))
    vs = fv(np.stack([xv, np.full_like(xv, 0.5)], 1))
    rms = np.sqrt(np.mean(np.concatenate([us - uref, vs - vref]) ** 2))
    return Result("Lid-driven cavity Re 100", "validation", "rms centerline velocity error (lid units)", rms,
                  "Ghia et al. 1982", rms < 0.02, "< 0.02",
                  {"y": yu.tolist(), "u": us.tolist(), "u_ref": uref.tolist(), "x": xv.tolist(), "v": vs.tolist(),
                   "v_ref": vref.tolist(), "n": n})


@_timed
def taylor_couette(level="quick", method="penalty"):
    """Rotating inner cylinder, fixed outer cylinder (both immersed): velocity profile and torque vs exact."""
    R1, R2, om, nu = 0.5, 1.0, 1.0, 0.1
    A = -om * R1 ** 2 / (R2 ** 2 - R1 ** 2)
    B = om * R1 ** 2 * R2 ** 2 / (R2 ** 2 - R1 ** 2)
    ns = (32, 64, 128) if level == "full" else (32, 64)
    errs, terr = [], []
    for n in ns:
        g = Grid(uniform_faces(-1.2, 1.2, n), uniform_faces(-1.2, 1.2, n), _slab_y())
        X, Y, Z = g.mesh()
        r = np.hypot(X, Y)
        d1, d2 = r - R1, R2 - r
        sdf = np.minimum(d1, d2)
        lab = np.where(d1 < d2, 0, 1).astype(np.int16)

        def vel(P, L):
            v = np.zeros((len(P), 3))
            m = L == 0
            v[m, 0] = -om * P[m, 1]
            v[m, 1] = om * P[m, 0]
            return v
        ib = ImmersedBoundary.from_sdf(g, sdf, lab, ("inner", "outer"), vel, wall_model=False, method=method)
        s = Solver(g, nu, Boundary(g).set("all", "slip"), sgs=None, ib=ib)
        s.initialize((0, 0, 0))
        s.run(t_end=6.0, cfl=0.5, progress=0)
        ut = (-Y * s.interior(s.u) + X * s.interior(s.v)) / np.maximum(r, 1e-9)
        m = (r > R1 + 0.05) & (r < R2 - 0.05)
        errs.append(np.sqrt(np.mean((ut[m] - (A * r[m] + B / r[m])) ** 2)) / (om * R1))
        Mz = np.mean(np.array(s.history["M"])[-50:, 0, 2])
        terr.append(Mz / (-4 * np.pi * nu * B) - 1)
    p, _ = observed_order(errs, 2.4 / np.array(ns))
    return Result(f"Taylor-Couette flow ({method} IB)", "validation", "torque error on the inner cylinder",
                  terr[-1], "exact 4 pi mu B", abs(terr[-1]) < 0.03 and p > 0.8, "|error| < 3 %, velocity order > 0.8",
                  {"n": list(ns), "velocity_errors": errs, "torque_errors": terr, "velocity_order": p})


def _cylinder(Re, ppd, t_end, method="penalty"):
    D, U = 1.0, 1.0
    h = D / ppd
    g = Grid(stretched_faces(-15, 30, 1.0, [(-1.0, 2.0 if Re < 50 else 1.5, h), (2.0, 5.0, 1.4 * h)], 1.06),
             _slab_y(), stretched_faces(-20, 20, 1.0, [(-1.0, 1.0, h)], 1.06))
    X, Y, Z = g.mesh()
    sdf = np.hypot(X, Z) - 0.5
    ib = ImmersedBoundary.from_sdf(g, sdf, wall_model=False, method=method)
    bc = Boundary(g)
    bc.set("xlo", "inflow", (U, 0, 0)); bc.set("xhi", "outflow")
    bc.set("zlo", "outflow"); bc.set("zhi", "outflow")
    bc.set("ylo", "slip"); bc.set("yhi", "slip")
    s = Solver(g, U * D / Re, bc, sgs=None, ib=ib, limiter="koren")
    if Re > 50:
        s.initialize(lambda X, Y, Z: (U + 0 * X, 0 * X, 0.05 * np.exp(-((X - 2) ** 2 + Z ** 2))))
    else:
        s.initialize((U, 0, 0))
    s.run(t_end=t_end, cfl=0.8, progress=0)
    return s, g


@_timed
def cylinder_re40(level="quick"):
    """Steady flow past a circular cylinder, Re = 40: drag and recirculation length."""
    ppd = 24 if level == "full" else 12
    s, g = _cylinder(40, ppd, 60.0, method="sharp")
    F, _, _ = _mean_window(s, 0.2)
    cd = F[0] / 0.5
    # recirculation length: where the centerline u changes sign behind the cylinder
    k0 = np.searchsorted(g.zc, 0.0)
    u = 0.5 * (s.interior(s.u)[:, 0, k0 - 1] + s.interior(s.u)[:, 0, k0])
    x = g.xc
    m = (x > 0.5) & (x < 6)
    xs, us = x[m], u[m]
    i = np.where((us[:-1] < 0) & (us[1:] >= 0))[0]
    lw = (xs[i[0]] - us[i[0]] * (xs[i[0] + 1] - xs[i[0]]) / (us[i[0] + 1] - us[i[0]]) - 0.5) if len(i) else 0.0
    lo, hi = R.CYL_RE40_CD
    r1 = Result("Cylinder Re 40: drag", "validation", "Cd", cd, f"{lo}-{hi} (Dennis & Chang, Fornberg, Tritton)",
                0.95 * lo <= cd <= 1.05 * hi, f"{0.95 * lo:.3f}-{1.05 * hi:.3f}", {"ppd": ppd})
    lo, hi = R.CYL_RE40_LW
    r2 = Result("Cylinder Re 40: wake length", "validation", "L_w / D", lw, f"{lo}-{hi} (Coutanceau & Bouard, Dennis & Chang)",
                0.85 * lo <= lw <= 1.1 * hi, f"{0.85 * lo:.2f}-{1.1 * hi:.2f}", {"x": xs.tolist(), "u": us.tolist()})
    return [r1, r2]


@_timed
def cylinder_re100(level="quick"):
    """Periodic vortex shedding behind a cylinder, Re = 100: mean drag and Strouhal number."""
    ppd = 24 if level == "full" else 12
    s, g = _cylinder(100, ppd, 200.0 if level == "full" else 160.0, method="sharp")
    t, F, Mo, Ff = s.force_history()
    m = t > 0.5 * t[-1]
    cd = F[m, 0, 0].mean() / 0.5
    cl = F[m, 0, 2] / 0.5
    tt = t[m]
    ti = np.linspace(tt[0], tt[-1], 8192)
    ci = np.interp(ti, tt, cl - cl.mean())
    f = np.fft.rfftfreq(len(ti), ti[1] - ti[0])
    P = np.abs(np.fft.rfft(ci * np.hanning(len(ci))))
    k = np.argmax(P[1:]) + 1
    # parabolic peak refinement
    if 1 <= k < len(P) - 1:
        a, b, c = np.log(P[k - 1] + 1e-30), np.log(P[k]), np.log(P[k + 1] + 1e-30)
        k = k + 0.5 * (a - c) / (a - 2 * b + c)
    st = k * (f[1] - f[0])
    lo, hi = R.CYL_RE100_CD
    r1 = Result("Cylinder Re 100: mean drag", "validation", "Cd", cd, f"{lo}-{hi} (Braza, Liu, Russell & Wang)",
                0.95 * lo <= cd <= 1.05 * hi, f"{0.95 * lo:.3f}-{1.05 * hi:.3f}", {"t": tt.tolist()[::5], "cl": cl.tolist()[::5]})
    lo, hi = R.CYL_RE100_ST
    r2 = Result("Cylinder Re 100: shedding frequency", "validation", "Strouhal number", st,
                f"{lo}-{hi} (Williamson 0.164)", 0.95 * lo <= st <= 1.05 * hi, f"{0.95 * lo:.3f}-{1.05 * hi:.3f}",
                {"cl_amplitude": float(np.abs(cl - cl.mean()).max())})
    return [r1, r2]


@_timed
def sphere_re100(level="quick"):
    """Steady flow past a sphere, Re = 100 (3D): drag."""
    ppd = 16 if level == "full" else 12
    h = 1.0 / ppd
    g = Grid(stretched_faces(-8, 16, 1.0, [(-0.8, 1.5, h), (1.5, 3.0, 1.5 * h)], 1.08),
             stretched_faces(-8, 8, 1.0, [(-0.8, 0.8, h)], 1.08), stretched_faces(-8, 8, 1.0, [(-0.8, 0.8, h)], 1.08))
    X, Y, Z = g.mesh()
    sdf = np.sqrt(X ** 2 + Y ** 2 + Z ** 2) - 0.5
    ib = ImmersedBoundary.from_sdf(g, sdf, wall_model=False, method="sharp")
    bc = Boundary(g)
    bc.set("xlo", "inflow", (1, 0, 0)); bc.set("xhi", "outflow")
    for s_ in ("ylo", "yhi", "zlo", "zhi"):
        bc.set(s_, "outflow")
    s = Solver(g, 0.01, bc, sgs=None, ib=ib)
    s.initialize((1, 0, 0))
    s.run(t_end=40.0, cfl=0.8, progress=0)
    F, _, _ = _mean_window(s, 0.2)
    cd = F[0] / (0.5 * np.pi * 0.25)
    ref = R.SPHERE_RE100_CD
    return Result("Sphere Re 100: drag", "validation", "Cd", cd, f"{ref:.3f} (Schiller-Naumann; Johnson & Patel 1.08)",
                  abs(cd / ref - 1) < 0.08, "within 8 %", {"ppd": ppd, "cells": g.ncells})


def _wing_2d(poly_xz, U, nu, h, t_end, ground_z=None, wall_model=True, lim="koren", method="sharp"):
    """2D external flow over a closed (x, z) section in an x-z slab; optional moving ground."""
    lo, hi = poly_xz.min(axis=0), poly_xz.max(axis=0)
    zlo = ground_z if ground_z is not None else -12.0
    zb = [(max(lo[1] - 0.15, zlo), hi[1] + 0.15, h)] if ground_z is None else [(zlo, hi[1] + 0.15, h)]
    g = Grid(stretched_faces(-10, 20, 1.0, [(lo[0] - 0.15, hi[0] + 0.25, h), (hi[0] + 0.25, hi[0] + 1.5, 2 * h)], 1.07),
             np.array([-0.5, 0.5]), stretched_faces(zlo, 12, 1.0, zb, 1.07))
    m = M.extrude_polygon(poly_xz, -2.0, 2.0)
    sdf, _, _, vf = voxelize(g, [m], fractions=True)
    ib = ImmersedBoundary.from_sdf(g, sdf, wall_model=wall_model, method=method,
                                   volume_fraction=vf if method == "penalty" else None, wall_layer=1.2)
    bc = Boundary(g)
    bc.set("xlo", "inflow", (U, 0, 0)); bc.set("xhi", "outflow")
    bc.set("zhi", "outflow")
    bc.set("zlo", "wall", (U, 0, 0)) if ground_z is not None else bc.set("zlo", "outflow")
    bc.set("ylo", "slip"); bc.set("yhi", "slip")
    s = Solver(g, nu, bc, ib=ib, limiter=lim)
    s.initialize((U, 0, 0))
    s.run(t_end=t_end, cfl=0.8, progress=0)
    F, t, Fs = _mean_window(s, 0.4)
    q = 0.5 * U ** 2
    return F / q, s, g


@_timed
def naca0012(level="quick"):
    """NACA 0012 at Re 1.3e6, 4 and 8 degrees (2D, wall-modeled): lift vs Abbott & von Doenhoff / Ladson."""
    h = 0.012 if level == "full" else 0.02
    out = []
    sec = naca4("0012", 120)
    for a in (4.0, 8.0):
        # positive angle of attack: leading edge up -> rotate the section nose-up (trailing edge down)
        poly = place_element(sec, 1.0, -a, (0.0, 0.0), inverted=False)
        C, s, g = _wing_2d(poly, 20.0, 1.5e-5, h, 2.0 if level == "full" else 1.5)
        cl = C[2]
        lo, hi = R.NACA0012_CL[a]
        out.append(Result(f"NACA 0012, alpha {a:.0f} deg: lift", "validation", "Cl", cl,
                          f"{lo}-{hi} (Abbott & von Doenhoff; Ladson 1988)", 0.9 * lo <= cl <= 1.1 * hi,
                          f"{0.9 * lo:.2f}-{1.1 * hi:.2f}", {"Cd": C[0], "h": h}))
    return out


@_timed
def flat_plate(level="quick", method="sharp"):
    """Thin flat plate at zero incidence, Re_L = 1e6: wall-model skin friction vs turbulent correlations
    (sharp method: wings and body; penalty method: wheels and suspension tubes)."""
    h = 0.01 if level == "full" else 0.02
    U, nu, L = 15.0, 1.5e-5, 1.0
    poly = np.array([[0.0, -0.001], [L, -0.001], [L, 0.001], [0.0, 0.001]])
    C, s, g = _wing_2d(poly, U, nu, h, 0.8, method=method)
    t, F, Mo, Ff = s.force_history()
    m = t > 0.6 * t[-1]
    cf = Ff[m, 0, 0].mean() / (0.5 * U ** 2 * 2 * L)
    ps, pw = R.flat_plate_cf(U * L / nu)
    ref = 0.5 * (ps + pw)
    return Result(f"Flat plate Re 1e6: skin friction ({method} IB)", "validation", "mean Cf (wall model)", cf,
                  f"{ps:.5f} (Prandtl-Schlichting) / {pw:.5f} (1/5 power)", abs(cf / ref - 1) < 0.2, "within 20 %",
                  {"total_Cd_per_side": C[0] / 2})


@_timed
def ground_effect_trend(level="quick"):
    """Inverted cambered wing over a moving ground: downforce must rise as the ground is approached
    (h/c 0.6 -> 0.15; Zerihan & Zhang 2000 trend)."""
    h = 0.012 if level == "full" else 0.02
    sec = naca4("4412", 100)
    res = []
    hcs = (0.6, 0.3, 0.15)
    for hc in hcs:
        poly = place_element(sec, 1.0, 4.0, (0.0, 0.0), inverted=True)
        poly[:, 1] += hc - poly[:, 1].min()
        C, s, g = _wing_2d(poly, 20.0, 1.5e-5, h, 1.2, ground_z=0.0)
        res.append(-C[2])
    mono = all(res[i + 1] > res[i] for i in range(len(res) - 1))
    return Result("Wing in ground effect: trend", "validation", "downforce coefficient at h/c 0.6 / 0.3 / 0.15",
                  res[-1], "rises towards the ground (Zerihan & Zhang 2000)", mono, "monotonic increase",
                  {"h_over_c": list(hcs), "ClA": res})


def ahmed_mesh(slant_deg=25.0):
    a = R.AHMED
    L, W, H, r, c = a["length"], a["width"], a["height"], a["nose_radius"], a["clearance"]
    ls = a["slant_length"] * np.cos(np.radians(slant_deg))
    dh = a["slant_length"] * np.sin(np.radians(slant_deg))
    xs = np.concatenate([r - r * np.cos(np.linspace(0, np.pi / 2, 10)), [L - ls], np.linspace(L - ls, L, 6)[1:]])
    st = []
    for x in xs:
        if x < r:
            k = r - np.sqrt(max(r ** 2 - (r - x) ** 2, 0.0))
        else:
            k = 0.0
        top = H if x <= L - ls else H - dh * (x - (L - ls)) / ls
        st.append((x, 0.5 * W - k, c + k, c + top - k, 12.0))
    body = M.lofted_body(st, n_ring=96, name="ahmed")
    stilts = [M.tube((x, y, 0.0), (x, y, c + 0.02), 0.5 * a["stilt_diameter"], n=16, name=f"stilt{i}")
              for i, (x, y) in enumerate([(0.163, -0.1185), (0.163, 0.1185), (0.635, -0.1185), (0.635, 0.1185)])]
    return body, stilts


@_timed
def ahmed_body(level="full"):
    """Ahmed body, 25 deg slant, 40 m/s, stationary ground: drag (LES, wall-modeled)."""
    hh = 0.022 if level == "full" else 0.035
    body, stilts = ahmed_mesh(25.0)
    parts = [body] + stilts
    g = Grid(stretched_faces(-3, 7, 0.4, [(-0.1, 1.15, hh), (1.15, 1.9, 1.5 * hh)], 1.08),
             stretched_faces(0, 2.5, 0.4, [(0, 0.3, hh)], 1.08),
             stretched_faces(0, 2.5, 0.4, [(0, 0.1, hh / 2), (0.1, 0.4, hh)], 1.08))
    sdf_b, lab_b, _ = voxelize(g, [body])
    sdf_s, lab_s, _, vf = voxelize(g, stilts, fractions=True)
    ib = ImmersedBoundary.hybrid(g, sdf_b, lab_b, sdf_s, (lab_s + 1).astype(np.int16), [p.name for p in parts],
                                 wall_model=True, volume_fraction=vf)
    U = 40.0
    bc = Boundary(g)
    bc.set("xlo", "inflow", (U, 0, 0)); bc.set("xhi", "outflow")
    bc.set("ylo", "symmetry"); bc.set("yhi", "farfield", (U, 0, 0)); bc.set("zhi", "farfield", (U, 0, 0))
    bc.set("zlo", "wall")                 # stationary floor as in the wind tunnel
    s = Solver(g, 1.5e-5, bc, rho=1.2, ib=ib)
    s.initialize((U, 0, 0))
    tc = R.AHMED["length"] / U
    s.run(t_end=(14 if level == "full" else 9) * tc, cfl=0.8, progress=0)
    t, F, Mo, Ff = s.force_history()
    m = t > 0.45 * t[-1]
    Fx = 2 * F[m].sum(axis=1)[:, 0].mean()                 # half model
    A = R.AHMED["width"] * R.AHMED["height"]
    cd = Fx / (0.5 * 1.2 * U ** 2 * A)
    ref = R.AHMED_25_CD
    return Result("Ahmed body 25 deg: drag", "validation", "Cd", cd, f"{ref} (Ahmed et al. 1984)",
                  abs(cd / ref - 1) < 0.2, "within 20 %", {"h": hh, "cells": g.ncells})


CODE_VERIFICATION = [poisson_exact, projection_divergence, taylor_green_order, kovasznay_order, poiseuille_order,
                     tvd_boundedness, rotating_frame_exact, momentum_budget, wall_law, axle_load_algebra,
                     gci_procedure, sdf_sphere, ib_geometry]
def flat_plate_penalty(level="quick"):
    """Flat plate skin friction with the penalty method (wheels, suspension tubes)."""
    return flat_plate(level, method="penalty")


VALIDATION = [cavity_re100, taylor_couette, cylinder_re40, cylinder_re100, sphere_re100, naca0012, flat_plate,
              flat_plate_penalty, ground_effect_trend, ahmed_body]
