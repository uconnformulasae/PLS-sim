"""Full-car case: geometry + motion + atmosphere -> grid, immersed boundary, boundary
conditions, solver -> run -> CarResult.

    case = CarCase("configs/ct17_cfd.yaml", VehicleMotion(speed=15.0), resolution="coarse")
    res = case.run()                 # LES, time-averaged loads with confidence intervals
    res.summary_table(); res.group_table(); res.save("results/cfd/straight_15ms")
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .forces import LoadSet
from .geometry.car import CarGeometry, build_car
from .geometry.sdf import mesh_sdf, voxelize
from .motion import Atmosphere, VehicleMotion
from .solver.boundary import Boundary
from .solver.grid import Grid, stretched_faces
from .solver.ib import ImmersedBoundary, PorousZone
from .solver.ns import Solver

# grid spacing around the car (h) and in the refinement bands
RESOLUTIONS = {
    "quick": {"h": 0.060},      # ~0.3 M cells: minutes, for trends and set-up checks
    "coarse": {"h": 0.045},     # ~0.7 M cells
    "medium": {"h": 0.032},     # ~2 M cells
    "fine": {"h": 0.024},       # ~4.5 M cells (8 GB RAM is enough; hours)
}


PENALTY_GROUPS = ("wheels", "suspension")


@dataclass
class DomainSpec:
    upstream: float = 6.0       # m ahead of the car's front
    downstream: float = 12.0    # m behind the car's tail
    half_width: float = 5.0     # m to each side of the centerline
    height: float = 5.0         # m
    wake_length: float = 2.0    # m of wake behind the tail kept at 1.5 h
    ratio: float = 1.10         # cell growth rate away from the refined region
    d_max: float = 0.5          # largest cell [m]

    def blockage(self, frontal_area):
        return frontal_area / (2 * self.half_width * self.height)


def car_grid(lo, hi, h, dom: DomainSpec, symmetric=False, ground_band=0.40, wing_band=(0.62, 1.12)) -> Grid:
    """Stretched grid: spacing h over the car's bounding box, h/3 vertically in the ground
    band (floor, front wing, wheel contact; up to ``ground_band``), h/2 in the rear-wing band
    (``wing_band`` z range), 1.5 h in the near wake."""
    pad = 1.5 * h
    x0, x1 = lo[0] - pad - 0.15, hi[0] + pad
    xf = stretched_faces(lo[0] - dom.upstream, hi[0] + dom.downstream, dom.d_max,
                         bands=[(x0, x1, h), (x1, x1 + dom.wake_length, 1.5 * h)], ratio=dom.ratio)
    yb = max(abs(lo[1]), abs(hi[1])) + pad
    if symmetric:
        yf = stretched_faces(0.0, dom.half_width, dom.d_max, bands=[(0.0, yb, h)], ratio=dom.ratio)
    else:
        yf = stretched_faces(-dom.half_width, dom.half_width, dom.d_max, bands=[(-yb, yb, h)], ratio=dom.ratio)
    zf = stretched_faces(0.0, dom.height, dom.d_max,
                         bands=[(0.0, ground_band, h / 3.0), (ground_band, hi[2] + pad, h), (wing_band[0], wing_band[1], h / 2.0)],
                         ratio=dom.ratio)
    return Grid(xf, yf, zf)


@dataclass
class CaseLog:
    lines: list = field(default_factory=list)

    def __call__(self, msg):
        self.lines.append(msg)
        print(msg, flush=True)


class CarCase:
    def __init__(self, config, motion: VehicleMotion, atmosphere: Atmosphere | None = None,
                 resolution: str = "coarse", h: float | None = None, domain: DomainSpec | None = None,
                 ib_method: str = "hybrid", wall_model: bool = True, limiter: str = "koren",
                 rotating_wheels: bool = True, radiator: bool = True, symmetric: bool | None = None,
                 include=None, exclude=(), log=None):
        self.config = config
        self.motion = motion
        self.atm = atmosphere or Atmosphere.michigan()
        self.h = float(h if h is not None else RESOLUTIONS[resolution]["h"])
        self.resolution = resolution if h is None else f"h={self.h:.3f}"
        self.dom = domain or DomainSpec()
        self.ib_method = ib_method
        self.wall_model = wall_model
        self.limiter = limiter
        self.rotating_wheels = rotating_wheels
        self.radiator = radiator
        self.include, self.exclude = include, exclude
        sym_ok = (motion.yaw_rate == 0 and motion.sideslip_deg == 0 and motion.roll_deg == 0
                  and (motion.wind_speed == 0 or motion.wind_from_deg % 180 == 0))
        if symmetric and not sym_ok:
            raise ValueError("symmetry plane only for straight, unyawed, unrolled running")
        self.symmetric = bool(symmetric) if symmetric is not None else False
        self.log = log or CaseLog()
        self.timings = {}
        self._built = False

    # ------------------------------------------------------------------ build
    def build(self):
        t0 = time.perf_counter()
        m = self.motion
        self.geom: CarGeometry = build_car(self.config, m.attitude(), include=self.include, exclude=self.exclude)
        cfg = self.geom.config
        ref = self.geom.reference
        # keep the motion consistent with the car's reference data
        m.cg = tuple(ref["cg"])
        m.wheelbase = ref["wheelbase"]
        m.track_front = ref["track_front"]
        lo, hi = self.geom.bounds()
        # refinement bands follow the wings actually on the car (CAD or parametric, at this attitude)
        bands = {}
        zr = [q.mesh.bounds() for q in self.geom.parts if q.group == "rear_wing" and q.name.startswith("rear_wing_el")]
        if zr:
            bands["wing_band"] = (min(0.62, min(b[0][2] for b in zr) - 0.03), max(1.12, max(b[1][2] for b in zr) + 0.03))
        zf = [q.mesh.bounds()[1][2] for q in self.geom.parts if q.group == "front_wing"]
        if zf:
            bands["ground_band"] = float(np.clip(max(zf) + 0.01, 0.40, 0.50))
        self.grid = car_grid(lo, hi, self.h, self.dom, self.symmetric, **bands)
        self.log(self.grid.summary())
        self.log(f"blockage {100 * self.dom.blockage(self.geom.frontal_area()) * (0.5 if self.symmetric else 1):.1f} %"
                 f" of the box cross-section")
        parts = self.geom.parts
        if self.symmetric:
            # parts entirely on the left (y < 0) are outside the half domain
            parts = [p for p in parts if p.mesh.bounds()[1][1] > 0]
        self.parts = parts
        t1 = time.perf_counter()
        sdf, lab, vinfo, vfrac = voxelize(self.grid, [p.mesh for p in parts], log=self.log, fractions=True)
        self.voxel_info = vinfo
        self.timings["voxelize_s"] = time.perf_counter() - t1
        names = [p.name for p in parts]
        groups = [p.group for p in parts]
        # wheel spin
        spins = {}
        for i, p in enumerate(parts):
            wd = self.geom.wheels.get(p.name)
            if wd is not None and self.rotating_wheels and wd["rotating"]:
                spins[i] = (wd["center"], m.wheel_spin(wd["center"], wd["axis"], wd["radius"]))
        self.wheel_spins = {names[i]: s[1] for i, s in spins.items()}

        def velocity_fn(P, L):
            v = np.zeros((len(P), 3))
            for i, (c, om) in spins.items():
                sel = L == i
                if sel.any():
                    v[sel] = np.cross(om, P[sel] - c)
            return v
        if self.ib_method == "hybrid":
            # sharp interface for lifting surfaces and the body; penalty for the parts that touch the
            # ground (wheels) and sub-cell tubes (suspension)
            pen = np.array([p.group in PENALTY_GROUPS for p in parts])
            idx_s, idx_p = np.nonzero(~pen)[0], np.nonzero(pen)[0]
            sdf_s, lab_s, _ = voxelize(self.grid, [parts[i].mesh for i in idx_s])
            sdf_p, lab_p, _, vf_p = voxelize(self.grid, [parts[i].mesh for i in idx_p], fractions=True)
            self.ib = ImmersedBoundary.hybrid(self.grid, sdf_s, idx_s[lab_s].astype(np.int16), sdf_p,
                                              idx_p[lab_p].astype(np.int16), names, velocity_fn,
                                              wall_model=self.wall_model, volume_fraction=vf_p)
        else:
            self.ib = ImmersedBoundary.from_sdf(self.grid, sdf, lab, names, velocity_fn,
                                                wall_model=self.wall_model, method=self.ib_method,
                                                volume_fraction=vfrac if self.ib_method == "penalty" else None)
        self.sdf = sdf
        self.groups = groups
        # porous radiator
        self.porous = []
        if self.radiator:
            for z in self.geom.porous:
                d, sl, _ = mesh_sdf(self.grid, z["mesh"], 4 * self.h)
                mask = np.zeros(self.grid.shape, bool)
                mask[sl] = d < 0
                mask &= sdf > 0
                if mask.any():
                    self.porous.append(PorousZone.from_mask(self.grid, mask, z["normal"], z["k_loss"],
                                                            z["thickness"], name=z["name"]))
        # boundary conditions
        bc = Boundary(self.grid)
        fs = lambda X, Y, Z: tuple(np.moveaxis(m.freestream(np.stack([X, Y, Z], -1)), -1, 0))
        gv = lambda X, Y, Z: tuple(np.moveaxis(m.ground_velocity(np.stack([X, Y, Z], -1)), -1, 0))
        for s in ("xlo", "xhi", "ylo", "yhi", "zhi"):
            bc.set(s, "farfield", fs)
        if self.symmetric:
            bc.set("ylo", "symmetry")
        bc.set("zlo", "wall", gv)
        self.bc = bc
        rc = m.rotation_center()
        self.solver = Solver(self.grid, self.atm.kinematic_viscosity, bc, rho=self.atm.density,
                             limiter=self.limiter, sgs="vreman", ib=self.ib, porous=self.porous,
                             omega=m.yaw_rate, rot_center=(rc[0], rc[1]) if rc is not None else (0.0, 0.0),
                             moment_ref=(0.0, 0.0, 0.0))
        self.solver.initialize(fs)
        self.timings["build_s"] = time.perf_counter() - t0
        self.log(f"immersed boundary ({self.ib_method}): {self.ib.info}")
        self.log(f"built in {self.timings['build_s']:.1f} s; {m.describe()}")
        self._built = True
        return self

    # ------------------------------------------------------------------ run
    @property
    def car_length(self):
        lo, hi = self.geom.bounds()
        return float(hi[0] - lo[0])

    def run(self, car_lengths: float = 10.0, average_from: float = 4.0, cfl: float = 0.8,
            progress: int = 200, max_wall_s: float | None = None) -> "CarResult":
        """Run for ``car_lengths`` flow passes over the car (t* = t V / L_car), averaging the
        loads and fields from t* = ``average_from``."""
        if not self._built:
            self.build()
        V = self.motion.airspeed()
        t_char = self.car_length / V
        s = self.solver
        s.start_averaging(average_from * t_char)
        t0 = time.perf_counter()
        s.run(t_end=car_lengths * t_char, cfl=cfl, progress=progress, log=self.log, max_wall_s=max_wall_s)
        self.timings["run_s"] = time.perf_counter() - t0
        self.timings["steps"] = s.nstep
        self.log(f"ran {s.nstep} steps in {self.timings['run_s']:.0f} s "
                 f"({self.timings['run_s'] / max(s.nstep, 1):.2f} s/step)")
        return CarResult.from_case(self, average_from * t_char, t_char)


class CarResult:
    """Everything a run produced: loads (with confidence intervals), mean fields, set-up."""

    def __init__(self, loads: LoadSet, fields: dict, grid: Grid, meta: dict, geom: CarGeometry | None = None,
                 sdf=None):
        self.loads = loads
        self.fields = fields
        self.grid = grid
        self.meta = meta
        self.geom = geom
        self.sdf = sdf

    @classmethod
    def from_case(cls, case: CarCase, t_avg, t_char):
        s = case.solver
        t, F, M, Ff = s.force_history()
        groups = case.groups + ["cooling"] * len(case.porous)
        if case.symmetric:
            # mirror: double x/z forces, y moments; side force, roll and yaw moment vanish
            F = F * np.array([2.0, 0.0, 2.0])
            M = M * np.array([0.0, 2.0, 0.0])
            Ff = Ff * np.array([2.0, 0.0, 2.0])
        loads = LoadSet(t, np.array(s.history["dt"]), F, M, Ff, s.labels, groups, case.atm.density,
                        case.motion.airspeed(), case.geom.reference["area"], case.geom.reference["wheelbase"], t_avg)
        mf = s.mean_fields()
        fields = {k: mf[k] for k in ("u", "v", "w", "p", "k", "nut")}
        fields["p"] = fields["p"] * case.atm.density        # kinematic -> Pa
        fields["chi"] = case.ib.chi
        meta = {"resolution": case.resolution, "h": case.h, "ib_method": case.ib_method,
                "wall_model": case.wall_model, "limiter": case.limiter, "symmetric": case.symmetric,
                "motion": {k: v for k, v in asdict(case.motion).items()},
                "atmosphere": asdict(case.atm), "rho": case.atm.density, "nu": case.atm.kinematic_viscosity,
                "airspeed": case.motion.airspeed(), "t_char": t_char, "t_avg_start": t_avg,
                "t_end": s.t, "averaged_time": mf["T"], "cells": case.grid.ncells, "timings": case.timings,
                "ib_info": case.ib.info, "voxel_info": case.voxel_info,
                "frontal_area_geometry": case.geom.frontal_area(), "reference": {
                    k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in case.geom.reference.items()},
                "wheel_spin": {k: v.tolist() for k, v in case.wheel_spins.items()},
                "max_div": float(max(s.history["div"])) if s.history["div"] else None,
                "log": list(getattr(case.log, "lines", []))}
        return cls(loads, fields, case.grid, meta, case.geom, case.sdf)

    # ------------------------------------------------------------------ tables
    def summary(self):
        return self.loads.summary()

    def summary_table(self):
        return self.loads.summary_table()

    def group_table(self):
        return self.loads.group_table()

    def part_table(self):
        return self.loads.part_table()

    def coefficients(self):
        s = self.summary()
        return {k: s[k][0] for k in ("CdA_m2", "ClA_m2", "CD", "CL", "front_balance", "L_over_D")}

    # ------------------------------------------------------------------ io
    def save(self, folder):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        l = self.loads
        np.savez_compressed(folder / "loads.npz", t=l.t, dt=l.dt, F=l.F, M=l.M, Ff=l.Ff)
        np.savez_compressed(folder / "fields.npz", xf=self.grid.xf, yf=self.grid.yf, zf=self.grid.zf,
                            sdf=self.sdf if self.sdf is not None else np.zeros(0),
                            **{k: v.astype(np.float32) for k, v in self.fields.items()})
        meta = dict(self.meta)
        meta["labels"] = l.labels
        meta["groups"] = l.groups
        meta["loads_scalars"] = {"rho": l.rho, "speed": l.speed, "area": l.area, "wheelbase": l.wheelbase,
                                 "t_avg_start": l.t_avg_start}
        (folder / "meta.json").write_text(json.dumps(meta, indent=1, default=_json_default))
        self.summary_table().to_csv(folder / "summary.csv", index=False)
        self.group_table().to_csv(folder / "groups.csv", index=False)
        self.part_table().to_csv(folder / "parts.csv", index=False)
        return folder

    @classmethod
    def load(cls, folder):
        folder = Path(folder)
        meta = json.loads((folder / "meta.json").read_text())
        L = np.load(folder / "loads.npz")
        sc = meta["loads_scalars"]
        loads = LoadSet(L["t"], L["dt"], L["F"], L["M"], L["Ff"], meta["labels"], meta["groups"], sc["rho"],
                        sc["speed"], sc["area"], sc["wheelbase"], sc["t_avg_start"])
        Fz = np.load(folder / "fields.npz")
        grid = Grid(Fz["xf"], Fz["yf"], Fz["zf"])
        fields = {k: Fz[k].astype(float) for k in Fz.files if k not in ("xf", "yf", "zf", "sdf")}
        sdf = Fz["sdf"] if Fz["sdf"].size else None
        return cls(loads, fields, grid, meta, None, sdf)


def _json_default(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return str(o)
