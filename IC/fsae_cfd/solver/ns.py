"""Incompressible Navier-Stokes solver (finite volume, collocated, fractional step).

    du/dt + div(u u) = -grad p / rho + div(nu_eff grad u) + f_frame + f_body + f_IB + f_wall + f_porous
    div u = 0

Space:  cell-centered velocity, face velocities for fluxes (Rhie-Chow coupled to the compact
        pressure gradient), TVD advection (gradient-ratio form, valid on stretched z),
        second-order central diffusion, Vreman LES eddy viscosity.
Time:   two-stage SSP Runge-Kutta (Heun); every stage is an incremental-pressure projection
        solved directly (pressure error at round-off level, no iterations).
Bodies: immersed boundary by implicit penalization of cells and faces, optional wall-stress
        model, porous zones; rotating frame (cornering) by Coriolis + centrifugal forces.

The body force is the momentum the penalization, the wall model and the porous zones remove
from the fluid; together with flux-form advection/diffusion and a telescoping pressure
gradient this is an exact discrete momentum balance (checked by ``momentum_budget``).
"""
from __future__ import annotations

import time

import numpy as np

from . import kernels as K
from .boundary import Boundary
from .grid import NG, Grid
from .ib import ImmersedBoundary, PorousZone
from .poisson import PoissonSolver


class Solver:
    def __init__(self, grid: Grid, nu: float, boundary: Boundary, *, rho: float = 1.0,
                 limiter: str = "koren", sgs: str | None = "vreman", c_vreman: float = 0.07,
                 ib: ImmersedBoundary | None = None, porous: list[PorousZone] | None = None,
                 omega: float = 0.0, rot_center=(0.0, 0.0), body_force=(0.0, 0.0, 0.0),
                 moment_ref=(0.0, 0.0, 0.0), track_budget: bool = False):
        self.g = grid
        self.nu = float(nu)
        self.rho = float(rho)
        self.bc = boundary
        if limiter not in K.LIMITERS:
            raise ValueError(f"limiter must be one of {list(K.LIMITERS)}")
        self.limiter_name = limiter
        self.lim = K.LIMITERS[limiter]
        self.sgs = sgs
        self.c_vreman = c_vreman
        self.ib = ib
        self.porous = porous or []
        self.omega = float(omega)
        self.rot_center = tuple(float(c) for c in rot_center)
        self.body_force = np.asarray(body_force, float)
        self.moment_ref = np.asarray(moment_ref, float)
        self.track_budget = track_budget

        nx, ny, nz = grid.shape
        P = grid.padded_shape
        self.u, self.v, self.w = np.zeros(P), np.zeros(P), np.zeros(P)
        self.U = np.zeros((nx + 1, ny, nz))
        self.V = np.zeros((nx, ny + 1, nz))
        self.W = np.zeros((nx, ny, nz + 1))
        self.p = np.zeros(grid.shape)
        self.nu_p = np.full(P, self.nu)
        self.nut_p = np.zeros(P)            # eddy viscosity alone (padded) for the transpose term
        self.nut = np.zeros(grid.shape)
        self.solid = ib.chi if ib is not None else np.zeros(grid.shape)
        self.fluid = 1.0 - self.solid
        self.ps = PoissonSolver(grid)
        # work arrays
        self.fx = np.zeros((nx + 1, ny, nz))
        self.fy = np.zeros((nx, ny + 1, nz))
        self.fz = np.zeros((nx, ny, nz + 1))
        self.ru, self.rv, self.rw = (np.zeros(grid.shape) for _ in range(3))
        self.gx, self.gy, self.gz = (np.zeros(grid.shape) for _ in range(3))
        self.div = np.zeros(grid.shape)
        self.vol = grid.volumes()
        # faces blocked by a body (sharp method): one-sided pressure gradient there
        self.bx = np.zeros((nx + 1, ny, nz), np.uint8)
        self.by = np.zeros((nx, ny + 1, nz), np.uint8)
        self.bz = np.zeros((nx, ny, nz + 1), np.uint8)
        # cells whose six faces all carry a prescribed velocity (fully penalized faces, wall faces):
        # nothing in them can respond to the pressure, so a net prescribed flux (a spinning tire
        # against the ground has one) would be added to p every step and grow without bound
        # (seen: Cp -180 in the contact patch, 120 N of false downforce per wheel). Their
        # divergence is taken out of the pressure equation.
        self.sealed = None
        if ib is not None and ib.face_chi is not None:
            fixed = [np.zeros((nx + 1, ny, nz), bool), np.zeros((nx, ny + 1, nz), bool),
                     np.zeros((nx, ny, nz + 1), bool)]
            for F, idx, chi in zip(fixed, ib.face_idx, ib.face_chi):
                if len(idx):
                    ii = idx[np.asarray(chi) >= 0.999]
                    F[ii[:, 0], ii[:, 1], ii[:, 2]] = True
            fixed[2][:, :, 0] = True          # ground
            sealed = (fixed[0][:-1] & fixed[0][1:] & fixed[1][:, :-1] & fixed[1][:, 1:]
                      & fixed[2][:, :, :-1] & fixed[2][:, :, 1:])
            if sealed.any():
                self.sealed = sealed
        # pressure jump across a blocked face pushes on the body: F_a = rho A (p_left - p_right)
        self.jump = []
        if ib is not None and ib.face_block is not None:
            for a, (B, idx, blk, lab) in enumerate(zip((self.bx, self.by, self.bz), ib.face_idx, ib.face_block,
                                                       ib.face_label)):
                if len(idx) and blk.any():
                    ii = idx[blk]
                    B[ii[:, 0], ii[:, 1], ii[:, 2]] = 1
                    left = ii.copy()
                    left[:, a] -= 1
                    i, j, k = ii[:, 0], ii[:, 1], ii[:, 2]
                    if a == 0:
                        area = grid.dys[j] * grid.dzs[k]
                        pos = np.stack([grid.xf[i], grid.yc[j], grid.zc[k]], 1)
                    elif a == 1:
                        area = grid.dxs[i] * grid.dzs[k]
                        pos = np.stack([grid.xc[i], grid.yf[j], grid.zc[k]], 1)
                    else:
                        area = grid.dxs[i] * grid.dys[j]
                        pos = np.stack([grid.xc[i], grid.yc[j], grid.zf[k]], 1)
                    self.jump.append({"axis": a, "L": tuple(left.T), "R": tuple(ii.T), "area": area, "pos": pos,
                                      "label": lab[blk], "acc": np.zeros(len(ii))})
        # force bookkeeping
        self.labels = (list(ib.labels) if ib is not None else []) + [z.name for z in self.porous]
        self.nlab = len(self.labels)
        # sharp forcing points and / or penalty wall-stress band (both present in hybrid mode)
        self.has_fp = ib is not None and ib.fp_idx is not None and len(ib.fp_idx) > 0
        self.has_band = ib is not None and ib.band_idx is not None and len(ib.band_idx) > 0 and ib.wall_model
        self.sharp = self.has_fp
        if ib is not None:
            self.acc_ib = np.zeros((len(ib.cell_idx), 3))
            nfp = len(ib.fp_idx) if self.has_fp else 0
            self.acc_fp = np.zeros((nfp, 3))
            self.utau = np.zeros(nfp)
            self.target = np.zeros((nfp, 3))
            nb = len(ib.band_idx) if self.has_band else 0
            self.acc_wm = np.zeros((nb, 3))
            self.utau_band = np.zeros(nb)
        self.acc_por = [np.zeros((len(z.idx), 3)) for z in self.porous]
        self.t = 0.0
        self.nstep = 0
        self.history = {"t": [], "dt": [], "F": [], "M": [], "Ff": [], "cfl": [], "div": [], "imb": []}
        self.budget = []
        self.avg = None
        self.wall_time = 0.0

    # ================================================================= set-up
    def interior(self, q):
        return q[NG:-NG, NG:-NG, NG:-NG]

    def initialize(self, value=(0.0, 0.0, 0.0)):
        """value: 3-vector or f(X, Y, Z) -> (u, v, w). The field is projected (divergence free)."""
        X, Y, Z = self.g.mesh()
        if callable(value):
            comps = value(X, Y, Z)
        else:
            comps = [np.full(self.g.shape, float(c)) for c in value]
        for q, c in zip((self.u, self.v, self.w), comps):
            self.interior(q)[...] = np.broadcast_to(c, self.g.shape)
        if self.ib is not None:
            dummy = np.zeros_like(self.acc_ib)
            if self.has_fp:
                self.bc.fill_ghosts(self.u, self.v, self.w)
                K.ib_reconstruct(self.u, self.v, self.w, self.ib.fp_base, self.ib.fp_frac, self.ib.fp_nrm,
                                 self.ib.fp_dist, self.ib.fp_yprobe, self.ib.fp_us, 1 if self.ib.wall_model else 0,
                                 self.nu, self.target, self.utau)
                K.apply_targets(self.u, self.v, self.w, self.ib.fp_idx, self.target, np.zeros_like(self.acc_fp), 0.0)
            K.ib_cells(self.u, self.v, self.w, self.ib.cell_idx, self.ib.cell_chi, self.ib.cell_us, dummy, 0.0)
        self.p[...] = 0.0
        self.bc.fill_ghosts(self.u, self.v, self.w)
        self._faces_and_project(dt=1.0, p_old=self.p)
        self.p[...] = 0.0

    # ================================================================= pieces
    def _rhs(self):
        g = self.g
        out = (self.ru, self.rv, self.rw)
        if self.track_budget:
            # face-flux arrays are kept so the boundary momentum fluxes can be summed
            for q, r in zip((self.u, self.v, self.w), out):
                K.flux_x(q, self.U, self.nu_p, g.xcp, g.xf, self.lim, self.fx)
                K.flux_y(q, self.V, self.nu_p, g.ycp, g.yf, self.lim, self.fy)
                K.flux_z(q, self.W, self.nu_p, g.zcp, g.zf, self.lim, self.fz)
                K.flux_divergence(self.fx, self.fy, self.fz, g.dxs, g.dys, g.dzs, r)
                self._bflux.append(self._boundary_flux_sum())
        else:
            K.adv_diff_rhs(self.u, self.v, self.w, self.U, self.V, self.W, self.nu_p, g.xcp, g.ycp, g.zcp,
                           g.xf, g.yf, g.zf, g.dxs, g.dys, g.dzs, self.lim, self.ru, self.rv, self.rw)
        if self.sgs is not None:
            K.sgs_transpose(self.u, self.v, self.w, self.nut_p, g.xcp, g.ycp, g.zcp, g.dxs, g.dys, g.dzs,
                            self.ru, self.rv, self.rw)
        if self.omega != 0.0:
            if self.track_budget:
                X, Y, _ = g.mesh()
                o = self.omega
                fu = (self.fluid * (2 * o * self.interior(self.v) + o * o * (X - self.rot_center[0])) * self.vol).sum()
                fv = (self.fluid * (-2 * o * self.interior(self.u) + o * o * (Y - self.rot_center[1])) * self.vol).sum()
                self._frame.append(np.array([fu, fv, 0.0]))
            K.add_frame_forces(self.ru, self.rv, self.u, self.v, self.fluid, g.xc, g.yc, self.omega,
                               self.rot_center[0], self.rot_center[1])
        for c, r in enumerate(out):
            if self.body_force[c] != 0.0:
                K.add_uniform_force(r, self.body_force[c])

    def _boundary_flux_sum(self):
        g = self.g
        ax = np.outer(g.dys, g.dzs)
        ay = np.outer(g.dxs, g.dzs)
        az = np.outer(g.dxs, g.dys)
        return ((self.fx[-1] * ax).sum() - (self.fx[0] * ax).sum() + (self.fy[:, -1] * ay).sum()
                - (self.fy[:, 0] * ay).sum() + (self.fz[:, :, -1] * az).sum() - (self.fz[:, :, 0] * az).sum())

    def _pressure_boundary_sum(self, p):
        g = self.g
        return np.array([(np.outer(g.dys, g.dzs) * (p[-1] - p[0])).sum(),
                         (np.outer(g.dxs, g.dzs) * (p[:, -1] - p[:, 0])).sum(),
                         (np.outer(g.dxs, g.dys) * (p[:, :, -1] - p[:, :, 0])).sum()])

    def _update_nut(self):
        g = self.g
        wall = self.sharp and self.ib.wall_model and len(self.ib.wl_idx) > 0
        if self.sgs == "vreman":
            K.vreman_nut(self.u, self.v, self.w, g.xcp, g.ycp, g.zcp, g.dxs, g.dys, g.dzs, self.c_vreman,
                         self.solid, self.nut)
        elif wall:
            self.nut[...] = 0.0
        if wall:
            K.wall_nut(self.nut, self.ib.wl_idx, self.ib.wl_dist, self.ib.wl_src, self.utau, self.nu, 0.41, 26.0)
        if self.sgs == "vreman" or wall:
            K.set_nu(self.nu_p, self.nu, self.nut, self.solid)
            K.base_ghosts_scalar(self.nu_p, self.nu)
            K.set_nu(self.nut_p, 0.0, self.nut, self.solid)
            K.base_ghosts_scalar(self.nut_p, 0.0)

    def _body_sources(self, dt, weight):
        """Penalty wall stress, penalization (fully solid cells take the body velocity), sharp
        reconstruction at the forcing points, porous zones - in that order."""
        if self.ib is not None:
            ib = self.ib
            if self.has_band:
                self.bc.fill_ghosts(self.u, self.v, self.w)
                K.wall_model(self.u, self.v, self.w, ib.band_idx, ib.band_nrm, ib.band_dist, ib.band_area,
                             ib.band_us, ib.band_chi, ib.band_base, ib.band_frac, ib.band_yprobe, self.nu, dt,
                             self.acc_wm, weight, self.utau_band)
            if ib.wall_model:
                K.ib_cells_slip(self.u, self.v, self.w, ib.cell_idx, ib.cell_chi, ib.cell_us, ib.cell_nrm,
                                self.acc_ib, weight)
            else:
                K.ib_cells(self.u, self.v, self.w, ib.cell_idx, ib.cell_chi, ib.cell_us, self.acc_ib, weight)
            if self.has_fp:
                self.bc.fill_ghosts(self.u, self.v, self.w)
                K.ib_reconstruct(self.u, self.v, self.w, ib.fp_base, ib.fp_frac, ib.fp_nrm, ib.fp_dist, ib.fp_yprobe,
                                 ib.fp_us, 1 if ib.wall_model else 0, self.nu, self.target, self.utau)
                K.apply_targets(self.u, self.v, self.w, ib.fp_idx, self.target, self.acc_fp, weight)
        for z, acc in zip(self.porous, self.acc_por):
            K.porous_cells(self.u, self.v, self.w, z.idx, z.nrm, z.c_n, z.c_t, dt, acc, weight)

    def _faces_and_project(self, dt, p_old):
        """Face velocities (Rhie-Chow), boundary faces, penalized faces, then exact projection.
        Returns the pressure increment phi (pressure units / rho)."""
        g = self.g
        K.cell_gradient(p_old, g.xc, g.yc, g.zc, g.dxs, g.dys, g.dzs, self.bx, self.by, self.bz, self.gx, self.gy, self.gz)
        K.face_predict(self.u, self.v, self.w, self.gx, self.gy, self.gz, p_old, dt, g.xcp, g.ycp, g.zcp,
                       g.xf, g.yf, g.zf, self.U, self.V, self.W)
        imb = self.bc.set_normal_faces(self.U, self.V, self.W, self.u, self.v, self.w)
        if self.ib is not None:
            for F, idx, chi, us in zip((self.U, self.V, self.W), self.ib.face_idx, self.ib.face_chi, self.ib.face_us):
                if len(idx):
                    K.ib_faces(F, idx, chi, us)
        K.divergence(self.U, self.V, self.W, g.dxs, g.dys, g.dzs, self.div)
        if self.sealed is not None:
            self.div[self.sealed] = 0.0
        phi = self.ps.solve(self.div / dt)
        K.project_faces(self.U, self.V, self.W, phi, dt, g.xcp, g.ycp, g.zcp)
        K.cell_gradient(phi, g.xc, g.yc, g.zc, g.dxs, g.dys, g.dzs, self.bx, self.by, self.bz, self.gx, self.gy, self.gz)
        for q, gq in zip((self.u, self.v, self.w), (self.gx, self.gy, self.gz)):
            K.axpy_interior(q, -dt, gq)
        self._last_imb = imb
        return phi

    def _accumulate_jump(self, weight):
        """Pressure difference across each blocked face (kinematic p * area), weighted by stage."""
        out = np.zeros(3)
        for jf in self.jump:
            d = (self.p[jf["L"]] - self.p[jf["R"]]) * jf["area"]
            jf["acc"] += weight * d
            out[jf["axis"]] += d.sum()
        return out

    def _stage(self, dt, weight):
        g = self.g
        self.bc.fill_ghosts(self.u, self.v, self.w)
        self._rhs()
        K.cell_gradient(self.p, g.xc, g.yc, g.zc, g.dxs, g.dys, g.dzs, self.bx, self.by, self.bz, self.gx, self.gy, self.gz)
        for q, r, gq in zip((self.u, self.v, self.w), (self.ru, self.rv, self.rw), (self.gx, self.gy, self.gz)):
            K.euler_update(q, q, 0.0, 1.0, r, dt, gq)
        self._body_sources(dt, weight)
        phi = self._faces_and_project(dt, self.p)
        self.p += phi
        jt = self._accumulate_jump(weight)
        if self.track_budget:
            self._jump_tot.append(jt)

    # ================================================================= time step
    def stable_dt(self, cfl=0.5, dt_max=np.inf):
        g = self.g
        rate = K.cfl_rate(self.U, self.V, self.W, g.dxs, g.dys, g.dzs)
        nu_max = self.nu + (self.nut.max() if self.sgs else 0.0)
        hmin2 = (1.0 / g.dxs.min() ** 2 if g.nx > 1 else 0) + (1.0 / g.dys.min() ** 2 if g.ny > 1 else 0) \
            + (1.0 / g.dzs.min() ** 2 if g.nz > 1 else 0)
        # full-stress eddy viscosity (2 nu_t S) about doubles the stiffest diffusion eigenvalue
        dt_visc = 0.45 / (2.0 * nu_max * hmin2) if nu_max > 0 else np.inf
        dt_adv = cfl / rate if rate > 0 else np.inf
        dt = min(dt_adv, dt_visc, dt_max)
        if not np.isfinite(dt):
            raise RuntimeError("no velocity and no viscosity: set dt explicitly")
        return dt

    def step(self, dt):
        t0 = time.perf_counter()
        if self.ib is not None:
            self.acc_ib[...] = 0.0
            self.acc_wm[...] = 0.0
            self.acc_fp[...] = 0.0
        for a in self.acc_por:
            a[...] = 0.0
        for jf in self.jump:
            jf["acc"][...] = 0.0
        if self.track_budget:
            self._jump_tot = []
            self._bflux = []
            self._frame = []
            m0 = self.momentum()
        self.bc.fill_ghosts(self.u, self.v, self.w)
        self._update_nut()
        un, vn, wn = self.u.copy(), self.v.copy(), self.w.copy()
        Un, Vn, Wn = self.U.copy(), self.V.copy(), self.W.copy()
        pn = self.p.copy()
        self._stage(dt, 0.5)
        p1 = self.p.copy()
        self._stage(dt, 0.5)
        for q, q0 in ((self.u, un), (self.v, vn), (self.w, wn), (self.U, Un), (self.V, Vn), (self.W, Wn)):
            q *= 0.5
            q += 0.5 * q0
        p2 = self.p
        self.p = 0.5 * (p1 + p2)
        if self.track_budget:
            self._record_budget(dt, m0, pn, p1, p2)
        self.t += dt
        self.nstep += 1
        self._record_forces(dt)
        if self.avg is not None and self.t >= self.avg["t0"]:
            self._accumulate(dt)
        self.wall_time += time.perf_counter() - t0

    def run(self, t_end=None, steps=None, cfl=0.5, dt=None, dt_max=np.inf, avg_start=None,
            progress=200, callback=None, max_wall_s=None, log=print):
        if t_end is None and steps is None:
            raise ValueError("give t_end or steps")
        if avg_start is not None and self.avg is None:
            self.start_averaging(avg_start)
        n = 0
        t_start = time.perf_counter()
        while True:
            if steps is not None and n >= steps:
                break
            if t_end is not None and self.t >= t_end - 1e-12:
                break
            h = dt if dt is not None else self.stable_dt(cfl, dt_max)
            if t_end is not None:
                h = min(h, t_end - self.t)
            self.step(h)
            n += 1
            if not np.isfinite(self.u).all():
                raise FloatingPointError(f"solution diverged at t = {self.t:.4g} (step {self.nstep})")
            if progress and log and (self.nstep % progress == 0):
                log(self.status())
            if callback is not None:
                callback(self)
            if max_wall_s is not None and time.perf_counter() - t_start > max_wall_s:
                if log:
                    log(f"stopped at the wall-time limit ({max_wall_s:.0f} s)")
                break
        return self

    def status(self):
        h = self.history
        F = np.sum(h["F"][-1], axis=0) if h["F"] and self.nlab else np.zeros(3)
        return (f"step {self.nstep:6d}  t = {self.t:.4f} s  dt = {h['dt'][-1]:.2e}  CFL = {h['cfl'][-1]:.2f}  "
                f"max|div| = {h['div'][-1]:.1e}  F = ({F[0]:8.2f}, {F[1]:8.2f}, {F[2]:8.2f}) N  "
                f"[{self.wall_time / max(self.nstep, 1):.2f} s/step]")

    # ================================================================= forces
    def _record_forces(self, dt):
        g = self.g
        F = np.zeros((self.nlab, 3))
        M = np.zeros((self.nlab, 3))
        Ff = np.zeros((self.nlab, 3))
        r0 = self.moment_ref
        if self.ib is not None:
            ib = self.ib
            f_cell = -self.rho * self.acc_ib * ib.cell_vol[:, None] / dt
            self._lab_sum(F, M, f_cell, ib.cell_label, ib.cell_pos - r0)
            if self.has_fp:
                f_p = -self.rho * self.acc_fp * ib.fp_vol[:, None] / dt
                self._lab_sum(F, M, f_p, ib.fp_label, ib.fp_pos - r0)
                # skin friction of the sharp parts: rho u_tau^2 over the wall area, along the slip
                w = np.stack([self.interior(q)[tuple(ib.fp_idx.T)] for q in (self.u, self.v, self.w)], 1) - ib.fp_us
                wt = w - np.sum(w * ib.fp_nrm, 1)[:, None] * ib.fp_nrm
                tn = wt / (np.linalg.norm(wt, axis=1, keepdims=True) + 1e-12)
                ff = self.rho * (self.utau ** 2 * ib.fp_area * ib.fp_vol)[:, None] * tn
                for c in range(3):
                    Ff[:, c] += np.bincount(ib.fp_label, ff[:, c], minlength=self.nlab)[:self.nlab]
            if self.has_band:
                f_w = -self.rho * self.acc_wm * ib.band_vol[:, None] / dt
                self._lab_sum(F, M, f_w, ib.band_label, ib.band_pos - r0)
                for c in range(3):
                    Ff[:, c] += np.bincount(ib.band_label, f_w[:, c], minlength=self.nlab)[:self.nlab]
        for jf in self.jump:
            f = np.zeros((len(jf["acc"]), 3))
            f[:, jf["axis"]] = self.rho * jf["acc"]
            self._lab_sum(F, M, f, jf["label"], jf["pos"] - r0)
        base = len(self.ib.labels) if self.ib is not None else 0
        for zi, (z, acc) in enumerate(zip(self.porous, self.acc_por)):
            f = -self.rho * acc * z.vol[:, None] / dt
            F[base + zi] += f.sum(axis=0)
            M[base + zi] += np.cross(z.pos - r0, f).sum(axis=0)
        h = self.history
        h["t"].append(self.t)
        h["dt"].append(dt)
        h["F"].append(F)
        h["M"].append(M)
        h["Ff"].append(Ff)
        h["cfl"].append(dt * K.cfl_rate(self.U, self.V, self.W, g.dxs, g.dys, g.dzs))
        K.divergence(self.U, self.V, self.W, g.dxs, g.dys, g.dzs, self.div)
        h["div"].append(float(np.abs(self.div).max()))
        h["imb"].append(float(self._last_imb))

    def _lab_sum(self, F, M, f, lab, r):
        mom = np.cross(r, f)
        for c in range(3):
            F[:, c] += np.bincount(lab, f[:, c], minlength=self.nlab)[:self.nlab]
            M[:, c] += np.bincount(lab, mom[:, c], minlength=self.nlab)[:self.nlab]

    def force_history(self):
        h = self.history
        return np.array(h["t"]), np.array(h["F"]), np.array(h["M"]), np.array(h["Ff"])

    # ================================================================= momentum budget
    def momentum(self):
        return np.array([(self.interior(q) * self.vol).sum() for q in (self.u, self.v, self.w)])

    def _record_budget(self, dt, m0, pn, p1, p2):
        m1 = self.momentum()
        bflux = np.array(self._bflux).reshape(2, 3)          # [stage][component]
        adv = -0.5 * dt * bflux.sum(axis=0)
        pres = -0.5 * dt * (self._pressure_boundary_sum(p1) + self._pressure_boundary_sum(p2))
        if self._jump_tot:
            pres = pres - 0.5 * dt * np.sum(self._jump_tot, axis=0)
        ib = np.zeros(3)
        if self.ib is not None:
            ib = (self.acc_ib * self.ib.cell_vol[:, None]).sum(axis=0)
            if self.has_fp:
                ib = ib + (self.acc_fp * self.ib.fp_vol[:, None]).sum(axis=0)
            if self.has_band:
                ib = ib + (self.acc_wm * self.ib.band_vol[:, None]).sum(axis=0)
        por = sum(((a * z.vol[:, None]).sum(axis=0) for z, a in zip(self.porous, self.acc_por)), np.zeros(3))
        body = dt * self.body_force * self.vol.sum()
        frame = 0.5 * dt * np.sum(self._frame, axis=0) if self._frame else np.zeros(3)
        self.budget.append({"dM": m1 - m0, "advection_diffusion": adv, "pressure": pres, "body": ib + por,
                            "volume_force": body, "frame": frame})

    # ================================================================= averaging
    def start_averaging(self, t0):
        z = lambda: np.zeros(self.g.shape)
        self.avg = {"t0": float(t0), "T": 0.0, "u": z(), "v": z(), "w": z(), "p": z(),
                    "uu": z(), "vv": z(), "ww": z(), "nut": z()}

    def _accumulate(self, dt):
        a = self.avg
        a["T"] += dt
        for name, q in (("u", self.u), ("v", self.v), ("w", self.w)):
            qi = self.interior(q)
            a[name] += dt * qi
            a[name + name] += dt * qi * qi
        a["p"] += dt * self.p
        a["nut"] += dt * self.nut

    def mean_fields(self):
        if self.avg is None or self.avg["T"] == 0:
            return {"u": self.interior(self.u).copy(), "v": self.interior(self.v).copy(),
                    "w": self.interior(self.w).copy(), "p": self.p.copy(), "T": 0.0,
                    "k": np.zeros(self.g.shape), "nut": self.nut.copy()}
        a = self.avg
        T = a["T"]
        out = {k: a[k] / T for k in ("u", "v", "w", "p", "nut")}
        k = 0.5 * sum(np.maximum(a[c + c] / T - out[c] ** 2, 0.0) for c in ("u", "v", "w"))
        out["k"] = k
        out["T"] = T
        return out
