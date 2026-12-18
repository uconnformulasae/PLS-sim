"""Immersed boundary built from a signed distance field d (negative inside the body).

Two methods, both driven by the same distance field:

``penalty`` (default; robust)
    solid fraction chi = clip(1/2 - d / h_n, 0, 1) and implicit penalization u <- u + chi (u_s - u)
    of cells and faces, with an explicit wall-stress sink (Spalding's law) in the first fluid
    layer when ``wall_model=True``. Faces crossing a sheet thinner than a cell (endplates,
    flaps) are blocked and get a one-sided pressure gradient, so a thin wing can carry a
    pressure jump without leaking.

``sharp`` (experimental; second order on simple shapes)
    * solid cells (d <= 0) are set to the body velocity;
    * forcing points = fluid cells next to the body (d <= h_n, or a solid 6-neighbor). Their
      velocity is reconstructed from a probe one normal spacing further out: normal component
      linear in wall distance, tangential component linear (laminar) or from Spalding's law of
      the wall (``wall_model=True``, for high-Reynolds flow on coarse grids);
    * with the wall model, a mixing-length eddy viscosity kappa u_tau y (van Driest damped) in
      the near-wall layer carries the wall stress into the forcing layer;
    * faces touching a solid cell, or crossing a sheet thinner than a cell, carry the body's
      normal velocity.

    On complex assemblies (tire contact wedges) the reconstruction and the projection can
    disagree and leave spurious fast cells one layer off the wall, so it is not the default.

h_n = |n_x| dx + |n_y| dy + |n_z| dz is the grid spacing along the surface normal.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.spatial import cKDTree

from .grid import NG, Grid


def _grad(sdf, grid):
    out = []
    for a, c in enumerate((grid.xc, grid.yc, grid.zc)):
        out.append(np.gradient(sdf, c, axis=a) if sdf.shape[a] > 1 else np.zeros_like(sdf))
    return out


def _trilinear_setup(grid: Grid, pts):
    """Padded-array base indices and fractions for trilinear interpolation at points."""
    base = np.empty((len(pts), 3), np.int64)
    frac = np.empty((len(pts), 3))
    for a, cp in enumerate((grid.xcp, grid.ycp, grid.zcp)):
        i = np.clip(np.searchsorted(cp, pts[:, a]) - 1, 0, len(cp) - 2)
        base[:, a] = i
        frac[:, a] = np.clip((pts[:, a] - cp[i]) / (cp[i + 1] - cp[i]), 0.0, 1.0)
    return base, frac


def _interp_cell_field(grid: Grid, q, pts):
    qp = np.pad(q, NG, mode="edge")
    base, frac = _trilinear_setup(grid, pts)
    i, j, k = base[:, 0], base[:, 1], base[:, 2]
    tx, ty, tz = frac[:, 0], frac[:, 1], frac[:, 2]
    c00 = qp[i, j, k] * (1 - tx) + qp[i + 1, j, k] * tx
    c10 = qp[i, j + 1, k] * (1 - tx) + qp[i + 1, j + 1, k] * tx
    c01 = qp[i, j, k + 1] * (1 - tx) + qp[i + 1, j, k + 1] * tx
    c11 = qp[i, j + 1, k + 1] * (1 - tx) + qp[i + 1, j + 1, k + 1] * tx
    return (c00 * (1 - ty) + c10 * ty) * (1 - tz) + (c01 * (1 - ty) + c11 * ty) * tz


@dataclass
class ImmersedBoundary:
    grid: Grid
    method: str
    chi: np.ndarray                  # solid fraction (sharp: 0/1)
    labels: list
    # cells forced directly to the body velocity (penalty: chi-weighted)
    cell_idx: np.ndarray
    cell_chi: np.ndarray
    cell_us: np.ndarray
    cell_label: np.ndarray
    cell_pos: np.ndarray
    cell_vol: np.ndarray
    # faces
    face_idx: list
    face_chi: list
    face_us: list
    wall_model: bool = True
    face_block: list = None          # faces with a one-sided pressure gradient (walls / thin sheets)
    face_label: list = None
    cell_nrm: np.ndarray = None
    # penalty: wall-stress band
    band_idx: np.ndarray = None
    band_nrm: np.ndarray = None
    band_dist: np.ndarray = None
    band_area: np.ndarray = None
    band_us: np.ndarray = None
    band_chi: np.ndarray = None
    band_label: np.ndarray = None
    band_pos: np.ndarray = None
    band_vol: np.ndarray = None
    band_base: np.ndarray = None
    band_frac: np.ndarray = None
    band_yprobe: np.ndarray = None
    # sharp: forcing points
    fp_idx: np.ndarray = None
    fp_base: np.ndarray = None
    fp_frac: np.ndarray = None
    fp_nrm: np.ndarray = None
    fp_dist: np.ndarray = None
    fp_yprobe: np.ndarray = None
    fp_us: np.ndarray = None
    fp_label: np.ndarray = None
    fp_pos: np.ndarray = None
    fp_vol: np.ndarray = None
    fp_area: np.ndarray = None
    # sharp: near-wall eddy-viscosity layer
    wl_idx: np.ndarray = None
    wl_dist: np.ndarray = None
    wl_src: np.ndarray = None
    info: dict = field(default_factory=dict)

    # ------------------------------------------------------------------ builder
    @classmethod
    def from_sdf(cls, grid: Grid, sdf: np.ndarray, label_field: np.ndarray | None = None,
                 label_names=("body",), velocity_fn=None, wall_model: bool = True,
                 method: str = "penalty", probe_factor: float = 1.0, wall_layer: float = 2.5,
                 volume_fraction: np.ndarray | None = None):
        if sdf.shape != grid.shape:
            raise ValueError("sdf must be given on the interior cells")
        if method not in ("sharp", "penalty"):
            raise ValueError("method must be 'sharp' or 'penalty'")
        if label_field is None:
            label_field = np.zeros(grid.shape, np.int16)
        gx, gy, gz = _grad(sdf, grid)
        gn = np.sqrt(gx * gx + gy * gy + gz * gz) + 1e-30
        nrm = (gx / gn, gy / gn, gz / gn)
        del gx, gy, gz, gn
        hn = (np.abs(nrm[0]) * grid.dxs[:, None, None] + np.abs(nrm[1]) * grid.dys[None, :, None]
              + np.abs(nrm[2]) * grid.dzs[None, None, :])
        # far from the body the clipped distance is flat (no normal): avoid dividing by zero
        hn = np.maximum(hn, 1e-3 * min(grid.dxs.min(), grid.dys.min(), grid.dzs.min()))
        vol = grid.volumes()

        def positions(ii):
            return np.stack([grid.xc[ii[:, 0]], grid.yc[ii[:, 1]], grid.zc[ii[:, 2]]], axis=1)

        def velocities(pos, lab):
            if velocity_fn is None or len(pos) == 0:
                return np.zeros((len(pos), 3))
            return np.asarray(velocity_fn(pos, lab), float).reshape(len(pos), 3)

        def take(a, ii):
            return a[ii[:, 0], ii[:, 1], ii[:, 2]]

        if method == "penalty":
            if volume_fraction is not None:
                # exact solid fraction from the mesh: sheets and edges thinner than a cell keep
                # their true (small) blockage instead of being smeared to a full cell
                chi = np.where(volume_fraction > 1e-3, volume_fraction, 0.0)
                chi = np.where(volume_fraction > 0.999, 1.0, chi)
            else:
                chi = np.clip(0.5 - sdf / hn, 0.0, 1.0)
        else:
            chi = (sdf <= 0).astype(float)
        ci = np.argwhere(chi > 0).astype(np.int32)
        cchi = take(chi, ci)
        clab = take(label_field, ci).astype(np.int64)
        cpos = positions(ci)
        cus = velocities(cpos, clab)
        cvol = take(vol, ci)

        # ---- faces
        fidx, fchi, fus, fblock, flabel = [], [], [], [], []
        lookup = -np.ones(grid.shape, np.int64)
        lookup[ci[:, 0], ci[:, 1], ci[:, 2]] = np.arange(len(ci))
        centers = (grid.xc, grid.yc, grid.zc)
        for a in range(3):
            n = grid.shape[a]
            empty = (np.zeros((0, 3), np.int32), np.zeros(0), np.zeros(0), np.zeros(0, bool), np.zeros(0, np.int64))
            if n < 2:
                for lst, e in zip((fidx, fchi, fus, fblock, flabel), empty):
                    lst.append(e)
                continue
            sl_l = [slice(None)] * 3
            sl_r = [slice(None)] * 3
            sl_l[a] = slice(0, n - 1)
            sl_r[a] = slice(1, n)
            dl, dr = sdf[tuple(sl_l)], sdf[tuple(sl_r)]
            gap = np.diff(centers[a]).reshape([-1 if b == a else 1 for b in range(3)])
            # a sheet thinner than a cell between two fluid cells: block the face. The sheet must lie
            # between them: each cell's distance gradient points away from the other cell (cells
            # alongside a sheet, on the same side, are close to it too but must stay open).
            nl, nr = nrm[a][tuple(sl_l)], nrm[a][tuple(sl_r)]
            thin = (dl > 0) & (dr > 0) & (dl + dr < 0.999 * gap) & (nl < -0.25) & (nr > 0.25)
            if method == "penalty":
                cf = 0.5 * (chi[tuple(sl_l)] + chi[tuple(sl_r)])
                if wall_model:
                    # wall-modeled: partly solid faces only block the wall-normal part of the flow
                    na = 0.5 * (nrm[a][tuple(sl_l)] + nrm[a][tuple(sl_r)])
                    cf = np.where(cf < 1.0, cf * np.minimum(na * na * 1.0, 1.0), cf)
                cf = np.maximum(cf, thin.astype(float))
            else:
                blocked = (dl <= 0) | (dr <= 0) | thin
                cf = blocked.astype(float)
            fi = np.argwhere(cf > 0).astype(np.int32)
            if len(fi) == 0:
                for lst, e in zip((fidx, fchi, fus, fblock, flabel), empty):
                    lst.append(e)
                continue
            ri = fi.copy()
            ri[:, a] += 1
            chl, chr_ = take(chi, fi), take(chi, ri)
            ml, mr = take(lookup, fi), take(lookup, ri)
            ul = np.zeros(len(fi))
            ur = np.zeros(len(fi))
            ul[ml >= 0] = cus[ml[ml >= 0], a]
            ur[mr >= 0] = cus[mr[mr >= 0], a]
            wsum = chl + chr_
            usf = np.where(wsum > 0, (chl * ul + chr_ * ur) / np.maximum(wsum, 1e-30), 0.0)
            if method == "sharp":
                # thin sheet between two fluid cells: use the body velocity at the face
                thin = wsum == 0
                if thin.any():
                    fpos = 0.5 * (positions(fi[thin]) + positions(ri[thin]))
                    usf[thin] = velocities(fpos, take(label_field, fi[thin]).astype(np.int64))[:, a]
            face = fi.copy()
            face[:, a] += 1
            fidx.append(np.ascontiguousarray(face))
            fchi.append(take(cf, fi) if method == "penalty" else np.ones(len(fi)))
            fus.append(usf)
            fblock.append(take(thin, fi) if method == "penalty" else np.ones(len(fi), bool))
            flabel.append(take(label_field, fi).astype(np.int64))

        ib = cls(grid, method, chi, list(label_names), ci, cchi, cus, clab, cpos, cvol, fidx, fchi, fus,
                 wall_model=wall_model)
        ib.cell_nrm = np.ascontiguousarray(np.stack([take(nrm[0], ci), take(nrm[1], ci), take(nrm[2], ci)], 1))
        ib.face_block = fblock
        ib.face_label = flabel
        n_ = lambda ii: np.stack([take(nrm[0], ii), take(nrm[1], ii), take(nrm[2], ii)], axis=1) if len(ii) else np.zeros((0, 3))

        if method == "penalty":
            bi = np.argwhere((sdf > 0) & (sdf <= hn)).astype(np.int32) if wall_model else np.zeros((0, 3), np.int32)
            bn = n_(bi)
            bd = take(sdf, bi)
            bpos = positions(bi)
            ib.band_idx, ib.band_nrm, ib.band_dist = bi, np.ascontiguousarray(bn), bd
            ib.band_area = 1.0 / take(hn, bi)
            ib.band_us = np.ascontiguousarray(velocities(bpos - bn * bd[:, None], take(label_field, bi).astype(np.int64)))
            ib.band_chi = take(chi, bi)
            ib.band_label = take(label_field, bi).astype(np.int64)
            ib.band_pos = bpos
            ib.band_vol = take(vol, bi)
            # velocity probe one normal spacing further out (outside the damped layer)
            bh = take(hn, bi)
            yprobe = bd + bh
            for _ in range(4):
                pts = bpos + bn * bh[:, None] if len(bi) else np.zeros((0, 3))
                dp = _interp_cell_field(grid, sdf, pts) if len(bi) else np.zeros(0)
                bad = dp < 0.6 * yprobe
                if not bad.any():
                    break
                bh = np.where(bad, 0.7 * bh, bh)
                yprobe = bd + bh
            pts = np.clip(bpos + bn * bh[:, None], grid.lo + 1e-9, grid.hi - 1e-9) if len(bi) else np.zeros((0, 3))
            ib.band_base, ib.band_frac = _trilinear_setup(grid, pts)
            ib.band_yprobe = yprobe
            area = float((ib.band_area * ib.band_vol).sum())
            nforce = len(bi)
        else:
            solid = sdf <= 0
            nb = np.zeros(grid.shape, bool)
            for a in range(3):
                if grid.shape[a] < 2:
                    continue
                s1 = [slice(None)] * 3
                s2 = [slice(None)] * 3
                s1[a] = slice(1, None)
                s2[a] = slice(0, -1)
                nb[tuple(s1)] |= solid[tuple(s2)]
                nb[tuple(s2)] |= solid[tuple(s1)]
            # Euclidean grid spacing along the normal (h for any direction on a uniform grid)
            hn2 = np.sqrt((nrm[0] * grid.dxs[:, None, None]) ** 2 + (nrm[1] * grid.dys[None, :, None]) ** 2
                          + (nrm[2] * grid.dzs[None, None, :]) ** 2)
            hn2 = np.maximum(hn2, 1e-3 * min(grid.dxs.min(), grid.dys.min(), grid.dzs.min()))
            # forcing points: fluid cells next to a solid cell, plus cells within half a spacing of a
            # sheet thinner than a cell (no solid cell center on either side)
            fmask = (~solid) & (nb | (sdf <= 0.5 * hn2))
            fi = np.argwhere(fmask).astype(np.int32)
            fn = n_(fi)
            fd = np.maximum(take(sdf, fi), 1e-6 * min(grid.dx, grid.dy, grid.dzs.min()))
            fh = take(hn2, fi)
            fpos = positions(fi)
            # probe: one normal spacing further out; shortened if it lands near another surface
            yprobe = fd + probe_factor * fh
            for _ in range(4):
                pts = fpos + fn * (yprobe - fd)[:, None]
                dp = _interp_cell_field(grid, sdf, pts)
                bad = dp < 0.6 * yprobe
                if not bad.any():
                    break
                yprobe = np.where(bad, fd + 0.7 * (yprobe - fd), yprobe)
            pts = fpos + fn * (yprobe - fd)[:, None]
            # keep probes inside the box
            lo, hi = grid.lo, grid.hi
            pts = np.clip(pts, lo + 1e-9, hi - 1e-9)
            base, frac = _trilinear_setup(grid, pts)
            flab = take(label_field, fi).astype(np.int64)
            wallpts = fpos - fn * fd[:, None]
            ib.fp_idx = fi
            ib.fp_base, ib.fp_frac = base, frac
            ib.fp_nrm = np.ascontiguousarray(fn)
            ib.fp_dist = fd
            ib.fp_yprobe = yprobe
            ib.fp_us = np.ascontiguousarray(velocities(wallpts, flab))
            ib.fp_label = flab
            ib.fp_pos = fpos
            ib.fp_vol = take(vol, fi)
            # surface area per forcing point: the first-layer band (0 < d <= h_n) tiles the surface with
            # V / h_n per cell; each band cell gives its share to the nearest forcing point
            bmask = (sdf > 0) & (sdf <= hn)
            bi_ = np.argwhere(bmask)
            fp_area = np.zeros(len(fi))
            if len(fi) and len(bi_):
                _, near = cKDTree(fpos).query(positions(bi_))
                fp_area = np.bincount(near, take(vol, bi_) / take(hn, bi_), minlength=len(fi))
            ib.fp_area = fp_area / np.maximum(take(vol, fi), 1e-30)        # area per unit volume
            area = float(fp_area.sum())
            nforce = len(fi)
            # near-wall eddy-viscosity layer, each cell tied to its nearest forcing point
            if wall_model and len(fi):
                hmax = wall_layer * fh.max()
                wl = np.argwhere((sdf > 0) & (sdf <= np.minimum(wall_layer * hn, hmax))).astype(np.int32)
                tree = cKDTree(fpos)
                _, src = tree.query(positions(wl))
                # keep only cells within wall_layer normal spacings of the wall point they are tied to
                keep = take(sdf, wl) <= wall_layer * fh[src]
                wl, src = wl[keep], src[keep]
                ib.wl_idx, ib.wl_dist, ib.wl_src = wl, take(sdf, wl), src.astype(np.int64)
            else:
                ib.wl_idx = np.zeros((0, 3), np.int32)
                ib.wl_dist = np.zeros(0)
                ib.wl_src = np.zeros(0, np.int64)
        ib.info = {"method": method, "solid_cells": int((chi > 0.5).sum()), "forced_cells": len(ci),
                   "forcing_points": nforce, "volume_m3": float((chi * vol).sum()), "area_m2": area,
                   "blocked_faces": int(sum(len(f) for f in fidx))}
        return ib

    # ------------------------------------------------------------------ hybrid
    @classmethod
    def hybrid(cls, grid: Grid, sdf_sharp, lab_sharp, sdf_pen, lab_pen, label_names, velocity_fn=None,
               wall_model=True, volume_fraction=None):
        """Sharp interface for the parts in sdf_sharp (lifting surfaces, body), penalization with
        exact volume fractions for the parts in sdf_pen (wheels touching the ground, sub-cell
        tubes). Labels are global part indices."""
        a = cls.from_sdf(grid, sdf_sharp, lab_sharp, label_names, velocity_fn, wall_model, "sharp")
        b = cls.from_sdf(grid, sdf_pen, lab_pen, label_names, velocity_fn, wall_model, "penalty",
                         volume_fraction=volume_fraction)
        cat = lambda x, y: np.concatenate([x, y]) if x is not None else y
        a.method = "hybrid"
        a.chi = np.maximum(a.chi, b.chi)
        for f in ("cell_idx", "cell_chi", "cell_us", "cell_label", "cell_pos", "cell_vol", "cell_nrm"):
            setattr(a, f, np.ascontiguousarray(cat(getattr(a, f), getattr(b, f))))
        for ax in range(3):
            a.face_idx[ax] = np.ascontiguousarray(cat(a.face_idx[ax], b.face_idx[ax])).astype(np.int32)
            a.face_chi[ax] = cat(a.face_chi[ax], b.face_chi[ax])
            a.face_us[ax] = cat(a.face_us[ax], b.face_us[ax])
            a.face_block[ax] = cat(a.face_block[ax], b.face_block[ax])
            a.face_label[ax] = cat(a.face_label[ax], b.face_label[ax])
        for f in ("band_idx", "band_nrm", "band_dist", "band_area", "band_us", "band_chi", "band_label", "band_pos",
                  "band_vol", "band_base", "band_frac", "band_yprobe"):
            setattr(a, f, getattr(b, f))
        a.info = {"method": "hybrid", "sharp": a.info, "penalty": b.info,
                  "volume_m3": a.info["volume_m3"] + b.info["volume_m3"], "area_m2": a.info["area_m2"] + b.info["area_m2"]}
        return a

    # ------------------------------------------------------------------ summaries
    def volume_by_label(self):
        out = {}
        for i, n in enumerate(self.labels):
            m = self.cell_label == i
            out[n] = float((self.cell_chi[m] * self.cell_vol[m]).sum())
        return out

    def area_by_label(self):
        out = {}
        if self.method == "sharp":
            lab, a, v = self.fp_label, self.fp_area, self.fp_vol
        else:
            lab, a, v = self.band_label, self.band_area, self.band_vol
        for i, n in enumerate(self.labels):
            m = lab == i
            out[n] = float((a[m] * v[m]).sum())
        return out


@dataclass
class PorousZone:
    """Directional inertial resistance (e.g. a radiator core). Pressure drop across a core of
    thickness t is K * 0.5 rho u_n^2  ->  c_n = K / t per meter; c_t blocks cross-flow."""
    name: str
    idx: np.ndarray
    nrm: np.ndarray
    c_n: np.ndarray
    c_t: np.ndarray
    vol: np.ndarray
    pos: np.ndarray

    @classmethod
    def from_mask(cls, grid: Grid, mask: np.ndarray, normal, k_loss: float, thickness: float,
                  cross_factor: float = 50.0, name="radiator"):
        idx = np.argwhere(mask).astype(np.int32)
        n = np.asarray(normal, float)
        n = n / np.linalg.norm(n)
        cn = np.full(len(idx), k_loss / thickness)
        vol = grid.volumes()[idx[:, 0], idx[:, 1], idx[:, 2]]
        pos = np.stack([grid.xc[idx[:, 0]], grid.yc[idx[:, 1]], grid.zc[idx[:, 2]]], axis=1)
        return cls(name, idx, np.ascontiguousarray(np.tile(n, (len(idx), 1))), cn, cn * cross_factor, vol, pos)
