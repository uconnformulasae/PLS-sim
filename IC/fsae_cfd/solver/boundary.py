"""Boundary conditions on the six faces of the box.

Each side holds a per-face type array and a per-face velocity array, so one side can be
inflow in one place and outflow in another (yawed or cornering flow).

    wall / inflow / dirichlet : velocity prescribed (no-slip wall moving with that velocity)
    outflow                   : zero normal gradient; outflow fluxes shifted so mass is conserved
    slip / symmetry           : zero normal velocity, zero tangential stress
    farfield                  : dirichlet where the given velocity enters the box, outflow where it leaves
"""
from __future__ import annotations

import numpy as np

from .grid import Grid
from .kernels import DIRICHLET, OUTFLOW, SLIP, fill_ghosts_axis0

SIDES = ("xlo", "xhi", "ylo", "yhi", "zlo", "zhi")
AXIS = {"xlo": 0, "xhi": 0, "ylo": 1, "yhi": 1, "zlo": 2, "zhi": 2}
OUTWARD = {"xlo": -1.0, "xhi": 1.0, "ylo": -1.0, "yhi": 1.0, "zlo": -1.0, "zhi": 1.0}
KINDS = {"wall": DIRICHLET, "inflow": DIRICHLET, "dirichlet": DIRICHLET, "outflow": OUTFLOW,
         "slip": SLIP, "symmetry": SLIP}


class Boundary:
    def __init__(self, grid: Grid):
        self.g = grid
        self.type = {}
        self.val = {}
        self.off = {}        # (3 components, ghost 1/2, n1, n2): far-field change from first cell to ghosts
        self.face_off = {}   # (3, n1, n2): far-field change from first cell to the boundary face
        for s in SIDES:
            shp = self.side_shape(s)
            self.type[s] = np.full(shp, SLIP, dtype=np.int8)
            self.val[s] = np.zeros((3,) + shp)
            self.off[s] = np.zeros((3, 2) + shp)
            self.face_off[s] = np.zeros((3,) + shp)

    # ----------------------------------------------------------------- geometry of sides
    def side_shape(self, s):
        g = self.g
        a = AXIS[s]
        return {0: (g.ny, g.nz), 1: (g.nx, g.nz), 2: (g.nx, g.ny)}[a]

    def face_points(self, s):
        """Coordinates (X, Y, Z) of the boundary face centers of side s."""
        g = self.g
        a = AXIS[s]
        lo = s.endswith("lo")
        if a == 0:
            Y, Z = np.meshgrid(g.yc, g.zc, indexing="ij")
            X = np.full_like(Y, g.xf[0] if lo else g.xf[-1])
        elif a == 1:
            X, Z = np.meshgrid(g.xc, g.zc, indexing="ij")
            Y = np.full_like(X, g.yf[0] if lo else g.yf[-1])
        else:
            X, Y = np.meshgrid(g.xc, g.yc, indexing="ij")
            Z = np.full_like(X, g.zf[0] if lo else g.zf[-1])
        return X, Y, Z

    def _ghost_points(self, s):
        """Coordinates of the first interior cell and the two ghost cells behind side s."""
        g = self.g
        a = AXIS[s]
        lo = s.endswith("lo")
        cp = (g.xcp, g.ycp, g.zcp)[a]
        idx = (2, 1, 0) if lo else (len(cp) - 3, len(cp) - 2, len(cp) - 1)
        out = []
        for i in idx:
            X, Y, Z = self.face_points(s)
            P = [X, Y, Z]
            P[a] = np.full_like(X, cp[i])
            out.append(tuple(P))
        return out

    def face_areas(self, s):
        g = self.g
        a = AXIS[s]
        if a == 0:
            return np.outer(g.dys, g.dzs)
        if a == 1:
            return np.outer(g.dxs, g.dzs)
        return np.outer(g.dxs, g.dys)

    # ----------------------------------------------------------------- setting
    def set(self, side, kind, value=None):
        """value: None, a 3-vector, an array (3, n1, n2) or a function f(X, Y, Z) -> (u, v, w)."""
        sides = SIDES if side == "all" else ([side] if isinstance(side, str) else side)
        for s in sides:
            shp = self.side_shape(s)
            if value is None:
                val = np.zeros((3,) + shp)
            elif callable(value):
                X, Y, Z = self.face_points(s)
                comps = value(X, Y, Z)
                val = np.stack([np.broadcast_to(np.asarray(c, float), shp) for c in comps])
            else:
                val = np.asarray(value, float)
                if val.ndim == 1:
                    val = np.broadcast_to(val[:, None, None], (3,) + shp).copy()
                else:
                    val = val.copy()
            off = np.zeros((3, 2) + shp)
            foff = np.zeros((3,) + shp)
            if kind == "farfield":
                vn = val[AXIS[s]] * OUTWARD[s]
                t = np.where(vn > 1e-12 * (np.abs(val).max() + 1e-30), OUTFLOW, DIRICHLET).astype(np.int8)
                if callable(value):
                    # outflow faces extrapolate the deviation from this far field
                    pts = self._ghost_points(s)
                    ref = [np.stack([np.broadcast_to(np.asarray(c, float), shp) for c in value(*p)]) for p in pts]
                    off[:, 0] = ref[1] - ref[0]
                    off[:, 1] = ref[2] - ref[0]
                    foff = val - ref[0]
            else:
                t = np.full(shp, KINDS[kind], dtype=np.int8)
            self.type[s] = t
            self.val[s] = np.ascontiguousarray(val)
            self.off[s] = np.ascontiguousarray(off)
            self.face_off[s] = np.ascontiguousarray(foff)
        return self

    def describe(self):
        out = {}
        for s in SIDES:
            t = self.type[s]
            names = {DIRICHLET: "dirichlet", OUTFLOW: "outflow", SLIP: "slip"}
            u, c = np.unique(t, return_counts=True)
            out[s] = ", ".join(f"{names[int(a)]} {100 * b / t.size:.0f}%" for a, b in zip(u, c))
        return out

    # ----------------------------------------------------------------- application
    def fill_ghosts(self, u, v, w):
        for comp, q in enumerate((u, v, w)):
            for a, (lo, hi) in enumerate((("xlo", "xhi"), ("ylo", "yhi"), ("zlo", "zhi"))):
                if a == 0:
                    qv = q
                elif a == 1:
                    qv = q.transpose(1, 0, 2)
                else:
                    qv = q.transpose(2, 0, 1)
                fill_ghosts_axis0(qv, comp == a, self.type[lo], self.val[lo][comp], self.type[hi], self.val[hi][comp],
                                  self.off[lo][comp], self.off[hi][comp])

    def set_normal_faces(self, U, V, W, u, v, w):
        """Boundary-face normal velocities; outflow faces take the adjacent cell velocity and are
        then shifted uniformly so the net flux through the box is zero. Returns the imbalance
        removed (m^3/s)."""
        faces = {"xlo": (U, 0, u[2, 2:-2, 2:-2]), "xhi": (U, -1, u[-3, 2:-2, 2:-2]),
                 "ylo": (V, 0, v[2:-2, 2, 2:-2]), "yhi": (V, -1, v[2:-2, -3, 2:-2]),
                 "zlo": (W, 0, w[2:-2, 2:-2, 2]), "zhi": (W, -1, w[2:-2, 2:-2, -3])}
        q_fixed = 0.0
        q_out = 0.0
        a_out = 0.0
        views = {}
        for s, (F, ind, adj) in faces.items():
            a = AXIS[s]
            fv = F[ind] if a == 0 else (F[:, ind] if a == 1 else F[:, :, ind])
            t = self.type[s]
            val = self.val[s][a]
            fv[...] = np.where(t == DIRICHLET, val, np.where(t == OUTFLOW, adj + self.face_off[s][a], 0.0))
            area = self.face_areas(s)
            flux = OUTWARD[s] * fv * area
            out = t == OUTFLOW
            q_fixed += flux[~out].sum()
            q_out += flux[out].sum()
            a_out += area[out].sum()
            views[s] = (fv, out)
        imbalance = q_fixed + q_out
        if a_out > 0:
            corr = -imbalance / a_out
            for s, (fv, out) in views.items():
                if out.any():
                    fv[out] += OUTWARD[s] * corr
        return imbalance

    def net_flux(self, U, V, W):
        tot = 0.0
        for s, F in (("xlo", U[0]), ("xhi", U[-1]), ("ylo", V[:, 0]), ("yhi", V[:, -1]),
                     ("zlo", W[:, :, 0]), ("zhi", W[:, :, -1])):
            tot += OUTWARD[s] * (F * self.face_areas(s)).sum()
        return tot
