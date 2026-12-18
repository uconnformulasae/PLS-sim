"""Cartesian grid, optionally stretched along every axis.

Cell-centered unknowns live on padded arrays with NG = 2 ghost layers per side, so an
interior cell (i, j, k) is element [i + 2, j + 2, k + 2]. Face arrays hold interior and
boundary faces: U has shape (nx + 1, ny, nz) and U[f] is the face at x = xf[f] between
interior cells f - 1 and f.

The direct pressure solver diagonalizes x and y exactly (cosine transform when uniform,
dense eigenvectors when stretched) and solves z tridiagonally, so all three axes may be
stretched: fine cells around the car, coarse cells out to a far boundary.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

NG = 2


def uniform_faces(lo: float, hi: float, n: int) -> np.ndarray:
    if n < 1 or hi <= lo:
        raise ValueError(f"bad axis: lo={lo}, hi={hi}, n={n}")
    return np.linspace(lo, hi, n + 1)


def stretched_faces(lo: float, hi: float, d_max: float, bands=(), ratio: float = 1.08,
                    d_min_floor: float | None = None) -> np.ndarray:
    """Face coordinates with spacing d_b inside each band (a, b, d_b), growing geometrically
    by ``ratio`` per cell away from the bands, capped at d_max.

    The spacing function is s(z) = min(d_max, min_b(d_b + (ratio - 1) * dist_b(z))), which is
    what a geometric progression with that ratio gives as a function of distance.
    """
    if hi <= lo or d_max <= 0:
        raise ValueError("bad stretched axis")
    if ratio < 1.0 or ratio > 1.3:
        raise ValueError("stretching ratio must be in [1, 1.3] for accuracy")
    bands = [(float(a), float(b), float(d)) for a, b, d in bands]

    def s(z):
        val = d_max
        for a, b, d in bands:
            dist = max(a - z, 0.0, z - b)
            val = min(val, d + (ratio - 1.0) * dist)
        if d_min_floor is not None:
            val = max(val, d_min_floor)
        return val

    z = [lo]
    while z[-1] < hi:
        zk = z[-1]
        dz = s(zk + 0.5 * s(zk))
        z.append(zk + dz)
    z = np.array(z)
    # last cell may overshoot: drop it if it is very small, then rescale onto [lo, hi]
    if len(z) > 2 and (hi - z[-2]) < 0.3 * (z[-1] - z[-2]):
        z = z[:-1]
    z = lo + (z - lo) * (hi - lo) / (z[-1] - lo)
    return z


def padded_centers(f: np.ndarray) -> np.ndarray:
    """Cell centers with two ghost centers per side, mirrored across the boundary faces."""
    c = 0.5 * (f[1:] + f[:-1])
    n = len(c)
    cp = np.empty(n + 2 * NG)
    cp[NG:NG + n] = c
    cp[1] = 2 * f[0] - c[0]
    cp[n + 2] = 2 * f[-1] - c[-1]
    if n >= 2:
        cp[0] = 2 * f[0] - c[1]
        cp[n + 3] = 2 * f[-1] - c[-2]
    else:
        w = f[1] - f[0]
        cp[0] = cp[1] - w
        cp[n + 3] = cp[n + 2] + w
    return cp


@dataclass
class Grid:
    xf: np.ndarray
    yf: np.ndarray
    zf: np.ndarray

    def __post_init__(self):
        self.xf = np.asarray(self.xf, float)
        self.yf = np.asarray(self.yf, float)
        self.zf = np.asarray(self.zf, float)
        for name, f in (("x", self.xf), ("y", self.yf), ("z", self.zf)):
            if np.any(np.diff(f) <= 0):
                raise ValueError(f"{name} faces must increase")
        self.nx, self.ny, self.nz = len(self.xf) - 1, len(self.yf) - 1, len(self.zf) - 1
        self.xc = 0.5 * (self.xf[1:] + self.xf[:-1])
        self.yc = 0.5 * (self.yf[1:] + self.yf[:-1])
        self.zc = 0.5 * (self.zf[1:] + self.zf[:-1])
        self.dxs = np.diff(self.xf)
        self.dys = np.diff(self.yf)
        self.dzs = np.diff(self.zf)
        self.dx = float(self.dxs.min())      # smallest spacings (scalar summaries)
        self.dy = float(self.dys.min())
        self.xcp = padded_centers(self.xf)
        self.ycp = padded_centers(self.yf)
        self.zcp = padded_centers(self.zf)

    # ------------------------------------------------------------------ constructors
    @classmethod
    def uniform(cls, lo, hi, n):
        return cls(uniform_faces(lo[0], hi[0], n[0]), uniform_faces(lo[1], hi[1], n[1]),
                   uniform_faces(lo[2], hi[2], n[2]))

    # ------------------------------------------------------------------ properties
    @property
    def shape(self):
        return (self.nx, self.ny, self.nz)

    @property
    def padded_shape(self):
        return (self.nx + 2 * NG, self.ny + 2 * NG, self.nz + 2 * NG)

    @property
    def ncells(self):
        return self.nx * self.ny * self.nz

    @property
    def lo(self):
        return np.array([self.xf[0], self.yf[0], self.zf[0]])

    @property
    def hi(self):
        return np.array([self.xf[-1], self.yf[-1], self.zf[-1]])

    def volumes(self) -> np.ndarray:
        """Cell volumes, shape (nx, ny, nz)."""
        return self.dxs[:, None, None] * self.dys[None, :, None] * self.dzs[None, None, :]

    def mesh(self):
        """Cell-center coordinate arrays, each (nx, ny, nz)."""
        return np.meshgrid(self.xc, self.yc, self.zc, indexing="ij")

    def zeros(self, padded=True):
        return np.zeros(self.padded_shape if padded else self.shape)

    def interior(self, q):
        return q[NG:-NG, NG:-NG, NG:-NG]

    def spacing_at(self, k):
        return self.dx, self.dy, self.dzs[k]

    def summary(self) -> str:
        r = lambda d: f"{d.min() * 1000:.1f}-{d.max() * 1000:.1f}" if np.ptp(d) > 1e-12 else f"{d[0] * 1000:.1f}"
        return (f"grid {self.nx} x {self.ny} x {self.nz} = {self.ncells / 1e6:.2f} M cells; "
                f"dx = {r(self.dxs)} mm, dy = {r(self.dys)} mm, dz = {r(self.dzs)} mm; "
                f"box x [{self.xf[0]:.2f}, {self.xf[-1]:.2f}] y [{self.yf[0]:.2f}, {self.yf[-1]:.2f}] "
                f"z [{self.zf[0]:.2f}, {self.zf[-1]:.2f}] m")

    def index_of(self, x, y, z):
        """Interior cell indices containing the point(s)."""
        i = np.clip(np.searchsorted(self.xf, x) - 1, 0, self.nx - 1)
        j = np.clip(np.searchsorted(self.yf, y) - 1, 0, self.ny - 1)
        k = np.clip(np.searchsorted(self.zf, z) - 1, 0, self.nz - 1)
        return i, j, k

    def coarsened(self, factor: float) -> "Grid":
        """A grid with every spacing multiplied by ``factor`` (for grid-convergence studies)."""
        def res(f):
            n = len(f) - 1
            if n == 1:
                return f.copy()
            m = max(2, int(round(n / factor)))
            return np.interp(np.linspace(0, n, m + 1), np.arange(n + 1), f)
        return Grid(res(self.xf), res(self.yf), res(self.zf))
