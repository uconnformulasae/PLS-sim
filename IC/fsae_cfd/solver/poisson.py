"""Direct solver for the pressure Poisson equation  D G phi = r  with zero normal gradient on
every boundary (all boundary normal velocities are prescribed before the projection).

D is the face-to-cell divergence and G the cell-to-face gradient used by the projection, so
D G is exactly the operator diagonalized here and the projected face velocities are
divergence free to round-off.

The 1D operator along x (and y) is diagonalized exactly:
  * uniform spacing  -> type-II cosine transform, eigenvalues -(4/h^2) sin^2(pi m / 2n);
  * stretched spacing -> eigenvectors of the symmetrized operator W^-1/2 A W^-1/2 (W = cell
    widths), applied as dense matrix products (BLAS).
z: one tridiagonal solve per (m, n) mode (Thomas algorithm, numba). Modes are ordered so
the constant (zero-eigenvalue) mode is index 0 on both transformed axes.
"""
from __future__ import annotations

import numpy as np
from numba import njit, prange
from scipy import fft

from .grid import Grid


@njit(parallel=True, cache=True)
def _solve_modes(r, lamx, lamy, a, b, c):
    nx, ny, nz = r.shape
    for m in prange(nx):
        cp = np.empty(nz)
        dp = np.empty(nz)
        for n in range(ny):
            lam = lamx[m] + lamy[n]
            singular = (m == 0) and (n == 0)
            if nz == 1:
                if singular or lam == 0.0:
                    r[m, n, 0] = 0.0
                else:
                    r[m, n, 0] = r[m, n, 0] / lam
                continue
            for k in range(nz):
                ak = a[k]
                bk = b[k] + lam
                ck = c[k]
                rk = r[m, n, k]
                if singular and k == 0:      # pin phi = 0 in the bottom cell of the mean mode
                    ak = 0.0
                    bk = 1.0
                    ck = 0.0
                    rk = 0.0
                if k == 0:
                    cp[k] = ck / bk
                    dp[k] = rk / bk
                else:
                    den = bk - ak * cp[k - 1]
                    cp[k] = ck / den
                    dp[k] = (rk - ak * dp[k - 1]) / den
            r[m, n, nz - 1] = dp[nz - 1]
            for k in range(nz - 2, -1, -1):
                r[m, n, k] = dp[k] - cp[k] * r[m, n, k + 1]


def neumann_operator(widths, centers):
    """Tridiagonal coefficients (sub, diag, super) of the 1D cell operator with zero-gradient ends."""
    n = len(widths)
    sub = np.zeros(n)
    sup = np.zeros(n)
    for k in range(n):
        if k > 0:
            sub[k] = 1.0 / (widths[k] * (centers[k] - centers[k - 1]))
        if k < n - 1:
            sup[k] = 1.0 / (widths[k] * (centers[k + 1] - centers[k]))
    return sub, -(sub + sup), sup


class _Axis:
    """Exact diagonalization of the 1D operator along one axis."""

    def __init__(self, widths, centers, workers):
        self.n = len(widths)
        self.workers = workers
        self.uniform = self.n == 1 or np.ptp(widths) <= 1e-9 * widths.mean()
        if self.uniform:
            h = widths[0]
            m = np.arange(self.n)
            self.lam = -(4.0 / h ** 2) * np.sin(np.pi * m / (2 * self.n)) ** 2
        else:
            sub, diag, sup = neumann_operator(widths, centers)
            # A = W L is symmetric: A[k, k+1] = 1 / (x_{k+1} - x_k)
            sw = np.sqrt(widths)
            off = 1.0 / (np.diff(centers) * sw[:-1] * sw[1:])
            S = np.diag(diag) + np.diag(off, 1) + np.diag(off, -1)
            lam, Q = np.linalg.eigh(S)
            order = np.argsort(-lam)                             # zero mode first
            self.lam = lam[order]
            self.lam[0] = 0.0
            Q = Q[:, order]
            self.fwd = (Q.T * sw[None, :])                       # phi_hat = Q^T W^1/2 phi
            self.inv = (Q / sw[:, None])                         # phi = W^-1/2 Q phi_hat

    def _apply(self, Mat, r, axis):
        if axis == 0:
            return (Mat @ r.reshape(r.shape[0], -1)).reshape(r.shape)
        return np.matmul(Mat, r)                       # axis 1: batched over the first axis

    def forward(self, r, axis):
        if self.uniform:
            return fft.dct(r, type=2, axis=axis, norm="ortho", workers=self.workers)
        return self._apply(self.fwd, r, axis)

    def inverse(self, r, axis):
        if self.uniform:
            return fft.idct(r, type=2, axis=axis, norm="ortho", workers=self.workers)
        return self._apply(self.inv, r, axis)


class PoissonSolver:
    def __init__(self, grid: Grid, workers: int = -1):
        self.g = grid
        self.ax = _Axis(grid.dxs, grid.xc, workers)
        self.ay = _Axis(grid.dys, grid.yc, workers)
        self.lamx = self.ax.lam
        self.lamy = self.ay.lam
        self.a, self.b, self.c = neumann_operator(grid.dzs, grid.zc)

    def solve(self, rhs: np.ndarray) -> np.ndarray:
        """Return phi with D G phi = rhs. rhs must sum (volume-weighted) to ~0."""
        r = self.ax.forward(rhs, 0)
        r = self.ay.forward(r, 1)
        r = np.ascontiguousarray(r)
        _solve_modes(r, self.lamx, self.lamy, self.a, self.b, self.c)
        r = self.ay.inverse(r, 1)
        return np.ascontiguousarray(self.ax.inverse(r, 0))

    def apply(self, phi: np.ndarray) -> np.ndarray:
        """D G phi with zero-gradient boundaries (reference implementation used by the tests)."""
        g = self.g
        out = np.zeros_like(phi)
        for a, (w, c) in enumerate(((g.dxs, g.xc), (g.dys, g.yc), (g.dzs, g.zc))):
            shp = [1, 1, 1]
            shp[a] = -1
            grad = np.diff(phi, axis=a) / np.diff(c).reshape(shp)
            pad = [(0, 0)] * 3
            pad[a] = (1, 1)
            grad = np.pad(grad, pad)
            out += np.diff(grad, axis=a) / w.reshape(shp)
        return out
