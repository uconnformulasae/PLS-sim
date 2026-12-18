"""Numba kernels for the finite-volume Navier-Stokes solver.

Conventions (see grid.py): q is a padded cell array (2 ghost layers), U/V/W are face
velocities (interior + boundary faces), interior index i <-> padded index i + 2.

Every flux is computed once per face and differenced, so the scheme conserves momentum
exactly (the control-volume force check in forces.py relies on this).
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit, prange

# advection limiters
UPWIND, CENTRAL, MINMOD, VANLEER, KOREN, SUPERBEE, LCENTRAL = 0, 1, 2, 3, 4, 5, 6
LIMITERS = {"upwind": UPWIND, "central": CENTRAL, "minmod": MINMOD, "vanleer": VANLEER,
            "koren": KOREN, "superbee": SUPERBEE, "limited_central": LCENTRAL}

# boundary types
DIRICHLET, OUTFLOW, SLIP = 0, 1, 2


# ============================================================================ advection
@njit(inline="always")
def _limiter(r, lim):
    if lim == MINMOD:
        return max(0.0, min(r, 1.0))
    if lim == VANLEER:
        return (r + abs(r)) / (1.0 + abs(r))
    if lim == KOREN:
        return max(0.0, min(2.0 * r, min((1.0 + 2.0 * r) / 3.0, 2.0)))
    if lim == SUPERBEE:
        return max(0.0, max(min(2.0 * r, 1.0), min(r, 2.0)))
    if lim == LCENTRAL:
        return max(0.0, min(2.0 * r, 1.0))
    return 0.0


@njit(inline="always")
def _face_value(qU, qC, qD, xU, xC, xD, xf, lim):
    """Upwind-biased face value in gradient-ratio form (valid on non-uniform spacing)."""
    if lim == UPWIND:
        return qC
    gD = (qD - qC) / (xD - xC)
    if lim == CENTRAL:
        return qC + (xf - xC) * gD
    if gD == 0.0:
        return qC
    gU = (qC - qU) / (xC - xU)
    return qC + _limiter(gU / gD, lim) * (xf - xC) * gD


@njit(parallel=True, cache=True)
def flux_x(q, U, nu, xcp, xf, lim, out):
    nx = U.shape[0] - 1
    ny, nz = U.shape[1], U.shape[2]
    for f in prange(nx + 1):
        L = f + 1
        R = f + 2
        dxLR = xcp[R] - xcp[L]
        for j in range(ny):
            J = j + 2
            for k in range(nz):
                K = k + 2
                u = U[f, j, k]
                if f == 0 or f == nx:
                    qf = 0.5 * (q[L, J, K] + q[R, J, K])
                elif u >= 0.0:
                    qf = _face_value(q[L - 1, J, K], q[L, J, K], q[R, J, K], xcp[L - 1], xcp[L], xcp[R], xf[f], lim)
                else:
                    qf = _face_value(q[R + 1, J, K], q[R, J, K], q[L, J, K], xcp[R + 1], xcp[R], xcp[L], xf[f], lim)
                nf = 0.5 * (nu[L, J, K] + nu[R, J, K])
                out[f, j, k] = u * qf - nf * (q[R, J, K] - q[L, J, K]) / dxLR


@njit(parallel=True, cache=True)
def flux_y(q, V, nu, ycp, yf, lim, out):
    nx = V.shape[0]
    ny = V.shape[1] - 1
    nz = V.shape[2]
    for i in prange(nx):
        I = i + 2
        for f in range(ny + 1):
            L = f + 1
            R = f + 2
            dLR = ycp[R] - ycp[L]
            for k in range(nz):
                K = k + 2
                v = V[i, f, k]
                if f == 0 or f == ny:
                    qf = 0.5 * (q[I, L, K] + q[I, R, K])
                elif v >= 0.0:
                    qf = _face_value(q[I, L - 1, K], q[I, L, K], q[I, R, K], ycp[L - 1], ycp[L], ycp[R], yf[f], lim)
                else:
                    qf = _face_value(q[I, R + 1, K], q[I, R, K], q[I, L, K], ycp[R + 1], ycp[R], ycp[L], yf[f], lim)
                nf = 0.5 * (nu[I, L, K] + nu[I, R, K])
                out[i, f, k] = v * qf - nf * (q[I, R, K] - q[I, L, K]) / dLR


@njit(parallel=True, cache=True)
def flux_z(q, W, nu, zcp, zf, lim, out):
    nx, ny = W.shape[0], W.shape[1]
    nz = W.shape[2] - 1
    for i in prange(nx):
        I = i + 2
        for j in range(ny):
            J = j + 2
            for f in range(nz + 1):
                L = f + 1
                R = f + 2
                w = W[i, j, f]
                if f == 0 or f == nz:
                    qf = 0.5 * (q[I, J, L] + q[I, J, R])
                elif w >= 0.0:
                    qf = _face_value(q[I, J, L - 1], q[I, J, L], q[I, J, R], zcp[L - 1], zcp[L], zcp[R], zf[f], lim)
                else:
                    qf = _face_value(q[I, J, R + 1], q[I, J, R], q[I, J, L], zcp[R + 1], zcp[R], zcp[L], zf[f], lim)
                nf = 0.5 * (nu[I, J, L] + nu[I, J, R])
                out[i, j, f] = w * qf - nf * (q[I, J, R] - q[I, J, L]) / (zcp[R] - zcp[L])


@njit(parallel=True, cache=True)
def flux_divergence(fx, fy, fz, dxs, dys, dzs, out):
    """out = -div(flux) on interior cells."""
    nx, ny, nz = out.shape
    for i in prange(nx):
        for j in range(ny):
            for k in range(nz):
                out[i, j, k] = (-(fx[i + 1, j, k] - fx[i, j, k]) / dxs[i]
                                - (fy[i, j + 1, k] - fy[i, j, k]) / dys[j]
                                - (fz[i, j, k + 1] - fz[i, j, k]) / dzs[k])


# ============================================================================ ghosts
@njit(cache=True)
def fill_ghosts_axis0(qv, is_normal, t_lo, v_lo, t_hi, v_hi, o_lo, o_hi):
    """Ghost cells along the first axis of view qv (shape (n+4, nb+4, nc+4)).

    DIRICHLET: linear extrapolation through the boundary value (mean of ghost and first cell = value)
    OUTFLOW:   zero gradient of the deviation from a reference far field: ghost = cell + o, with
               o[0] / o[1] the reference field's change from the first cell to ghost 1 / ghost 2
               (o = 0: plain zero gradient). Keeps a rotating far field exact.
    SLIP:      mirror; normal component odd, tangential even
    """
    n = qv.shape[0] - 4
    nb = qv.shape[1] - 4
    nc = qv.shape[2] - 4
    for j in range(nb):
        J = j + 2
        for k in range(nc):
            K = k + 2
            # low side
            t = t_lo[j, k]
            q0 = qv[2, J, K]
            q1 = qv[3, J, K] if n > 1 else q0
            if t == DIRICHLET:
                b = v_lo[j, k]
                qv[1, J, K] = 2.0 * b - q0
                qv[0, J, K] = 2.0 * b - q1
            elif t == OUTFLOW:
                qv[1, J, K] = q0 + o_lo[0, j, k]
                qv[0, J, K] = q0 + o_lo[1, j, k]
            else:
                s = -1.0 if is_normal else 1.0
                qv[1, J, K] = s * q0
                qv[0, J, K] = s * q1
            # high side
            t = t_hi[j, k]
            qn = qv[n + 1, J, K]
            qm = qv[n, J, K] if n > 1 else qn
            if t == DIRICHLET:
                b = v_hi[j, k]
                qv[n + 2, J, K] = 2.0 * b - qn
                qv[n + 3, J, K] = 2.0 * b - qm
            elif t == OUTFLOW:
                qv[n + 2, J, K] = qn + o_hi[0, j, k]
                qv[n + 3, J, K] = qn + o_hi[1, j, k]
            else:
                s = -1.0 if is_normal else 1.0
                qv[n + 2, J, K] = s * qn
                qv[n + 3, J, K] = s * qm


@njit(parallel=True, cache=True)
def copy_ghosts_scalar(q):
    """Zero-gradient ghosts on every side (used for viscosity fields)."""
    nx, ny, nz = q.shape[0] - 4, q.shape[1] - 4, q.shape[2] - 4
    for j in prange(ny):
        for k in range(nz):
            q[0, j + 2, k + 2] = q[2, j + 2, k + 2]
            q[1, j + 2, k + 2] = q[2, j + 2, k + 2]
            q[nx + 2, j + 2, k + 2] = q[nx + 1, j + 2, k + 2]
            q[nx + 3, j + 2, k + 2] = q[nx + 1, j + 2, k + 2]
    for i in prange(nx):
        for k in range(nz):
            q[i + 2, 0, k + 2] = q[i + 2, 2, k + 2]
            q[i + 2, 1, k + 2] = q[i + 2, 2, k + 2]
            q[i + 2, ny + 2, k + 2] = q[i + 2, ny + 1, k + 2]
            q[i + 2, ny + 3, k + 2] = q[i + 2, ny + 1, k + 2]
    for i in prange(nx):
        for j in range(ny):
            q[i + 2, j + 2, 0] = q[i + 2, j + 2, 2]
            q[i + 2, j + 2, 1] = q[i + 2, j + 2, 2]
            q[i + 2, j + 2, nz + 2] = q[i + 2, j + 2, nz + 1]
            q[i + 2, j + 2, nz + 3] = q[i + 2, j + 2, nz + 1]


# ============================================================================ pressure
@njit(parallel=True, cache=True)
def cell_gradient(p, xc, yc, zc, dxs, dys, dzs, bx, by, bz, gx, gy, gz):
    """Conservative cell gradient: (p_face(+) - p_face(-)) / width, faces linearly
    interpolated, boundary faces take the adjacent cell value (zero normal gradient).
    Summed over a line of cells it telescopes to boundary values only.

    bx/by/bz flag faces blocked by an immersed body: there each side takes its own value
    (zero normal pressure gradient at the wall), so the solid interior's pressure never
    reaches the fluid."""
    nx, ny, nz = p.shape
    for i in prange(nx):
        for j in range(ny):
            for k in range(nz):
                pc = p[i, j, k]
                # x and y: linear interpolation to the faces (stretched axes)
                if i + 1 < nx and bx[i + 1, j, k] == 0:
                    a = 0.5 * dxs[i] / (xc[i + 1] - xc[i])
                    pe = pc + a * (p[i + 1, j, k] - pc)
                else:
                    pe = pc
                if i > 0 and bx[i, j, k] == 0:
                    a = 0.5 * dxs[i] / (xc[i] - xc[i - 1])
                    pw = pc + a * (p[i - 1, j, k] - pc)
                else:
                    pw = pc
                gx[i, j, k] = (pe - pw) / dxs[i]
                if j + 1 < ny and by[i, j + 1, k] == 0:
                    a = 0.5 * dys[j] / (yc[j + 1] - yc[j])
                    pn = pc + a * (p[i, j + 1, k] - pc)
                else:
                    pn = pc
                if j > 0 and by[i, j, k] == 0:
                    a = 0.5 * dys[j] / (yc[j] - yc[j - 1])
                    ps = pc + a * (p[i, j - 1, k] - pc)
                else:
                    ps = pc
                gy[i, j, k] = (pn - ps) / dys[j]
                # z: linear interpolation to the face on a stretched axis
                if k + 1 < nz and bz[i, j, k + 1] == 0:
                    zfu = zc[k] + 0.5 * dzs[k]
                    a = (zfu - zc[k]) / (zc[k + 1] - zc[k])
                    pt = pc + a * (p[i, j, k + 1] - pc)
                else:
                    pt = pc
                if k > 0 and bz[i, j, k] == 0:
                    zfd = zc[k] - 0.5 * dzs[k]
                    a = (zfd - zc[k - 1]) / (zc[k] - zc[k - 1])
                    pb = p[i, j, k - 1] + a * (pc - p[i, j, k - 1])
                else:
                    pb = pc
                gz[i, j, k] = (pt - pb) / dzs[k]


@njit(parallel=True, cache=True)
def face_predict(u, v, w, gx, gy, gz, p, dt, xcp, ycp, zcp, xf, yf, zf, U, V, W):
    """Interior face velocities from cell velocities, Rhie-Chow style:
    U_f = interp(u + dt Gc p) - dt Gf p   (couples face velocity to the compact pressure gradient)."""
    nx, ny, nz = p.shape
    for f in prange(1, nx):
        xl = xcp[f + 1]
        xr = xcp[f + 2]
        a = (xf[f] - xl) / (xr - xl)
        for j in range(ny):
            for k in range(nz):
                ul = u[f + 1, j + 2, k + 2] + dt * gx[f - 1, j, k]
                ur = u[f + 2, j + 2, k + 2] + dt * gx[f, j, k]
                U[f, j, k] = (1.0 - a) * ul + a * ur - dt * (p[f, j, k] - p[f - 1, j, k]) / (xr - xl)
    for i in prange(nx):
        for f in range(1, ny):
            yl = ycp[f + 1]
            yr = ycp[f + 2]
            a = (yf[f] - yl) / (yr - yl)
            for k in range(nz):
                vl = v[i + 2, f + 1, k + 2] + dt * gy[i, f - 1, k]
                vr = v[i + 2, f + 2, k + 2] + dt * gy[i, f, k]
                V[i, f, k] = (1.0 - a) * vl + a * vr - dt * (p[i, f, k] - p[i, f - 1, k]) / (yr - yl)
    for i in prange(nx):
        for j in range(ny):
            for f in range(1, nz):
                zl = zcp[f + 1]
                zr = zcp[f + 2]
                a = (zf[f] - zl) / (zr - zl)
                wl = w[i + 2, j + 2, f + 1] + dt * gz[i, j, f - 1]
                wr = w[i + 2, j + 2, f + 2] + dt * gz[i, j, f]
                W[i, j, f] = (1.0 - a) * wl + a * wr - dt * (p[i, j, f] - p[i, j, f - 1]) / (zr - zl)


@njit(parallel=True, cache=True)
def divergence(U, V, W, dxs, dys, dzs, out):
    nx, ny, nz = out.shape
    for i in prange(nx):
        for j in range(ny):
            for k in range(nz):
                out[i, j, k] = ((U[i + 1, j, k] - U[i, j, k]) / dxs[i]
                                + (V[i, j + 1, k] - V[i, j, k]) / dys[j]
                                + (W[i, j, k + 1] - W[i, j, k]) / dzs[k])


@njit(parallel=True, cache=True)
def project_faces(U, V, W, phi, dt, xcp, ycp, zcp):
    nx, ny, nz = phi.shape
    for f in prange(1, nx):
        d = xcp[f + 2] - xcp[f + 1]
        for j in range(ny):
            for k in range(nz):
                U[f, j, k] -= dt * (phi[f, j, k] - phi[f - 1, j, k]) / d
    for i in prange(nx):
        for f in range(1, ny):
            d = ycp[f + 2] - ycp[f + 1]
            for k in range(nz):
                V[i, f, k] -= dt * (phi[i, f, k] - phi[i, f - 1, k]) / d
    for i in prange(nx):
        for j in range(ny):
            for f in range(1, nz):
                W[i, j, f] -= dt * (phi[i, j, f] - phi[i, j, f - 1]) / (zcp[f + 2] - zcp[f + 1])


@njit(parallel=True, cache=True)
def axpy_interior(q, a, g):
    """q[interior] += a * g"""
    nx, ny, nz = g.shape
    for i in prange(nx):
        for j in range(ny):
            for k in range(nz):
                q[i + 2, j + 2, k + 2] += a * g[i, j, k]


@njit(parallel=True, cache=True)
def euler_update(q, q0, a0, b, rhs, dt, gp):
    """q[int] = a0*q0[int] + b*q[int] + dt*(rhs - gp)  (stage update of the SSP-RK2 scheme)."""
    nx, ny, nz = rhs.shape
    for i in prange(nx):
        for j in range(ny):
            for k in range(nz):
                I, J, K = i + 2, j + 2, k + 2
                q[I, J, K] = a0 * q0[I, J, K] + b * q[I, J, K] + dt * (rhs[i, j, k] - gp[i, j, k])


# ============================================================================ turbulence
@njit(parallel=True, cache=True)
def vreman_nut(u, v, w, xcp, ycp, zcp, dxs, dys, dzs, c, solid, nut):
    """Vreman (2004) eddy viscosity. Vanishes in pure shear near walls and in laminar
    regions; c = 2.5 Cs^2 (0.07 for Cs = 0.17)."""
    nx, ny, nz = nut.shape
    for i in prange(nx):
        I = i + 2
        hx = 1.0 / (xcp[I + 1] - xcp[I - 1])
        for j in range(ny):
            J = j + 2
            hy = 1.0 / (ycp[J + 1] - ycp[J - 1])
            for k in range(nz):
                K = k + 2
                if solid[i, j, k] > 0.5:
                    nut[i, j, k] = 0.0
                    continue
                hz = 1.0 / (zcp[K + 1] - zcp[K - 1])
                # a[m][n] = d u_n / d x_m
                a11 = (u[I + 1, J, K] - u[I - 1, J, K]) * hx
                a12 = (v[I + 1, J, K] - v[I - 1, J, K]) * hx
                a13 = (w[I + 1, J, K] - w[I - 1, J, K]) * hx
                a21 = (u[I, J + 1, K] - u[I, J - 1, K]) * hy
                a22 = (v[I, J + 1, K] - v[I, J - 1, K]) * hy
                a23 = (w[I, J + 1, K] - w[I, J - 1, K]) * hy
                a31 = (u[I, J, K + 1] - u[I, J, K - 1]) * hz
                a32 = (v[I, J, K + 1] - v[I, J, K - 1]) * hz
                a33 = (w[I, J, K + 1] - w[I, J, K - 1]) * hz
                d1 = dxs[i] * dxs[i]
                d2 = dys[j] * dys[j]
                d3 = dzs[k] * dzs[k]
                b11 = d1 * a11 * a11 + d2 * a21 * a21 + d3 * a31 * a31
                b22 = d1 * a12 * a12 + d2 * a22 * a22 + d3 * a32 * a32
                b33 = d1 * a13 * a13 + d2 * a23 * a23 + d3 * a33 * a33
                b12 = d1 * a11 * a12 + d2 * a21 * a22 + d3 * a31 * a32
                b13 = d1 * a11 * a13 + d2 * a21 * a23 + d3 * a31 * a33
                b23 = d1 * a12 * a13 + d2 * a22 * a23 + d3 * a32 * a33
                bb = b11 * b22 - b12 * b12 + b11 * b33 - b13 * b13 + b22 * b33 - b23 * b23
                aa = (a11 * a11 + a12 * a12 + a13 * a13 + a21 * a21 + a22 * a22 + a23 * a23
                      + a31 * a31 + a32 * a32 + a33 * a33)
                if aa < 1e-12 or bb <= 0.0:
                    nut[i, j, k] = 0.0
                else:
                    nut[i, j, k] = c * math.sqrt(bb / aa)


@njit(parallel=True, cache=True)
def set_nu(nu_p, nu, nut, solid):
    nx, ny, nz = nut.shape
    for i in prange(nx):
        for j in range(ny):
            for k in range(nz):
                nu_p[i + 2, j + 2, k + 2] = nu + nut[i, j, k] * (1.0 - min(1.0, solid[i, j, k]))


# ============================================================================ body forces
@njit(parallel=True, cache=True)
def add_frame_forces(ru, rv, u, v, fluid, xc, yc, om, xr, yr):
    """Rotating-frame forces for rotation om about the vertical axis through (xr, yr):
    Coriolis -2 Om x w and centrifugal -Om x (Om x r); applied in the fluid only (the
    body's interior moves with the frame, so it carries no fictitious force)."""
    nx, ny, nz = ru.shape
    o2 = om * om
    for i in prange(nx):
        rx = xc[i] - xr
        for j in range(ny):
            ry = yc[j] - yr
            for k in range(nz):
                f = fluid[i, j, k]
                ru[i, j, k] += f * (2.0 * om * v[i + 2, j + 2, k + 2] + o2 * rx)
                rv[i, j, k] += f * (-2.0 * om * u[i + 2, j + 2, k + 2] + o2 * ry)


@njit(parallel=True, cache=True)
def add_uniform_force(r, g):
    nx, ny, nz = r.shape
    for i in prange(nx):
        for j in range(ny):
            for k in range(nz):
                r[i, j, k] += g


# ============================================================================ immersed boundary
@njit(parallel=True, cache=True)
def ib_cells(u, v, w, idx, chi, us, acc, weight):
    """Implicit penalization u <- u + chi (u_s - u); acc += weight * (velocity change)."""
    n = idx.shape[0]
    for m in prange(n):
        I = idx[m, 0] + 2
        J = idx[m, 1] + 2
        K = idx[m, 2] + 2
        c = chi[m]
        du = c * (us[m, 0] - u[I, J, K])
        dv = c * (us[m, 1] - v[I, J, K])
        dw = c * (us[m, 2] - w[I, J, K])
        u[I, J, K] += du
        v[I, J, K] += dv
        w[I, J, K] += dw
        acc[m, 0] += weight * du
        acc[m, 1] += weight * dv
        acc[m, 2] += weight * dw


@njit(parallel=True, cache=True)
def ib_faces(F, idx, chi, us):
    n = idx.shape[0]
    for m in prange(n):
        i, j, k = idx[m, 0], idx[m, 1], idx[m, 2]
        F[i, j, k] += chi[m] * (us[m] - F[i, j, k])


@njit(inline="always")
def spalding_utau(ut, y, nu, kappa, B):
    """Friction velocity from Spalding's law of the wall (valid from the viscous sublayer
    through the log layer) by Newton iteration on log(u_tau)."""
    if ut <= 0.0 or y <= 0.0:
        return 0.0
    eb = math.exp(-kappa * B)
    # initial guess: larger of laminar and log-law estimate
    utau = max(math.sqrt(nu * ut / y), 1e-8)
    for _ in range(4):  # a few fixed-point log-law steps for a good start
        yp = y * utau / nu
        if yp > 11.0:
            utau = ut / (math.log(yp) / kappa + B)
    for _ in range(30):
        up = ut / utau
        yp = y * utau / nu
        ku = kappa * up
        e = math.exp(min(ku, 50.0))
        f = up + eb * (e - 1.0 - ku - 0.5 * ku * ku - ku * ku * ku / 6.0) - yp
        # derivatives w.r.t. utau
        dup = -up / utau
        dyp = yp / utau
        dfdup = 1.0 + eb * kappa * (e - 1.0 - ku - 0.5 * ku * ku)
        df = dfdup * dup - dyp
        step = f / df
        un = utau - step
        if un <= 0.0:
            un = 0.5 * utau
        if abs(un - utau) < 1e-10 * utau:
            utau = un
            break
        utau = un
    return utau


@njit(inline="always")
def _tri(q, i, j, k, tx, ty, tz):
    c00 = q[i, j, k] * (1 - tx) + q[i + 1, j, k] * tx
    c10 = q[i, j + 1, k] * (1 - tx) + q[i + 1, j + 1, k] * tx
    c01 = q[i, j, k + 1] * (1 - tx) + q[i + 1, j, k + 1] * tx
    c11 = q[i, j + 1, k + 1] * (1 - tx) + q[i + 1, j + 1, k + 1] * tx
    return (c00 * (1 - ty) + c10 * ty) * (1 - tz) + (c01 * (1 - ty) + c11 * ty) * tz


@njit(parallel=True, cache=True)
def wall_model(u, v, w, idx, nrm, dist, area, us, chi, base, frac, yprobe, nu, dt, acc, weight, utau_out):
    """Wall-stress model on the immersed surface: in the first fluid layer, a tangential
    sink tau_w / rho per unit area (area = surface area per cell volume). u_tau comes from
    Spalding's law applied to the velocity at a probe one normal spacing further out (wall
    distance yprobe), which the penalization does not damp. Applied after the convective
    update; limited so it can never reverse the tangential velocity."""
    n = idx.shape[0]
    for m in prange(n):
        I = idx[m, 0] + 2
        J = idx[m, 1] + 2
        K = idx[m, 2] + 2
        bi, bj, bk = base[m, 0], base[m, 1], base[m, 2]
        fx_, fy_, fz_ = frac[m, 0], frac[m, 1], frac[m, 2]
        wx = _tri(u, bi, bj, bk, fx_, fy_, fz_) - us[m, 0]
        wy = _tri(v, bi, bj, bk, fx_, fy_, fz_) - us[m, 1]
        wz = _tri(w, bi, bj, bk, fx_, fy_, fz_) - us[m, 2]
        nx_, ny_, nz_ = nrm[m, 0], nrm[m, 1], nrm[m, 2]
        wn = wx * nx_ + wy * ny_ + wz * nz_
        tx = wx - wn * nx_
        ty = wy - wn * ny_
        tz = wz - wn * nz_
        ut = math.sqrt(tx * tx + ty * ty + tz * tz)
        if ut < 1e-9:
            utau_out[m] = 0.0
            continue
        utau = spalding_utau(ut, yprobe[m], nu, 0.41, 5.2)
        utau_out[m] = utau
        # direction from the probe; magnitude limited by the cell's own tangential velocity
        cx = u[I, J, K] - us[m, 0]
        cy = v[I, J, K] - us[m, 1]
        cz = w[I, J, K] - us[m, 2]
        cn = cx * nx_ + cy * ny_ + cz * nz_
        ct = math.sqrt((cx - cn * nx_) ** 2 + (cy - cn * ny_) ** 2 + (cz - cn * nz_) ** 2)
        scale = 1.0 / max(1.0 - chi[m], 0.5)
        dv = dt * utau * utau * area[m] * scale
        lim = 0.5 * max(ct, 0.0)
        if dv > lim:
            dv = lim
        fx = -dv * tx / ut
        fy = -dv * ty / ut
        fz = -dv * tz / ut
        u[I, J, K] += fx
        v[I, J, K] += fy
        w[I, J, K] += fz
        acc[m, 0] += weight * fx
        acc[m, 1] += weight * fy
        acc[m, 2] += weight * fz


@njit(parallel=True, cache=True)
def porous_cells(u, v, w, idx, nrm, c_n, c_t, dt, acc, weight):
    """Directional inertial porous resistance (radiator core): pressure drop per length
    c * 0.5 |u| u, normal coefficient c_n, tangential c_t (flow straightening). Implicit."""
    n = idx.shape[0]
    for m in prange(n):
        I = idx[m, 0] + 2
        J = idx[m, 1] + 2
        K = idx[m, 2] + 2
        ux, uy, uz = u[I, J, K], v[I, J, K], w[I, J, K]
        nx_, ny_, nz_ = nrm[m, 0], nrm[m, 1], nrm[m, 2]
        un = ux * nx_ + uy * ny_ + uz * nz_
        tx, ty, tz = ux - un * nx_, uy - un * ny_, uz - un * nz_
        sp = math.sqrt(ux * ux + uy * uy + uz * uz)
        fn = 1.0 / (1.0 + dt * c_n[m] * 0.5 * sp)
        ft = 1.0 / (1.0 + dt * c_t[m] * 0.5 * sp)
        nux = un * fn * nx_ + tx * ft
        nuy = un * fn * ny_ + ty * ft
        nuz = un * fn * nz_ + tz * ft
        acc[m, 0] += weight * (nux - ux)
        acc[m, 1] += weight * (nuy - uy)
        acc[m, 2] += weight * (nuz - uz)
        u[I, J, K] = nux
        v[I, J, K] = nuy
        w[I, J, K] = nuz


# ============================================================================ diagnostics
@njit(parallel=True, cache=True)
def cfl_rate(U, V, W, dxs, dys, dzs):
    """max over cells of |u|/dx + |v|/dy + |w|/dz (face velocities, cell-max)."""
    nx, ny, nz = U.shape[0] - 1, V.shape[1] - 1, W.shape[2] - 1
    best = np.zeros(nx)
    for i in prange(nx):
        b = 0.0
        for j in range(ny):
            for k in range(nz):
                a = (max(abs(U[i, j, k]), abs(U[i + 1, j, k])) / dxs[i]
                     + max(abs(V[i, j, k]), abs(V[i, j + 1, k])) / dys[j]
                     + max(abs(W[i, j, k]), abs(W[i, j, k + 1])) / dzs[k])
                if a > b:
                    b = a
        best[i] = b
    return best.max()


@njit(parallel=True, cache=True)
def trilinear(q, xcp, ycp, zcp, pts, out):
    """Interpolate a padded cell field at points (n, 3) (ghosts must be filled)."""
    n = pts.shape[0]
    for m in prange(n):
        x, y, z = pts[m, 0], pts[m, 1], pts[m, 2]
        i = np.searchsorted(xcp, x) - 1
        j = np.searchsorted(ycp, y) - 1
        k = np.searchsorted(zcp, z) - 1
        i = min(max(i, 0), xcp.shape[0] - 2)
        j = min(max(j, 0), ycp.shape[0] - 2)
        k = min(max(k, 0), zcp.shape[0] - 2)
        tx = min(max((x - xcp[i]) / (xcp[i + 1] - xcp[i]), 0.0), 1.0)
        ty = min(max((y - ycp[j]) / (ycp[j + 1] - ycp[j]), 0.0), 1.0)
        tz = min(max((z - zcp[k]) / (zcp[k + 1] - zcp[k]), 0.0), 1.0)
        c00 = q[i, j, k] * (1 - tx) + q[i + 1, j, k] * tx
        c10 = q[i, j + 1, k] * (1 - tx) + q[i + 1, j + 1, k] * tx
        c01 = q[i, j, k + 1] * (1 - tx) + q[i + 1, j, k + 1] * tx
        c11 = q[i, j + 1, k + 1] * (1 - tx) + q[i + 1, j + 1, k + 1] * tx
        c0 = c00 * (1 - ty) + c10 * ty
        c1 = c01 * (1 - ty) + c11 * ty
        out[m] = c0 * (1 - tz) + c1 * tz


# ============================================================================ sharp immersed boundary
@njit(inline="always")
def spalding_uplus(yp, kappa, B):
    """u+ from y+ by inverting Spalding's law (Newton)."""
    if yp <= 0.0:
        return 0.0
    eb = math.exp(-kappa * B)
    up = yp if yp < 5.0 else math.log(yp) / kappa + B
    up = min(up, yp)
    for _ in range(40):
        ku = kappa * up
        e = math.exp(min(ku, 50.0))
        f = up + eb * (e - 1.0 - ku - 0.5 * ku * ku - ku * ku * ku / 6.0) - yp
        df = 1.0 + eb * kappa * (e - 1.0 - ku - 0.5 * ku * ku)
        dn = f / df
        up -= dn
        if up < 0.0:
            up = 0.0
        if abs(dn) < 1e-10 * (1.0 + up):
            break
    return up


@njit(parallel=True, cache=True)
def ib_reconstruct(u, v, w, base, frac, nrm, dist, yprobe, us, wallfn, nu, target, utau_out):
    """Target velocity at each forcing point from a probe at wall distance yprobe along the
    normal: normal component linear in wall distance; tangential component linear (laminar)
    or from the law of the wall through the probe value (wallfn = 1)."""
    n = base.shape[0]
    for m in prange(n):
        i, j, k = base[m, 0], base[m, 1], base[m, 2]
        tx, ty, tz = frac[m, 0], frac[m, 1], frac[m, 2]
        vals = np.zeros(3)
        for c in range(3):
            q = u if c == 0 else (v if c == 1 else w)
            c00 = q[i, j, k] * (1 - tx) + q[i + 1, j, k] * tx
            c10 = q[i, j + 1, k] * (1 - tx) + q[i + 1, j + 1, k] * tx
            c01 = q[i, j, k + 1] * (1 - tx) + q[i + 1, j, k + 1] * tx
            c11 = q[i, j + 1, k + 1] * (1 - tx) + q[i + 1, j + 1, k + 1] * tx
            vals[c] = (c00 * (1 - ty) + c10 * ty) * (1 - tz) + (c01 * (1 - ty) + c11 * ty) * tz
        wx = vals[0] - us[m, 0]
        wy = vals[1] - us[m, 1]
        wz = vals[2] - us[m, 2]
        nx_, ny_, nz_ = nrm[m, 0], nrm[m, 1], nrm[m, 2]
        wn = wx * nx_ + wy * ny_ + wz * nz_
        tx_, ty_, tz_ = wx - wn * nx_, wy - wn * ny_, wz - wn * nz_
        wt = math.sqrt(tx_ * tx_ + ty_ * ty_ + tz_ * tz_)
        d = dist[m]
        yp = yprobe[m]
        ratio = d / yp
        ft = ratio
        utau = 0.0
        if wt > 1e-12:
            if wallfn == 1:
                utau = spalding_utau(wt, yp, nu, 0.41, 5.2)
                upl = spalding_uplus(d * utau / nu, 0.41, 5.2)
                ft = min(utau * upl / wt, 1.0)
            else:
                utau = math.sqrt(nu * wt / yp)
        utau_out[m] = utau
        target[m, 0] = us[m, 0] + wn * ratio * nx_ + ft * tx_
        target[m, 1] = us[m, 1] + wn * ratio * ny_ + ft * ty_
        target[m, 2] = us[m, 2] + wn * ratio * nz_ + ft * tz_


@njit(parallel=True, cache=True)
def apply_targets(u, v, w, idx, target, acc, weight):
    n = idx.shape[0]
    for m in prange(n):
        I = idx[m, 0] + 2
        J = idx[m, 1] + 2
        K = idx[m, 2] + 2
        du = target[m, 0] - u[I, J, K]
        dv = target[m, 1] - v[I, J, K]
        dw = target[m, 2] - w[I, J, K]
        u[I, J, K] = target[m, 0]
        v[I, J, K] = target[m, 1]
        w[I, J, K] = target[m, 2]
        acc[m, 0] += weight * du
        acc[m, 1] += weight * dv
        acc[m, 2] += weight * dw


@njit(parallel=True, cache=True)
def wall_nut(nut, idx, dist, src, utau, nu, kappa, a_plus):
    """Mixing-length eddy viscosity in the near-wall layer, kappa u_tau y (1 - exp(-y+/A+))^2,
    so the resolved shear carries the wall stress into the forcing layer."""
    n = idx.shape[0]
    for m in prange(n):
        ut = utau[src[m]]
        y = dist[m]
        yp = y * ut / nu
        damp = 1.0 - math.exp(-yp / a_plus)
        val = kappa * ut * y * damp * damp
        i, j, k = idx[m, 0], idx[m, 1], idx[m, 2]
        if val > nut[i, j, k]:
            nut[i, j, k] = val


# ============================================================================ fused advection-diffusion
@njit(inline="always")
def _flux_face_x(q, u_f, nu, xcp, xf, lim, f, nx, J, K):
    L = f + 1
    R = f + 2
    if f == 0 or f == nx:
        qf = 0.5 * (q[L, J, K] + q[R, J, K])
    elif u_f >= 0.0:
        qf = _face_value(q[L - 1, J, K], q[L, J, K], q[R, J, K], xcp[L - 1], xcp[L], xcp[R], xf[f], lim)
    else:
        qf = _face_value(q[R + 1, J, K], q[R, J, K], q[L, J, K], xcp[R + 1], xcp[R], xcp[L], xf[f], lim)
    nf = 0.5 * (nu[L, J, K] + nu[R, J, K])
    return u_f * qf - nf * (q[R, J, K] - q[L, J, K]) / (xcp[R] - xcp[L])


@njit(inline="always")
def _flux_face_y(q, v_f, nu, ycp, yf, lim, f, ny, I, K):
    L = f + 1
    R = f + 2
    if f == 0 or f == ny:
        qf = 0.5 * (q[I, L, K] + q[I, R, K])
    elif v_f >= 0.0:
        qf = _face_value(q[I, L - 1, K], q[I, L, K], q[I, R, K], ycp[L - 1], ycp[L], ycp[R], yf[f], lim)
    else:
        qf = _face_value(q[I, R + 1, K], q[I, R, K], q[I, L, K], ycp[R + 1], ycp[R], ycp[L], yf[f], lim)
    nf = 0.5 * (nu[I, L, K] + nu[I, R, K])
    return v_f * qf - nf * (q[I, R, K] - q[I, L, K]) / (ycp[R] - ycp[L])


@njit(inline="always")
def _flux_face_z(q, w_f, nu, zcp, zf, lim, f, nz, I, J):
    L = f + 1
    R = f + 2
    if f == 0 or f == nz:
        qf = 0.5 * (q[I, J, L] + q[I, J, R])
    elif w_f >= 0.0:
        qf = _face_value(q[I, J, L - 1], q[I, J, L], q[I, J, R], zcp[L - 1], zcp[L], zcp[R], zf[f], lim)
    else:
        qf = _face_value(q[I, J, R + 1], q[I, J, R], q[I, J, L], zcp[R + 1], zcp[R], zcp[L], zf[f], lim)
    nf = 0.5 * (nu[I, J, L] + nu[I, J, R])
    return w_f * qf - nf * (q[I, J, R] - q[I, J, L]) / (zcp[R] - zcp[L])


@njit(parallel=True, cache=True)
def adv_diff_rhs(u, v, w, U, V, W, nu, xcp, ycp, zcp, xf, yf, zf, dxs, dys, dzs, lim, ru, rv, rw):
    """-div(flux) for all three velocity components in one pass. Each face flux is evaluated
    by both of its cells with identical arithmetic, so the scheme stays exactly conservative."""
    nx, ny, nz = ru.shape
    for i in prange(nx):
        I = i + 2
        for j in range(ny):
            J = j + 2
            for k in range(nz):
                K = k + 2
                uw, ue = U[i, j, k], U[i + 1, j, k]
                vs, vn = V[i, j, k], V[i, j + 1, k]
                wb, wt = W[i, j, k], W[i, j, k + 1]
                ix, iy, iz = 1.0 / dxs[i], 1.0 / dys[j], 1.0 / dzs[k]
                for c in range(3):
                    q = u if c == 0 else (v if c == 1 else w)
                    r = (-(_flux_face_x(q, ue, nu, xcp, xf, lim, i + 1, nx, J, K)
                           - _flux_face_x(q, uw, nu, xcp, xf, lim, i, nx, J, K)) * ix
                         - (_flux_face_y(q, vn, nu, ycp, yf, lim, j + 1, ny, I, K)
                            - _flux_face_y(q, vs, nu, ycp, yf, lim, j, ny, I, K)) * iy
                         - (_flux_face_z(q, wt, nu, zcp, zf, lim, k + 1, nz, I, J)
                            - _flux_face_z(q, wb, nu, zcp, zf, lim, k, nz, I, J)) * iz)
                    if c == 0:
                        ru[i, j, k] = r
                    elif c == 1:
                        rv[i, j, k] = r
                    else:
                        rw[i, j, k] = r


# ============================================================================ eddy-viscosity transpose term
@njit(inline="always")
def _dq(q, a, I, J, K, xcp, ycp, zcp):
    """Central derivative of padded q along axis a at padded cell (I, J, K)."""
    if a == 0:
        return (q[I + 1, J, K] - q[I - 1, J, K]) / (xcp[I + 1] - xcp[I - 1])
    if a == 1:
        return (q[I, J + 1, K] - q[I, J - 1, K]) / (ycp[J + 1] - ycp[J - 1])
    return (q[I, J, K + 1] - q[I, J, K - 1]) / (zcp[K + 1] - zcp[K - 1])


@njit(inline="always")
def _tflux(u, v, w, nut, a, i_comp, LI, LJ, LK, RI, RJ, RK, xcp, ycp, zcp):
    """nu_t (d u_a / d x_i) on the face between padded cells L and R (normal a)."""
    qa = u if a == 0 else (v if a == 1 else w)
    nf = 0.5 * (nut[LI, LJ, LK] + nut[RI, RJ, RK])
    if nf == 0.0:
        return 0.0
    if i_comp == a:
        cp = xcp if a == 0 else (ycp if a == 1 else zcp)
        d = (qa[RI, RJ, RK] - qa[LI, LJ, LK]) / ((cp[RI] - cp[LI]) if a == 0 else ((cp[RJ] - cp[LJ]) if a == 1 else (cp[RK] - cp[LK])))
    else:
        d = 0.5 * (_dq(qa, i_comp, LI, LJ, LK, xcp, ycp, zcp) + _dq(qa, i_comp, RI, RJ, RK, xcp, ycp, zcp))
    return nf * d


@njit(parallel=True, cache=True)
def sgs_transpose(u, v, w, nut, xcp, ycp, zcp, dxs, dys, dzs, ru, rv, rw):
    """Adds div(nu_t (grad u)^T) so the eddy stress is 2 nu_t S (zero for rigid rotation).
    nut is padded with zero-gradient ghosts; boundary faces carry no transpose flux."""
    nx, ny, nz = ru.shape
    for i in prange(nx):
        I = i + 2
        for j in range(ny):
            J = j + 2
            for k in range(nz):
                K = k + 2
                for c in range(3):
                    acc = 0.0
                    # x faces
                    if i + 1 < nx:
                        acc += _tflux(u, v, w, nut, 0, c, I, J, K, I + 1, J, K, xcp, ycp, zcp) / dxs[i]
                    if i > 0:
                        acc -= _tflux(u, v, w, nut, 0, c, I - 1, J, K, I, J, K, xcp, ycp, zcp) / dxs[i]
                    if j + 1 < ny:
                        acc += _tflux(u, v, w, nut, 1, c, I, J, K, I, J + 1, K, xcp, ycp, zcp) / dys[j]
                    if j > 0:
                        acc -= _tflux(u, v, w, nut, 1, c, I, J - 1, K, I, J, K, xcp, ycp, zcp) / dys[j]
                    if k + 1 < nz:
                        acc += _tflux(u, v, w, nut, 2, c, I, J, K, I, J, K + 1, xcp, ycp, zcp) / dzs[k]
                    if k > 0:
                        acc -= _tflux(u, v, w, nut, 2, c, I, J, K - 1, I, J, K, xcp, ycp, zcp) / dzs[k]
                    if c == 0:
                        ru[i, j, k] += acc
                    elif c == 1:
                        rv[i, j, k] += acc
                    else:
                        rw[i, j, k] += acc


@njit(parallel=True, cache=True)
def base_ghosts_scalar(q, base):
    """Ghosts set so every boundary-face average (ghost + interior) / 2 equals ``base``
    (eddy viscosity acts on interior faces only; boundary faces see the molecular value)."""
    nx, ny, nz = q.shape[0] - 4, q.shape[1] - 4, q.shape[2] - 4
    for j in prange(ny):
        for k in range(nz):
            q[1, j + 2, k + 2] = 2 * base - q[2, j + 2, k + 2]
            q[0, j + 2, k + 2] = q[1, j + 2, k + 2]
            q[nx + 2, j + 2, k + 2] = 2 * base - q[nx + 1, j + 2, k + 2]
            q[nx + 3, j + 2, k + 2] = q[nx + 2, j + 2, k + 2]
    for i in prange(nx):
        for k in range(nz):
            q[i + 2, 1, k + 2] = 2 * base - q[i + 2, 2, k + 2]
            q[i + 2, 0, k + 2] = q[i + 2, 1, k + 2]
            q[i + 2, ny + 2, k + 2] = 2 * base - q[i + 2, ny + 1, k + 2]
            q[i + 2, ny + 3, k + 2] = q[i + 2, ny + 2, k + 2]
    for i in prange(nx):
        for j in range(ny):
            q[i + 2, j + 2, 1] = 2 * base - q[i + 2, j + 2, 2]
            q[i + 2, j + 2, 0] = q[i + 2, j + 2, 1]
            q[i + 2, j + 2, nz + 2] = 2 * base - q[i + 2, j + 2, nz + 1]
            q[i + 2, j + 2, nz + 3] = q[i + 2, j + 2, nz + 2]


@njit(parallel=True, cache=True)
def ib_cells_slip(u, v, w, idx, chi, us, nrm, acc, weight):
    """Penalization for wall-modeled flow: fully solid cells (chi = 1) take the body velocity;
    cells straddling the surface only lose the wall-normal relative velocity (no penetration),
    their tangential velocity is left to the wall-stress model."""
    n = idx.shape[0]
    for m in prange(n):
        I = idx[m, 0] + 2
        J = idx[m, 1] + 2
        K = idx[m, 2] + 2
        c = chi[m]
        rx = us[m, 0] - u[I, J, K]
        ry = us[m, 1] - v[I, J, K]
        rz = us[m, 2] - w[I, J, K]
        if c < 1.0:
            nx_, ny_, nz_ = nrm[m, 0], nrm[m, 1], nrm[m, 2]
            rn = rx * nx_ + ry * ny_ + rz * nz_
            rx, ry, rz = rn * nx_, rn * ny_, rn * nz_
        du, dv, dw = c * rx, c * ry, c * rz
        u[I, J, K] += du
        v[I, J, K] += dv
        w[I, J, K] += dw
        acc[m, 0] += weight * du
        acc[m, 1] += weight * dv
        acc[m, 2] += weight * dw
