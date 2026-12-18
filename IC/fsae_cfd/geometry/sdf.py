"""Triangle mesh -> signed distance on the solver grid (negative inside).

Sign:     parity of crossings along vertical rays through every (x, y) column of cell centers
          (needs a closed mesh; rays are offset by a tiny irrational fraction of a cell so
          they never pass exactly through an edge or vertex).
Distance: exact point-triangle distance for cells within ``band`` of a triangle; further
          away the distance is clipped to +/- band (only the near-surface values and the sign
          are used by the immersed boundary).
Parts are combined by the minimum distance; the label of a cell is the part it is closest to.
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit

from ..solver.grid import Grid


@njit(cache=True)
def _raster_triangles(tris, lo, res, img):
    nu, nv = img.shape
    for t in range(tris.shape[0]):
        ax, ay = tris[t, 0, 0], tris[t, 0, 1]
        bx, by = tris[t, 1, 0], tris[t, 1, 1]
        cx, cy = tris[t, 2, 0], tris[t, 2, 1]
        det = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay)
        if abs(det) < 1e-18:
            continue
        i0 = max(int((min(ax, bx, cx) - lo[0]) / res) - 1, 0)
        i1 = min(int((max(ax, bx, cx) - lo[0]) / res) + 1, nu - 1)
        j0 = max(int((min(ay, by, cy) - lo[1]) / res) - 1, 0)
        j1 = min(int((max(ay, by, cy) - lo[1]) / res) + 1, nv - 1)
        for i in range(i0, i1 + 1):
            px = lo[0] + (i + 0.5) * res
            for j in range(j0, j1 + 1):
                py = lo[1] + (j + 0.5) * res
                l1 = ((bx - px) * (cy - py) - (cx - px) * (by - py)) / det
                l2 = ((cx - px) * (ay - py) - (ax - px) * (cy - py)) / det
                l3 = 1.0 - l1 - l2
                if l1 >= 0 and l2 >= 0 and l3 >= 0:
                    img[i, j] = 1


@njit(cache=True)
def _column_hits(tris, xc, yc, counts, store, zs):
    """Pass 1 (store=False): count crossings per column. Pass 2: write z of each crossing."""
    nx, ny = xc.shape[0], yc.shape[0]
    fill = np.zeros((nx, ny), np.int64)
    for t in range(tris.shape[0]):
        ax, ay, az = tris[t, 0, 0], tris[t, 0, 1], tris[t, 0, 2]
        bx, by, bz = tris[t, 1, 0], tris[t, 1, 1], tris[t, 1, 2]
        cx, cy, cz = tris[t, 2, 0], tris[t, 2, 1], tris[t, 2, 2]
        det = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay)
        if abs(det) < 1e-20:
            continue
        xmin, xmax = min(ax, bx, cx), max(ax, bx, cx)
        ymin, ymax = min(ay, by, cy), max(ay, by, cy)
        i0 = np.searchsorted(xc, xmin)
        i1 = np.searchsorted(xc, xmax)
        j0 = np.searchsorted(yc, ymin)
        j1 = np.searchsorted(yc, ymax)
        for i in range(i0, min(i1, nx)):
            px = xc[i]
            for j in range(j0, min(j1, ny)):
                py = yc[j]
                l1 = ((bx - px) * (cy - py) - (cx - px) * (by - py)) / det
                l2 = ((cx - px) * (ay - py) - (ax - px) * (cy - py)) / det
                l3 = 1.0 - l1 - l2
                if l1 >= 0.0 and l2 >= 0.0 and l3 >= 0.0:
                    if store:
                        zs[counts[i, j] + fill[i, j]] = l1 * az + l2 * bz + l3 * cz
                        fill[i, j] += 1
                    else:
                        counts[i, j] += 1


@njit(cache=True)
def _inside_from_hits(offsets, zs, zc, inside, odd):
    nx, ny = inside.shape[0], inside.shape[1]
    nz = zc.shape[0]
    for i in range(nx):
        for j in range(ny):
            a = offsets[i, j]
            b = offsets[i, j + 1] if j + 1 < ny else (offsets[i + 1, 0] if i + 1 < nx else zs.shape[0])
            n = b - a
            if n == 0:
                continue
            h = np.sort(zs[a:b])
            if n % 2 == 1:
                odd[0] += 1
                n -= 1
            for p in range(0, n, 2):
                z0, z1 = h[p], h[p + 1]
                k0 = np.searchsorted(zc, z0)
                k1 = np.searchsorted(zc, z1)
                for k in range(k0, min(k1, nz)):
                    inside[i, j, k] = True


@njit(inline="always")
def _pt_tri_dist2(px, py, pz, ax, ay, az, bx, by, bz, cx, cy, cz):
    """Squared distance from a point to a triangle (Ericson, Real-Time Collision Detection 5.1.5)."""
    abx, aby, abz = bx - ax, by - ay, bz - az
    acx, acy, acz = cx - ax, cy - ay, cz - az
    apx, apy, apz = px - ax, py - ay, pz - az
    d1 = abx * apx + aby * apy + abz * apz
    d2 = acx * apx + acy * apy + acz * apz
    if d1 <= 0.0 and d2 <= 0.0:
        qx, qy, qz = ax, ay, az
    else:
        bpx, bpy, bpz = px - bx, py - by, pz - bz
        d3 = abx * bpx + aby * bpy + abz * bpz
        d4 = acx * bpx + acy * bpy + acz * bpz
        if d3 >= 0.0 and d4 <= d3:
            qx, qy, qz = bx, by, bz
        else:
            vc = d1 * d4 - d3 * d2
            if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
                v = d1 / (d1 - d3)
                qx, qy, qz = ax + v * abx, ay + v * aby, az + v * abz
            else:
                cpx, cpy, cpz = px - cx, py - cy, pz - cz
                d5 = abx * cpx + aby * cpy + abz * cpz
                d6 = acx * cpx + acy * cpy + acz * cpz
                if d6 >= 0.0 and d5 <= d6:
                    qx, qy, qz = cx, cy, cz
                else:
                    vb = d5 * d2 - d1 * d6
                    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
                        w = d2 / (d2 - d6)
                        qx, qy, qz = ax + w * acx, ay + w * acy, az + w * acz
                    else:
                        va = d3 * d6 - d5 * d4
                        if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
                            w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
                            qx, qy, qz = bx + w * (cx - bx), by + w * (cy - by), bz + w * (cz - bz)
                        else:
                            den = 1.0 / (va + vb + vc)
                            v = vb * den
                            w = vc * den
                            qx = ax + abx * v + acx * w
                            qy = ay + aby * v + acy * w
                            qz = az + abz * v + acz * w
    dx, dy, dz = px - qx, py - qy, pz - qz
    return dx * dx + dy * dy + dz * dz


@njit(cache=True)
def _band_distance(tris, xc, yc, zc, band, d2):
    nx, ny, nz = d2.shape
    b2 = band * band
    for t in range(tris.shape[0]):
        ax, ay, az = tris[t, 0, 0], tris[t, 0, 1], tris[t, 0, 2]
        bx, by, bz = tris[t, 1, 0], tris[t, 1, 1], tris[t, 1, 2]
        cx, cy, cz = tris[t, 2, 0], tris[t, 2, 1], tris[t, 2, 2]
        i0 = np.searchsorted(xc, min(ax, bx, cx) - band)
        i1 = np.searchsorted(xc, max(ax, bx, cx) + band)
        j0 = np.searchsorted(yc, min(ay, by, cy) - band)
        j1 = np.searchsorted(yc, max(ay, by, cy) + band)
        k0 = np.searchsorted(zc, min(az, bz, cz) - band)
        k1 = np.searchsorted(zc, max(az, bz, cz) + band)
        for i in range(i0, min(i1, nx)):
            for j in range(j0, min(j1, ny)):
                for k in range(k0, min(k1, nz)):
                    if d2[i, j, k] <= 1e-30:
                        continue
                    v = _pt_tri_dist2(xc[i], yc[j], zc[k], ax, ay, az, bx, by, bz, cx, cy, cz)
                    if v < d2[i, j, k] and v < b2:
                        d2[i, j, k] = v


@njit(cache=True)
def _fraction_from_hits(offsets, zs, zf, ns, frac):
    """Accumulate the covered length of every sub-column into cell volume fractions.
    Sub-column (a, b) belongs to cell column (a // ns, b // ns)."""
    na, nb = offsets.shape
    nz = zf.shape[0] - 1
    w = 1.0 / (ns * ns)
    for a in range(na):
        for b in range(nb):
            s0 = offsets[a, b]
            s1 = offsets[a, b + 1] if b + 1 < nb else (offsets[a + 1, 0] if a + 1 < na else zs.shape[0])
            n = s1 - s0
            if n < 2:
                continue
            h = np.sort(zs[s0:s1])
            if n % 2 == 1:
                n -= 1
            i, j = a // ns, b // ns
            for p in range(0, n, 2):
                z0, z1 = h[p], h[p + 1]
                k0 = max(np.searchsorted(zf, z0) - 1, 0)
                k1 = min(np.searchsorted(zf, z1), nz)
                for k in range(k0, k1):
                    lo = max(z0, zf[k])
                    hi = min(z1, zf[k + 1])
                    if hi > lo:
                        frac[i, j, k] += w * (hi - lo) / (zf[k + 1] - zf[k])


def mesh_volume_fraction(grid: Grid, mesh, sub: int = 4, sl=None):
    """Fraction of every cell (in the block ``sl``) inside a closed mesh, from sub x sub vertical
    rays per cell column (exact in z). Captures sheets and edges thinner than a cell."""
    if sl is None:
        lo, hi = mesh.bounds()
        i0 = max(np.searchsorted(grid.xf, lo[0]) - 1, 0)
        i1 = min(np.searchsorted(grid.xf, hi[0]) + 1, grid.nx)
        j0 = max(np.searchsorted(grid.yf, lo[1]) - 1, 0)
        j1 = min(np.searchsorted(grid.yf, hi[1]) + 1, grid.ny)
        k0 = max(np.searchsorted(grid.zf, lo[2]) - 1, 0)
        k1 = min(np.searchsorted(grid.zf, hi[2]) + 1, grid.nz)
        sl = (slice(i0, i1), slice(j0, j1), slice(k0, k1))
    xf, yf, zf = grid.xf[sl[0].start:sl[0].stop + 1], grid.yf[sl[1].start:sl[1].stop + 1], grid.zf[sl[2].start:sl[2].stop + 1]
    t = (np.arange(sub) + 0.5) / sub
    xs = (xf[:-1, None] + np.diff(xf)[:, None] * t[None, :]).ravel() + math.pi * 1e-7 * grid.dx
    ys = (yf[:-1, None] + np.diff(yf)[:, None] * t[None, :]).ravel() + math.e * 1e-7 * grid.dy
    tris = np.ascontiguousarray(mesh.triangles)
    counts = np.zeros((len(xs), len(ys)), np.int64)
    _column_hits(tris, xs, ys, counts, False, np.zeros(1))
    offsets = np.zeros_like(counts)
    flat = counts.ravel()
    offsets.ravel()[1:] = np.cumsum(flat)[:-1]
    zs = np.zeros(max(int(flat.sum()), 1))
    _column_hits(tris, xs, ys, offsets, True, zs)
    frac = np.zeros((len(xf) - 1, len(yf) - 1, len(zf) - 1))
    _fraction_from_hits(offsets, zs, zf, sub, frac)
    return frac, sl


def mesh_sdf(grid: Grid, mesh, band: float, region=None):
    """Signed distance of one closed mesh on (a sub-block of) the grid.

    region: (i0, i1, j0, j1, k0, k1) index ranges to evaluate; defaults to the mesh bounding
    box expanded by the band. Returns (sdf_block, slices, n_odd_columns)."""
    lo, hi = mesh.bounds()
    if region is None:
        i0 = max(np.searchsorted(grid.xc, lo[0] - band) - 1, 0)
        i1 = min(np.searchsorted(grid.xc, hi[0] + band) + 1, grid.nx)
        j0 = max(np.searchsorted(grid.yc, lo[1] - band) - 1, 0)
        j1 = min(np.searchsorted(grid.yc, hi[1] + band) + 1, grid.ny)
        k0 = max(np.searchsorted(grid.zc, lo[2] - band) - 1, 0)
        k1 = min(np.searchsorted(grid.zc, hi[2] + band) + 1, grid.nz)
    else:
        i0, i1, j0, j1, k0, k1 = region
    sl = (slice(i0, i1), slice(j0, j1), slice(k0, k1))
    xc, yc, zc = grid.xc[i0:i1], grid.yc[j0:j1], grid.zc[k0:k1]
    shape = (len(xc), len(yc), len(zc))
    if min(shape) == 0:
        return np.zeros(shape), sl, 0
    tris = np.ascontiguousarray(mesh.triangles)
    # ray offsets: a tiny irrational shift so rays miss edges and vertices
    xr = xc + math.pi * 1e-7 * grid.dx
    yr = yc + math.e * 1e-7 * grid.dy
    counts = np.zeros((shape[0], shape[1]), np.int64)
    _column_hits(tris, xr, yr, counts, False, np.zeros(1))
    offsets = np.zeros_like(counts)
    flat = counts.ravel()
    offsets.ravel()[1:] = np.cumsum(flat)[:-1]
    zs = np.zeros(max(int(flat.sum()), 1))
    _column_hits(tris, xr, yr, offsets, True, zs)
    inside = np.zeros(shape, np.bool_)
    odd = np.zeros(1, np.int64)
    _inside_from_hits(offsets, zs, zc, inside, odd)
    d2 = np.full(shape, band * band)
    _band_distance(tris, xc, yc, zc, band, d2)
    d = np.sqrt(d2)
    d[inside] *= -1.0
    return d, sl, int(odd[0])


def voxelize(grid: Grid, parts, band_cells: float = 4.0, log=None, fractions: bool = False, sub: int = 4):
    """Combined signed distance and per-cell label for a list of meshes.

    Returns sdf (nx, ny, nz), labels (int16), info dict per part (volume from the mesh and from
    the voxels, odd-parity columns = mesh not closed). With ``fractions=True`` also the solid
    volume fraction of every cell (union of the parts, overlaps clipped at 1) as a 4th value."""
    h = max(grid.dx, grid.dy, grid.dzs.max())
    band = band_cells * h
    sdf = np.full(grid.shape, band)
    lab = np.zeros(grid.shape, np.int16)
    info = []
    vol = grid.volumes()
    vf = np.zeros(grid.shape) if fractions else None
    for p, m in enumerate(parts):
        if fractions:
            f, fsl = mesh_volume_fraction(grid, m, sub)
            vf[fsl] += f
        d, sl, odd = mesh_sdf(grid, m, band)
        cur = sdf[sl]
        better = d < cur
        cur[better] = d[better]
        lab[sl][better] = p
        info.append({"part": m.name, "triangles": len(m.faces), "mesh_volume_m3": m.volume(),
                     "voxel_volume_m3": float(vol[sl][d < 0].sum()), "open_columns": odd,
                     "watertight": m.is_watertight()})
        if log and odd > 3:
            log(f"warning: {m.name}: {odd} ray columns with an odd crossing count (mesh not closed?)")
    if fractions:
        np.clip(vf, 0.0, 1.0, out=vf)
        return sdf, lab, info, vf
    return sdf, lab, info
