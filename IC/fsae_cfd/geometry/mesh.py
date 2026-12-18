"""Closed triangle meshes: the one geometry representation in the package.

Parametric parts (lofted bodies, tires, extruded airfoils, plates, tubes) are generated as
watertight meshes, and CAD exports are read from STL, so every part goes through the same
mesh -> signed-distance path (sdf.py). Units: meters, outward-facing triangles.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class TriMesh:
    vertices: np.ndarray   # (V, 3)
    faces: np.ndarray      # (F, 3) int, counter-clockwise seen from outside
    name: str = "part"

    def __post_init__(self):
        self.vertices = np.ascontiguousarray(self.vertices, float)
        self.faces = np.ascontiguousarray(self.faces, np.int64)

    # ------------------------------------------------------------------ geometry
    @property
    def triangles(self):
        return self.vertices[self.faces]

    def face_normals(self, unit=True):
        t = self.triangles
        n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        if unit:
            n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-300
        return n

    def area(self):
        return 0.5 * np.linalg.norm(self.face_normals(unit=False), axis=1).sum()

    def volume(self):
        t = self.triangles
        return np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])).sum() / 6.0

    def centroid(self):
        t = self.triangles
        v = np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])) / 6.0
        c = t.sum(axis=1) / 4.0
        return (v[:, None] * c).sum(axis=0) / v.sum()

    def bounds(self):
        return self.vertices.min(axis=0), self.vertices.max(axis=0)

    def edge_counts(self):
        e = np.sort(np.concatenate([self.faces[:, [0, 1]], self.faces[:, [1, 2]], self.faces[:, [2, 0]]]), axis=1)
        _, counts = np.unique(e, axis=0, return_counts=True)
        return counts

    def is_watertight(self):
        return bool(np.all(self.edge_counts() == 2))

    def projected_area(self, axis=0, resolution=0.004, other=None):
        """Area of the silhouette seen along ``axis`` (frontal area for axis=0), by rasterizing
        the triangles on a grid of the given resolution."""
        return projected_area([self] + (other or []), axis, resolution)

    # ------------------------------------------------------------------ transforms
    def copy(self, name=None):
        return TriMesh(self.vertices.copy(), self.faces.copy(), name or self.name)

    def translated(self, t):
        m = self.copy()
        m.vertices += np.asarray(t, float)
        return m

    def rotated(self, R, about=(0.0, 0.0, 0.0)):
        m = self.copy()
        a = np.asarray(about, float)
        m.vertices = (m.vertices - a) @ np.asarray(R).T + a
        return m

    def scaled(self, s, about=(0.0, 0.0, 0.0)):
        m = self.copy()
        a = np.asarray(about, float)
        m.vertices = (m.vertices - a) * np.asarray(s, float) + a
        if np.prod(np.broadcast_to(np.asarray(s, float), 3)) < 0:
            m.faces = m.faces[:, ::-1].copy()
        return m

    def mirrored_y(self, name=None):
        m = self.copy(name)
        m.vertices[:, 1] *= -1
        m.faces = m.faces[:, ::-1].copy()
        return m

    def flipped(self):
        m = self.copy()
        m.faces = m.faces[:, ::-1].copy()
        return m

    # ------------------------------------------------------------------ io
    def to_stl(self, path):
        path = Path(path)
        n = self.face_normals()
        t = self.triangles.astype(np.float32)
        with open(path, "wb") as f:
            f.write(struct.pack("<80sI", self.name.encode()[:80].ljust(80, b" "), len(self.faces)))
            rec = np.zeros(len(self.faces), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
            rec["n"] = n
            rec["v"] = t
            f.write(rec.tobytes())
        return path


def merge(meshes, name="merged"):
    vs, fs, off = [], [], 0
    for m in meshes:
        vs.append(m.vertices)
        fs.append(m.faces + off)
        off += len(m.vertices)
    return TriMesh(np.vstack(vs), np.vstack(fs), name)


def read_stl(path, scale=1.0, name=None, weld_tol=1e-9):
    """Read a binary or ASCII STL (scale converts to meters, e.g. 0.001 for mm). Duplicate
    vertices are welded so watertightness can be checked."""
    path = Path(path)
    data = path.read_bytes()
    tris = None
    if len(data) >= 84:
        n = struct.unpack("<I", data[80:84])[0]
        if 84 + 50 * n == len(data):
            rec = np.frombuffer(data[84:], dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")], count=n)
            tris = rec["v"].astype(float)
    if tris is None:
        txt = data.decode(errors="ignore")
        vals = [list(map(float, ln.split()[1:4])) for ln in txt.splitlines() if ln.strip().startswith("vertex")]
        tris = np.array(vals, float).reshape(-1, 3, 3)
    tris *= scale
    v = tris.reshape(-1, 3)
    key = np.round(v / max(weld_tol, 1e-12)).astype(np.int64)
    _, idx, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    faces = inv.reshape(-1, 3)
    good = (faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])
    return TriMesh(v[idx], faces[good], name or path.stem)


def projected_area(meshes, axis=0, resolution=0.004):
    """Silhouette area of several meshes along an axis (union, so overlaps count once)."""
    ax = [a for a in range(3) if a != axis]
    tris = np.vstack([m.triangles[:, :, ax] for m in meshes])
    lo = tris.reshape(-1, 2).min(axis=0) - resolution
    hi = tris.reshape(-1, 2).max(axis=0) + resolution
    nu = int(np.ceil((hi[0] - lo[0]) / resolution))
    nv = int(np.ceil((hi[1] - lo[1]) / resolution))
    from .sdf import _raster_triangles
    img = np.zeros((nu, nv), np.uint8)
    _raster_triangles(tris, lo, resolution, img)
    return img.sum() * resolution * resolution


# ====================================================================== generators
def rotation(axis, angle_rad):
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    c, s = np.cos(angle_rad), np.sin(angle_rad)
    x, y, z = a
    return np.array([[c + x * x * (1 - c), x * y * (1 - c) - z * s, x * z * (1 - c) + y * s],
                     [y * x * (1 - c) + z * s, c + y * y * (1 - c), y * z * (1 - c) - x * s],
                     [z * x * (1 - c) - y * s, z * y * (1 - c) + x * s, c + z * z * (1 - c)]])


def _cap(ring_idx, center_idx, reverse):
    n = len(ring_idx)
    f = np.stack([np.full(n, center_idx), ring_idx, np.roll(ring_idx, -1)], axis=1)
    return f[:, ::-1] if reverse else f


def _newell(ring):
    r = np.asarray(ring, float)
    rn = np.roll(r, -1, axis=0)
    return np.array([np.sum((r[:, 1] - rn[:, 1]) * (r[:, 2] + rn[:, 2])),
                     np.sum((r[:, 2] - rn[:, 2]) * (r[:, 0] + rn[:, 0])),
                     np.sum((r[:, 0] - rn[:, 0]) * (r[:, 1] + rn[:, 1]))])


def loft(rings, name="loft", cap_ends=True, cap_points=None):
    """Closed mesh through a sequence of closed rings (each (n, 3), same n). Rings are
    re-ordered if needed so every face points outward. cap_points: optional (start, end)
    apex points for the end caps (default: ring centroids)."""
    rings = [np.asarray(r, float) for r in rings]
    direction = rings[-1].mean(axis=0) - rings[0].mean(axis=0)
    if np.dot(_newell(rings[0]), direction) < 0:
        rings = [r[::-1].copy() for r in rings]
    n = len(rings[0])
    V = np.vstack(rings)
    F = []
    for s in range(len(rings) - 1):
        a = s * n + np.arange(n)
        b = (s + 1) * n + np.arange(n)
        an, bn = np.roll(a, -1), np.roll(b, -1)
        F.append(np.stack([a, bn, b], axis=1))
        F.append(np.stack([a, an, bn], axis=1))
    F = np.vstack(F)
    if cap_ends:
        c0 = len(V)
        p0, p1 = cap_points if cap_points is not None else (rings[0].mean(axis=0), rings[-1].mean(axis=0))
        V = np.vstack([V, p0, p1])
        # rings run counter-clockwise about the loft direction: the start cap faces backwards
        F = np.vstack([F, _cap(np.arange(n), c0, reverse=True),
                       _cap((len(rings) - 1) * n + np.arange(n), c0 + 1, reverse=False)])
    return TriMesh(V, F, name)


def superellipse(n_pts, b, a, expo, yc=0.0, zc=0.0):
    """Points of |y/b|^e + |(z-zc)/a|^e = 1, counter-clockwise in the (y, z) plane."""
    t = np.linspace(0, 2 * np.pi, n_pts, endpoint=False)
    c, s = np.cos(t), np.sin(t)
    y = yc + b * np.sign(c) * np.abs(c) ** (2.0 / expo)
    z = zc + a * np.sign(s) * np.abs(s) ** (2.0 / expo)
    return y, z


def lofted_body(stations, n_ring=64, name="body", y_center=0.0):
    """Body through superellipse sections; stations: list of (x, half_width, z_bottom, z_top, exponent)."""
    rings = []
    for x, b, zb, zt, e in stations:
        y, z = superellipse(n_ring, max(b, 1e-4), max(0.5 * (zt - zb), 1e-4), e, y_center, 0.5 * (zt + zb))
        rings.append(np.stack([np.full(n_ring, x), y, z], axis=1))
    return loft(rings, name)


def box(lo, hi, name="box"):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    V = np.array([[lo[0], lo[1], lo[2]], [hi[0], lo[1], lo[2]], [hi[0], hi[1], lo[2]], [lo[0], hi[1], lo[2]],
                  [lo[0], lo[1], hi[2]], [hi[0], lo[1], hi[2]], [hi[0], hi[1], hi[2]], [lo[0], hi[1], hi[2]]])
    F = np.array([[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4],
                  [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]])
    return TriMesh(V, F, name)


def oriented_box(center, half, R, name="box"):
    m = box(-np.asarray(half, float), np.asarray(half, float), name)
    return m.rotated(R).translated(center)


def uv_sphere(center, radius, n_lat=24, n_lon=48, name="sphere", radii=None):
    """Sphere (or ellipsoid with radii=(rx, ry, rz)), poles on the x axis."""
    r = np.broadcast_to(np.asarray(radii if radii is not None else radius, float), 3)
    th = np.linspace(0, np.pi, n_lat + 1)[1:-1]
    ph = np.linspace(0, 2 * np.pi, n_lon, endpoint=False)
    rings = [np.stack([-r[0] * np.cos(t) * np.ones_like(ph), r[1] * np.sin(t) * np.cos(ph),
                       r[2] * np.sin(t) * np.sin(ph)], axis=1) for t in th]
    m = loft(rings, name, cap_points=(np.array([-r[0], 0, 0]), np.array([r[0], 0, 0])))
    return m.translated(center)


def revolve(profile_rz, n_theta=72, name="revolved"):
    """Solid of revolution about the local y axis from a closed (r, y) profile (r >= 0)."""
    th = np.linspace(0, 2 * np.pi, n_theta, endpoint=False)
    r, y = profile_rz[:, 0], profile_rz[:, 1]
    rings = []
    for t in th:
        rings.append(np.stack([r * np.cos(t), y, r * np.sin(t)], axis=1))
    # rings around theta, each ring is the profile: loft over theta, closing back to the start
    n = len(r)
    V = np.vstack(rings)
    F = []
    for s in range(n_theta):
        a = s * n + np.arange(n)
        b = ((s + 1) % n_theta) * n + np.arange(n)
        an, bn = np.roll(a, -1), np.roll(b, -1)
        F += [np.stack([a, bn, b], 1), np.stack([a, an, bn], 1)]
    m = TriMesh(V, np.vstack(F), name)
    if m.volume() < 0:
        m = m.flipped()
    return m


def tire(center, radius, width, rim_radius=None, shoulder=0.035, n_theta=96, name="tire"):
    """Closed tire + wheel body: rounded-shoulder tread, flat sidewalls (rim faces recessed
    slightly when rim_radius is given). Axis along y."""
    h = 0.5 * width
    sh = min(shoulder, h * 0.9, radius * 0.3)
    a = np.linspace(0, 0.5 * np.pi, 8)
    prof = [(0.0, -h + 0.0)]
    if rim_radius:
        prof += [(rim_radius * 0.6, -h + 0.012), (rim_radius, -h + 0.012), (rim_radius + 0.01, -h)]
    prof += [(radius - sh + sh * np.sin(t), -h + sh - sh * np.cos(t)) for t in a]
    prof += [(radius - sh + sh * np.cos(t), h - sh + sh * np.sin(t)) for t in a]
    if rim_radius:
        prof += [(rim_radius + 0.01, h), (rim_radius, h - 0.012), (rim_radius * 0.6, h - 0.012)]
    prof += [(0.0, h)]
    prof = np.array(prof)
    # profile must not repeat the axis points for the revolve; collapse r=0 points to tiny radius
    prof[:, 0] = np.maximum(prof[:, 0], 1e-4)
    return revolve(prof, n_theta, name).translated(center)


def extrude_polygon(poly_xz, y0, y1, name="extrusion"):
    """Prism from a closed polygon in the (x, z) plane between y0 and y1."""
    poly = np.asarray(poly_xz, float)
    # orientation: counter-clockwise in (x, z) seen from +y is clockwise seen from -y
    area = 0.5 * np.sum(poly[:, 0] * np.roll(poly[:, 1], -1) - np.roll(poly[:, 0], -1) * poly[:, 1])
    if area < 0:
        poly = poly[::-1]
    n = len(poly)
    r0 = np.stack([poly[:, 0], np.full(n, y0), poly[:, 1]], axis=1)
    r1 = np.stack([poly[:, 0], np.full(n, y1), poly[:, 1]], axis=1)
    m = loft([r0, r1], name)
    return m


def tube(p0, p1, radius, n=12, name="tube"):
    """Closed cylinder between two points."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    ax = p1 - p0
    L = np.linalg.norm(ax)
    ax /= L
    tmp = np.array([0, 0, 1.0]) if abs(ax[2]) < 0.9 else np.array([1.0, 0, 0])
    e1 = np.cross(ax, tmp)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(ax, e1)
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ring = radius * (np.cos(t)[:, None] * e1 + np.sin(t)[:, None] * e2)
    m = loft([p0 + ring, p1 + ring], name)
    return m


def oriented(mesh: TriMesh) -> TriMesh:
    """Make triangle orientation consistent across shared edges (breadth-first), then outward
    (positive volume). Useful for STL exports and assembled meshes."""
    F = mesh.faces.copy()
    nf = len(F)
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    fid = np.tile(np.arange(nf), 3)
    key = np.sort(e, axis=1)
    order = np.lexsort((key[:, 1], key[:, 0]))
    ks = key[order]
    same = np.all(ks[1:] == ks[:-1], axis=1)
    pairs = np.nonzero(same)[0]
    adj = [[] for _ in range(nf)]
    for p in pairs:
        a, b = order[p], order[p + 1]
        fa, fb = fid[a], fid[b]
        consistent = e[a, 0] == e[b, 1]          # shared edge must run in opposite directions
        adj[fa].append((fb, consistent))
        adj[fb].append((fa, consistent))
    flip = np.zeros(nf, bool)
    seen = np.zeros(nf, bool)
    for s in range(nf):
        if seen[s]:
            continue
        seen[s] = True
        stack = [s]
        while stack:
            f = stack.pop()
            for g, cons in adj[f]:
                if not seen[g]:
                    seen[g] = True
                    flip[g] = flip[f] if cons else (not flip[f])
                    stack.append(g)
    F[flip] = F[flip][:, ::-1]
    m = TriMesh(mesh.vertices, F, mesh.name)
    if m.volume() < 0:
        m = m.flipped()
    return m


def duct(outer_rings, inner_rings, name="duct"):
    """Closed hollow tube (open at both ends) between outer and inner loft rings."""
    outer = [np.asarray(r, float) for r in outer_rings]
    inner = [np.asarray(r, float) for r in inner_rings]
    S, n = len(outer), len(outer[0])
    V = np.vstack(outer + inner)
    F = []
    for base in (0, S * n):
        for s in range(S - 1):
            a = base + s * n + np.arange(n)
            b = base + (s + 1) * n + np.arange(n)
            an, bn = np.roll(a, -1), np.roll(b, -1)
            F += [np.stack([a, bn, b], 1), np.stack([a, an, bn], 1)]
    for s in (0, S - 1):
        o = s * n + np.arange(n)
        i = S * n + s * n + np.arange(n)
        on, inn = np.roll(o, -1), np.roll(i, -1)
        F += [np.stack([o, on, inn], 1), np.stack([o, inn, i], 1)]
    return oriented(TriMesh(V, np.vstack(F), name))
