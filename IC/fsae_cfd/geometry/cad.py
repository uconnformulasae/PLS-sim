"""CAD assemblies (SolidWorks "save assembly as STL", one file per part) -> closed CFD parts.

The exports are in the assembly's own axes and units, and the wing elements are thin hollow
skins (0.5-1 mm carbon, open at the span ends) that a CFD grid cannot see. So each assembly in
the config's ``cad`` block is

  1. mapped to car axes (``axes``, ``scale``) and placed with ``anchor`` (e.g. the lowest point of
     the front wing at the measured ground clearance) or, for CAD drawn in the car's own datum,
     ``origin`` (car position of the CAD origin),
  2. turned into closed solids per part ``kind``:
       skin   hollow wing skin -> its outer section, extruded (or lofted) across its span
       solid  already a closed solid (plates, swan necks): used as it is
       tube   hollow round tube -> closed cylinder on its axis
       shell  open bodywork skin (nose cone, body panel) -> closed solid: its outline at stations
              along the car, each closed across the open side
  3. mirrored about the car centerline where the export is one half (``mirror``).

Fasteners, spars, inserts and bungs inside the skins are simply not listed.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from . import mesh as M

AXES = {"x": 0, "y": 1, "z": 2}


# ---------------------------------------------------------------------------- axes and placement
def axes_matrix(axes):
    """3x3 matrix taking assembly coordinates to car axes. ``axes`` lists, for car x, y, z, the
    assembly axis it comes from, e.g. ["-z", "-x", "+y"]. Must be a rotation (no mirror)."""
    R = np.zeros((3, 3))
    for i, a in enumerate(axes):
        a = a.strip()
        sign = -1.0 if a.startswith("-") else 1.0
        R[i, AXES[a.lstrip("+-").lower()]] = sign
    if not np.isclose(np.linalg.det(R), 1.0):
        raise ValueError(f"cad axes {axes} mirror the part (determinant {np.linalg.det(R):+.0f}); use a rotation")
    return R


def anchor_shift(meshes: dict, anchor: dict):
    """Translation putting the assembly at its car position. ``anchor``: per car axis
    [mode, value] or [mode, value, part_name]; mode min / max / mid of the bounding box (of every
    part, or of the named one) goes to ``value``."""
    t = np.zeros(3)
    for ax, spec in (anchor or {}).items():
        mode, value = spec[0], float(spec[1])
        ms = [meshes[spec[2]]] if len(spec) > 2 else list(meshes.values())
        lo = min(m.bounds()[0][AXES[ax]] for m in ms)
        hi = max(m.bounds()[1][AXES[ax]] for m in ms)
        ref = {"min": lo, "max": hi, "mid": 0.5 * (lo + hi)}[mode]
        t[AXES[ax]] = value - ref
    return t


# ---------------------------------------------------------------------------- sections
def slice_loops(mesh: M.TriMesh, axis: int, pos: float, tol: float = 1e-7):
    """Closed polylines where the plane ``axis = pos`` cuts the mesh; each (n, 2) in the other
    two axes (in x, y, z order)."""
    T = mesh.triangles
    d = T[:, :, axis] - pos
    d = np.where(d == 0.0, 1e-12, d)
    cut = (d.min(axis=1) < 0) & (d.max(axis=1) > 0)
    T, d = T[cut], d[cut]
    other = [a for a in range(3) if a != axis]
    segs = []
    for t, dd in zip(T, d):
        pts = []
        for i in range(3):
            j = (i + 1) % 3
            if (dd[i] < 0) != (dd[j] < 0):
                s = dd[i] / (dd[i] - dd[j])
                pts.append(t[i, other] + s * (t[j, other] - t[i, other]))
        if len(pts) == 2:
            segs.append(pts)
    if not segs:
        return []
    segs = np.asarray(segs)                                   # (m, 2, 2)
    key = np.round(segs.reshape(-1, 2) / tol).astype(np.int64)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    ends = inv.reshape(-1, 2)
    pts = np.zeros((inv.max() + 1, 2))
    pts[inv] = segs.reshape(-1, 2)
    nbr = {}
    for a, b in ends:
        if a != b:
            nbr.setdefault(a, []).append(b)
            nbr.setdefault(b, []).append(a)
    loops, seen = [], set()
    for start in nbr:
        if start in seen:
            continue
        loop, prev, cur = [start], None, start
        seen.add(start)
        while True:
            nxt = [n for n in nbr[cur] if n != prev and (n not in seen or n == start)]
            if not nxt or nxt[0] == start:
                break
            prev, cur = cur, nxt[0]
            seen.add(cur)
            loop.append(cur)
        if len(loop) >= 3:
            loops.append(pts[loop])
    return loops


def polygon_area(p):
    return 0.5 * np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1])


def outer_section(mesh: M.TriMesh, axis: int, pos: float):
    """The outer loop of the section at ``axis = pos`` (largest enclosed area), counter-clockwise."""
    loops = slice_loops(mesh, axis, pos)
    if not loops:
        raise ValueError(f"{mesh.name}: no section at axis {axis} = {pos:.4f}")
    p = max(loops, key=lambda q: abs(polygon_area(q)))
    return p if polygon_area(p) > 0 else p[::-1]


def _resample(p, n):
    """n points equally spaced along the closed polygon, starting at its point furthest along +x
    (first in-plane axis)."""
    p = np.roll(p, -int(np.argmax(p[:, 0])), axis=0)
    q = np.vstack([p, p[:1]])
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    u = np.linspace(0.0, s[-1], n, endpoint=False)
    return np.stack([np.interp(u, s, q[:, 0]), np.interp(u, s, q[:, 1])], axis=1)


# ---------------------------------------------------------------------------- solids
def solid_from_skin(mesh: M.TriMesh, axis: int = 1, name=None, n_stations: int = 7, n_pts: int = 240,
                    tol: float = 2e-4):
    """Closed solid from a hollow wing skin whose span runs along ``axis``: the outer section,
    extruded when it is the same along the span (within ``tol`` meters), otherwise lofted through
    ``n_stations`` sections. Ends trimmed obliquely (to a canted endplate) are squared off at the
    skin's full span. Returns (mesh, section polygon at mid-span in the other two axes)."""
    name = name or mesh.name
    lo, hi = mesh.bounds()[0][axis], mesh.bounds()[1][axis]
    span = hi - lo
    inset = min(1e-3, 0.02 * span)
    # irrational-ish fractions keep the cutting planes off mesh vertices
    fr = np.linspace(0.0, 1.0, n_stations) * 0.99731 + 0.00127
    ys = lo + inset + fr * (span - 2 * inset)
    raw = [outer_section(mesh, axis, y) for y in ys]
    # a skin trimmed obliquely at an end (to a canted endplate) gives a partial section there:
    # only stations with (nearly) the full section area describe the profile
    areas = np.array([polygon_area(q) for q in raw])
    full = areas >= 0.9 * np.median(areas)
    secs = [_resample(q, n_pts) for q, ok in zip(raw, full) if ok]
    ys_full = ys[full]
    k = len(secs) // 2
    mid = secs[k]
    dev = max(np.abs(s - mid).max() for s in secs)
    other = [a for a in range(3) if a != axis]

    def ring(sec, y):
        r = np.zeros((len(sec), 3))
        r[:, other[0]], r[:, other[1]], r[:, axis] = sec[:, 0], sec[:, 1], y
        return r

    if dev <= tol:
        poly = raw[int(np.flatnonzero(full)[k])]                # keep the CAD points (sharp edges)
        rings = [ring(poly, lo), ring(poly, hi)]                # full section out to both ends
    else:
        poly = mid
        rings = [ring(secs[0], lo)] + [ring(s, y) for s, y in zip(secs[1:-1], ys_full[1:-1])] + [ring(secs[-1], hi)]
    return M.loft(rings, name), poly


def components(mesh: M.TriMesh):
    """Connected pieces of a mesh (a skin exported as several bodies), largest first."""
    parent = np.arange(len(mesh.vertices))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b, c in mesh.faces:
        ra, rb, rc = find(a), find(b), find(c)
        parent[rb] = ra
        parent[rc] = ra
    root = np.array([find(i) for i in range(len(parent))])
    out = []
    for r in np.unique(root[mesh.faces[:, 0]]):
        F = mesh.faces[root[mesh.faces[:, 0]] == r]
        idx, inv = np.unique(F, return_inverse=True)
        out.append(M.TriMesh(mesh.vertices[idx], inv.reshape(-1, 3), mesh.name))
    return sorted(out, key=lambda m: -m.area())


def solid_from_skins(mesh: M.TriMesh, axis: int = 1, name=None, **kw):
    """solid_from_skin for every separate piece of the skin, merged into one part. Returns
    (mesh, section polygon of the largest piece)."""
    solids = [solid_from_skin(c, axis, name, **kw) for c in components(mesh)]
    return M.merge([m for m, _ in solids], name or mesh.name), solids[0][1]


def tube_from_shell(mesh: M.TriMesh, name=None, n: int = 12):
    """Closed cylinder on the axis of a (hollow) round tube: principal axis, end points and
    outer radius from its vertices."""
    V = mesh.vertices
    c = V.mean(axis=0)
    w, E = np.linalg.eigh(np.cov((V - c).T))
    a = E[:, -1]
    s = (V - c) @ a
    r = np.linalg.norm((V - c) - np.outer(s, a), axis=1).max()
    return M.tube(c + s.min() * a, c + s.max() * a, r, n=n, name=name or mesh.name)


def plane_points(mesh: M.TriMesh, axis: int, pos: float):
    """Points (n, 3) where the plane ``axis = pos`` cuts the mesh's triangle edges."""
    V, F = mesh.vertices, mesh.faces
    d = V[:, axis] - pos
    d = np.where(d == 0.0, 1e-12, d)          # a vertex exactly on the plane counts as just above it
    out = []
    for a, b in ((0, 1), (1, 2), (2, 0)):
        da, db = d[F[:, a]], d[F[:, b]]
        cut = (da * db) < 0
        t = (da[cut] / (da[cut] - db[cut]))[:, None]
        out.append(V[F[cut, a]] + t * (V[F[cut, b]] - V[F[cut, a]]))
    return np.vstack(out) if out else np.zeros((0, 3))


def _convex_hull(p):
    """Counter-clockwise convex hull of 2-D points (monotone chain)."""
    p = np.unique(np.round(p, 9), axis=0)
    if len(p) < 3:
        return p
    cross = lambda o, a, b: (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lower, upper = [], []
    for q in p:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], q) <= 0:
            lower.pop()
        lower.append(q)
    for q in p[::-1]:
        while len(upper) >= 2 and cross(upper[-2], upper[-1], q) <= 0:
            upper.pop()
        upper.append(q)
    return np.array(lower[:-1] + upper[:-1])


def _ring_by_angle(hull, n):
    """n points on a convex polygon at equal angles about its centroid (counter-clockwise from +u)."""
    a = polygon_area(hull)
    x, y = hull[:, 0], hull[:, 1]
    xn, yn = np.roll(x, -1), np.roll(y, -1)
    w = x * yn - xn * y
    c = np.array([np.sum((x + xn) * w), np.sum((y + yn) * w)]) / (6.0 * a)
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    d = np.stack([np.cos(th), np.sin(th)], 1)
    p0, e = hull - c, np.roll(hull, -1, axis=0) - hull
    out = np.empty((n, 2))
    for k in range(n):                       # ray c + s d meets edge p0 + u e
        den = d[k, 0] * e[:, 1] - d[k, 1] * e[:, 0]
        with np.errstate(divide="ignore", invalid="ignore"):
            sdist = (p0[:, 0] * e[:, 1] - p0[:, 1] * e[:, 0]) / den
            u = (p0[:, 0] * d[k, 1] - p0[:, 1] * d[k, 0]) / den
        ok = (np.abs(den) > 1e-14) & (u >= -1e-9) & (u <= 1 + 1e-9) & (sdist > 0)
        out[k] = c + sdist[ok].max() * d[k] if ok.any() else c
    return out


def solid_from_shell(mesh: M.TriMesh, axis: int = 0, name=None, n_stations: int = 48, n_pts: int = 96,
                     min_area: float = 1e-5):
    """Closed solid from an open bodywork skin (a nose cone, a body panel): at stations along
    ``axis`` the skin's cut is closed across its open side (the convex outline of the cut) and the
    rings are lofted. Stations are packed towards both ends, where the shape changes fastest; the
    ends are closed with a point on the end section. Returns (mesh, {"stations", "half_width",
    "z_bottom", "z_top"}) - the outline's size along the car, for checking against the body."""
    lo, hi = mesh.bounds()
    L = hi[axis] - lo[axis]
    s = 0.5 * (1 - np.cos(np.linspace(0, np.pi, n_stations + 2)[1:-1]))          # cosine spacing
    o = [a for a in range(3) if a != axis]
    rings, xs = [], []
    for x in lo[axis] + s * L:
        p = plane_points(mesh, axis, x)
        if len(p) < 3:
            continue
        hull = _convex_hull(p[:, o])
        if len(hull) < 3 or abs(polygon_area(hull)) < min_area:
            continue
        r2 = _ring_by_angle(hull, n_pts)
        ring = np.empty((n_pts, 3))
        ring[:, axis], ring[:, o[0]], ring[:, o[1]] = x, r2[:, 0], r2[:, 1]
        rings.append(ring)
        xs.append(x)
    if len(rings) < 2:
        raise ValueError(f"CAD shell '{name or mesh.name}': fewer than two usable sections along axis {axis}")

    def tip(ring, x_end):                    # the skin's own end, on the end section's center
        c = ring.mean(axis=0)
        c[axis] = x_end
        return c

    m = M.loft(rings, name or mesh.name, cap_points=(tip(rings[0], lo[axis]), tip(rings[-1], hi[axis])))
    R = np.array(rings)
    info = {"stations": np.array(xs), "half_width": 0.5 * (R[:, :, o[0]].max(1) - R[:, :, o[0]].min(1)),
            "z_bottom": R[:, :, o[1]].min(1), "z_top": R[:, :, o[1]].max(1)}
    return M.oriented(m), info


def mirrored(mesh: M.TriMesh, name):
    return M.oriented(mesh.mirrored_y(name))


# ---------------------------------------------------------------------------- assemblies
def _side_names(name, mesh, mirror):
    """Name for a part and (when mirrored) its copy: _r is the driver's right (+y)."""
    if not mirror:
        return name, None
    right = 0.5 * (mesh.bounds()[0][1] + mesh.bounds()[1][1]) >= 0.0
    return (f"{name}_r", f"{name}_l") if right else (f"{name}_l", f"{name}_r")


def load_assembly(spec: dict, folder):
    """One ``cad.assemblies`` entry -> ([(mesh, group)], {part name: section polygon (x, z)},
    info dict). See the module docstring for the keys."""
    folder = Path(folder)
    if spec.get("folder"):                               # an assembly may live in its own folder
        folder = Path(spec["folder"]) if Path(spec["folder"]).is_absolute() else folder / spec["folder"]
    R = axes_matrix(spec.get("axes", ["+x", "+y", "+z"]))
    scale = float(spec.get("scale", 1.0))
    prefix, suffix = spec.get("prefix", ""), spec.get("suffix", ".STL")
    raw = {}
    for p in spec["parts"]:
        f = folder / f"{prefix}{p['file']}{suffix}"
        if not f.exists():
            raise FileNotFoundError(f"CAD part '{p['name']}': {f} not found")
        m = M.read_stl(f, scale=scale, name=p["name"], weld_tol=float(spec.get("weld_tol", 1e-7)))
        m.vertices = m.vertices @ R.T
        raw[p["name"]] = m
    t = anchor_shift(raw, spec.get("anchor"))
    if spec.get("origin") is not None:                   # CAD modeled in the car's own datum: place its origin
        t = t + np.asarray(spec["origin"], float)
    group = spec["group"]
    mirror = spec.get("mirror", False)
    out, sections, info = [], {}, {"shift": t.tolist(), "parts": {}}
    for p in spec["parts"]:
        name, kind = p["name"], p.get("kind", "solid")
        m = raw[name].translated(t)
        if kind == "skin":
            m, poly = solid_from_skins(m, axis=1, name=name)
            sections[name] = poly
        elif kind == "tube":
            m = tube_from_shell(m, name=name)
        elif kind == "solid":
            m = M.oriented(m)
        elif kind == "shell":
            m, shell = solid_from_shell(m, axis=0, name=name, n_stations=int(p.get("stations", 48)))
            info.setdefault("shells", {})[name] = {k: v.tolist() for k, v in shell.items()}
        else:
            raise ValueError(f"CAD part '{name}': unknown kind '{kind}' (skin, solid, tube or shell)")
        if not m.is_watertight():
            raise ValueError(f"CAD part '{name}' is not a closed surface after '{kind}' processing")
        mir = bool(p.get("mirror", mirror is True or mirror == "all" or (isinstance(mirror, list) and name in mirror)))
        n0, n1 = _side_names(name, m, mir)
        m.name = n0
        out.append((m, p.get("group", group)))
        if mir:
            out.append((mirrored(m, n1), p.get("group", group)))
        lo, hi = m.bounds()
        info["parts"][name] = {"kind": kind, "mirrored": mir, "lo": lo.tolist(), "hi": hi.tolist()}
    return out, sections, info
