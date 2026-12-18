"""Airfoil sections and multi-element wings.

Sections come from the NACA 4-digit equations or from a coordinate file (Selig or Lednicer
.dat, as downloaded from the UIUC airfoil database) - drop the real FX 76-MP-120, GOE 448 and
Ah 74-7-6 files into ``configs/airfoils/`` and name them in the config.

Wing convention (car axes: x rearward, z up): an element's ``angle_deg`` is the angle of its
chord above horizontal with the trailing edge up. Downforce wings are built inverted (suction
side down), so a larger angle gives more downforce.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from . import mesh as M


def naca4(code: str, n: int = 80, closed_te: bool = True) -> np.ndarray:
    """Closed polygon (x, z) in chord units, from the upper trailing edge round the leading
    edge to the lower trailing edge (cosine spacing)."""
    code = str(code).zfill(4)
    m = int(code[0]) / 100.0
    p = int(code[1]) / 10.0
    t = int(code[2:]) / 100.0
    beta = np.linspace(0, np.pi, n)
    x = 0.5 * (1 - np.cos(beta))
    a4 = -0.1036 if closed_te else -0.1015
    yt = 5 * t * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x ** 2 + 0.2843 * x ** 3 + a4 * x ** 4)
    if m > 0 and p > 0:
        yc = np.where(x < p, m / p ** 2 * (2 * p * x - x ** 2), m / (1 - p) ** 2 * ((1 - 2 * p) + 2 * p * x - x ** 2))
        dyc = np.where(x < p, 2 * m / p ** 2 * (p - x), 2 * m / (1 - p) ** 2 * (p - x))
    else:
        yc = np.zeros_like(x)
        dyc = np.zeros_like(x)
    th = np.arctan(dyc)
    xu, zu = x - yt * np.sin(th), yc + yt * np.cos(th)
    xl, zl = x + yt * np.sin(th), yc - yt * np.cos(th)
    upper = np.stack([xu[::-1], zu[::-1]], axis=1)          # TE -> LE
    lower = np.stack([xl[1:], zl[1:]], axis=1)              # LE -> TE
    poly = np.vstack([upper, lower])
    if closed_te:
        poly = poly[:-1]                                    # TE point appears once
    return poly


def read_dat(path, n: int | None = 120) -> np.ndarray:
    """Selig (TE -> upper -> LE -> lower -> TE) or Lednicer (counts line, upper LE->TE then
    lower LE->TE) coordinate file, normalized to unit chord, LE at the origin."""
    lines = [ln.split() for ln in Path(path).read_text().splitlines()[1:] if ln.strip()]
    vals = []
    for ln in lines:
        try:
            vals.append([float(ln[0]), float(ln[1])])
        except (ValueError, IndexError):
            continue
    a = np.array(vals)
    if a[0, 0] > 1.5:                                       # Lednicer: first row holds the point counts
        nu, nl = int(a[0, 0]), int(a[0, 1])
        up = a[1:1 + nu]
        lo = a[1 + nu:1 + nu + nl]
        a = np.vstack([up[::-1], lo[1:]])
    le = np.argmin(a[:, 0])
    a[:, 0] -= a[le, 0]
    a[:, 1] -= a[le, 1]
    a /= a[:, 0].max()
    if np.allclose(a[0], a[-1]):
        a = a[:-1]
    if n is not None:
        a = _resample(a, n)
    return a


def _resample(poly, n):
    """Resample a closed section to n points per surface with cosine spacing in x."""
    le = np.argmin(poly[:, 0])
    up = poly[:le + 1][::-1]          # LE -> TE
    lo = poly[le:]                    # LE -> TE
    x = 0.5 * (1 - np.cos(np.linspace(0, np.pi, n)))
    zu = np.interp(x, up[:, 0], up[:, 1])
    zl = np.interp(x, lo[:, 0], lo[:, 1])
    return np.vstack([np.stack([x[::-1], zu[::-1]], 1), np.stack([x[1:-1], zl[1:-1]], 1)])


def section(spec, n=80, base_dir=None) -> np.ndarray:
    """spec: 'naca6412' / '6412' or a path to a .dat file."""
    s = str(spec).lower().replace(" ", "")
    if s.startswith("naca"):
        s = s[4:]
    if s.isdigit() and len(s) == 4:
        return naca4(s, n)
    p = Path(spec)
    if not p.is_absolute() and base_dir is not None:
        p = Path(base_dir) / p
    return read_dat(p, n)


def place_element(poly, chord, angle_deg, le_xz, inverted=True, thickness_scale=1.0):
    """Scale, invert (downforce) and rotate a unit section; returns (x, z) polygon in car axes."""
    p = np.asarray(poly, float).copy()
    p[:, 1] *= thickness_scale
    if inverted:
        p[:, 1] *= -1
    p *= chord
    a = np.radians(angle_deg)
    x = p[:, 0] * np.cos(a) - p[:, 1] * np.sin(a)
    z = p[:, 0] * np.sin(a) + p[:, 1] * np.cos(a)
    return np.stack([x + le_xz[0], z + le_xz[1]], axis=1)


def trailing_edge(poly_xz):
    """Trailing edge of a placed section (sections from naca4 / read_dat start at the TE)."""
    return np.asarray(poly_xz)[0]


def leading_edge(poly_xz):
    """Point of a placed section farthest from its trailing edge."""
    p = np.asarray(poly_xz)
    return p[np.argmax(np.linalg.norm(p - p[0], axis=1))]


def build_wing(elements, span, y_center=0.0, name="wing", base_dir=None, n=80):
    """Multi-element wing. elements: list of dicts with
        section, chord, angle_deg, and either le: [x, z] (absolute) or gap/overlap (m) relative
        to the previous element's trailing edge (flap leading edge = TE + (-overlap, +gap)).
    Returns (list of meshes, list of placed (x, z) polygons)."""
    meshes, polys = [], []
    prev = None
    y0, y1 = y_center - 0.5 * span, y_center + 0.5 * span
    for i, e in enumerate(elements):
        sec = section(e["section"], n, base_dir)
        if "le" in e:
            le = np.asarray(e["le"], float)
        else:
            te = trailing_edge(prev)
            le = te + np.array([-float(e.get("overlap", 0.01)), float(e.get("gap", 0.012))])
        poly = place_element(sec, float(e["chord"]), float(e["angle_deg"]), le, e.get("inverted", True),
                             float(e.get("thickness_scale", 1.0)))
        meshes.append(M.extrude_polygon(poly, y0, y1, name=f"{name}_el{i}"))
        polys.append(poly)
        prev = poly
    return meshes, polys
