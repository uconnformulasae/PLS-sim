"""Read SolidWorks .SLDPRT / .SLDASM files without SolidWorks.

A SolidWorks 2015+ file is a list of named, deflate-compressed streams. This reads
  * the feature tree with its driving dimensions (swXmlContents/KeyWords),
  * the component list of an assembly with each instance's placement (COMPINSTANCETREE),
  * the display tessellation SolidWorks saves with the file: one triangle mesh per part
    (FaceTessellations in an assembly, DisplayLists in a part), in meters,
  * the preview image.
The tessellation is the mesh SolidWorks draws on screen (chord error ~0.01-0.1 mm on these
parts): good for dimensions, areas, volumes and CFD, not a substitute for a STEP file when exact
surfaces matter. Parts of an assembly are returned in their own part axes; ``Component.place``
moves points into assembly axes.

Usage (from the repository root):
  python tools/cad/sw_read.py "633-01-17IC Nood.SLDPRT"                    summary
  python tools/cad/sw_read.py data/cad/Rotor_Corner_Assembly.SLDASM --stl out_dir   one binary STL per part (mm)
  python tools/cad/sw_read.py part.SLDPRT --preview preview.png
  python tools/cad/sw_read.py "A0-17EV Full Car Model.SLDASM" --profile ct17-ev.png --color "#2dd4bf"
                                                                       side-view line drawing (Garage picture)

From Python:
  from tools.cad.sw_read import SwFile
  f = SwFile("Rotor_Corner_Assembly.SLDASM")
  f.dimensions()            # {feature: {dimension: text}}
  f.components()            # [Component(name, file, matrix, suppressed, hidden)] as listed (sub-assembly axes)
  f.instances()             # every part instance placed in the top assembly's axes
  f.side_profile("car.png") # side-view line drawing from the saved meshes
  f.meshes()                # {part name: Mesh(tris (n,3,3) [m], faces [(points, normals)])}
"""
from __future__ import annotations

import argparse
import re
import struct
import sys
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

_MARK = b"\x14\x00\x06\x00\x08\x00"          # start of a stream record
_F3 = struct.pack("<3I", 12, 100, 2)         # header of a float32 xyz array (followed by its count)


@dataclass
class Component:
    """One instance in an assembly."""
    name: str                     # part name (file stem)
    file: str                     # path the assembly references
    matrix: np.ndarray            # 4x4, row-vector convention: p_asm = p_part @ M[:3, :3] + M[3, :3]
    suppressed: bool = False
    hidden: bool = False
    instance: int = 1

    def place(self, pts):
        return np.asarray(pts, float) @ self.matrix[:3, :3] + self.matrix[3, :3]


@dataclass
class Mesh:
    """Tessellation of one part: ``tris`` (n, 3, 3) outward-wound, meters. ``faces`` keeps the CAD
    faces apart: a list of (triangles (k, 3, 3), vertex normals (m, 3), points (m, 3))."""
    name: str
    tris: np.ndarray
    faces: list = field(default_factory=list)

    @property
    def points(self):
        return self.tris.reshape(-1, 3)

    def bounds(self):
        p = self.points
        return p.min(0), p.max(0)

    def area(self):
        return float(tri_area(self.tris).sum())

    def volume(self):
        """Enclosed volume (meaningful for a closed solid only)."""
        t = self.tris
        return float(np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])).sum() / 6.0)

    def placed(self, comp: Component):
        R = comp.matrix[:3, :3]
        t = comp.place(self.tris.reshape(-1, 3)).reshape(-1, 3, 3)
        if np.linalg.det(R) < 0:
            t = t[:, ::-1]
        return Mesh(self.name, t, [(comp.place(a.reshape(-1, 3)).reshape(-1, 3, 3), n @ R, comp.place(p))
                                   for a, n, p in self.faces])

    def write_stl(self, path, scale=1000.0):
        """Binary STL; ``scale`` 1000 writes millimeters (what SolidWorks exports by default)."""
        write_stl(path, self.tris * scale, self.name)


def tri_area(tris):
    return 0.5 * np.linalg.norm(np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), axis=1)


def write_stl(path, tris, name="part"):
    tris = np.asarray(tris, "<f4")
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    n = np.divide(n, ln, out=np.zeros_like(n), where=ln > 0)
    rec = np.zeros(len(tris), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    rec["n"], rec["v"] = n, tris
    with open(path, "wb") as fh:
        fh.write(name.encode("ascii", "replace")[:80].ljust(80, b" "))
        fh.write(struct.pack("<I", len(tris)))
        fh.write(rec.tobytes())


# ----------------------------------------------------------------------------- container
def read_streams(path) -> dict:
    """{stream name: bytes}. The last copy of a stream in the file wins (older copies are stale)."""
    d = Path(path).read_bytes()
    out, i = {}, 0
    while True:
        i = d.find(_MARK, i)
        if i < 0:
            break
        if i + 26 > len(d):
            break
        _crc, _f, csz, _usz, nlen = struct.unpack_from("<5I", d, i + 6)
        if 0 < nlen <= 300 and i + 26 + nlen + csz <= len(d):
            raw = d[i + 26:i + 26 + nlen]
            name = bytes(((b << 4) & 0xF0) | (b >> 4) for b in raw).decode("latin1")   # nibble-swapped
            if name.isprintable():
                try:
                    out[name] = zlib.decompress(d[i + 26 + nlen:i + 26 + nlen + csz], -15)
                except zlib.error:
                    pass
        i += 1
    if not out:
        raise ValueError(f"{path}: no SolidWorks streams found (needs a SolidWorks 2015 or newer file)")
    return out


def _strips_to_tris(L, P, N):
    """Triangle strips (lengths L over points P) -> (k, 3, 3), wound to agree with the vertex normals N."""
    out, o = [], 0
    for l in L:
        l = int(l)
        if l >= 3:
            i = o + np.arange(l - 2)
            t = np.stack([P[i], P[i + 1], P[i + 2]], axis=1)
            nn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
            flip = np.einsum("ij,ij->i", nn, N[i] + N[i + 1] + N[i + 2]) < 0
            t[flip] = t[flip][:, ::-1]
            out.append(t[np.linalg.norm(nn, axis=1) > 0])
        o += l
    return np.concatenate(out) if out else np.zeros((0, 3, 3))


def _faces(buf, lo, hi):
    """CAD faces between byte offsets: each is [strip lengths][points][normals]."""
    faces, i = [], lo
    while True:
        i = buf.find(_F3, i, hi)
        if i < 0:
            break
        n = struct.unpack_from("<I", buf, i + 12)[0]
        j = i + 16 + 12 * n
        if n == 0 or j + 16 + 12 * n > hi or buf[j:j + 12] != _F3 or struct.unpack_from("<I", buf, j + 12)[0] != n:
            i += 1
            continue
        P = np.frombuffer(buf, "<f4", 3 * n, i + 16).reshape(n, 3).astype(float)
        N = np.frombuffer(buf, "<f4", 3 * n, j + 16).reshape(n, 3).astype(float)
        L = None
        for k in range(1, n // 3 + 2):                 # the strip-length array sits just before the points
            h = i - 16 - 4 * k
            if h < lo:
                break
            if struct.unpack_from("<4I", buf, h) == (4, 8, 2, k):
                v = np.frombuffer(buf, "<u4", k, h + 16)
                if int(v.sum()) == n:
                    L = v
                    break
        if L is not None:
            faces.append((_strips_to_tris(L, P, N), N, P))
        i = j + 16 + 12 * n
    return faces


def _mesh(name, faces):
    tris = np.concatenate([f[0] for f in faces]) if faces else np.zeros((0, 3, 3))
    return Mesh(name, tris, faces)


class SwFile:
    def __init__(self, path):
        self.path = Path(path)
        self.streams = read_streams(self.path)
        self.is_assembly = "swXmlContents/COMPINSTANCETREE" in self.streams

    # ---------------------------------------------------------------- metadata
    def _xml(self, name):
        raw = self.streams.get(name)
        if not raw:
            return None
        return ET.fromstring(raw.decode("utf-8", "ignore").strip().lstrip("﻿"))

    def dimensions(self) -> dict:
        """{feature name: {dimension name: text as shown in SolidWorks}} for features that have any.
        Values are in the document's units (not stored here: inches on the UConn parts)."""
        root = self._xml("swXmlContents/KeyWords")
        out = {}
        for el in (root if root is not None else []):
            dims = {d.get("Name"): (d.text or "") for d in el.findall("Dimension")}
            if dims:
                out[el.get("Name")] = dims
        return out

    def features(self) -> list:
        root = self._xml("swXmlContents/KeyWords")
        return [(el.tag, el.get("Name"), el.get("Type")) for el in (root if root is not None else [])]

    def material(self):
        root = self._xml("swXmlContents/KeyWords")
        for el in (root if root is not None else []):
            if el.tag == "Configuration" and el.get("Material"):
                m = el.get("Material")
                return None if "not specified" in m else m
        return None

    def components(self) -> list:
        """Instances of an assembly, in tree order (empty for a part)."""
        root = self._xml("swXmlContents/COMPINSTANCETREE")
        if root is None:
            return []
        ns = {"s": "http://www.solidworks.com/sw2003/schema"}
        files = {f.get("id"): f.get("swPath") for f in root.iterfind(".//s:swFile", ns)}
        model_file = {m.get("id"): files.get(m.get("swFileRef")) for m in root.iterfind(".//s:swModel", ns)}
        out = []
        for r in root.iterfind(".//s:swReference", ns):
            M = np.array(r.get("swTransform").split(), float).reshape(4, 4)
            out.append(Component(r.get("swComponentName"), model_file.get(r.get("swModelRef"), ""), M,
                                 r.get("swSuppressed") == "YES", r.get("swHidden") == "YES",
                                 int(r.get("swReferenceNumber", 1))))
        return out

    def instances(self, visible_only=False) -> list:
        """Every part instance with its placement in the top assembly's axes, sub-assemblies walked through.

        COMPINSTANCETREE lists each model once with its own references in its own axes (swModelList); the
        top assembly is the configuration's model. A part inside a sub-assembly is placed by its matrix
        times the sub-assembly's, and is hidden or suppressed when anything above it is. Falls back to the
        flat ``components()`` list for a file without that structure."""
        root = self._xml("swXmlContents/COMPINSTANCETREE")
        if root is None:
            return []
        ns = "{http://www.solidworks.com/sw2003/schema}"
        ml, cl = root.find(ns + "swModelList"), root.find(ns + "swConfigurationList")
        if ml is None or cl is None or not len(cl) or cl[0].get("swModelRef") is None:
            return [c for c in self.components() if not (visible_only and (c.hidden or c.suppressed))]
        files = {f.get("id"): f.get("swPath") for f in root.iterfind(f".//{ns}swFile")}
        models = {m.get("id"): m for m in ml}
        out = []

        def walk(mid, W, hidden, suppressed, depth):
            if depth > 32 or mid not in models:
                return
            for r in models[mid].findall(ns + "swReference"):
                M = np.array(r.get("swTransform").split(), float).reshape(4, 4) @ W
                h, sp = hidden or r.get("swHidden") == "YES", suppressed or r.get("swSuppressed") == "YES"
                sub = r.get("swModelRef")
                if sub in models and models[sub].findall(ns + "swReference"):
                    walk(sub, M, h, sp, depth + 1)
                elif not (visible_only and (h or sp)):
                    name = r.get("swComponentName") or (models[sub].get("swName") if sub in models else None) or ""
                    out.append(Component(name, files.get(models.get(sub, r).get("swFileRef"), ""), M,
                                         sp, h, int(r.get("swReferenceNumber", 1))))

        walk(cl[0].get("swModelRef"), np.eye(4), False, False, 0)
        return out

    def preview_png(self):
        return self.streams.get("PreviewPNG")

    # ---------------------------------------------------------------- geometry
    def meshes(self) -> dict:
        """{part name: Mesh} in part axes, meters. A part file gives one mesh under its own name."""
        tess = [k for k in self.streams if k.startswith("FaceTessellations/") and not k.endswith("Directory")]
        if not self.is_assembly or not tess:
            buf = self.streams.get("Contents/DisplayLists", b"")
            faces = _faces(buf, 0, len(buf))
            if not faces:
                raise ValueError(f"{self.path.name}: no display tessellation saved in the file "
                                 "(open it in SolidWorks, rebuild, save - or export an STL)")
            return {self.path.stem: _mesh(self.path.stem, faces)}
        # big assemblies spread the parts over several FaceTessellations streams: look in all of them
        ids = self._tess_directory()
        out = {}
        for k in sorted(tess):
            buf = self.streams[k]
            starts = sorted((buf.find(key), name) for name, key in ids.items() if name not in out and buf.find(key) >= 0)
            # a block id can also turn up inside the header of the block before it: keep the first of two hits that close
            starts = [st for i, st in enumerate(starts) if i == 0 or st[0] - starts[i - 1][0] >= 32]
            for (a, name), b in zip(starts, [s for s, _ in starts[1:]] + [len(buf)]):
                faces = _faces(buf, a, b)
                if faces:
                    out[name] = _mesh(name, faces)
        return out

    def _tess_directory(self) -> dict:
        """{part name: 8-byte block id} from FaceTessellations/Directory (first instance of each part)."""
        d = self.streams.get("FaceTessellations/Directory", b"")
        ents, i = [], 0
        while True:
            i = d.find(b"\xff\xfe\xff", i)
            if i < 0 or i + 4 > len(d):
                break
            n, o = d[i + 3], i + 4
            if n == 0xFF:                                # a name over 254 characters: 2-byte length
                n, o = int.from_bytes(d[i + 4:i + 6], "little"), i + 6
            name = d[o:o + 2 * n].decode("utf-16le", "ignore")
            j = d.find(b"\xff\xfe\xff", o + 2 * n)
            ents.append((name, d[o + 2 * n:j if j >= 0 else len(d)]))
            i = o + 2 * n
        out = {}
        for (name, rec), (nxt, nrec) in zip(ents, ents[1:]):
            # "<part>-<n>@<assembly>" followed by a block entry holding its index; the id is the
            # last 8 bytes of the instance record
            if "@" in name and len(rec) >= 28 and nxt and len(nrec) >= 4 and nrec[:4] != b"\xff\xff\xff\xff":
                # "<part>-<n>@<asm>", or for a part inside a sub-assembly "<sub>-1@<asm>/<part>-<n>@<sub>"
                part = re.sub(r"-\d+$", "", name.split("/")[-1].split("@")[0])
                out.setdefault(part, rec[20:28])
        return out

    def placed_meshes(self, visible_only=True) -> list:
        """[(Component, Mesh in assembly axes)] for every instance with a saved tessellation."""
        meshes = self.meshes()
        out = []
        for c in self.instances():
            if c.name in meshes and not c.suppressed and not (visible_only and c.hidden):
                out.append((c, meshes[c.name].placed(c)))
        return out

    def side_profile(self, path, color="#ee6921", width=1100, stroke=0.0029, flip=False, render_width=3300):
        """Draw the assembly's side view as a line drawing (``side_profile`` below) and save it as a PNG."""
        tris = [m.tris for _, m in self.placed_meshes(visible_only=True)]
        if not tris:
            raise ValueError(f"{self.path.name}: no saved display meshes to draw (needs an assembly saved with its "
                             "tessellation; export a drawing as PDF instead)")
        img = side_profile(np.concatenate(tris), color=color, width=width, stroke=stroke, flip=flip, render_width=render_width)
        img.save(path)
        return img


# ----------------------------------------------------------------------------- side-view line drawing
def _raster(U, V, D, N, W, H):
    """Z-buffer: nearest depth and its triangle's normal per pixel (numba when installed)."""
    zb = np.full((H, W), -1e9)
    nb = np.zeros((H, W, 3))
    for t in range(U.shape[0]):
        x0, x1, x2 = U[t, 0], U[t, 1], U[t, 2]
        y0, y1, y2 = V[t, 0], V[t, 1], V[t, 2]
        den = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(den) < 1e-12:
            continue
        a, b = max(0, int(np.floor(min(x0, x1, x2)))), min(W - 1, int(np.ceil(max(x0, x1, x2))))
        c, d = max(0, int(np.floor(min(y0, y1, y2)))), min(H - 1, int(np.ceil(max(y0, y1, y2))))
        for py in range(c, d + 1):
            for px in range(a, b + 1):
                X, Y = px + 0.5, py + 0.5
                l0 = ((y1 - y2) * (X - x2) + (x2 - x1) * (Y - y2)) / den
                l1 = ((y2 - y0) * (X - x2) + (x0 - x2) * (Y - y2)) / den
                l2 = 1.0 - l0 - l1
                if l0 < 0 or l1 < 0 or l2 < 0:
                    continue
                z = l0 * D[t, 0] + l1 * D[t, 1] + l2 * D[t, 2]
                if z > zb[py, px]:
                    zb[py, px] = z
                    nb[py, px, 0], nb[py, px, 1], nb[py, px, 2] = N[t, 0], N[t, 1], N[t, 2]
    return zb, nb


try:                                                # ~100x faster; a full car is millions of triangles
    import numba
    _raster = numba.njit(cache=True)(_raster)
except ImportError:                                 # pragma: no cover
    pass


def profile_edges(tris, render_width=3300, length_axis=None, up_axis=1, depth_tol=0.02, crease_deg=40.0, pad=20):
    """Lines of a side view of triangles (n, 3, 3), meters: outline, depth steps and creases.

    The view looks across the car: the length axis (default: the longer of x and z) runs left to
    right with its low end on the left, ``up_axis`` points up. Returns a bool image (True on a line)."""
    T = np.asarray(tris, float)
    P = T.reshape(-1, 3)
    if length_axis is None:
        ext = P.max(0) - P.min(0)
        length_axis = 2 if ext[2] >= ext[0] else 0
    depth_axis = 3 - length_axis - up_axis
    lo, hi = P.min(0), P.max(0)
    s = (render_width - 2 * pad) / (hi[length_axis] - lo[length_axis])
    H = int((hi[up_axis] - lo[up_axis]) * s) + 2 * pad
    U = (T[:, :, length_axis] - lo[length_axis]) * s + pad
    V = (hi[up_axis] - T[:, :, up_axis]) * s + pad
    D = T[:, :, depth_axis]
    N = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    nl = np.linalg.norm(N, axis=1)
    N[nl > 0] /= nl[nl > 0, None]
    zb, nb = _raster(np.ascontiguousarray(U), np.ascontiguousarray(V), np.ascontiguousarray(D), N, render_width, H)
    bg = zb < -1e8
    cos_t = np.cos(np.radians(crease_deg))
    E = np.zeros(zb.shape, bool)
    for dy, dx in ((0, 1), (1, 0)):
        a = (slice(0, zb.shape[0] - dy), slice(0, zb.shape[1] - dx))
        c = (slice(dy, None), slice(dx, None))
        both = ~bg[a] & ~bg[c]
        step = np.abs(zb[a] - zb[c]) > depth_tol
        crease = np.abs((nb[a] * nb[c]).sum(-1)) < cos_t
        e = (bg[a] != bg[c]) | (both & step) | (both & ~step & crease)
        E[a] |= e
        E[c] |= e
    return E


def side_profile(tris, color="#ee6921", width=1100, stroke=0.0029, flip=False, render_width=3300, **kw):
    """The Garage's car picture: ``profile_edges`` in one color on a clear background, cropped to the car,
    ``width`` px wide, lines thickened to ``stroke`` x width (about 3 px at 1100). Returns a PIL RGBA image."""
    from PIL import Image, ImageFilter
    E = profile_edges(tris, render_width=render_width, **kw)
    ys, xs = np.nonzero(E)
    m = 30
    E = E[max(ys.min() - m, 0):ys.max() + m, max(xs.min() - m, 0):xs.max() + m]
    k = width / E.shape[1]
    # source px to add each side of the 2-px edge lines; calibrated so that, after scaling and anti-aliasing, the
    # weight measured as ink area / center-line length is ``stroke`` x width, as on the other Garage pictures
    r = max(0, int(round(stroke * width / k / 4)))
    img = Image.fromarray((E * 255).astype(np.uint8))
    if r:
        img = img.filter(ImageFilter.MaxFilter(2 * r + 1))
    if flip:
        img = img.transpose(Image.FLIP_LEFT_RIGHT)
    a = img.resize((width, round(E.shape[0] * k)), Image.LANCZOS)
    rgb = tuple(int(color.lstrip("#")[i:i + 2], 16) for i in (0, 2, 4))
    out = Image.new("RGBA", a.size, rgb + (0,))
    out.putalpha(a.point(lambda v: min(255, int(v * 1.3))))
    return out


# ----------------------------------------------------------------------------- CLI
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("file", type=Path)
    ap.add_argument("--stl", type=Path, help="folder to write one binary STL per part (part axes)")
    ap.add_argument("--stl-scale", type=float, default=1000.0, help="meters x this (default 1000 = mm)")
    ap.add_argument("--preview", type=Path, help="write the embedded preview PNG here")
    ap.add_argument("--profile", type=Path, help="draw the assembly's side view as a line drawing, write this PNG")
    ap.add_argument("--color", default="#ee6921", help="line color of --profile (Garage: IC #ee6921, EV #2dd4bf)")
    ap.add_argument("--flip", action="store_true", help="mirror --profile (the Garage shows every car nose left)")
    a = ap.parse_args(argv)

    f = SwFile(a.file)
    print(f"{a.file.name}: {'assembly' if f.is_assembly else 'part'}, {len(f.streams)} streams"
          + (f", material {f.material()}" if f.material() else ""))
    dims = f.dimensions()
    if dims:
        print("\nDimensions (document units):")
        for feat, d in dims.items():
            print(f"  {feat:<24s} " + "  ".join(f"{k}={v}" for k, v in d.items()))
    comps = f.components()
    if comps:
        print("\nComponents:")
        for c in comps:
            flag = " (suppressed)" if c.suppressed else " (hidden)" if c.hidden else ""
            print(f"  {c.name}-{c.instance:<3d} at {np.round(1e3 * c.matrix[3, :3], 2)} mm{flag}")
    meshes = f.meshes()
    print("\nMeshes (part axes):")
    for name, m in meshes.items():
        lo, hi = m.bounds()
        print(f"  {name:<40s} {len(m.faces):4d} faces {len(m.tris):6d} tris  size "
              f"{' x '.join(f'{1e3 * s:.1f}' for s in hi - lo)} mm  area {1e4 * m.area():.1f} cm^2  "
              f"volume {1e6 * m.volume():.1f} cm^3")
    if a.stl:
        a.stl.mkdir(parents=True, exist_ok=True)
        for name, m in meshes.items():
            m.write_stl(a.stl / f"{name}.STL", a.stl_scale)
        print(f"\nWrote {len(meshes)} STL file(s) to {a.stl}")
    if a.profile:
        img = f.side_profile(a.profile, color=a.color, flip=a.flip)
        print(f"Wrote {a.profile} ({img.width} x {img.height})")
    if a.preview and f.preview_png():
        a.preview.write_bytes(f.preview_png())
        print(f"Wrote {a.preview}")


if __name__ == "__main__":
    sys.exit(main())
