"""Parametric full-car geometry (CT17-IC) from the YAML config, at any attitude.

Every part is a closed mesh with a ``group`` used for the force breakdown:
    front_wing, rear_wing, body, sidepods, driver, roll_hoop, frame, wheels, suspension.
The spaceframe's tubes come from the frame CAD (``frame`` block: tube list written by fsae_frame).
Whole CAD assemblies (the wings) come from the ``cad`` block (cad.py): SolidWorks STL exports
mapped to car axes, made solid and placed; an assembly with ``replaces`` takes the place of that
parametric group. Any single part can also be replaced by an STL already in car axes listed under
``stl_parts`` (same name), or new parts added the same way.

Attitude (``Attitude``): ride-height change at each axle (heave / pitch), roll and steer.
Sprung parts (body, wings, driver, sidepods, radiator) move with heave, pitch and roll; wheels
stay on the ground (front wheels steer); suspension links are left in place.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

from . import cad as C
from . import mesh as M
from .airfoils import build_wing

WHEELS = ("wheel_fl", "wheel_fr", "wheel_rl", "wheel_rr")


@dataclass
class Attitude:
    dz_front: float = 0.0       # ride-height change at the front axle [m], + = higher
    dz_rear: float = 0.0        # ride-height change at the rear axle [m], + = higher
    roll_deg: float = 0.0       # + = body leans with the right side down
    steer_fl_deg: float = 0.0   # road-wheel steer, + = towards the driver's left (left turn)
    steer_fr_deg: float = 0.0
    roll_axis_z: float = 0.07   # roll axis height [m] (between the CT17 roll centers)

    @property
    def pitch_deg(self):
        return 0.0  # informational; use pitch_rad(L)

    def pitch_rad(self, wheelbase):
        """+ = nose down."""
        return np.arctan2(self.dz_rear - self.dz_front, wheelbase)


@dataclass
class Part:
    mesh: M.TriMesh
    group: str
    sprung: bool = True

    @property
    def name(self):
        return self.mesh.name


@dataclass
class CarGeometry:
    parts: list
    wheels: dict                       # name -> {"center", "axis", "radius"}
    porous: list                       # [{"name", "mesh", "normal", "k_loss", "thickness"}]
    reference: dict
    attitude: Attitude
    config: dict
    wing_sections: dict = field(default_factory=dict)
    cad: dict = field(default_factory=dict)      # per CAD assembly: placement and part boxes

    @property
    def names(self):
        return [p.name for p in self.parts]

    @property
    def groups(self):
        return [p.group for p in self.parts]

    def bounds(self):
        lo = np.min([p.mesh.bounds()[0] for p in self.parts], axis=0)
        hi = np.max([p.mesh.bounds()[1] for p in self.parts], axis=0)
        return lo, hi

    def frontal_area(self, resolution=0.004, groups=None):
        ms = [p.mesh for p in self.parts if groups is None or p.group in groups]
        return M.projected_area(ms, axis=0, resolution=resolution)

    def wetted_area(self):
        return sum(p.mesh.area() for p in self.parts)

    def table(self):
        import pandas as pd
        rows = []
        for p in self.parts:
            lo, hi = p.mesh.bounds()
            rows.append({"part": p.name, "group": p.group, "triangles": len(p.mesh.faces),
                         "volume [L]": 1000 * p.mesh.volume(), "area [m^2]": p.mesh.area(),
                         "watertight": p.mesh.is_watertight(),
                         "x [m]": f"{lo[0]:.3f} .. {hi[0]:.3f}", "z [m]": f"{lo[2]:.3f} .. {hi[2]:.3f}"})
        return pd.DataFrame(rows)

    def to_stl(self, folder):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        return [p.mesh.to_stl(folder / f"{p.name}.stl") for p in self.parts]


def load_config(path_or_dict) -> dict:
    if isinstance(path_or_dict, dict):
        cfg = dict(path_or_dict)
        cfg.setdefault("_dir", ".")
        return cfg
    p = Path(path_or_dict)
    cfg = yaml.safe_load(p.read_text())
    cfg["_dir"] = str(p.parent)
    return cfg


# ---------------------------------------------------------------------------- transforms
def sprung_transform(att: Attitude, wheelbase: float):
    """Function mapping static sprung-body points to their position at this attitude."""
    pitch = att.pitch_rad(wheelbase)
    Rp = M.rotation([0, 1, 0], -pitch)          # rear up when dz_rear > dz_front
    Rr = M.rotation([1, 0, 0], -np.radians(att.roll_deg))
    zr = att.roll_axis_z

    def f(P):
        P = np.asarray(P, float)
        Q = P @ Rp.T                            # about the front-axle ground point
        Q[..., 2] += att.dz_front
        Q = (Q - [0.0, 0.0, zr]) @ Rr.T + [0.0, 0.0, zr]
        return Q
    return f


def _plate(spec, y0, y1, name):
    """Thin vertical plate between y0 and y1: a box from x/z ranges, or an (x, z) side profile."""
    if spec.get("profile"):
        return M.extrude_polygon(np.asarray(spec["profile"], float), y0, y1, name=name)
    return M.box((spec["x"][0], y0, spec["z"][0]), (spec["x"][1], y1, spec["z"][1]), name=name)


def _element_spans(sections, i, name):
    """(name, (y0, y1)) extrusion ranges of wing element i from a mirrored spanwise layout
    [{y: [a, b], elements: n}, ...] (a, b >= 0 on one side; element i present where n > i)."""
    iv = sorted((float(s["y"][0]), float(s["y"][1])) for s in sections if int(s["elements"]) > i)
    merged = []
    for a, b in iv:
        if merged and a <= merged[-1][1] + 1e-9:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    out = []
    for k, (a, b) in enumerate(merged):
        tag = "" if len(merged) == 1 else f"_s{k}"
        if a <= 1e-9:
            out.append((f"{name}{tag}", (-b, b)))
        else:
            out.append((f"{name}{tag}_l", (-b, -a)))
            out.append((f"{name}{tag}_r", (a, b)))
    return out


def _apply(m: M.TriMesh, f):
    out = m.copy()
    out.vertices = f(out.vertices)
    return out


# ---------------------------------------------------------------------------- builder
def build_car(config, attitude: Attitude | None = None, include=None, exclude=()) -> CarGeometry:
    cfg = load_config(config)
    att = attitude or Attitude()
    ref = cfg["reference"]
    L = float(ref["wheelbase"])
    base_dir = cfg.get("_dir", ".")
    parts: list[Part] = []

    # ---------------- wheels
    w = cfg["wheels"]
    R, Wd = float(w["radius"]), float(w["width"])
    zc = R - float(w.get("squash", 0.0))
    wheels = {}
    pos = {"wheel_fl": (0.0, -0.5 * ref["track_front"]), "wheel_fr": (0.0, 0.5 * ref["track_front"]),
           "wheel_rl": (L, -0.5 * ref["track_rear"]), "wheel_rr": (L, 0.5 * ref["track_rear"])}
    steer = {"wheel_fl": att.steer_fl_deg, "wheel_fr": att.steer_fr_deg, "wheel_rl": 0.0, "wheel_rr": 0.0}
    for name, (x, y) in pos.items():
        c = np.array([x, y, zc])
        m = M.tire((0, 0, 0), R, Wd, rim_radius=w.get("rim_radius"), name=name)
        Rz = M.rotation([0, 0, 1], np.radians(steer[name]))
        m = m.rotated(Rz).translated(c)
        wheels[name] = {"center": c, "axis": Rz @ np.array([0.0, 1.0, 0.0]), "radius": R - float(w.get("squash", 0.0)),
                        "rotating": bool(w.get("rotating", True))}
        parts.append(Part(m, "wheels", sprung=False))

    # ---------------- body
    b = cfg["body"]
    parts.append(Part(M.lofted_body([tuple(s) for s in b["stations"]], n_ring=72, name="body"), "body"))

    # ---------------- sidepods
    porous = []
    for sp in cfg.get("sidepods", []):
        x0, x1 = sp["x"]
        z0, z1 = sp["z"]
        yc_, hw = float(sp["y_center"]), float(sp["half_width"])
        xs = np.linspace(x0, x1, 7)
        # gentle taper: full section over the middle, 75 % at the ends
        taper = 0.75 + 0.25 * np.clip(np.sin(np.pi * (xs - x0) / (x1 - x0)), 0, 1) ** 0.5
        outer = []
        inner = []
        n = 48
        wall = float(sp.get("wall", 0.03))
        for x, t in zip(xs, taper):
            zm, a = 0.5 * (z0 + z1), 0.5 * (z1 - z0) * t
            y, z = M.superellipse(n, hw * t, a, 4.0, yc_, zm)
            outer.append(np.stack([np.full(n, x), y, z], 1))
            y, z = M.superellipse(n, hw * t - wall, a - wall, 4.0, yc_, zm)
            inner.append(np.stack([np.full(n, x), y, z], 1))
        if sp.get("duct", False):
            m = M.duct(outer, inner, name=sp["name"])
        else:
            m = M.loft(outer, name=sp["name"])
        parts.append(Part(m, "sidepods"))
        rad = cfg.get("radiator", {})
        if rad.get("enabled") and rad.get("sidepod") == sp["name"] and sp.get("duct", False):
            rx0, rx1 = rad["x"]
            t_mid = 0.75 + 0.25 * np.clip(np.sin(np.pi * (0.5 * (rx0 + rx1) - x0) / (x1 - x0)), 0, 1) ** 0.5
            hy = hw * t_mid - wall
            hz = 0.5 * (z1 - z0) * t_mid - wall
            core = M.box((rx0, yc_ - 0.92 * hy, 0.5 * (z0 + z1) - 0.92 * hz),
                         (rx1, yc_ + 0.92 * hy, 0.5 * (z0 + z1) + 0.92 * hz), name="radiator")
            porous.append({"name": "radiator", "mesh": core, "normal": np.array([1.0, 0, 0]),
                           "k_loss": float(rad["k_loss"]), "thickness": rx1 - rx0})

    # ---------------- driver
    d = cfg.get("driver")
    if d:
        parts.append(Part(M.uv_sphere(d["helmet_center"], d["helmet_radius"], 20, 40, name="helmet"), "driver"))
        parts.append(Part(M.uv_sphere(d["torso_center"], None, 16, 32, name="torso", radii=d["torso_radii"]), "driver"))

    # ---------------- roll hoop
    h = cfg.get("roll_hoop")
    if h:
        r = 0.5 * float(h["tube_diameter"])
        x, (zb, zt) = float(h["x"]), h["z"]
        bw, tw = float(h["base_half_width"]), float(h["top_half_width"])
        for s, nm in ((-1, "hoop_l"), (1, "hoop_r")):
            parts.append(Part(M.tube((x, s * bw, zb), (x, s * tw, zt), r, name=nm), "roll_hoop"))
        parts.append(Part(M.tube((x, -tw - r, zt), (x, tw + r, zt), r, name="hoop_top"), "roll_hoop"))

    # ---------------- wings
    sections = {}
    fw = cfg.get("front_wing")
    if fw:
        els = [dict(e) for e in fw["elements"]]
        els[0]["le"] = [float(fw["main_le_x"]), 0.10]
        meshes, polys = build_wing(els, float(fw["span"]), 0.0, "front_wing", base_dir)
        zmin = min(p[:, 1].min() for p in polys)
        dz = float(fw["ground_clearance"]) - zmin
        meshes = [m.translated((0, 0, dz)) for m in meshes]
        polys = [p + [0, dz] for p in polys]
        sections["front_wing"] = polys
        if fw.get("sections"):
            # spanwise layout: each element only over the sections that carry it (mirrored)
            for i, poly in enumerate(polys):
                for nm, (y0, y1) in _element_spans(fw["sections"], i, f"front_wing_el{i}"):
                    parts.append(Part(M.extrude_polygon(poly, y0, y1, name=nm), "front_wing"))
        else:
            for m in meshes:
                parts.append(Part(m, "front_wing"))
        ep = fw.get("endplate")
        if ep:
            t = float(ep["thickness"])
            for s, nm in ((-1, "fw_endplate_l"), (1, "fw_endplate_r")):
                yo = s * 0.5 * float(fw["span"])
                parts.append(Part(_plate(ep, min(yo, yo + s * t), max(yo, yo + s * t), nm), "front_wing"))
        fe = fw.get("fences")
        if fe:
            t = float(fe["thickness"])
            for k, yf in enumerate(fe["y"]):
                for s, side in ((-1, "l"), (1, "r")):
                    yo = s * float(yf)
                    parts.append(Part(_plate(fe, yo - 0.5 * t, yo + 0.5 * t, f"fw_fence{k}_{side}"), "front_wing"))
    rw = cfg.get("rear_wing")
    if rw:
        els = [dict(e) for e in rw["elements"]]
        els[0]["le"] = list(rw["main_le"])
        meshes, polys = build_wing(els, float(rw["span"]), 0.0, "rear_wing", base_dir)
        sections["rear_wing"] = polys
        for m in meshes:
            parts.append(Part(m, "rear_wing"))
        ep = rw.get("endplate")
        if ep:
            t = float(ep["thickness"])
            for s, nm in ((-1, "rw_endplate_l"), (1, "rw_endplate_r")):
                yo = s * 0.5 * float(rw["span"])
                parts.append(Part(M.box((ep["x"][0], min(yo, yo + s * t), ep["z"][0]),
                                        (ep["x"][1], max(yo, yo + s * t), ep["z"][1]), name=nm), "rear_wing"))
        st = rw.get("struts")
        if st:
            r = 0.5 * float(st["diameter"])
            for s, nm in ((-1, "rw_strut_l"), (1, "rw_strut_r")):
                parts.append(Part(M.tube((st["x"][1], s * st["y"], st["z"][0]), (st["x"][0], s * st["y"], st["z"][1]), r,
                                         name=nm), "rear_wing"))

    # ---------------- spaceframe tubes (fsae_frame tube list from the frame CAD), replace the parametric hoop
    fr = cfg.get("frame") or {}
    if fr.get("enabled", False):
        from fsae_frame.tubes import load_tubes
        fp = Path(fr["tubes"])
        if not fp.is_absolute():
            fp = Path(base_dir) / fp
        Rf = C.axes_matrix(fr.get("axes", ["+x", "+y", "+z"]))
        t0 = np.asarray(fr.get("origin", [0.0, 0.0, 0.0]), float)
        group = fr.get("group", "frame")
        if fr.get("replaces_roll_hoop", True):
            parts = [q for q in parts if q.group != "roll_hoop"]
        for i, tb in enumerate(load_tubes(fp)):
            if tb.length < float(fr.get("min_length", 0.01)):
                continue
            a, b = Rf @ tb.p0 + t0, Rf @ tb.p1 + t0
            parts.append(Part(M.tube(a, b, 0.5 * tb.drag_width, n=int(fr.get("sides", 10)), name=f"frame_{i:03d}"), group))

    # ---------------- suspension (unsprung links, left in place)
    sus = cfg.get("suspension", {})
    if sus.get("enabled", False):
        r = 0.5 * float(sus.get("tube_diameter", 0.016))
        for ax_name, xa, yt in (("f", 0.0, 0.5 * ref["track_front"]), ("r", L, 0.5 * ref["track_rear"])):
            for s, side in ((-1, "l"), (1, "r")):
                yo = s * (yt - 0.075)
                yi = s * 0.20
                links = {
                    "ua_fwd": ((xa - 0.13, yi, 0.30), (xa, yo, 0.31)),
                    "ua_aft": ((xa + 0.13, yi, 0.30), (xa, yo, 0.31)),
                    "la_fwd": ((xa - 0.15, yi, 0.12), (xa, s * (yt - 0.065), 0.10)),
                    "la_aft": ((xa + 0.15, yi, 0.12), (xa, s * (yt - 0.065), 0.10)),
                    "pull": ((xa + 0.02, s * (yt - 0.09), 0.29), (xa + 0.03, s * 0.22, 0.12)),
                    "tie": ((xa + 0.07 * (1 if ax_name == "f" else -1), yi, 0.15),
                            (xa + 0.07 * (1 if ax_name == "f" else -1), s * (yt - 0.07), 0.15)),
                }
                for ln, (a, bpt) in links.items():
                    parts.append(Part(M.tube(a, bpt, r, n=10, name=f"susp_{ax_name}{side}_{ln}"), "suspension", sprung=False))

    # ---------------- CAD replacements / additions
    for spec in cfg.get("stl_parts", []) or []:
        p = Path(spec["file"])
        if not p.is_absolute():
            p = Path(base_dir) / p
        m = M.oriented(M.read_stl(p, scale=float(spec.get("scale", 1.0)), name=spec["name"]))
        group = spec.get("group", "body")
        if spec["name"] in WHEELS:
            group = "wheels"
        parts = [q for q in parts if q.name != spec["name"]]
        parts.append(Part(m, group, sprung=bool(spec.get("sprung", spec["name"] not in WHEELS))))

    # ---------------- CAD assemblies (wings): replace the parametric group of the same name
    cad_info = {}
    cad = cfg.get("cad") or {}
    if cad.get("enabled", False):
        folder = Path(cad.get("folder", "."))
        if not folder.is_absolute():
            folder = Path(base_dir) / folder
        if not folder.is_dir():                          # CAD is kept off the public repo: keep the parametric parts
            warnings.warn(f"CAD folder {folder} not found: using the parametric wings and body", stacklevel=2)
            cad = {}
        for spec in cad.get("assemblies", []):
            if spec.get("enabled", True) is False:
                continue
            new, secs, info = C.load_assembly(spec, folder)
            if spec.get("replaces"):
                parts = [q for q in parts if q.group != spec["replaces"]]
                sections.pop(spec["replaces"], None)
            parts += [Part(m, g) for m, g in new]
            if secs:
                sections[spec["group"]] = list(secs.values())
            cad_info[spec["group"]] = info

    if include is not None:
        parts = [p for p in parts if p.group in include or p.name in include]
    parts = [p for p in parts if p.group not in exclude and p.name not in exclude]

    # ---------------- attitude
    f = sprung_transform(att, L)
    if att.dz_front != 0 or att.dz_rear != 0 or att.roll_deg != 0:
        parts = [Part(_apply(p.mesh, f), p.group, p.sprung) if p.sprung else p for p in parts]
        for z in porous:
            z["mesh"] = _apply(z["mesh"], f)
            Rp = M.rotation([0, 1, 0], -att.pitch_rad(L))
            z["normal"] = Rp @ z["normal"]
    reference = {"area": float(ref["area"]), "wheelbase": L, "cg": np.asarray(ref["cg"], float),
                 "front_axle": np.array([0.0, 0.0, 0.0]), "rear_axle": np.array([L, 0.0, 0.0]),
                 "track_front": float(ref["track_front"]), "track_rear": float(ref["track_rear"])}
    return CarGeometry(parts, wheels, porous, reference, att, cfg, sections, cad_info)
