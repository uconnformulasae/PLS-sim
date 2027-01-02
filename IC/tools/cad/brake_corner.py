"""Measure the brake hardware from a SolidWorks corner assembly (rotor + pads + caliper + hub).

Reads the tessellation saved inside the .SLDASM (tools/cad/sw_read.py; no SolidWorks needed) and
measures what the brake model needs:
  rotor    outer radius, thickness, volume -> mass, air-cooled surface, how solid the swept band is
  pads     friction area, lining thickness, radial position on the rotor, effective radius
  caliper  piston axis position; the bore itself is usually not modeled, so the piston diameter
           is an input (--piston-diameter) and the housing boss around it is reported as its limit
  hub      volume -> mass, rotor mounting buttons
and writes results/brakes/corner_cad/corner.yaml (+ corner.png), with a ``brakes:`` block ready to
paste into the car config.

Usage (repository root):
  python tools/cad/brake_corner.py data/cad/Rotor_Corner_Assembly.SLDASM
  python tools/cad/brake_corner.py data/cad/Rotor_Corner_Assembly.SLDASM --piston-diameter "1.12 in" --rotor-material steel
  python tools/cad/brake_corner.py corner.SLDASM --config configs/ct17_baseline.yaml     # compare with the log-fitted torque

From Python:
  from tools.cad.brake_corner import measure_corner
  m = measure_corner("Rotor_Corner_Assembly.SLDASM")
"""
from __future__ import annotations

import argparse
import math
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools" / "cad"))

from sw_read import SwFile, tri_area                      # noqa: E402
from fsae_vd.brakes import ROTOR_MATERIALS                # noqa: E402
from fsae_vd.units import parse_quantity                  # noqa: E402

HUB_DENSITY = {"aluminum_7075": 2810.0, "aluminum_6061": 2700.0, "steel": 7850.0}


# ----------------------------------------------------------------------------- geometry helpers
def _unit(v):
    return v / np.linalg.norm(v)


def _planar_faces(mesh, tol=2e-3):
    """[(unit normal, offset along it, area, triangles)] for the flat CAD faces of a mesh."""
    out = []
    for tris, N, _P in mesh.faces:
        if len(tris) == 0 or np.ptp(N, axis=0).max() > tol:
            continue
        n = _unit(N.mean(0))
        out.append((n, float(np.mean(tris.reshape(-1, 3) @ n)), float(tri_area(tris).sum()), tris))
    return out


def _cylinders(mesh, axis, tol=2e-5, min_pts=12):
    """Cylindrical CAD faces whose axis is parallel to ``axis`` (unit vector):
    [(diameter, center point (3,) on the plane through the origin normal to axis, lo, hi along axis,
    'bore' | 'boss')]."""
    e1 = _unit(np.cross(axis, [1.0, 0.0, 0.0]) if abs(axis[0]) < 0.9 else np.cross(axis, [0.0, 1.0, 0.0]))
    e2 = np.cross(axis, e1)
    out = []
    for _tris, N, P in mesh.faces:
        if len(P) < min_pts or np.abs(N @ axis).max() > 0.03:
            continue
        uv = np.stack([P @ e1, P @ e2], axis=1)
        A = np.c_[2 * uv, np.ones(len(uv))]
        c = np.linalg.lstsq(A, (uv ** 2).sum(1), rcond=None)[0]
        r = math.sqrt(max(c[2] + c[0] ** 2 + c[1] ** 2, 0.0))
        if r > 1.0 or np.abs(np.hypot(uv[:, 0] - c[0], uv[:, 1] - c[1]) - r).max() > tol:
            continue
        nuv = np.stack([N @ e1, N @ e2], axis=1)
        inward = np.mean(np.einsum("ij,ij->i", uv - c[:2], nuv)) < 0
        s = P @ axis
        out.append((2 * r, c[0] * e1 + c[1] * e2, float(s.min()), float(s.max()), "bore" if inward else "boss"))
    return out


def _pick(placed, pattern, exclude=None):
    out = []
    for comp, mesh in placed:
        if re.search(pattern, comp.name, re.I) and not (exclude and re.search(exclude, comp.name, re.I)):
            out.append((comp, mesh))
    return out


# ----------------------------------------------------------------------------- measurement
def measure_corner(path, rotor=r"rotor", pad=r"pad", caliper=r"caliper", hub=r"hub|hindle|spindle",
                   button=r"button|bobbin", rotor_material="steel", hub_material="aluminum_7075",
                   piston_diameter=None, pistons_per_side=1):
    """Measure a corner assembly. The name patterns pick the parts (visible instances only; a
    full-ring '360' analysis pad is ignored). Lengths in meters, areas m^2, masses kg."""
    f = SwFile(path)
    placed = f.placed_meshes(visible_only=True)
    if not placed:
        raise ValueError(f"{path}: no visible parts with a saved tessellation")
    rot = _pick(placed, rotor, exclude=button)
    if not rot:
        raise ValueError(f"no part matching /{rotor}/ in {[c.name for c, _ in placed]}")
    # the rotor is the thin disc; alternates (e.g. a slot study) are reported, the first one measured
    rcomp, rmesh = rot[0]
    P = rmesh.points
    lo, hi = P.min(0), P.max(0)
    k = int(np.argmin(hi - lo))
    axis = np.eye(3)[k]
    center = 0.5 * (lo + hi)
    rad = lambda pts: np.linalg.norm((pts - center) - np.outer((pts - center) @ axis, axis), axis=1)
    thickness = float(hi[k] - lo[k])
    r_out = float(rad(P).max())
    r_in = float(rad(P).min())
    rho, cp = ROTOR_MATERIALS[rotor_material]
    out = {"file": str(Path(path).name), "rotor": {
        "part": rcomp.name, "outer_radius": r_out, "inner_radius": r_in, "thickness": thickness,
        "volume": rmesh.volume(), "area_total": rmesh.area(), "material": rotor_material, "density": rho,
        "specific_heat": cp, "mass": rho * rmesh.volume(),
        "alternates": [c.name for c, _ in rot[1:]]}}
    for comp, mesh in placed:          # another disc drawn on top of the rotor (e.g. a slot study)
        if mesh is not rmesh and comp.name not in out["rotor"]["alternates"]:
            l2, h2 = mesh.bounds()
            if np.abs(l2 - lo).max() < 1e-3 and np.abs(h2 - hi).max() < 1e-3:
                out["rotor"]["alternates"].append(comp.name)

    # ---- pads: the flat face lying on a rotor face is the friction face
    faces_z = (float(lo[k]), float(hi[k]))
    pads = []
    for comp, mesh in _pick(placed, pad, exclude=r"360"):
        best = None
        for n, off, area, tris in _planar_faces(mesh):
            if abs(abs(n @ axis) - 1) > 1e-3:
                continue
            gap = min(abs(off * np.sign(n @ axis) - z) for z in faces_z)
            if gap < 2e-4 and (best is None or area > best[2]):
                best = (n, off, area, tris)
        if best is None:
            continue
        n, off, area, tris = best
        a = tri_area(tris)
        c = tris.mean(1)
        r = rad(c)
        # lining thickness: distance to the next flat face behind the friction face (backing plate)
        behind = sorted(abs(o2 * np.sign(n2 @ n) - off) for n2, o2, _a, _t in _planar_faces(mesh)
                        if abs(abs(n2 @ n) - 1) < 1e-3 and abs(o2 * np.sign(n2 @ n) - off) > 1e-4)
        pads.append({"part": f"{comp.name}-{comp.instance}", "area": float(a.sum()),
                     "r_inner": float(rad(tris.reshape(-1, 3)).min()), "r_outer": float(rad(tris.reshape(-1, 3)).max()),
                     "r_mean": float((a * r).sum() / a.sum()),                  # uniform pressure
                     "r_uniform_wear": float(a.sum() / (a / r).sum()),          # pressure ~ 1/r (bedded pad)
                     "lining_thickness": float(behind[0]) if behind else None,
                     "centroid": ((a[:, None] * c).sum(0) / a.sum()).tolist()})
    if pads:
        p0 = pads[0]
        band = (min(p["r_inner"] for p in pads), min(max(p["r_outer"] for p in pads), r_out))
        # how much of the swept band is metal (slots / holes / lightening cut it down)
        top = [(a_, t) for n, off, a_, t in _planar_faces(rmesh) if (n @ axis) > 0.999]
        t_all = np.concatenate([t for _a, t in top]) if top else np.zeros((0, 3, 3))
        rc = rad(t_all.mean(1)) if len(t_all) else np.zeros(0)
        inb = (rc >= band[0]) & (rc <= band[1])
        swept = math.pi * (band[1] ** 2 - band[0] ** 2)
        out["pads"] = {"count": len(pads), "area": p0["area"], "r_inner": band[0], "r_outer": band[1],
                       "r_mean": float(np.mean([p["r_mean"] for p in pads])),
                       "r_uniform_wear": float(np.mean([p["r_uniform_wear"] for p in pads])),
                       "lining_thickness": p0["lining_thickness"],
                       "wear_volume": None if p0["lining_thickness"] is None else p0["area"] * p0["lining_thickness"],
                       "instances": [p["part"] for p in pads]}
        out["rotor"].update({"swept_area_per_side": swept, "band_solidity": float(tri_area(t_all[inb]).sum() / swept) if swept else None,
                             "pad_overhang": max(max(p["r_outer"] for p in pads) - r_out, 0.0)})

    # ---- caliper: the piston axis is the boss / bore axis that passes through the pad
    cals = _pick(placed, caliper)
    if cals and pads:
        comp, mesh = cals[0]
        cyl = [c for c in _cylinders(mesh, axis) if c[0] > 0.012]
        pc = np.asarray(pads[0]["centroid"])
        lo_p, hi_p = out["pads"]["r_inner"], out["pads"]["r_outer"]
        cand = {}
        for d, c0, s0, s1, kind in cyl:
            rr = float(np.linalg.norm((c0 - center) - ((c0 - center) @ axis) * axis))
            off = (c0 - pc) - ((c0 - pc) @ axis) * axis          # in-plane distance to the pad centroid
            if lo_p < rr < hi_p and np.linalg.norm(off) < 0.012:
                key = (round(rr, 4),)
                cand.setdefault(key, []).append((d, kind))
        cal = {"part": comp.name, "alternates": [c.name for c, _ in cals[1:]], "volume": mesh.volume()}
        if cand:
            (rr,), lst = max(cand.items(), key=lambda kv: len(kv[1]))
            bores = sorted({round(d, 6) for d, kind in lst if kind == "bore"})
            bosses = sorted({round(d, 6) for d, kind in lst if kind == "boss"})
            cal.update({"piston_axis_radius": rr, "bores_on_axis": bores, "bosses_on_axis": bosses,
                        "piston_diameter_limit": max(bosses) if bosses else None})
        out["caliper"] = cal
    hidden_cal = [c.name for c in f.components() if re.search(caliper, c.name, re.I) and c.hidden]
    if hidden_cal:
        out.setdefault("caliper", {})["hidden_alternates"] = hidden_cal

    # ---- hub and rotor buttons
    hubs = _pick(placed, hub)
    if hubs:
        comp, mesh = hubs[0]
        out["hub"] = {"part": comp.name, "volume": mesh.volume(), "material": hub_material,
                      "mass": HUB_DENSITY[hub_material] * mesh.volume()}
    btn = [c for c in f.components() if re.search(button, c.name, re.I) and not c.suppressed]
    if btn:
        rb = [float(np.linalg.norm((c.matrix[3, :3] - center) - ((c.matrix[3, :3] - center) @ axis) * axis)) for c in btn]
        out["rotor"]["buttons"] = {"count": len(btn), "pitch_radius": float(np.mean(rb))}

    # ---- brake torque
    r_eff = out.get("caliper", {}).get("piston_axis_radius") or out.get("pads", {}).get("r_mean")
    out["effective_radius"] = r_eff
    if piston_diameter is not None:
        area = pistons_per_side * math.pi * piston_diameter ** 2 / 4
        lim = out.get("caliper", {}).get("piston_diameter_limit")
        out["piston"] = {"diameter": piston_diameter, "per_side": pistons_per_side, "area_per_side": area,
                         "fits_housing": None if lim is None else bool(piston_diameter < lim),
                         "torque_per_bar_per_mu": 2 * area * r_eff * 1e5 if r_eff else None}
    return out


def config_block(m):
    """``brakes:`` lines (front corner) for the car config from a measurement."""
    r, p = m["rotor"], m.get("pads", {})
    lines = [f"  rotor_radius_front: {m['effective_radius']:.4f}        # effective radius: piston axis (pad area center {p.get('r_mean', float('nan')):.4f})",
             f"  rotor_outer_radius_front: {r['outer_radius']:.5f}",
             f"  rotor_thickness_front: {r['thickness']:.5f}",
             f"  rotor_mass_front: {r['mass']:.3f}             # {1e6 * r['volume']:.1f} cm^3 x {r['density']:.0f} kg/m^3 ({r['material']})",
             f"  rotor_area_front: {r['area_total']:.5f}          # whole surface: faces, slots and edges",
             f"  rotor_specific_heat: {r['specific_heat']:.0f}"]
    if p:
        lines.append(f"  pad_area_front: {p['area']:.6f}")
    if "piston" in m:
        lines.append(f"  piston_area_front: {m['piston']['area_per_side']:.7f}     # {m['piston']['per_side']} x {1e3 * m['piston']['diameter']:.2f} mm per side")
    return "\n".join(lines)


# ----------------------------------------------------------------------------- drawing
def plot_corner(path, m, out_png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    f = SwFile(path)
    placed = f.placed_meshes(visible_only=True)
    rot = _pick(placed, "rotor", exclude="button")[0][1]
    P = rot.points
    lo, hi = P.min(0), P.max(0)
    k = int(np.argmin(hi - lo))
    i, j = [a for a in range(3) if a != k]
    c = 0.5 * (lo + hi)
    fig, ax = plt.subplots(figsize=(7.5, 7.5), constrained_layout=True)
    style = (("hub|hindle", "#d9d8d3", "#b9b8b2", 1), ("rotor", "#9fb9de", "#2a78d6", 2), ("caliper", "#f3c7b3", "#eb6834", 3),
             ("pad", "#1baf7a", "#0b6b49", 4))
    for pat, face, edge, z in style:
        for comp, mesh in _pick(placed, pat, exclude="button|360" if pat in ("rotor", "pad") else None):
            if pat == "rotor" and mesh is not rot:
                continue
            t = (mesh.tris - c)[:, :, [i, j]] * 1e3
            ax.add_collection(PolyCollection(t, facecolors=face, edgecolors="none", alpha=0.55 if pat == "caliper" else 0.9, zorder=z))
    th = np.linspace(0, 2 * np.pi, 400)
    p = m.get("pads", {})
    for r, lab, col, ls in ((m["rotor"]["outer_radius"], f"rotor OD {2e3 * m['rotor']['outer_radius']:.1f} mm", "#0b0b0b", "-"),
                            (p.get("r_inner"), f"pad inner r {1e3 * p.get('r_inner', 0):.1f} mm", "#52514e", ":"),
                            (m.get("effective_radius"), f"effective radius {1e3 * (m.get('effective_radius') or 0):.1f} mm", "#eda100", "--")):
        if r:
            ax.plot(1e3 * r * np.cos(th), 1e3 * r * np.sin(th), color=col, ls=ls, lw=1.3, label=lab, zorder=6)
    ax.set_aspect("equal")
    ax.autoscale()
    ax.set_xlabel("mm"); ax.set_ylabel("mm")
    ax.grid(True, color="#e4e3df", lw=0.6); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(loc="upper right", fontsize=8, frameon=False)
    r = m["rotor"]
    ax.set_title(f"{Path(path).stem}: rotor {1e3 * r['thickness']:.2f} mm thick, {r['mass']:.3f} kg ({r['material']}), "
                 f"pad {1e4 * p.get('area', 0):.1f} cm$^2$", fontsize=10, loc="left")
    fig.savefig(out_png, dpi=140)
    plt.close(fig)


# ----------------------------------------------------------------------------- CLI
def _report(m):
    r = m["rotor"]
    print(f"\nRotor  {r['part']}")
    print(f"  outer diameter {2e3 * r['outer_radius']:.2f} mm, inner {2e3 * r['inner_radius']:.2f} mm, thickness {1e3 * r['thickness']:.2f} mm")
    print(f"  volume {1e6 * r['volume']:.2f} cm^3 -> {r['mass']:.3f} kg as {r['material']} ({r['density']:.0f} kg/m^3)")
    print(f"  air-cooled surface {1e4 * r['area_total']:.1f} cm^2")
    if "swept_area_per_side" in r:
        print(f"  swept band {1e4 * r['swept_area_per_side']:.1f} cm^2 per side, {100 * r['band_solidity']:.0f} % metal"
              + (f"; pad overhangs the rotor by {1e3 * r['pad_overhang']:.2f} mm" if r["pad_overhang"] > 1e-4 else ""))
    if "buttons" in r:
        print(f"  {r['buttons']['count']} floating buttons on a {2e3 * r['buttons']['pitch_radius']:.2f} mm circle")
    if r["alternates"]:
        print(f"  also in the assembly at the same place: {', '.join(r['alternates'])}")
    if "pads" in m:
        p = m["pads"]
        print(f"\nPads  {', '.join(p['instances'])}")
        print(f"  friction area {1e4 * p['area']:.2f} cm^2 each, radii {1e3 * p['r_inner']:.1f}-{1e3 * p['r_outer']:.1f} mm")
        print(f"  area-center radius {1e3 * p['r_mean']:.2f} mm (uniform pressure), {1e3 * p['r_uniform_wear']:.2f} mm (uniform wear)")
        if p["lining_thickness"]:
            print(f"  lining {1e3 * p['lining_thickness']:.2f} mm -> {1e6 * p['wear_volume']:.2f} cm^3 of friction material per pad")
    if "caliper" in m and "part" in m["caliper"]:
        c = m["caliper"]
        print(f"\nCaliper  {c['part']}")
        if "piston_axis_radius" in c:
            print(f"  piston axis {1e3 * c['piston_axis_radius']:.2f} mm from the wheel axis")
            if c["bores_on_axis"]:
                print(f"  bores on that axis: {', '.join(f'{1e3 * d:.2f}' for d in c['bores_on_axis'])} mm")
            elif c["piston_diameter_limit"]:
                print(f"  piston bore is not modeled; housing boss on that axis is {1e3 * c['piston_diameter_limit']:.2f} mm "
                      f"-> the piston is smaller than that")
        for key, lab in (("alternates", "also visible"), ("hidden_alternates", "hidden")):
            if c.get(key):
                print(f"  {lab}: {', '.join(c[key])}")
    if "hub" in m:
        h = m["hub"]
        print(f"\nHub  {h['part']}: {1e6 * h['volume']:.1f} cm^3 -> {h['mass']:.3f} kg as {h['material']}")
    if "piston" in m:
        p = m["piston"]
        print(f"\nPiston {1e3 * p['diameter']:.2f} mm x {p['per_side']} per side: {1e4 * p['area_per_side']:.3f} cm^2, "
              f"torque {p['torque_per_bar_per_mu']:.2f} x pad_mu N*m/bar per wheel"
              + ("" if p["fits_housing"] is not False else "   <-- LARGER than the housing boss"))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("assembly", type=Path)
    ap.add_argument("--rotor-material", default="steel", choices=sorted(ROTOR_MATERIALS))
    ap.add_argument("--hub-material", default="aluminum_7075", choices=sorted(HUB_DENSITY))
    ap.add_argument("--piston-diameter", help='caliper piston diameter, e.g. "1.12 in" or "28.6 mm"')
    ap.add_argument("--pistons-per-side", type=int, default=1)
    ap.add_argument("--config", type=Path, help="car config: compare with its fitted brake torque")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "brakes" / "corner_cad")
    a = ap.parse_args(argv)

    d = parse_quantity(a.piston_diameter) if a.piston_diameter else None
    m = measure_corner(a.assembly, rotor_material=a.rotor_material, hub_material=a.hub_material,
                       piston_diameter=d, pistons_per_side=a.pistons_per_side)
    _report(m)
    if a.config:
        from fsae_vd import load_config
        cfg = load_config(a.config)
        k = cfg.brakes.torque_per_bar_front
        if k is not None and "piston" in m and m["piston"]["torque_per_bar_per_mu"]:
            mu = k * 1e5 / m["piston"]["torque_per_bar_per_mu"]
            print(f"\n{a.config.name}: fitted front torque {k * 1e5:.2f} N*m/bar -> pad mu {mu:.2f} with this hardware"
                  + ("" if 0.25 <= mu <= 0.65 else "   <-- outside 0.25-0.65: check the piston size / the fit"))
    print("\nbrakes:   # front corner, from the CAD\n" + config_block(m))
    a.out.mkdir(parents=True, exist_ok=True)
    import yaml
    (a.out / "corner.yaml").write_text(yaml.safe_dump(m, sort_keys=False))
    plot_corner(a.assembly, m, a.out / "corner.png")
    print(f"\nSaved {a.out / 'corner.yaml'} and corner.png")


if __name__ == "__main__":
    main()
