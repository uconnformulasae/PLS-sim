#!/usr/bin/env python
"""Export every part's aero load from saved fsae_cfd runs for the website's aero studio (Aero page).

    python web/export_cfd_loads.py                                  # every medium run in IC/results/cfd/runs/
    python web/export_cfd_loads.py --runs <run folder> ...

Needs only numpy: it reads each run's loads.npz (the solver's force and moment history on each of its parts) and
meta.json, not the geometry, so it works even when configs/ct17_cfd.yaml has changed since the run was solved. For
each run it writes <website>/assets/data/cfd/<state>_parts.json:

    parts    per part: group, mean force [N] (pressure + friction, car axes: x rearward, y right, z up), the friction
             part of it, mean moment about the front-axle ground point [N m], the front and rear axle loads it causes,
             and a center of pressure on its line of action (below)
    window   the averaging window (the run's own, as its summary uses)

and IC/data/aero/cfd_attitude_loads.csv: each run's attitude (drop at each axle, sideslip, roll) and the loads on the
lap simulation's three aero components (front wing, rear wing, body = the rest), which fsae_vd.aero fits its
ride-height and pitch map to (aero.attitude_map).

The center of pressure: the line of action (M = r x F) is cut by a plane through the part. The part's geometry is
not in the run, so the plane comes from where its group sits on the website's surface mesh (base.json, already
exported): the horizontal plane at the group's height for a part that mostly lifts, the plane across the flow for
one that mostly drags (at its axle for wheels and suspension links). Each point is kept inside the group's box.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

WEB = Path(__file__).resolve().parent
ROOT = (WEB.parent if (WEB.parent / "IC").is_dir() else Path.cwd()).resolve()
SITE = Path(os.environ.get("LAPSIM_SITE") or WEB.parents[1] / "PLS")
OUT = SITE / "assets" / "data" / "cfd"
MESH_GROUP = {"roll_hoop": "frame", "cooling": "sidepods"}     # solver groups that sit inside another mesh group


def _f(v, nd=3):
    v = float(v)
    return round(v, nd) if np.isfinite(v) else None


def group_boxes():
    """{group: (lo, hi, area-weighted centroid)} of the website's surface mesh [m]."""
    b = json.loads((OUT / "base.json").read_text())
    F = np.asarray(json.loads((OUT / "faces.json").read_text())["faces"]).reshape(-1, 3)
    V = np.asarray(b["vertices"], float).reshape(-1, 3) / 1e3
    out = {}
    for g, (f0, n) in b["groups"].items():
        tri = V[F[f0:f0 + n]]
        a = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
        c = (tri.mean(1) * a[:, None]).sum(0) / max(a.sum(), 1e-12)
        out[g] = (tri.reshape(-1, 3).min(0), tri.reshape(-1, 3).max(0), c)
    return out


def side_of(name, lo, hi):
    """Narrow a group box to the part's side and axle from its name (_l / _r, fl / fr / rl / rr)."""
    lo, hi = lo.copy(), hi.copy()
    n = name.lower()
    left = n.endswith("_l") or "_fl" in n or "_rl" in n or n.endswith("fl") or n.endswith("rl")
    right = n.endswith("_r") or "_fr" in n or "_rr" in n or n.endswith("fr") or n.endswith("rr")
    if left and not right:
        hi[1] = min(hi[1], 0.0)
    elif right and not left:
        lo[1] = max(lo[1], 0.0)
    return lo, hi


def export(run: Path, boxes, wheelbase_default=1.5494):
    m = json.loads((run / "meta.json").read_text())
    d = np.load(run / "loads.npz")
    labels, groups = list(m["labels"]), list(m["groups"])
    w = d["t"] >= float(m["t_avg_start"])
    if not w.any():
        w = np.ones_like(w)
    dt = d["dt"][w]
    mean = lambda x: (x[w] * dt[:, None, None]).sum(0) / dt.sum()   # noqa: E731
    Fm, Mm, Ffm = mean(d["F"]), mean(d["M"]), mean(d["Ff"])
    wb = float((m.get("reference") or {}).get("wheelbase") or wheelbase_default)
    parts = []
    for k, (n, g) in enumerate(zip(labels, groups)):
        F, M = Fm[k], Mm[k]
        rear = M[1] / wb
        front = -F[2] - rear
        box = boxes.get(MESH_GROUP.get(g, g)) or boxes.get("body")
        lo, hi = side_of(n, box[0], box[1])
        c = box[2]
        cop = None
        if np.linalg.norm(F) > 0.05:
            if abs(F[2]) >= abs(F[0]):                       # lifting part: cut at the group's height
                z = float(np.clip(c[2], lo[2], hi[2]))
                cop = np.array([(z * F[0] - M[1]) / F[2], (M[0] + z * F[1]) / F[2], z])
            else:                                            # drag part: cut across the flow
                nl = n.lower()
                x = 0.0 if ("_f" in nl and ("wheel" in nl or "susp" in nl)) else wb if ("wheel" in nl or "susp" in nl) else float(c[0])
                cop = np.array([x, (x * F[1] - M[2]) / F[0], (M[1] + x * F[2]) / F[0]])
            pad = 0.05 * (hi - lo) + 0.01
            cop = np.clip(cop, lo - pad, hi + pad)
        parts.append({"name": n, "group": g, "F": [_f(x) for x in F], "F_friction": [_f(x) for x in Ffm[k]], "M": [_f(x) for x in M],
                      "front_axle_N": _f(front), "rear_axle_N": _f(rear), "cop": None if cop is None else [_f(x, 4) for x in cop]})
    state = run.name.split("_")[0]
    out = {"state": state, "run": run.name, "speed": float(m["airspeed"]), "rho": float(m["rho"]), "wheelbase": wb,
           "window_s": [_f(m["t_avg_start"], 4), _f(d["t"][-1], 4)], "parts": parts}
    p = OUT / f"{state}_parts.json"
    p.write_text(json.dumps(out, separators=(",", ":"), allow_nan=False))
    tot = Fm.sum(0)
    print(f"  {state}: {len(parts)} parts, drag {tot[0]:.1f} N, downforce {-tot[2]:.1f} N -> {p.stat().st_size / 1e3:.1f} kB")
    # the lap simulation's attitude table: the run's loads on the aero model's three components
    mo = m.get("motion") or {}
    rows = []
    for comp in ("front_wing", "rear_wing", "body"):
        k = [i for i, g in enumerate(groups) if (g == comp if comp != "body" else g not in ("front_wing", "rear_wing"))]
        F, M = Fm[k].sum(0), Mm[k].sum(0)
        rear = M[1] / wb
        rows.append({"state": state, "run": run.name, "speed": float(m["airspeed"]), "rho": float(m["rho"]),
                     "drop_front_m": -float(mo.get("dz_front", 0.0)), "drop_rear_m": -float(mo.get("dz_rear", 0.0)),
                     "sideslip_deg": float(mo.get("sideslip_deg", 0.0)), "roll_deg": float(mo.get("roll_deg", 0.0)),
                     "component": comp, "downforce_N": -F[2], "drag_N": F[0], "side_N": F[1], "Mx_Nm": M[0],
                     "front_axle_N": -F[2] - rear, "rear_axle_N": rear})
    return state, rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--resolution", default="medium")
    ap.add_argument("--runs", nargs="*", help="run folders (default: every <state>_<resolution>_* in IC/results/cfd/runs)")
    a = ap.parse_args()
    runs = [Path(r) for r in a.runs] if a.runs else sorted(p for p in (ROOT / "IC" / "results" / "cfd" / "runs").glob(f"*_{a.resolution}_*") if p.is_dir())
    if not runs:
        sys.exit("no runs found")
    if not (OUT / "base.json").exists():
        sys.exit(f"no surface mesh at {OUT}: run  python web/export_cfd.py  first")
    boxes = group_boxes()
    print(f"exporting the part loads of {len(runs)} run(s) -> {OUT}")
    rows = []
    for r in runs:
        rows += export(r, boxes)[1]
    # the attitude table the lap simulation fits its aero map to (aero.attitude_map in the car config)
    tab = ROOT / "IC" / "data" / "aero" / f"cfd_attitude_loads.csv"
    tab.parent.mkdir(parents=True, exist_ok=True)
    cols = list(rows[0])
    with open(tab, "w") as f:
        f.write("# per-component loads of the saved fsae_cfd runs (web/export_cfd_loads.py): car axes, downforce + down, "
                "drop + = car lower than the reference ride height; body = everything but the two wings\n")
        f.write(",".join(cols) + "\n")
        for r in rows:
            f.write(",".join(f"{r[c]:.5g}" if isinstance(r[c], float) else str(r[c]) for c in cols) + "\n")
    print(f"attitude table: {len(rows)} rows -> {tab}")


if __name__ == "__main__":
    main()
