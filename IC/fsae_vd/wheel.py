"""The wheel (rim) the tire is mounted on, and what it sets for the tire and the suspension.

The CT-17 runs BRAID Sturace FSAE wheels, 10 x 8.0 in, offset ET23, 5.9 lb: spin-forged one-piece aluminum, an
8-slot dished face, a 10 in bead seat and an 8 in barrel (bead seat to bead seat). The tire model already matches
this rim: its MF 6.1 fit is the TTC Round 8 run on an 8 in rim (tires.tir_file).

* ``rim_spin_inertia``: the rim's own spin inertia from its mass and size (barrel and flanges at the bead seat,
  the face as a disc).
* ``corner_inertia`` / ``spin_inertias``: one wheel corner's spin inertia, tire + rim + hub and rotor (the rear
  wheel in the tire model also carries its share of the driveline, ``driveline_share``). These are what the lap uses whenever
  ``tire_dynamics.wheel_inertia_*`` or the powertrain's ``wheels.*_corner_inertia`` are left empty (None);
  a number given there overrides the calculation.
* ``rim_fit``: where the hub face is and whether the upright fits inside the wheel. ET is the distance from the
  rim's center plane to the hub face, + outboard: ET23 puts the hub face 23 mm outboard of the tire's center
  plane, so the wheel sits over the hub. The hard-point file gives the tire's center plane (half track); the
  upright's ball joints, tie-rod and pull-rod points are checked against the barrel's inside and the hub face.
"""
from __future__ import annotations

import numpy as np

BARREL_WALL = 0.004          # m, barrel wall under the bead seat (typical forged 10 in FSAE rim)
FLANGE_HEIGHT = 0.0173       # m, J-type flange above the bead seat
BARREL_SHARE = 0.72          # of the rim's mass in the barrel and flanges (the rest is the dished face)
FACE_BORE = 0.03             # m, center-bore radius of the face


def rim(tires) -> dict:
    """The rim inputs of ``cfg.tires`` as one dict (SI)."""
    return {"name": tires.rim_name, "diameter": tires.rim_diameter, "width": tires.rim_width,
            "offset": tires.rim_offset, "mass": tires.rim_mass}


def rim_spin_inertia(tires) -> float | None:
    """Spin inertia of the rim [kg m^2]: barrel + flanges as a thin ring at the bead seat, the face as an annulus."""
    m, d = tires.rim_mass, tires.rim_diameter
    if not m or not d:
        return None
    r = d / 2
    r_ring = r - BARREL_WALL / 2 + FLANGE_HEIGHT * 0.15          # the flanges pull the ring's radius out a little
    r_face = r - BARREL_WALL - 0.008
    return BARREL_SHARE * m * r_ring ** 2 + (1 - BARREL_SHARE) * m * (r_face ** 2 + FACE_BORE ** 2) / 2


def rim_fit(corner, tires) -> dict | None:
    """Where the hub face sits and how the upright's points clear the wheel, for one (left) hard-point corner
    (``hardpoints.Corner``). Axial distances are along the wheel's spin axis, + outboard; radial ones from it."""
    if not tires.rim_diameter or not tires.rim_width or tires.rim_offset is None:
        return None
    wc, ax = np.asarray(corner.wc0, float), np.asarray(corner.spin0, float)
    ax = ax / np.linalg.norm(ax)
    if ax[1] < 0:
        ax = -ax                                                    # outboard (+y for the left corner)
    r_in = tires.rim_diameter / 2 - BARREL_WALL                     # inside of the barrel
    half_w = tires.rim_width / 2
    hub = float(tires.rim_offset)                                   # hub face, from the tire's center plane
    names = {"UPRI_LowPnt": "lower ball joint", "UPRI_UppPnt": "upper ball joint", "UPRI_TiePnt": "tie-rod end",
             "NSMA_PPAttPnt": "pull-rod mount"}
    pts = []
    for key, label in names.items():
        p = corner.P.get(key)
        if p is None:
            continue
        v = np.asarray(p, float) - wc
        a = float(v @ ax)                                           # + outboard of the tire's center plane
        r = float(np.linalg.norm(v - a * ax))
        inside = a > -half_w                                        # within the wheel's width (inboard of the outer flange)
        pts.append({"point": key, "label": label, "axial": a, "radial": r, "in_wheel": bool(inside),
                    "radial_clearance": (r_in - r) if inside else None, "behind_hub_face": hub - a})
    inside = [q for q in pts if q["in_wheel"]]
    worst = min(inside, key=lambda q: q["radial_clearance"]) if inside else None
    return {"hub_face_from_center_plane": hub, "hub_face_y": float(wc[1] + hub * ax[1]),
            "rim_inboard_edge_y": float(wc[1] - half_w * ax[1]), "rim_outboard_edge_y": float(wc[1] + half_w * ax[1]),
            "barrel_inner_radius": r_in, "points": pts,
            "least_clearance": worst["radial_clearance"] if worst else None, "least_clearance_point": worst["label"] if worst else None,
            "fits": all(q["radial_clearance"] > 0 for q in inside)}


def corner_inertia(tires, front: bool = True) -> float | None:
    """Spin inertia of one wheel corner [kg m^2]: tire + rim + hub, bearings, rotor and nuts. None if a part is missing."""
    parts = (tires.tire_spin_inertia, rim_spin_inertia(tires), tires.hub_rotor_inertia_front if front else tires.hub_rotor_inertia_rear)
    return None if any(x is None for x in parts) else float(sum(parts))


def driveline_share(cfg, veh=None) -> float:
    """Driveline spin inertia on each rear wheel [kg m^2] when the axle is not split: ``tire_dynamics.driveline_inertia_rear``
    when given, else half the differential and rear sprocket + one half-shaft of the vehicle's powertrain config
    (``veh.ptc``; the fsae_pt defaults without one). 0 for an EV: its ``drivetrain.inertia`` (or hub motors) holds these
    parts and reaches the wheels with the motor's inertia."""
    given = cfg.tire_dynamics.driveline_inertia_rear
    if given is not None:
        return float(given)
    if hasattr(veh, "ep"):
        return 0.0
    from fsae_pt.config import Differential, FinalDrive, Halfshaft
    ptc = getattr(veh, "ptc", None)
    df = getattr(ptc, "differential", None) or Differential()
    fd = getattr(ptc, "final_drive", None) or FinalDrive()
    hs = getattr(ptc, "halfshaft", None) or Halfshaft()
    return 0.5 * (float(df.inertia) + float(fd.sprocket_inertia)) + float(hs.inertia)


def breakdown(cfg, front: bool = True, veh=None) -> dict:
    """The parts of one wheel's spin inertia as the lap uses it [kg m^2] (for reports and the website)."""
    t, td = cfg.tires, cfg.tire_dynamics
    d = {"tire": t.tire_spin_inertia, "rim": rim_spin_inertia(t), "hub_rotor": t.hub_rotor_inertia_front if front else t.hub_rotor_inertia_rear}
    if not front:
        d["driveline"] = driveline_share(cfg, veh)
    given = td.wheel_inertia_front if front else td.wheel_inertia_rear
    d["total"] = float(given) if given is not None else wheel_inertia(cfg, front, veh)
    d["calculated"] = given is None
    return d


def wheel_inertia(cfg, front: bool = True, veh=None) -> float:
    """Spin inertia the tire model gives each wheel [kg m^2]: ``tire_dynamics.wheel_inertia_*`` when given, else the
    calculated corner (rear: plus ``driveline_share``)."""
    td = cfg.tire_dynamics
    given = td.wheel_inertia_front if front else td.wheel_inertia_rear
    if given is not None:
        return float(given)
    c = corner_inertia(cfg.tires, front)
    if c is None:                                       # not enough parts given: the old assumed totals
        c = 0.18 if front else 0.20
    return c if front else c + driveline_share(cfg, veh)


def spin_inertias(cfg, veh=None) -> tuple:
    """(front, rear) wheel spin inertia for the tire model [kg m^2]."""
    return wheel_inertia(cfg, True, veh), wheel_inertia(cfg, False, veh)


def pt_corner_inertia(cfg, pt_wheels, front: bool = True) -> float:
    """The powertrain's corner inertia (wheel, hub, rotor; no driveline): its ``wheels.*_corner_inertia`` when given,
    else the calculated corner."""
    given = pt_wheels.front_corner_inertia if front else pt_wheels.rear_corner_inertia
    if given is not None:
        return float(given)
    c = corner_inertia(cfg.tires, front)
    return c if c is not None else (0.18 if front else 0.20)
