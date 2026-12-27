"""An editable suspension design: hard points, wheel, rod, rocker, members and materials.

A design starts as a copy of the CT17 OptimumK hard-point exports and is changed in a notebook:

    D = SuspensionDesign.from_config(cfg)                 # the car as built
    D.move("front", "UPRI_UppPnt", dz="5 mm")             # raise the front upper ball joint
    D.set_point("rear", "CHAS_LowFor", [-1451.7, 233.6, 135.0])     # mm, OptimumK axes
    D.set_upright("front", kpi_deg=12)                    # stand the kingpin up
    D.set_rocker("front", damper_arm="4.2 in")            # longer damper arm
    D.set_member("front", "lower_arm", od="0.75 in", wall="0.035 in", material="4130 steel")
    D.set("front.spring_rate", "300 lbf/in")              # any value of the car config
    cfg2 = D.to_config(cfg)                               # a car the lap simulation runs
    D.save("stiffer_front")                               # designs/suspension/stiffer_front/

Axes are OptimumK's: x forward from the front axle, y to the LEFT, z up from the ground. Only the
left corner is stored; the right is its mirror image. A plain number is millimeters, as in OptimumK;
a string carries its unit ("0.25 in", "6 mm").

Saved designs keep the hard points as OptimumK-format .csv files (front.csv, rear.csv), so they open
in the same tools as the originals, plus design.yaml for everything else.
"""
from __future__ import annotations

import copy
import csv
import dataclasses as dc
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from fsae_vd import hardpoints as hp
from fsae_vd.hardpoints import _rot
from fsae_vd.units import INCH, parse_quantity

ROOT = Path(__file__).resolve().parents[1]
DESIGNS = ROOT / "designs" / "suspension"

# point -> (part it belongs to, plain-language name)
POINTS = {
    "CHAS_LowFor": ("frame", "lower A-arm, front frame pickup"),
    "CHAS_LowAft": ("frame", "lower A-arm, rear frame pickup"),
    "CHAS_UppFor": ("frame", "upper A-arm, front frame pickup"),
    "CHAS_UppAft": ("frame", "upper A-arm, rear frame pickup"),
    "CHAS_TiePnt": ("frame", "tie rod / toe link, inboard end (rack end or frame)"),
    "CHAS_AttPnt": ("frame", "damper, frame mount"),
    "CHAS_RocPiv": ("frame", "rocker pivot"),
    "CHAS_RocAxi": ("frame", "second point on the rocker pivot axis"),
    "CHAS_PivPnt": ("frame", "anti-roll bar, pivot on the frame"),
    "UPRI_LowPnt": ("upright", "lower ball joint"),
    "UPRI_UppPnt": ("upright", "upper ball joint"),
    "UPRI_TiePnt": ("upright", "tie rod / toe link, outboard end"),
    "NSMA_PPAttPnt": ("rod", "pull / push rod, outboard end"),
    "ROCK_RodPnt": ("rocker", "pull / push rod, rocker end"),
    "ROCK_CoiPnt": ("rocker", "damper, rocker end"),
    "NSMA_UBarAttPnt": ("rocker", "anti-roll bar drop link, rocker end"),
    "UBAR_AttPnt": ("arb", "anti-roll bar drop link, blade end"),
}
ROCKER_BODY = ("CHAS_RocPiv", "CHAS_RocAxi", "ROCK_RodPnt", "ROCK_CoiPnt", "NSMA_UBarAttPnt")
ARMS = {"lower": ("CHAS_LowFor", "CHAS_LowAft", "UPRI_LowPnt"), "upper": ("CHAS_UppFor", "CHAS_UppAft", "UPRI_UppPnt")}

# the six links that hold the upright: name -> (upright-side point, frame-side point, member it is made of)
LINKS = {
    "lower arm, front leg": ("UPRI_LowPnt", "CHAS_LowFor", "lower_arm"),
    "lower arm, rear leg": ("UPRI_LowPnt", "CHAS_LowAft", "lower_arm"),
    "upper arm, front leg": ("UPRI_UppPnt", "CHAS_UppFor", "upper_arm"),
    "upper arm, rear leg": ("UPRI_UppPnt", "CHAS_UppAft", "upper_arm"),
    "tie rod": ("UPRI_TiePnt", "CHAS_TiePnt", "tie_rod"),
    "pull/push rod": ("NSMA_PPAttPnt", "ROCK_RodPnt", "rod"),
}
MEMBERS = ("lower_arm", "upper_arm", "tie_rod", "rod")

# Handbook room-temperature values. yield = 0.2 % proof strength. The carbon tube is a placeholder:
# a tube's stiffness and strength depend on its layup - put the supplier's numbers in with add_material().
MATERIALS = {
    "4130 steel": {"E": 205e9, "density": 7850.0, "yield": 435e6, "note": "normalized 4130 (63 ksi)"},
    "1020 steel": {"E": 200e9, "density": 7870.0, "yield": 305e6, "note": "FSAE rules baseline steel"},
    "6061-T6 aluminum": {"E": 68.9e9, "density": 2700.0, "yield": 276e6, "note": ""},
    "7075-T6 aluminum": {"E": 71.7e9, "density": 2810.0, "yield": 503e6, "note": ""},
    "Ti-6Al-4V": {"E": 113.8e9, "density": 4430.0, "yield": 880e6, "note": "grade 5, annealed"},
    "carbon tube (placeholder)": {"E": 100e9, "density": 1600.0, "yield": 600e6,
                                  "note": "ASSUMED: replace with the supplier's axial modulus and strength"},
    # Carbon fiber / epoxy tubes for links (axial load): axial modulus and a design allowable (compressive strength,
    # the weaker side). Typical values for 55-60 % fiber volume - put in your supplier's datasheet.
    "CF tube, 2x2 twill roll-wrapped": {"E": 55e9, "density": 1550.0, "yield": 420e6, "note": "0/90 fabric, typical"},
    "CF tube, plain weave roll-wrapped": {"E": 52e9, "density": 1550.0, "yield": 400e6, "note": "0/90 fabric, typical"},
    "CF tube, twill + UD T700": {"E": 85e9, "density": 1560.0, "yield": 600e6, "note": "UD core, twill skins, typical"},
    "CF tube, pultruded UD T700": {"E": 125e9, "density": 1580.0, "yield": 800e6, "note": "all fiber along the tube, typical"},
    "CF tube, high-modulus UD M40J": {"E": 170e9, "density": 1620.0, "yield": 550e6, "note": "stiff, lower compressive strength"},
}
# A-arm and tie-rod tube sizes are not recorded anywhere in the car config: these are placeholders so
# the mass and stress sums run. Only a CHANGE from them moves the car's mass, so the baseline lap is
# not affected - but the absolute member masses and safety factors are, until the real sizes go in.
ASSUMED_MEMBERS = {
    "lower_arm": {"od": 0.625 * INCH, "wall": 0.035 * INCH, "material": "4130 steel", "source": "ASSUMED"},
    "upper_arm": {"od": 0.625 * INCH, "wall": 0.035 * INCH, "material": "4130 steel", "source": "ASSUMED"},
    "tie_rod": {"od": 0.5 * INCH, "wall": 0.035 * INCH, "material": "4130 steel", "source": "ASSUMED"},
}
UNSPRUNG_SHARE = 0.5          # half of every link's mass moves with the wheel
_WHEEL_ROWS = {"Half Track": ("half_track", 1e3), "Longitudinal Offset": ("x_offset", 1e3), "Static Camber": ("camber_deg", 1.0),
               "Static Toe": ("toe_deg", 1.0), "Rim Diameter": ("rim_diameter", 1e3), "Tire Diameter": ("tire_diameter", 1e3),
               "Tire Width": ("tire_width", 1e3)}
_ATTACH_LABEL = {"upright": "Upright", "lower": "Lower A-Arm", "upper": "Upper A-Arm"}


def add_material(name, E, density, yield_strength, note=""):
    """Add (or replace) a material: E [Pa], density [kg/m^3], yield / design strength [Pa]."""
    MATERIALS[name] = {"E": float(E), "density": float(density), "yield": float(yield_strength), "note": note}


def length(v):
    """A length in meters: a plain number is millimeters, a string carries its unit."""
    if isinstance(v, str):
        return float(parse_quantity(v))
    return float(v) * 1e-3


def _vec(v):
    return np.array([length(c) for c in v], float)


def _unit(v):
    return v / np.linalg.norm(v)


def _angle(a, b):
    return float(np.degrees(np.arccos(np.clip(_unit(a) @ _unit(b), -1.0, 1.0))))


def tube_area(od, wall):
    return np.pi / 4 * (od ** 2 - (od - 2 * wall) ** 2)


def tube_inertia(od, wall):
    return np.pi / 64 * (od ** 4 - (od - 2 * wall) ** 4)


# ----------------------------------------------------------------------------- one axle
@dc.dataclass
class AxleDesign:
    which: str                               # 'front' or 'rear'
    template: str                            # OptimumK file whose layout is used when writing
    points: dict                             # name -> np.array([x, y, z]) in meters, left corner
    wheel: dict                              # half_track, x_offset, camber_deg, toe_deg, tire_diameter, ...
    rod_type: str = "pull"                   # 'pull' or 'push'
    rod_attach: str = "upright"              # what the rod's outboard end is bolted to: 'upright', 'lower' or 'upper' (A-arm)
    members: dict = dc.field(default_factory=dict)        # member -> {od, wall, material, source}
    upright_mass_change: float = 0.0         # kg per corner, relative to the car as built (upright, hub, brake, wheel...)
    baseline_link_mass: float | None = None  # kg per corner of the six links of the car as built

    def data(self):
        """The dict fsae_vd.hardpoints.Corner takes."""
        return {"points": {k: v.copy() for k, v in self.points.items()}, "wheel": dict(self.wheel),
                "attach": {"Push Pull": ("NSMA_PPAttPnt", "Double A-Arm", _ATTACH_LABEL[self.rod_attach])},
                "name": f"{self.which} suspension", "meta": {}}

    def corner(self):
        return hp.Corner(self.data(), self.which == "front")

    def link_lengths(self):
        return {n: float(np.linalg.norm(self.points[a] - self.points[b])) for n, (a, b, _) in LINKS.items()}

    def link_masses(self):
        """kg of each link's tube (one corner)."""
        out = {}
        for n, (a, b, m) in LINKS.items():
            s = self.members[m]
            out[n] = float(np.linalg.norm(self.points[a] - self.points[b]) * tube_area(s["od"], s["wall"])
                           * MATERIALS[s["material"]]["density"])
        return out

    def key(self):
        h = hashlib.sha1()
        for k in sorted(self.points):
            h.update(k.encode() + np.round(self.points[k] * 1e7).astype(np.int64).tobytes())
        for k in sorted(self.wheel):
            h.update(f"{k}={self.wheel[k]:.7f}".encode())
        h.update(self.rod_attach.encode())
        return h.hexdigest()[:14]


def write_optimumk(axle: AxleDesign, path):
    """Write the axle's hard points in the layout of its OptimumK template (both sides, mm)."""
    with open(axle.template, newline="", encoding="utf-8-sig", errors="replace") as fh:
        rows = list(csv.reader(fh))
    section, done = None, set()
    for r in rows:
        if not r:
            continue
        if r[0].strip():
            section = r[0].strip()
        name = r[1].strip() if len(r) > 1 else ""
        key = name[:-2] if name.endswith("_L") else name
        if section in ("Double A-Arm", "Push Pull", "U-Bar") and key in axle.points and len(r) >= 9 and hp._num(r[2].strip()):
            x, y, z = axle.points[key] * 1e3
            r[2:5] = [f"{x:.3f}", f"{y:.3f}", f"{z:.3f}"]
            r[6:9] = [f"{x:.3f}", f"{-y:.3f}", f"{z:.3f}"]
            done.add(key)
        elif section == "Wheels" and name in _WHEEL_ROWS and len(r) >= 7:
            k, f = _WHEEL_ROWS[name]
            if k in axle.wheel:
                r[2] = r[6] = f"{axle.wheel[k] * f:.3f}"
        elif section == "Attachment" and name == "Push Pull" and len(r) >= 5:
            r[4] = _ATTACH_LABEL[axle.rod_attach]
    missing = set(axle.points) - done
    if missing:
        raise ValueError(f"{axle.which}: the template {Path(axle.template).name} has no row for {sorted(missing)}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        csv.writer(fh).writerows(rows)
    return path


# ----------------------------------------------------------------------------- the design
class SuspensionDesign:
    def __init__(self, name, front: AxleDesign, rear: AxleDesign, overrides=None, notes=None, based_on=None):
        self.name = name
        self.front, self.rear = front, rear
        self.overrides = dict(overrides or {})       # car-config path -> value, e.g. {"front.spring_rate": "300 lbf/in"}
        self.notes = list(notes or [])
        self.based_on = based_on

    # ------------------------------------------------------------------ making one
    @classmethod
    def from_config(cls, cfg, name="CT17 as built"):
        """The car as built: the hard-point files named in the car config."""
        axles = {}
        for which in ("front", "rear"):
            ax = getattr(cfg, which)
            if not ax.hardpoint_file:
                raise ValueError(f"{which}.hardpoint_file is not set in the car config: a design needs the hard points")
            axles[which] = _axle_from_file(which, ax.hardpoint_file, ax.rod_type or "pull")
            m = copy.deepcopy(ASSUMED_MEMBERS)
            if ax.rod_od and ax.rod_id:
                # the config records the rod's size but not its alloy (rod_E is just "steel")
                m["rod"] = {"od": ax.rod_od, "wall": (ax.rod_od - ax.rod_id) / 2, "material": "4130 steel",
                            "source": "size: car config, alloy ASSUMED"}
            else:
                m["rod"] = dict(ASSUMED_MEMBERS["tie_rod"])
            axles[which].members = m
            axles[which].baseline_link_mass = sum(axles[which].link_masses().values())
        return cls(name, axles["front"], axles["rear"])

    @classmethod
    def load(cls, name, root=None):
        """A saved design: designs/suspension/<name>/ (or a path to such a folder)."""
        d = Path(name)
        if not (d / "design.yaml").exists():
            d = (Path(root) / "designs" / "suspension" if root else DESIGNS) / str(name)
        if not (d / "design.yaml").exists():
            raise FileNotFoundError(f"no saved design '{name}' ({d}). Saved designs: {list_designs(root) or 'none yet'}")
        meta = yaml.safe_load((d / "design.yaml").read_text())
        axles = {}
        for which in ("front", "rear"):
            a = meta[which]
            ax = _axle_from_file(which, d / f"{which}.csv", a["rod_type"])
            ax.rod_attach = a["rod_attach"]
            ax.members = a["members"]
            ax.upright_mass_change = float(a.get("upright_mass_change", 0.0))
            ax.baseline_link_mass = a.get("baseline_link_mass")
            axles[which] = ax
        return cls(meta.get("name", d.name), axles["front"], axles["rear"], meta.get("overrides"), meta.get("notes"),
                   meta.get("based_on"))

    def save(self, name=None, root=None, overwrite=True):
        """Write designs/suspension/<name>/: front.csv, rear.csv (OptimumK layout) and design.yaml."""
        name = name or self.name
        d = (Path(root) / "designs" / "suspension" if root else DESIGNS) / _slug(name)
        if d.exists() and not overwrite:
            raise FileExistsError(f"{d} exists (overwrite=False)")
        d.mkdir(parents=True, exist_ok=True)
        meta = {"name": name, "based_on": self.based_on, "overrides": self.overrides, "notes": self.notes}
        for which in ("front", "rear"):
            ax = self.axle(which)
            write_optimumk(ax, d / f"{which}.csv.tmp")
            (d / f"{which}.csv.tmp").replace(d / f"{which}.csv")
            meta[which] = {"rod_type": ax.rod_type, "rod_attach": ax.rod_attach, "members": _plain(ax.members),
                           "upright_mass_change": float(ax.upright_mass_change),
                           "baseline_link_mass": None if ax.baseline_link_mass is None else float(ax.baseline_link_mass)}
        (d / "design.yaml").write_text(yaml.safe_dump(meta, sort_keys=False))
        self.name = name
        return d

    def copy(self, name=None):
        c = copy.deepcopy(self)
        if name:
            c.based_on, c.name = self.name, name
        return c

    def axle(self, which) -> AxleDesign:
        if which not in ("front", "rear"):
            raise ValueError("axle is 'front' or 'rear'")
        return getattr(self, which)

    def _axles(self, which):
        return ("front", "rear") if which in ("both", "all") else (which,)

    # ------------------------------------------------------------------ hard points
    def point(self, axle, name):
        """A point in mm."""
        return self._pts(axle, name) * 1e3

    def _pts(self, axle, name):
        P = self.axle(axle).points
        if name not in P:
            raise KeyError(f"{axle} has no point '{name}'. Points: {', '.join(P)}")
        return P[name]

    def set_point(self, axle, name, xyz):
        """Put a point at [x, y, z] (numbers = mm; x forward from the front axle, y left, z up)."""
        self._pts(axle, name)
        self.axle(axle).points[name] = _vec(xyz)
        return self

    def set_points(self, axle, points: dict):
        """Several points at once: {"CHAS_LowFor": [x, y, z], ...}. A frame change is this with the CHAS_ points."""
        for k, v in points.items():
            self.set_point(axle, k, v)
        return self

    def move(self, axle, name, dx=0.0, dy=0.0, dz=0.0):
        """Shift a point (or a list of points) by dx forward, dy outboard (left), dz up."""
        d = np.array([length(dx), length(dy), length(dz)])
        for n in ([name] if isinstance(name, str) else name):
            self.axle(axle).points[n] = self._pts(axle, n) + d
        return self

    def points_table(self, axle, part=None, unit="mm"):
        """Every hard point of an axle (left corner). part: 'frame', 'upright', 'rod', 'rocker' or 'arb'."""
        f = 1e3 if unit == "mm" else 1 / INCH
        rows = [{"point": k, "part": POINTS.get(k, ("", ""))[0], "what": POINTS.get(k, ("", k))[1],
                 f"x_{unit}": v[0] * f, f"y_{unit}": v[1] * f, f"z_{unit}": v[2] * f}
                for k, v in self.axle(axle).points.items() if part is None or POINTS.get(k, ("",))[0] == part]
        return pd.DataFrame(rows).set_index("point")

    def changes(self, other, tol=1e-6):
        """Points and wheel values that differ from another design (mm / deg): what was changed."""
        rows = []
        for which in ("front", "rear"):
            a, b = self.axle(which), other.axle(which)
            for k in a.points:
                if k in b.points and np.linalg.norm(a.points[k] - b.points[k]) > tol:
                    d = (a.points[k] - b.points[k]) * 1e3
                    rows.append({"axle": which, "item": k, "what": POINTS.get(k, ("", k))[1], "dx_mm": d[0], "dy_mm": d[1],
                                 "dz_mm": d[2], "moved_mm": float(np.linalg.norm(d))})
            for k in a.wheel:
                if abs(a.wheel[k] - b.wheel.get(k, np.nan)) > tol:
                    rows.append({"axle": which, "item": f"wheel.{k}", "what": f"{b.wheel.get(k)} -> {a.wheel[k]}"})
            for k in ("rod_type", "rod_attach", "upright_mass_change"):
                if getattr(a, k) != getattr(b, k):
                    rows.append({"axle": which, "item": k, "what": f"{getattr(b, k)} -> {getattr(a, k)}"})
            for m in MEMBERS:
                if _member_key(a.members[m]) != _member_key(b.members[m]):
                    rows.append({"axle": which, "item": m, "what": f"{_member_text(b.members[m])} -> {_member_text(a.members[m])}"})
        for k in sorted(set(self.overrides) | set(other.overrides)):
            if self.overrides.get(k) != other.overrides.get(k):
                rows.append({"axle": k.split(".")[0], "item": k, "what": f"{other.overrides.get(k, '(car config)')} -> "
                                                                         f"{self.overrides.get(k, '(car config)')}"})
        return pd.DataFrame(rows, columns=["axle", "item", "what", "dx_mm", "dy_mm", "dz_mm", "moved_mm"])

    # ------------------------------------------------------------------ wheel and upright
    def set_wheel(self, axle, half_track=None, camber_deg=None, toe_deg=None, tire_diameter=None, move_upright=True):
        """Wheel position and alignment. A half-track change carries the upright's points with the wheel
        (move_upright=True), so the arms get longer or shorter and the frame stays where it is."""
        for which in self._axles(axle):
            ax = self.axle(which)
            if half_track is not None:
                d = length(half_track) - ax.wheel["half_track"]
                ax.wheel["half_track"] += d
                if move_upright:
                    out = ["UPRI_LowPnt", "UPRI_UppPnt", "UPRI_TiePnt"] + (["NSMA_PPAttPnt"] if ax.rod_attach == "upright" else [])
                    for k in out:
                        ax.points[k] = ax.points[k] + np.array([0.0, d, 0.0])
            if camber_deg is not None:
                ax.wheel["camber_deg"] = float(camber_deg)
            if toe_deg is not None:
                ax.wheel["toe_deg"] = float(toe_deg)
            if tire_diameter is not None:
                ax.wheel["tire_diameter"] = length(tire_diameter)
        return self

    def set_upright(self, axle, kpi_deg=None, caster_deg=None, keep="lower"):
        """Tilt the steering axis to a kingpin inclination and / or caster by moving one ball joint
        sideways / fore-aft at its present height. keep='lower' moves the upper ball joint."""
        for which in self._axles(axle):
            P = self.axle(which).points
            k = P["UPRI_UppPnt"] - P["UPRI_LowPnt"]
            kx = -k[2] * np.tan(np.radians(caster_deg)) if caster_deg is not None else k[0]
            ky = -k[2] * np.tan(np.radians(kpi_deg)) if kpi_deg is not None else k[1]
            new = np.array([kx, ky, k[2]])
            if keep == "lower":
                P["UPRI_UppPnt"] = P["UPRI_LowPnt"] + new
            else:
                P["UPRI_LowPnt"] = P["UPRI_UppPnt"] - new
        return self

    # ------------------------------------------------------------------ A-arms
    def arm_angle(self, axle, arm):
        """Angle between the two legs of an A-arm at the ball joint [deg]."""
        f, a, bj = (self._pts(axle, k) for k in ARMS[arm])
        return _angle(f - bj, a - bj)

    def set_arm_angle(self, axle, arm, angle_deg):
        """Open or close an A-arm to an included angle by sliding its two frame pickups along the
        arm's own pivot axis. The axis does not move, so the wheel's motion is unchanged: what
        changes is how the legs share the load, their length and their mass."""
        from scipy.optimize import brentq
        P = self.axle(axle).points
        kf, ka, kb = ARMS[arm]
        f, a, bj = P[kf], P[ka], P[kb]
        e = _unit(a - f)
        foot = f + ((bj - f) @ e) * e
        sf, sa = (f - foot) @ e, (a - foot) @ e
        ang = lambda k: _angle(foot + k * sf * e - bj, foot + k * sa * e - bj) - angle_deg
        if ang(0.02) * ang(50.0) > 0:
            raise ValueError(f"{axle} {arm} arm cannot reach {angle_deg} deg")
        k = brentq(ang, 0.02, 50.0)
        P[kf], P[ka] = foot + k * sf * e, foot + k * sa * e
        return self

    # ------------------------------------------------------------------ rod and rocker
    def set_rod(self, axle, rod_type=None, attach=None, outboard=None, rocker_end=None):
        """Pull or push rod. rod_type: 'pull' / 'push'. attach: what the outboard end is bolted to -
        'upright', 'lower' or 'upper' (A-arm). outboard / rocker_end: the rod's two end points [x, y, z]."""
        ax = self.axle(axle)
        if rod_type is not None:
            if rod_type not in ("pull", "push"):
                raise ValueError("rod_type is 'pull' or 'push'")
            ax.rod_type = rod_type
        if attach is not None:
            if attach not in _ATTACH_LABEL:
                raise ValueError("attach is 'upright', 'lower' or 'upper'")
            ax.rod_attach = attach
        if outboard is not None:
            ax.points["NSMA_PPAttPnt"] = _vec(outboard)
        if rocker_end is not None:
            ax.points["ROCK_RodPnt"] = _vec(rocker_end)
        return self

    def rod_angle(self, axle):
        """Rod angle from vertical [deg] (the angle in the car config's rod_angle_deg)."""
        P = self.axle(axle).points
        d = P["ROCK_RodPnt"] - P["NSMA_PPAttPnt"]
        return float(np.degrees(np.arccos(abs(d[2]) / np.linalg.norm(d))))

    def set_rod_angle(self, axle, angle_deg, with_damper_mount=True):
        """Lay the rod down or stand it up to an angle from vertical, at the same length, by swinging
        it about its outboard end in its own vertical plane. The rocker (pivot, axis, both arms, bar
        link) moves bodily with the rod's inboard end, and so does the damper's frame mount unless
        with_damper_mount=False - then the damper changes length and the ride height with it."""
        P = self.axle(axle).points
        o, r = P["NSMA_PPAttPnt"], P["ROCK_RodPnt"]
        d = r - o
        L = np.linalg.norm(d)
        hdir = np.array([d[0], d[1], 0.0])
        if np.linalg.norm(hdir) < 1e-9:
            hdir = np.array([0.0, -1.0, 0.0])          # a vertical rod leans inboard
        hdir = _unit(hdir)
        a = np.radians(angle_deg)
        new = o + L * (np.sin(a) * hdir + np.cos(a) * np.array([0.0, 0.0, np.sign(d[2]) or 1.0]))
        return self.move_rocker(axle, *((new - r) * 1e3), with_damper_mount=with_damper_mount)

    def move_rocker(self, axle, dx=0.0, dy=0.0, dz=0.0, with_damper_mount=False):
        """Move the whole rocker (pivot, axis, rod and damper arms, bar link point) without changing its shape."""
        P = self.axle(axle).points
        names = [k for k in ROCKER_BODY if k in P] + (["CHAS_AttPnt"] if with_damper_mount else [])
        return self.move(axle, names, dx, dy, dz)

    def rocker(self, axle):
        """Rocker shape and how the rod and damper meet it."""
        P = self.axle(axle).points
        c, e = P["CHAS_RocPiv"], _unit(P["CHAS_RocAxi"] - P["CHAS_RocPiv"])
        rad = lambda p: (p - c) - ((p - c) @ e) * e
        rr, rd = rad(P["ROCK_RodPnt"]), rad(P["ROCK_CoiPnt"])
        rod, dmp = P["NSMA_PPAttPnt"] - P["ROCK_RodPnt"], P["CHAS_AttPnt"] - P["ROCK_CoiPnt"]
        arm = lambda r, f: abs(np.cross(r, _unit(f)) @ e)            # moment arm about the pivot axis
        return {"rod arm [mm]": 1e3 * np.linalg.norm(rr), "damper arm [mm]": 1e3 * np.linalg.norm(rd),
                "angle between the arms [deg]": _angle(rr, rd),
                "rod to its arm [deg]": _angle(rod, rr), "damper to its arm [deg]": _angle(dmp, rd),
                "rod moment arm [mm]": 1e3 * arm(rr, rod), "damper moment arm [mm]": 1e3 * arm(rd, dmp),
                "damper force / rod force": arm(rr, rod) / max(arm(rd, dmp), 1e-12),
                "rod out of the rocker plane [deg]": 90.0 - _angle(rod, e), "damper out of the rocker plane [deg]": 90.0 - _angle(dmp, e),
                "rod length [mm]": 1e3 * np.linalg.norm(rod), "damper length [mm]": 1e3 * np.linalg.norm(dmp)}

    def set_rocker(self, axle, rod_arm=None, damper_arm=None, angle_deg=None, pivot=None, axis=None):
        """Rocker geometry. rod_arm / damper_arm: arm lengths from the pivot axis. angle_deg: angle
        between the two arms (the damper arm is swung about the pivot axis). pivot: move the pivot
        to [x, y, z], carrying the rocker with it. axis: direction of the pivot axis [x, y, z]
        (the rocker's arms are turned with it)."""
        for which in self._axles(axle):
            P = self.axle(which).points
            if pivot is not None:
                d = (_vec(pivot) - P["CHAS_RocPiv"]) * 1e3
                self.move_rocker(which, *d)
            c, e = P["CHAS_RocPiv"], _unit(P["CHAS_RocAxi"] - P["CHAS_RocPiv"])
            if axis is not None:
                e2 = _unit(np.array(axis, float))
                R = hp._align(e, e2)
                for k in ("CHAS_RocAxi", "ROCK_RodPnt", "ROCK_CoiPnt", "NSMA_UBarAttPnt"):
                    if k in P:
                        P[k] = c + R @ (P[k] - c)
                e = e2
            for key, L in (("ROCK_RodPnt", rod_arm), ("ROCK_CoiPnt", damper_arm)):
                if L is not None:
                    p = P[key]
                    ax_part = ((p - c) @ e) * e
                    r = (p - c) - ax_part
                    P[key] = c + ax_part + r * (length(L) / np.linalg.norm(r))
            if angle_deg is not None:
                rad = lambda p: (p - c) - ((p - c) @ e) * e
                rr, rd = rad(P["ROCK_RodPnt"]), rad(P["ROCK_CoiPnt"])
                now = np.arctan2(np.cross(rr, rd) @ e, rr @ rd)              # signed, about the axis
                turn = np.sign(now or 1.0) * np.radians(angle_deg) - now
                P["ROCK_CoiPnt"] = c + _rot(e, turn) @ (P["ROCK_CoiPnt"] - c)
        return self

    def angles(self, axle):
        """The angles of the linkage as drawn (static): arms, rod, rocker, steering axis."""
        P = self.axle(axle).points
        k = P["UPRI_UppPnt"] - P["UPRI_LowPnt"]
        rod = P["ROCK_RodPnt"] - P["NSMA_PPAttPnt"]
        n_low = _unit(np.cross(P["CHAS_LowFor"] - P["UPRI_LowPnt"], P["CHAS_LowAft"] - P["UPRI_LowPnt"]))
        tie = P["CHAS_TiePnt"] - P["UPRI_TiePnt"]
        r = self.rocker(axle)
        fv = lambda a, b: float(np.degrees(np.arctan2((P[a] - P[b])[2], abs((P[a] - P[b])[1]))))     # front view, from horizontal
        return pd.Series({
            "lower arm: angle between its legs [deg]": self.arm_angle(axle, "lower"),
            "upper arm: angle between its legs [deg]": self.arm_angle(axle, "upper"),
            "lower arm: front-view slope, ball joint above frame [deg]": fv("UPRI_LowPnt", "CHAS_LowFor"),
            "upper arm: front-view slope, ball joint above frame [deg]": fv("UPRI_UppPnt", "CHAS_UppFor"),
            "rod: angle from vertical [deg]": self.rod_angle(axle),
            "rod: angle to the lower arm's plane [deg]": 90.0 - _angle(rod, n_low) if _angle(rod, n_low) <= 90 else _angle(rod, n_low) - 90.0,
            "rod to its rocker arm [deg]": r["rod to its arm [deg]"],
            "damper to its rocker arm [deg]": r["damper to its arm [deg]"],
            "rocker: angle between the arms [deg]": r["angle between the arms [deg]"],
            "tie rod: front-view slope [deg]": float(np.degrees(np.arctan2(-tie[2], abs(tie[1])))),
            "kingpin inclination [deg]": float(np.degrees(np.arctan2(-k[1], k[2]))),
            "caster [deg]": float(np.degrees(np.arctan2(-k[0], k[2]))),
        })

    # ------------------------------------------------------------------ members, materials, masses
    def set_member(self, axle, member, od=None, wall=None, material=None):
        """Tube of 'lower_arm', 'upper_arm', 'tie_rod' or 'rod': outside diameter, wall thickness, material."""
        if member not in MEMBERS:
            raise ValueError(f"member is one of {MEMBERS}")
        if material is not None and material not in MATERIALS:
            raise ValueError(f"unknown material '{material}'. Known: {', '.join(MATERIALS)} (add_material adds one)")
        for which in self._axles(axle):
            s = self.axle(which).members[member]
            if od is not None:
                s["od"] = length(od)
            if wall is not None:
                s["wall"] = length(wall)
            if material is not None:
                s["material"] = material
            if s["wall"] * 2 >= s["od"]:
                raise ValueError(f"{which} {member}: wall {s['wall'] * 1e3:.2f} mm does not fit in a {s['od'] * 1e3:.2f} mm tube")
            s["source"] = "design"
        return self

    def set_upright_mass(self, axle, change=None, old=None, new=None):
        """Mass change of the wheel assembly per corner (upright, hub, bearings, brake, wheel): either
        the change directly ('-0.3 kg'), or the old and new part masses."""
        d = float(parse_quantity(change)) if change is not None else float(parse_quantity(new)) - float(parse_quantity(old))
        for which in self._axles(axle):
            self.axle(which).upright_mass_change = d
        return self

    def mark_as_built(self):
        """Call after entering the car's real tube sizes: makes the present links and wheel assembly
        the reference that mass changes are measured from."""
        for which in ("front", "rear"):
            ax = self.axle(which)
            ax.baseline_link_mass = sum(ax.link_masses().values())
            ax.upright_mass_change = 0.0
        return self

    def members_table(self, axle):
        ax = self.axle(axle)
        L, M = ax.link_lengths(), ax.link_masses()
        rows = []
        for n, (_, _, m) in LINKS.items():
            s = ax.members[m]
            rows.append({"link": n, "member": m, "length_mm": 1e3 * L[n], "od_mm": 1e3 * s["od"], "wall_mm": 1e3 * s["wall"],
                         "material": s["material"], "mass_g": 1e3 * M[n], "size_source": s.get("source", "")})
        return pd.DataFrame(rows).set_index("link")

    def mass_change(self):
        """What the member and upright changes do to the car's masses, relative to the car as built.
        Per corner: unsprung = half of the links' change + the wheel assembly's change."""
        out = {}
        for which in ("front", "rear"):
            ax = self.axle(which)
            links = sum(ax.link_masses().values())
            d_links = links - (ax.baseline_link_mass if ax.baseline_link_mass is not None else links)
            z = float(np.mean([0.5 * (ax.points[a][2] + ax.points[b][2]) for a, b, _ in LINKS.values()]))
            out[which] = {"links_kg": links, "d_links_kg": d_links, "d_upright_kg": ax.upright_mass_change,
                          "d_unsprung_kg": UNSPRUNG_SHARE * d_links + ax.upright_mass_change,
                          "d_corner_kg": d_links + ax.upright_mass_change, "links_height_m": z,
                          "wheel_center_height_m": ax.wheel["tire_diameter"] / 2}
        return out

    # ------------------------------------------------------------------ everything else on the car
    def set(self, path, value):
        """Any value of the car config, e.g. D.set("front.spring_rate", "300 lbf/in"),
        D.set("rear.arb_blade_length", "2.42 in"), D.set("front.damping_ratio_bump", 0.7)."""
        self.overrides[path] = value
        return self

    # ------------------------------------------------------------------ into the lap simulation
    def to_config(self, base_cfg, workdir=None):
        """A copy of the car with this suspension: hard-point files, track / wheelbase, alignment,
        rod, masses and CG moved by the member changes, then the overrides."""
        c = base_cfg.copy()
        work = Path(workdir) if workdir else DESIGNS / ".work"
        for which in ("front", "rear"):
            ax, cax = self.axle(which), getattr(c, which)
            f = work / f"{which}_{ax.key()}.csv"
            if not f.exists():
                write_optimumk(ax, f)
            cax.hardpoint_file = str(f)
            cax.hardpoints = None
            cax.static_camber_deg = ax.wheel["camber_deg"]
            cax.static_toe_deg = 0.0            # the wheel's toe is in the hard-point file; the config value adds to it
            cax.rod_type = ax.rod_type
            s = ax.members["rod"]
            cax.rod_od, cax.rod_id, cax.rod_E = s["od"], s["od"] - 2 * s["wall"], MATERIALS[s["material"]]["E"]
            cax.rod_length = ax.link_lengths()["pull/push rod"]
        c.geometry.track_front, c.geometry.track_rear = 2 * self.front.wheel["half_track"], 2 * self.rear.wheel["half_track"]
        c.geometry.wheelbase = self.front.wheel["x_offset"] - self.rear.wheel["x_offset"]
        if abs(self.front.wheel["tire_diameter"] - self.rear.wheel["tire_diameter"]) < 1e-9:
            c.tires.tire_radius = self.front.wheel["tire_diameter"] / 2
        mc = self.mass_change()
        m0, ff0, h0 = c.mass.total, c.mass.front_weight_fraction, c.mass.cg_height
        dm = {w: 2 * mc[w]["d_corner_kg"] for w in mc}
        if any(abs(v) > 1e-9 for v in dm.values()):
            m1 = m0 + dm["front"] + dm["rear"]
            mz = sum(2 * (mc[w]["d_links_kg"] * mc[w]["links_height_m"] + mc[w]["d_upright_kg"] * mc[w]["wheel_center_height_m"])
                     for w in mc)
            c.mass.mass_no_driver += dm["front"] + dm["rear"]
            c.mass.front_weight_fraction = (m0 * ff0 + dm["front"]) / m1
            c.mass.cg_height = (m0 * h0 + mz) / m1
            for w, key in (("front", "unsprung_mass_front"), ("rear", "unsprung_mass_rear")):
                if getattr(c.mass, key) is not None:
                    setattr(c.mass, key, getattr(c.mass, key) + mc[w]["d_unsprung_kg"])
        for k, v in self.overrides.items():
            c.set(k, v)
        c.name = self.name
        return c

    def __repr__(self):
        return f"SuspensionDesign('{self.name}': front {self.front.rod_type} rod, rear {self.rear.rod_type} rod, {len(self.overrides)} config overrides)"


# ----------------------------------------------------------------------------- helpers
def _axle_from_file(which, path, rod_type):
    d = hp.load_optimumk_csv(path)
    att = str((d["attach"].get("Push Pull") or ("", "", "Upright"))[2]).lower()
    need = [k for k in POINTS if k not in d["points"] and k not in ("NSMA_UBarAttPnt", "UBAR_AttPnt", "CHAS_PivPnt")]
    if need:
        raise ValueError(f"{path}: hard points missing: {need}")
    return AxleDesign(which, str(path), d["points"], d["wheel"], rod_type,
                      "lower" if "low" in att else "upper" if "upp" in att else "upright")


def list_designs(root=None):
    d = Path(root) / "designs" / "suspension" if root else DESIGNS
    return sorted(p.parent.name for p in d.glob("*/design.yaml")) if d.exists() else []


def _slug(name):
    return "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in str(name).strip()) or "design"


def _member_key(s):
    return (round(s["od"], 7), round(s["wall"], 7), s["material"])


def _member_text(s):
    return f"{s['od'] / INCH:.3f} x {s['wall'] / INCH:.3f} in {s['material']}"


def _plain(o):
    if isinstance(o, dict):
        return {k: _plain(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_plain(v) for v in o]
    if isinstance(o, np.generic):
        return o.item()
    return o
