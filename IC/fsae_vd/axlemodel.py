"""One interface for an axle's kinematics, built either from the CT17 hardpoint
files (3-D linkage solution) or, if no file is given, from the summary values in
the config (roll-center height + FVSA, linear camber gain)."""
from __future__ import annotations

import functools

import numpy as np
from scipy import optimize

from . import arb
from . import hardpoints as hp
from .config import CarConfig, MissingDataError


@functools.lru_cache(maxsize=16)
def _load(path):
    return hp.load_optimumk_csv(path)


TRAVEL = 0.045        # half-width of the kinematics table around the static wheel position [m]
REACH = 0.075         # furthest static wheel position a pull-rod change may set, from design ride height [m]


@functools.lru_cache(maxsize=256)
def _analyze(path, front, d_rod, d_tie, h, L, bias, lo=-TRAVEL, hi=TRAVEL):
    c = hp.Corner(_load(path), front)
    travel = np.linspace(lo, hi, int(round((hi - lo) / 0.003)) + 1)          # 3 mm steps (31 points for +-45 mm)
    k = hp.analyze_corner(c, travel, h, L, bias, d_rod=d_rod, d_tie=d_tie)
    base = hp.analyze_corner(c, np.array([0.0]), None, None, None) if (d_rod or d_tie) else k
    return c, k, base.static["damper_length_static"]


@functools.lru_cache(maxsize=256)
def _static_travel(path, front, d_rod, d_tie, L0):
    """Wheel travel at which the damper sits at its baseline length L0 (same spring load) with the pull rod
    changed by d_rod. Sweeps +-REACH and takes the crossing nearest design ride height; None if there is none."""
    c = hp.Corner(_load(path), front)
    z = np.linspace(-REACH, REACH, 51)
    k = hp.analyze_corner(c, z, None, None, None, d_rod=d_rod, d_tie=d_tie)
    g = np.asarray(k.damper_len) - L0
    cross = [i for i in range(len(z) - 1) if g[i] == 0 or g[i] * g[i + 1] < 0]
    if not cross:
        return None
    i = min(cross, key=lambda i: abs(z[i] + z[i + 1]))
    if g[i] == 0:
        return float(z[i])
    return float(optimize.brentq(lambda t: np.interp(t, z, g), z[i], z[i + 1]))


class AxleModel:
    def __init__(self, cfg: CarConfig, which: str):
        self.which = which
        self.front = which == "front"
        ax = cfg.front if self.front else cfg.rear
        self.ax = ax
        self.track = cfg.geometry.track_front if self.front else cfg.geometry.track_rear
        adj = cfg.adjust
        self.shim = adj.camber_shim_front if self.front else adj.camber_shim_rear
        self.notes = []
        from .adjust import shim_change_range
        rng = shim_change_range(cfg.adjustability)
        if rng and self.shim and not (rng[0] - 1e-6 <= self.shim <= rng[1] + 1e-6):
            a = cfg.adjustability
            self.notes.append(f"{which} camber shim change {self.shim / 0.0254:+.3f} in is outside what the bracket takes "
                              f"({rng[0] / 0.0254:+.3f} to {rng[1] / 0.0254:+.3f} in: {sum(a.shims_installed)} shims fitted "
                              f"at the static camber, at most {a.shims_max})")
        self.source = "hardpoints" if ax.hardpoint_file else "config"
        if ax.hardpoint_file:
            d_rod = round(adj.pull_rod_front if self.front else adj.pull_rod_rear, 7)
            d_tie = round(adj.tie_rod_front if self.front else adj.tie_rod_rear, 7)
            args = (str(ax.hardpoint_file), self.front, d_rod, d_tie, cfg.mass.cg_height,
                    cfg.geometry.wheelbase, cfg.brakes.front_bias or 0.6)
            c, k, L0 = _analyze(*args)
            # static wheel position: same spring length (load) as the baseline pull rod
            self.z_static = 0.0
            if d_rod:
                f = lambda z: np.interp(z, k.travel, k.damper_len) - L0
                if f(k.travel[0]) * f(k.travel[-1]) < 0:
                    self.z_static = float(optimize.brentq(f, k.travel[0], k.travel[-1]))
                else:                                # a long rod change: the static point is off the table
                    z = _static_travel(str(ax.hardpoint_file), self.front, d_rod, d_tie, L0)
                    if z is None:
                        raise ValueError(
                            f"{which} pull-rod change of {d_rod * 1e3:+.1f} mm moves the wheel more than "
                            f"{REACH * 1e3:.0f} mm from design ride height, past what the linkage reaches. "
                            f"The value is in meters: 2 mm is 0.002.")
                    self.z_static = z
                    lo, hi = min(-TRAVEL, np.floor((z - TRAVEL) * 1e3) / 1e3), max(TRAVEL, np.ceil((z + TRAVEL) * 1e3) / 1e3)
                    c, k, L0 = _analyze(*args, lo, hi)          # table wide enough for +-45 mm about static
                    self.notes.append(f"{which}: pull rod {d_rod * 1e3:+.1f} mm sets the wheel "
                                      f"{z * 1e3:+.1f} mm from design ride height")
            self.corner, self.k = c, k
            self.body_rise = -self.z_static          # body rises when the wheel sits in droop
            s = k.static
            self.kpi_deg, self.caster_deg = s["kpi_deg"], s["caster_deg"]
            self.scrub, self.trail = s["scrub_radius"], s["mech_trail"]
            dl = np.gradient(k.damper_len, k.travel)
            self.mr_d = float(-np.interp(self.z_static, k.travel, dl))       # damper shortening per wheel bump
            self.rod_angle_deg = s["pull_rod_angle_from_vertical_deg"]
            self.fvsa = s["fvsa"]
            self.blade_rate = (float(np.interp(self.z_static, k.travel, np.gradient(k.blade, k.travel)))
                               if k.blade is not None else None)
            self.blade_len_file = s.get("blade_length_in_file")
            self.anti = {kk: s[kk] for kk in ("anti_dive", "anti_lift", "anti_squat") if kk in s}
            # static toe (+ in) set in the config adds to the toe of the hardpoint linkage (a toe change
            # without moving a point, like a tie-rod turn the hardpoint file does not record)
            self.toe_offset = float(ax.static_toe_deg or 0.0)
            self.toe_static = float(np.interp(self.z_static, k.travel, k.toe)) + self.toe_offset
            if not ax.use_hardpoint_rc and ax.roll_center_height is not None:
                off = ax.roll_center_height - float(np.interp(0.0, k.travel, k.rc_height))
                self._rc = lambda z: np.interp(z, k.travel, k.rc_height) + off
                self.notes.append(f"{which}: roll-center curve shifted to the configured static height")
            else:
                self._rc = lambda z: np.interp(z, k.travel, k.rc_height)
        else:
            if ax.roll_center_height is None or ax.fvsa_length is None:
                raise MissingDataError(f"{which}: give hardpoint_file, or roll_center_height and fvsa_length")
            self.corner = self.k = None
            self.z_static = self.body_rise = 0.0
            self.kpi_deg, self.caster_deg = ax.kpi_deg or 0.0, ax.caster_deg or 0.0
            self.scrub, self.trail = ax.scrub_radius, ax.mechanical_trail
            self.mr_d = None
            self.rod_angle_deg = ax.rod_angle_deg
            self.fvsa = ax.fvsa_length
            self.blade_rate = None
            self.blade_len_file = None
            self.anti = {}
            self.toe_offset = 0.0
            self.toe_static = ax.static_toe_deg or 0.0
            rc0 = ax.roll_center_height
            self._rc = lambda z: np.full(np.shape(z), rc0, float) if np.ndim(z) else rc0

    # -------------------------------------------------------------- curves
    def rc(self, heave):
        return self._rc(self.z_static + np.asarray(heave, float))

    def dcamber(self, z):
        """Camber change relative to the body [deg] (+ top outboard) at wheel travel z (+ bump)."""
        if self.k is None:
            return np.degrees(-np.asarray(z, float) / self.fvsa)
        return np.interp(self.z_static + np.asarray(z, float), self.k.travel, self.k.camber) - \
            np.interp(self.z_static, self.k.travel, self.k.camber)

    def static_camber(self):
        c0 = self.ax.static_camber_deg or 0.0
        sh = hp.camber_per_shim(self.corner, self.shim) if self.corner is not None and self.shim else \
            (np.degrees(np.arctan2(self.shim, 0.2034)) if self.shim else 0.0)
        ride = (np.interp(self.z_static, self.k.travel, self.k.camber) if self.k is not None else 0.0)
        return c0 + sh + ride

    def toe(self, z=0.0):
        if self.k is None:
            return self.toe_static
        return np.interp(self.z_static + np.asarray(z, float), self.k.travel, self.k.toe) + self.toe_offset

    # -------------------------------------------------------------- ARB
    def arb_roll_stiffness(self):
        """ARB roll stiffness [N*m/rad] from the hardpoint drop-link geometry and the
        bar's cross sections: K = k_bar * k^2 * t^2, with k = blade rotation per wheel travel
        scaled by (blade length in the file / selected blade length) and k_bar the tube
        (G J / L_t) in series with both blades' bending (see arb.py)."""
        ax = self.ax
        if ax.arb_roll_stiffness is not None:
            return np.degrees(1) * ax.arb_roll_stiffness
        if self.blade_rate is None or None in (ax.arb_torsion_length, ax.arb_od):
            return None
        Lb = ax.arb_blade_length
        if Lb is None:
            Lb = self.blade_len_file
            self.notes.append(f"{self.which}: ARB blade length not set - using the {Lb / 0.0254:.2f} in "
                              "blade implied by the hardpoint file")
        if Lb == 0:
            return 0.0     # disconnected
        return arb.roll_stiffness(ax, self.arb_rot_per_travel(Lb), Lb, self.track)

    def arb_blade_length(self):
        Lb = self.ax.arb_blade_length
        return self.blade_len_file if Lb is None else Lb

    def arb_rot_per_travel(self, Lb=None):
        """Blade rotation per wheel travel [rad/m] at blade length Lb (hardpoints, or arb_motion_ratio / Lb)."""
        Lb = self.arb_blade_length() if Lb is None else Lb
        if not Lb:
            return None
        if self.blade_rate is not None:
            return self.blade_rate * self.blade_len_file / Lb
        mr = self.ax.arb_motion_ratio
        return None if mr is None else mr / Lb

    def arb_report(self, roll_deg=None):
        """Cross sections, stiffness split, mass and stress of this axle's ARB (arb.arb_report)."""
        return arb.arb_report(self.ax, self.arb_rot_per_travel(), self.arb_blade_length(), self.track, roll_deg)

    def summary(self):
        d = {"source": self.source, "kpi_deg": self.kpi_deg, "caster_deg": self.caster_deg,
             "scrub_radius_mm": (self.scrub or np.nan) * 1000, "mech_trail_mm": (self.trail or np.nan) * 1000,
             "rc_static_in": float(self.rc(0.0)) / 0.0254, "fvsa_in": self.fvsa / 0.0254,
             "static_camber_deg": self.static_camber(), "static_toe_deg": float(self.toe(0.0)),
             "body_rise_mm": self.body_rise * 1000}
        if self.mr_d:
            d["motion_ratio_wheel_per_damper"] = 1 / self.mr_d
        if self.rod_angle_deg is not None:
            d["rod_angle_deg"] = self.rod_angle_deg
        d.update({k: v for k, v in self.anti.items()})
        return d
