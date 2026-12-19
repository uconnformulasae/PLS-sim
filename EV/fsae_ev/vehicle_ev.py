"""The EV as an fsae_vd vehicle.

``EVVehicle`` is the same chassis model as the IC car (load transfer, roll, camber, kinematics from
the hardpoints, tires, aero: fsae_vd.Vehicle) and the same differential model (fsae_pt), with the
motor / inverter / accumulator in place of the engine and gearbox:

* drive force limit = the motor torque the accumulator can supply at each speed (EVTables);
* under braking the differential's coast side is loaded by the regen torque instead of engine braking.

Hub-motor layouts (``drivetrain.layout`` = rear_hub / awd_hub) have no differential: every driven wheel has
its own motor, so the drive is placed wheel by wheel (``_wheel_fx_hub``): front / rear by axle load or a fixed
share, left / right between equal torque and load-proportional (``hub.torque_vectoring``), each wheel inside
its own motor's limit. The left-right difference is a yaw moment in the axle balance, as the differential's is.
The mass changes of the layout (``config.apply_layout_mass``) are applied before the chassis model is built.

``traction_ggv()`` (tires + differential only) is what the lap solver uses; the powertrain limit is
applied in the solver from the tables of the current SOC and temperatures.
"""
from __future__ import annotations

import numpy as np

from ._paths import LAPSIM_ROOT  # noqa: F401
from fsae_vd.vehicle import Vehicle
from fsae_pt.drivetrain import Differential
from fsae_pt.vehicle_pt import PTVehicle

from .config import EVConfig, apply_layout_mass
from .powertrain import EVPowertrain, EVTables

ASSUMED_CRR = 0.020


class _DriveLimit:
    """Stands in for fsae_vd's Powertrain: the force the motor can put down at each speed."""

    def __init__(self, veh):
        self.veh = veh
        self.unlimited = False

    def available(self):
        return True

    def force(self, v):
        v = np.atleast_1d(np.asarray(v, float))
        if self.unlimited:
            return np.full(v.shape, np.inf)
        T = self.veh.tables0
        return np.interp(v, T.v, T.F) * (self.veh.m / T.meq)


class EVVehicle(PTVehicle):
    def __init__(self, cfg, evc: EVConfig, bcfg):
        cfg = cfg.copy()
        cfg, self.layout_notes = apply_layout_mass(cfg, evc)
        self.assumed = []
        if cfg.tires.rolling_resistance is None:
            cfg.tires.rolling_resistance = ASSUMED_CRR
            self.assumed.append(f"tires.rolling_resistance = {ASSUMED_CRR} (ASSUMED, fit a coast-down)")
        cfg.powertrain.kind = "EV"
        Vehicle.__init__(self, cfg)
        self.evc = self.ptc = evc
        self.bcfg = bcfg
        self.ep = self.dt = EVPowertrain(evc, bcfg, cfg.tires.tire_radius, self.m)
        self.cfg.powertrain.final_drive_ratio = self.ep.G
        self.hub = self.ep.hub
        if self.hub:
            # models that only know a rear differential (the time-domain chassis) see an open one: equal torque
            # to the two rear wheels. They read hub_drive for the front share and the left / right split.
            e = evc.copy()
            e.differential.type = "open"
            self.diff = Differential(e)
            h = evc.hub
            self.hub_drive = {"front_motors": self.ep.nf, "rear_motors": self.ep.nr,
                              "front_share": (None if h.front_torque_share is None else float(np.clip(h.front_torque_share, 0, 1)))
                              if self.ep.nf else 0.0,
                              "torque_vectoring": float(np.clip(h.torque_vectoring, 0.0, 1.0))}
        else:
            self.diff = Differential(evc)
            self.hub_drive = None
        if self.hub:
            # the motor reacts on the upright, so the rear drive force acts along the outboard (brake) force line:
            # anti-squat = that line's slope x the rear share of the drive, not the inboard-differential value
            bias = self.bias if self.bias is not None else 0.6
            phi0 = self.hub_drive["front_share"] if self.hub_drive["front_share"] is not None else self.ff
            self.anti["anti_squat"] = self.anti["anti_lift"] / max(1 - bias, 1e-6) * (1 - (phi0 if self.ep.nf else 0.0))
        self._tables0 = None
        self.pt = _DriveLimit(self)
        self.warnings += self.assumed + self.layout_notes

    # nominal tables (start-of-event SOC and temperatures)
    @property
    def tables0(self) -> EVTables:
        if self._tables0 is None:
            self._tables0 = self.tables()
        return self._tables0

    def tables(self, state=None, p_limit=None) -> EVTables:
        return EVTables(self.ep, getattr(self, "resist_drive", self.resist), state, p_limit)

    # ---------------------------------------------------------------- drive split
    def _wheel_fx(self, v, ax, st=None):
        if self.hub:
            return self._wheel_fx_hub(v, ax, st)
        need = self.m * ax + (self.resist_state(st) if st is not None else self.resist(v))
        drive = np.maximum(need, 0.0)
        brk = np.maximum(-need, 0.0)
        bias = self.bias if self.bias is not None else 0.6
        fo = fi = brk * bias / 2
        rb = brk * (1 - bias) / 2
        if st is None:
            return {"fo": fo, "fi": fi, "ro": drive / 2 + rb, "ri": drive / 2 + rb}, drive, brk
        kap_t = self.tr * np.abs(st["ay"]) / np.maximum(st["v"], 1.0) ** 2
        ci, co = self._rear_caps(st)
        Fi, Fo, ok = self.diff.split(drive, ci, co, st["Fz"]["ri"], st["Fz"]["ro"], kap_t, self.ep.r)
        if np.any(brk > 0) and self.diff.type != "open":
            # coast side of the diff: loaded by the regen torque at the axle (preload alone without regen)
            T = self.tables0
            t_regen = np.interp(st["v"], T.v, T.F_regen) * self.ep.r
            fi_k, fo_k = self.diff.locked_split(-2 * rb, ci, co, st["Fz"]["ri"], st["Fz"]["ro"], kap_t)
            lock_c = self.diff.lock_torque(t_regen, coast=True) / self.ep.r
            dF_c = np.where(brk > 0, np.minimum(np.maximum(fi_k - fo_k, 0.0), lock_c), 0.0)
        else:
            dF_c = np.zeros_like(drive)
        ro = np.where(brk > 0, rb + dF_c / 2, Fo)
        ri = np.where(brk > 0, np.abs(rb - dF_c / 2), Fi)
        self._diff_ok = np.where(brk > 0, True, ok)
        self._mz = np.where(brk > 0, -dF_c, Fo - Fi) * self.tr / 2
        return {"fo": fo, "fi": fi, "ro": ro, "ri": ri}, drive, brk

    # ---------------------------------------------------------------- hub motors
    def _wheel_fx_hub(self, v, ax, st=None):
        """Per-wheel longitudinal force with a motor at each driven wheel (no differential).

        Weights: front axle share phi (0 for rear_hub; hub.front_torque_share, or the axle's share of the load),
        and in each axle the inside wheel's share 0.5 + tv * (its share of the axle load - 0.5). A wheel asked for
        more than its own motor can give (EVTables.F_wheel) passes the excess to the wheels with torque left, by
        the same weights. Friction brakes by the fixed bias (regen is blended inside the same force)."""
        need = self.m * ax + (self.resist_state(st) if st is not None else self.resist(v))
        drive = np.maximum(need, 0.0)
        brk = np.maximum(-need, 0.0)
        bias = self.bias if self.bias is not None else 0.6
        fb, rb = brk * bias / 2, brk * (1 - bias) / 2
        hd = self.hub_drive
        if st is None:
            phi = (hd["front_share"] if hd["front_share"] is not None else self.ff) if self.ep.nf else 0.0
            return {"fo": phi * drive / 2 + fb, "fi": phi * drive / 2 + fb,
                    "ro": (1 - phi) * drive / 2 + rb, "ri": (1 - phi) * drive / 2 + rb}, drive, brk
        Fz = {k: np.maximum(np.asarray(x, float), 0.0) for k, x in st["Fz"].items()}
        f_ax, r_ax = Fz["fo"] + Fz["fi"], Fz["ro"] + Fz["ri"]
        if not self.ep.nf:
            phi = 0.0
        elif hd["front_share"] is not None:
            phi = hd["front_share"]
        else:
            phi = f_ax / np.maximum(f_ax + r_ax, 1e-6)
        tv = hd["torque_vectoring"]
        wf = 0.5 + tv * (Fz["fi"] / np.maximum(f_ax, 1e-6) - 0.5)          # inside wheel's share of its axle
        wr = 0.5 + tv * (Fz["ri"] / np.maximum(r_ax, 1e-6) - 0.5)
        w = {"fo": phi * (1 - wf), "fi": phi * wf, "ro": (1 - phi) * (1 - wr), "ri": (1 - phi) * wr}
        keys = ("fo", "fi", "ro", "ri") if self.ep.nf else ("ro", "ri")
        d = {k: drive * w[k] for k in keys}
        if np.any(drive > 0):
            T = self.tables0
            cap = np.interp(st["v"], T.v, T.F_wheel)                         # one motor at its wheel
            for _ in range(3):
                over = sum(np.maximum(d[k] - cap, 0.0) for k in keys)
                d = {k: np.minimum(d[k], cap) for k in keys}
                room = sum(np.where(d[k] < cap * 0.9999, w[k], 0.0) for k in keys)
                d = {k: d[k] + np.where(d[k] < cap * 0.9999, over * w[k] / np.maximum(room, 1e-9), 0.0) for k in keys}
            left = np.maximum(drive - sum(d.values()), 0.0)                 # every motor at its limit (tire-only envelope)
            d = {k: d[k] + left * w[k] / np.maximum(sum(w[q] for q in keys), 1e-9) for k in keys}
        z = np.zeros_like(drive)
        d = {k: d.get(k, z) for k in ("fo", "fi", "ro", "ri")}
        self._diff_ok = np.ones(np.shape(drive), bool)                      # a spinning wheel shows as combined-slip overload
        self._mz = (d["ro"] - d["ri"]) * self.tr / 2 + (d["fo"] - d["fi"]) * self.tf / 2
        self._drive_w = d
        return {"fo": d["fo"] + fb, "fi": d["fi"] + fb, "ro": d["ro"] + rb, "ri": d["ri"] + rb}, drive, brk

    def diff_state(self, v, ax, ay):
        out = super().diff_state(v, ax, ay)
        if self.hub:                                                       # drive force of each wheel [N] (no brakes)
            out["drive_w"] = {k: np.where(out["drive"] > 0, x, 0.0) for k, x in self._drive_w.items()}
        return out
