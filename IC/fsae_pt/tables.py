"""Drive force, gear and equivalent mass of the IC car on a speed grid (powertrain data shared by the transient chassis,
the sweeps and the archived quasi-steady solver)."""
from __future__ import annotations

import numpy as np

from .vehicle_pt import PTVehicle


class PTTables:
    """Per-gear WOT force, equivalent mass and resistance on a fine speed grid (fast lookups)."""

    def __init__(self, veh: PTVehicle, coolant_temp=None, fan_on=False, dv=0.05, v_max=45.0):
        dt = veh.dt
        self.v = np.arange(0.0, v_max + dv, dv)
        self.dv = dv
        self.n = dt.n_gears
        self.F = np.stack([dt.wheel_force_wot(self.v, k, coolant_temp, fan_on) for k in range(1, self.n + 1)])
        self.meq = np.array([dt.equivalent_mass(k, veh.m) for k in range(1, self.n + 1)])
        resist = getattr(veh, "resist_drive", veh.resist)     # on power: DRS open when fitted
        self.R = resist(np.maximum(self.v, 0.0))
        self.vmax_gear = dt.top_speed_in_gear()
        self.shift_rpm = dt.shift_rpms(veh.m, lambda v: resist(v))
        self.v_shift = np.array([dt.v_at(r, k) for k, r in enumerate(self.shift_rpm, start=1)] + [self.vmax_gear[-1]])
        self.v_min = dt.v_at(veh.ptc.engine.min_drive_rpm, np.arange(1, self.n + 1))
        # equivalent mass per gear and speed (gear 1 below lock-up: clutch slipping at launch)
        self.v_lock = dt.launch_lockup_speed()
        self.meq_v = np.repeat(self.meq[:, None], self.v.size, axis=1)
        self.meq_v[0, self.v < self.v_lock] = dt.equivalent_mass(1, veh.m, clutch_slipping=True)
        A = (self.F - self.R[None, :]) / self.meq_v
        # best gear per speed respecting shift points
        Ab = np.where(self.v[None, :] <= self.v_shift[:, None] * 1.0001, A, -np.inf)
        Ab[0] = np.where(np.isfinite(Ab[0]), Ab[0], A[0])
        lrg = int(max(1, getattr(veh.ptc.gearbox, "lowest_running_gear", 1)))
        if lrg > 1:     # drivers' strategy: no gear below lrg after the launch (unless it would lug)
            hold = self.v[None, :] >= self.v_min[lrg - 1]
            Ab[:lrg - 1] = np.where(hold, -np.inf, Ab[:lrg - 1])
        self.best = 1 + np.argmax(Ab, axis=0)
        self.A = A
        env = A.max(0)
        neg = np.flatnonzero((env <= 0) & (self.v > 5))
        self.v_top = float(self.v[neg[0]]) if neg.size else float(self.v[-1])

    def idx(self, v):
        return min(int(v / self.dv + 0.5), self.v.size - 1)
