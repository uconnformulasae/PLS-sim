"""The standing start on the multibody car itself (time domain): the wheelspin phase of the acceleration event.

``fsae_pt.dynamics.DrivelineModel`` launches a car that is one mass with a rear axle: its load transfer is a formula
with a lag, its two rear tires are one, and it has no suspension. Here the same engine, clutch and gearbox drive the
multibody chassis (``CornerChassisModel`` or ``fsae_mbd.MBChassisModel`` with the split rear axle), so everything after
the clutch is the chassis model's own: the diff carrier and the Drexler, the two halfshafts, each rear wheel's spin,
the carcass slip of each tire, the tire forces at the load the suspension puts on them (squat, pitch, anti-squat,
the unsprung masses), aero and rolling resistance.

What is coupled on
    crank        J_e dw_e/dt = T_eng(w_e, throttle, ignition cut, limiter) - T_clutch / i_primary
    clutch       Coulomb, as the launch simulator: slipping it passes its capacity in the direction of the slip; stuck,
                 crank and gearbox turn as one while the torque to hold is within the capacity. The instant the slip
                 ends is located inside the step.
    gearbox      ratio and efficiency to the diff carrier; an upshift cuts the ignition for upshift_time and swaps
                 the ratio half-way through the cut.
The chassis model is built without a powertrain (its drive input is then the torque on the carrier, and the carrier
has its own inertia only). The inertia upstream of the carrier, J_up (gearbox output; with the clutch stuck also the
crank, eta N^2 J_e), is put on as the torque that gives the carrier the same acceleration:

    T_drive = T_shafts + (T_in - T_shafts) J_0 / (J_0 + J_up)        J_0: carrier + side gears (chassis model)

Tire past its data. A dumped clutch slides the rear tires at up to 15 m/s; the tire data ends at 2 m/s. The chassis
tire is therefore built with ``sliding_friction`` (``CornerChassisModel``): the same hold at the last measured slip and
the same fall with sliding speed as the launch simulator, with the numbers of ``launch`` in the powertrain config.

The two launches (``run``): as driven (full throttle on the launch limiter, clutch let go, 2nd when the tires have
hooked up) and controlled (clutch slipped and ignition cut to hold the slip of peak force), the same rules as
``DrivelineModel.launch_and_shifts``. Straight ahead: no steering input (the car and the Drexler are symmetric).
"""
from __future__ import annotations

import dataclasses as dc
import math

import casadi as ca
import numpy as np
import pandas as pd

MODELS = ("mbd", "corner")


@dc.dataclass
class LaunchRun:
    t: np.ndarray
    x: np.ndarray                 # chassis states, one row per output step (``model.x_names``)
    trace: pd.DataFrame           # t, s, v, ax, rpm, gear, slip (worst rear), slip_rl/rr, Fz_rl/rr, Fx_rl/rr,
                                  # T_hs_rl/rr, clutch_slip_rpm, stuck, pitch_deg (mbd)
    model: str
    x_names: tuple = ()           # names of the columns of ``x``

    def time_to(self, s):
        """Time from rest to distance ``s`` [m] (nan if the run stops short of it)."""
        d = self.trace
        return float(np.interp(s, d["s"], d["t"])) if d["s"].iloc[-1] >= s else float("nan")


def chassis(veh, kind="mbd", tire_temp_C=None):
    """The chassis model a launch runs on: split rear axle, no powertrain, the tire's sliding friction on.
    ``veh``: the vehicle with that model's grip scaling (``fsae_vd.for_model``)."""
    la = veh.ptc.launch
    kw = dict(saturate_drive=False, tire_temp_C=tire_temp_C, driveline="halfshafts", powertrain=None,
              sliding_friction=(la.slip_data_max, la.sliding_speed_ref, la.sliding_speed_decay))
    if kind == "mbd":
        from fsae_mbd.car_sym import MBChassisModel
        return MBChassisModel(veh, **kw)
    if kind == "corner":
        from .chassis_corner_sym import CornerChassisModel
        return CornerChassisModel(veh, **kw)
    raise ValueError(f"a launch runs on the 'mbd' or 'corner' model, not {kind!r} (the lumped-axle model has no wheel spin)")


class MBLaunch:
    """Engine, clutch and gearbox of ``dm`` (a ``fsae_pt.dynamics.DrivelineModel``) on the chassis ``model`` (from
    ``chassis``)."""

    P = ("h", "Ng", "throttle", "cut", "limit", "cap", "stuck", "way", "eta")

    def __init__(self, model, dm, kind="mbd"):
        self.m, self.dm, self.kind = model, dm, kind
        cm = getattr(model, "cm", model)
        if getattr(model, "driveline", None) != "halfshafts" or cm.pt is not None:
            raise ValueError("the launch needs the chassis model of mb_launch.chassis (split rear axle, no powertrain)")
        nm = list(model.x_names)
        self.nx = nx = model.nx
        self.i_wa, self.i_u = nm.index("omega_diff"), nm.index("u")
        i_wd, i_tw = nm.index("omegad_diff"), (nm.index("twist_rl"), nm.index("twist_rr"))
        i_om = (nm.index("omega_rl"), nm.index("omega_rr"))
        self.J0 = float(cm.J_carrier + 2 * cm.J_gear)
        self.J_gb = float(dm.pt.gearbox.output_inertia * dm.dt.fd ** 2)
        X, z, P = ca.SX.sym("X", nx + 1), ca.SX.sym("z", model.nz), ca.SX.sym("P", len(self.P))
        x, we = X[:nx], X[nx]
        h, Ng, thr, cut, limit, cap, stuck, way, eta = [P[i] for i in range(len(self.P))]
        wa, wd = x[self.i_wa], x[i_wd]
        wo = (wa - wd, wa + wd)
        T_hs = sum(cm.hs_k * x[i_tw[j]] + cm.hs_c * (wo[j] - x[i_om[j]]) for j in range(2))
        N = dm.ip * Ng
        w_eng = ca.if_else(stuck > 0.5, N * wa, we)
        Te = self._engine(w_eng, thr, cut, limit)
        T_in = ca.if_else(stuck > 0.5, eta * N * Te, eta * way * cap * Ng)
        J_up = self.J_gb + ca.if_else(stuck > 0.5, eta * N * N * dm.J_e, 0.0)
        T_drive = T_hs + (T_in - T_hs) * self.J0 / (self.J0 + J_up)
        xd, g = model.f_time(x, ca.vertcat(0.0, T_drive, 0.0), z, 0.0)
        dwe = ca.if_else(stuck > 0.5, N * xd[self.i_wa], (Te - way * cap / dm.ip) / dm.J_e)
        Xd = ca.vertcat(xd, dwe)
        self._f = ca.Function("f", [X, z, P], [Xd, T_drive, Te, T_hs])
        self._root = ca.rootfinder("alg", "newton", ca.Function("g", [z, ca.vertcat(X, P)], [g]), {"abstol": 1e-9})
        self._step = ca.integrator("launch", "idas", {"x": X, "z": z, "p": P, "ode": h * Xd, "alg": g}, 0.0, 1.0,
                                   {"abstol": 1e-6, "reltol": 1e-6, "calc_ic": False})

    def _engine(self, w, thr, cut, limit):
        """``DrivelineModel.engine_torque`` as a CasADi expression."""
        dm = self.dm
        wc = ca.fmin(ca.fmax(w, float(dm._w[0])), float(dm._w[-1]))
        T = ca.pw_lin(wc, ca.DM(dm._w), ca.DM(dm._T))
        Tf = ca.pw_lin(wc, ca.DM(dm._w), ca.DM(dm._fric))
        band = max(dm.la.limiter_band, 1.0) * math.pi / 30
        th = thr * ca.fmin(ca.fmax(0.5 + (limit - w) / band, 0.0), 1.0)
        return ca.if_else(cut > 0.5, -Tf, th * T - (1 - th) * Tf)

    # ------------------------------------------------------------------ one step
    def _par(self, h, gear, thr, cut, limit, cap, stuck, way, eta):
        dm = self.dm
        return np.array([h, dm.dt.gears[gear - 1] * dm.dt.fd, thr, float(cut), 1e6 if limit is None else limit, cap,
                         float(stuck), way, eta])

    def _z(self, X, z, p):
        return np.asarray(self._root(z, np.r_[X, p])).ravel()

    def _go(self, X, z, p):
        z = self._z(X, z, p)
        r = self._step(x0=X, z0=z, p=p)
        return np.asarray(r["xf"]).ravel(), np.asarray(r["zf"]).ravel()

    def slip(self, X, gear):
        """Clutch slip at the clutch shaft [rad/s], + with the engine side faster."""
        dm = self.dm
        return X[self.nx] / dm.ip - X[self.i_wa] * dm.dt.gears[gear - 1] * dm.dt.fd

    def hold_torque(self, X, z, gear, thr, cut, limit):
        """(torque [N m, clutch shaft] a stuck clutch carries at this state, the efficiency it acts through)."""
        dm = self.dm
        N = dm.ip * dm.dt.gears[gear - 1] * dm.dt.fd
        for eta in (dm.eta, 1.0 / dm.eta):                       # the losses go by the sign of the torque in the gears
            p = self._par(0.0, gear, thr, cut, limit, 0.0, True, 1.0, eta)
            z = self._z(X, z, p)
            Xd, _, Te, _ = self._f(X, z, p)
            hold = dm.ip * (float(Te) - dm.J_e * N * float(Xd[self.i_wa]))
            if (hold >= 0) == (eta == dm.eta):
                break
        return hold, eta

    def clutch_step(self, X, z, h, gear, thr, cut, cap, limit, stuck):
        """One step ``h`` with the clutch free to stick and slip (as ``DrivelineModel._clutch_step``)."""
        dm = self.dm
        N = dm.ip * dm.dt.gears[gear - 1] * dm.dt.fd
        left = h
        while left > 1e-9:
            dw = self.slip(X, gear)
            if stuck or abs(dw) < 1e-6:
                hold, eta = self.hold_torque(X, z, gear, thr, cut, limit)
                stuck, dw = abs(hold) <= cap, 0.0
                if stuck:
                    X[self.nx] = N * X[self.i_wa]
                    X, z = self._go(X, z, self._par(left, gear, thr, cut, limit, cap, True, 1.0, eta))
                    X[self.nx] = N * X[self.i_wa]
                    break
                way = math.copysign(1.0, hold)
            else:
                way = math.copysign(1.0, dw)
            eta = dm.eta if way > 0 else 1.0 / dm.eta
            p = self._par(left, gear, thr, cut, limit, cap, False, way, eta)
            Y, zy = self._go(X, z, p)
            dy = self.slip(Y, gear)
            if dw * dy >= 0.0:                                   # still slipping the same way (or just broken loose)
                X, z = Y, zy
                break
            part = left * dw / (dw - dy)                         # the slip ends inside the step
            p[0] = part
            X, z = self._go(X, z, p)
            X[self.nx] = N * X[self.i_wa]
            left -= part
        return X, z, stuck

    # ------------------------------------------------------------------ the launch
    def run(self, t_end=8.0, distance=None, traction_control=False, dt=0.002, launch_rpm=None, shift_rpm=None,
            tc_target_slip=None, tc_gain=2.0, throttle=None, progress=None) -> LaunchRun:
        """Standing start and full-throttle upshifts, the rules of ``DrivelineModel.launch_and_shifts``:
        ``traction_control=False`` as driven, True the controlled launch. ``distance`` [m]: stop there."""
        dm, m, nx = self.dm, self.m, self.nx
        pt, la = dm.pt, dm.la
        lr = (launch_rpm or pt.engine.launch_rpm) * math.pi / 30
        sr = np.atleast_1d(shift_rpm or dm.dt.shift_rpms(dm.veh.m, dm.veh.resist)) * math.pi / 30
        if sr.size == 1:
            sr = np.repeat(sr, dm.dt.n_gears - 1)
        if tc_target_slip is None:
            tc_target_slip = dm.peak_slip()
        band = max(la.limiter_band, 1.0) * math.pi / 30
        X = np.r_[m.static_state(0.0), lr]
        z = np.zeros(m.nz)
        gear, t, s, cut_until, swap_at = 1, 0.0, 0.0, -1.0, None
        locked, stuck, thr, cap = False, False, 1.0, 0.0
        ch = self._channels(X, z, gear, thr, False, lr, cap, stuck)
        rows, xs = [], []
        while t < t_end and (distance is None or s < distance):
            cut = t < cut_until
            if swap_at is not None and t >= swap_at:
                gear, swap_at, stuck = gear + 1, None, False
            ig = dm.dt.gears[gear - 1]
            dw = self.slip(X, gear)
            limit = None
            kap = float(max(ch["slip_ratio"][2], ch["slip_ratio"][3]))
            if traction_control:
                if not locked and gear == 1:
                    T_axle = float(ch["Fx"][2] + ch["Fx"][3]) * dm.r + dm._k_tc * (tc_target_slip - kap)
                    Te = float(dm.engine_torque(X[nx], 1.0, False))
                    want = float(np.clip(min(T_axle / (dm.eta * ig * dm.dt.fd), Te * dm.ip + 0.8 * (X[nx] - lr + band)),
                                         0.0, dm.T_cap))
                    cap = cap + (want - cap) * min(dt / 0.03, 1.0)
                    thr, limit = 1.0, lr
                    if dw < 30.0 and t > 0.3:
                        locked = True
                else:
                    thr_t = float(np.clip(1.0 - tc_gain * (kap - tc_target_slip) / tc_target_slip, 0.05, 1.0))
                    thr = thr + (thr_t - thr) * min(dt / 0.02, 1.0)
                    cap = dm.T_cap
            else:
                thr = 1.0 if throttle is None else float(np.clip(throttle(t), 0.0, 1.0))
                cap = dm.T_cap * min(t / max(la.clutch_release_time, 1e-3), 1.0)
                limit = lr if gear == 1 else None
                locked = locked or (abs(dw) < 2.0 and t > la.clutch_release_time)
            v0 = X[self.i_u]
            try:
                X, z, stuck = self.clutch_step(X, z, dt, gear, thr, cut, cap, limit, stuck)
            except RuntimeError as e:
                raise RuntimeError(f"multibody launch: integration failed at t = {t:.3f} s, {v0:.2f} m/s, gear {gear}: "
                                   f"{str(e).splitlines()[-1]}") from e
            s += 0.5 * (v0 + X[self.i_u]) * dt
            t += dt
            ch = self._channels(X, z, gear, thr, cut, limit, cap, stuck)
            kL, kR = float(ch["slip_ratio"][2]), float(ch["slip_ratio"][3])
            if gear < dm.dt.n_gears and locked and not cut and swap_at is None:
                hooked = traction_control or gear > 1 or (max(kL, kR) <= la.first_shift_slip and X[self.i_u] > 2.0)
                if hooked and X[nx] >= min(sr[gear - 1], lr - 0.5 * band if gear == 1 else np.inf):
                    cut_until = t + pt.gearbox.upshift_time
                    swap_at = t + 0.5 * pt.gearbox.upshift_time
            row = {"t": t, "s": s, "v": float(X[self.i_u]), "ax": float(ch["ax"][0]), "rpm": X[nx] * 30 / math.pi,
                   "gear": gear, "slip": max(kL, kR), "slip_rl": kL, "slip_rr": kR,
                   "Fz_rl": float(ch["Fz"][2]), "Fz_rr": float(ch["Fz"][3]), "Fx_rl": float(ch["Fx"][2]),
                   "Fx_rr": float(ch["Fx"][3]), "T_hs_rl": float(ch["T_halfshaft"][0]),
                   "T_hs_rr": float(ch["T_halfshaft"][1]), "clutch_slip_rpm": self.slip(X, gear) * 30 / math.pi * dm.ip,
                   "stuck": bool(stuck), "cut": bool(cut)}
            if "pitch_deg" in ch:
                row["pitch_deg"] = float(ch["pitch_deg"][0])
            rows.append(row)
            xs.append(X[:nx].copy())
            if progress is not None and len(rows) % 250 == 0:
                progress(t, s, float(X[self.i_u]))
        return LaunchRun(np.array([r["t"] for r in rows]), np.array(xs), pd.DataFrame(rows), self.kind, tuple(m.x_names))

    def _channels(self, X, z, gear, thr, cut, limit, cap, stuck):
        """The chassis model's output channels at this state (the drive torque as the coupling gives it)."""
        dm = self.dm
        if stuck:
            _, eta = self.hold_torque(X, z, gear, thr, cut, limit)
            way = 1.0
        else:
            way = math.copysign(1.0, self.slip(X, gear))
            eta = dm.eta if way > 0 else 1.0 / dm.eta
        p = self._par(0.0, gear, thr, cut, limit, cap, stuck, way, eta)
        z = self._z(X, z, p)
        T_drive = float(self._f(X, z, p)[1])
        return self.m.channels(X[:self.nx], [0.0, T_drive, 0.0], z)


def handover(run: LaunchRun, upshift_time, slip=0.08, settle=0.10):
    """Row of ``run.trace`` where the lap can take over: 2nd gear in, the torque back after the shift and the rear
    tires gripping (|slip| < ``slip``). None if the run never gets there."""
    d = run.trace
    up = np.flatnonzero(d["gear"].to_numpy() > 1)
    if not up.size:
        return None
    ok = np.flatnonzero((d["t"].to_numpy() >= d["t"].iloc[up[0]] + upshift_time + settle) & (d["slip"].abs().to_numpy() < slip))
    return int(ok[0]) if ok.size else None
