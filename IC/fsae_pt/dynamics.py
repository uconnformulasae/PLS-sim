"""Transient driveline model (time domain): the launch simulator, and the source of launch / shift-shock loads.

Degrees of freedom
    w_e    crank (engine + clutch basket reflected to the crank)
    w_a    rear axle input (gearbox output, chain, sprocket, diff reflected to the axle)
    th_L, th_R  halfshaft twist (torsional springs + damping)
    w_L, w_R    rear wheels
    v      vehicle speed
    u_L, u_R    longitudinal carcass deflection of the rear tires (transient slip kappa' = u / sigma)
    z      rear load transfer carried by the springs (lags the acceleration; the anti-squat share is immediate)

    J_e dw_e/dt = T_eng(w_e, throttle, ignition cut, limiter) - T_clutch / i_p
    J_a dw_a/dt = eta * i_g i_fd T_clutch - (T_hsL + T_hsR)      (1 / eta on engine braking: the losses add to it)
    T_hs = k th + c (w_a - w_wheel)
    J_w dw/dt  = T_hs - Fx r - bearing drag
    m dv/dt    = Fx_L + Fx_R - R(v)
    du/dt      = (w r - v) - max(|v|, |w r - v| / slip_max) / sigma * u
    tau dz/dt  = (1 - anti_squat) m a h / L - z
    Fz_rear    = static + rear downforce + anti_squat * m a h / L + z        (a solved with Fx: it is an algebraic loop)

Tire. The longitudinal force is the car's own tire model read at the transient slip: the full MF 6.1 curve
(``veh.tire``: load, pressure, the grip scaling of the car) where the car has one, else D sin(C atan(B kappa)).
A launch runs the rear tires far past what the tire data covers (TTC drive / brake runs: slip to about 0.2 at
25 mph, 2 m/s of sliding; a dumped clutch: 15 m/s). Past ``launch.slip_data_max`` the friction is held at its last
measured value instead of following the fitted curve's tail, which is an extrapolation, and it falls with sliding
speed as rubber does: x 1 / (1 + (v_slide - ref) / decay) beyond ``launch.sliding_speed_ref``.
``launch.sliding_speed_decay`` is fitted to the logged launches (``identify.fit_launch``); None: no fall.

Clutch (wet slipper clutch) and dog engagement share a Coulomb law: slipping, it passes its whole capacity in the
direction of the slip; stuck, crank and gearbox turn as one while the torque to hold is within the capacity. The
instant the slip ends is located inside the step (``_clutch_step``). A smoothed law (tanh over 2 rad/s, until
2026-12-31) damped the halfshafts' swing after a shift or a dumped clutch: a fifth of the peak torque was missing.
Two launches (``launch_and_shifts``):
    as driven   (``traction_control=False``) what the 2026 drivers did: full throttle on the launch limiter,
                the clutch let go in ``launch.clutch_release_time``, the tires spinning until the car has caught
                up with them, 2nd taken when the slip is down to ``launch.first_shift_slip``.
    controlled  (``traction_control=True``) the clutch slipped to hold the launch rpm and the engine torque
                cut to hold the slip of peak force: what a launch / traction control could do.
An upshift cuts ignition for upshift_time and swaps the ratio half-way through the cut.

The load-transfer lag, the slip relaxation and the solved acceleration / load loop follow the team's EV launch
simulation (the ``vdkernel`` repository); ``fsae_pt.vdkernel`` runs that simulation's own vehicle model on this
car as an independent check. It has a normalized three-parameter slip curve with a linear load sensitivity, not
a full tire model, so here the force comes from the car's MF 6.1 tire.

``DrivelineModel.wheel_torques(x)`` / ``rhs(t, x, inputs)`` are the coupling points for
a multibody chassis: give it wheel speeds and loads, get halfshaft torques back.
"""
from __future__ import annotations

import dataclasses as dc
import math

import numpy as np

from fsae_vd.units import G0

from .vehicle_pt import PTVehicle


@dc.dataclass
class TransientResult:
    t: np.ndarray
    x: np.ndarray
    ch: dict


class DrivelineModel:
    NX = 10                                                      # states: w_e, w_a, thL, thR, wL, wR, v, uL, uR, z

    def __init__(self, veh: PTVehicle, mu_x=None, C=1.65):
        """``mu_x`` / ``C``: peak friction and shape factor of the simple slip curve, used when the car's tire has
        no longitudinal data (or when ``mu_x`` is given)."""
        self.veh = veh
        pt, dt = veh.ptc, veh.dt
        self.pt, self.dt = pt, dt
        self.la = pt.launch
        self.ip = dt.primary
        self.J_e = pt.engine.crank_inertia + pt.clutch.inertia / self.ip ** 2
        self.J_a = (pt.gearbox.output_inertia * dt.fd ** 2 + pt.final_drive.sprocket_inertia + pt.differential.inertia)
        J_front, J_rear = dt.corner_inertia                      # given in the config, or calculated from tire, rim and hub
        self.J_w = J_rear + pt.halfshaft.inertia / 2
        self.k = pt.halfshaft.torsional_stiffness
        self.c = pt.halfshaft.damping
        self.r = dt.r
        self.m = veh.m + 2 * J_front / dt.r ** 2
        tire = veh.tire
        self.W_r = veh.m * G0 * (1 - veh.ff)                     # static rear axle load
        fz = self.W_r / 2
        self.Cmf = C
        self.k_s = pt.wheels.slip_stiffness_per_load
        self.eta = float(np.prod([1 - pt.gearbox.loss_scale * (1 - e) for e in (       # every stage, as Drivetrain.transmit
            pt.gearbox.primary_efficiency, pt.gearbox.mesh_efficiency, dt.eta_chain(), pt.differential.efficiency, dt.eta_cv())]))
        self.T_cap = pt.clutch.torque_capacity * self.ip         # at the clutch shaft
        w = np.arange(500, pt.engine.rev_limit + 600, 100.0)
        self._w = w * np.pi / 30
        self._T = veh.dt.crank_torque_wot(w)
        self._T[w > pt.engine.rev_limit] = -5.0
        self._fric = veh.engine.motoring_torque(w)
        # ---- tire: the car's MF 6.1 longitudinal curve, tabulated over slip and load
        mf = getattr(tire, "m", None)
        self.full_tire = mu_x is None and mf is not None and not getattr(tire, "no_longitudinal", True)
        self.mu_x = mu_x or float(tire.peak_fx(fz, 0.0, veh.p_r) / fz)
        self._kap = np.r_[np.arange(0.0, 0.3, 0.005), np.geomspace(0.3, max(self.la.slip_max, 1.0), 40)]
        self._fz = np.linspace(50.0, 3500.0, 36)
        if self.full_tire:
            K, FZ = np.meshgrid(self._kap, self._fz, indexing="ij")
            self._mu_pos = mf.fx0(K, FZ, 0.0, veh.p_r) / FZ
            self._mu_neg = -mf.fx0(-K, FZ, 0.0, veh.p_r) / FZ
            Ck = float(mf.slip_stiffness(fz, 0.0, veh.p_r)) if hasattr(mf, "slip_stiffness") else self.k_s * fz
        else:
            B = self.k_s / (self.Cmf * self.mu_x)
            mu = self.mu_x * np.sin(self.Cmf * np.arctan(B * self._kap))
            self._mu_pos = self._mu_neg = np.repeat(mu[:, None], self._fz.size, axis=1)
            Ck = self.k_s * fz
        kd = self.la.slip_data_max
        if kd:                                                   # past the measured slip: the last measured friction
            for tab in ((self._mu_pos, self._mu_neg) if self.full_tire else (self._mu_pos,)):
                edge = np.array([np.interp(kd, self._kap, tab[:, j]) for j in range(self._fz.size)])
                tab[self._kap > kd, :] = edge[None, :]
        td = getattr(veh.cfg, "tire_dynamics", None)
        kx = td.carcass_kx if td is not None else 175e3
        lo = td.relaxation_min if td is not None else 0.04
        self.sigma = float(min(max(abs(Ck) / kx, lo), 1.0))      # relaxation length = slip stiffness / carcass stiffness
        # ---- load transfer: anti-squat share at once, the rest through the springs
        anti = getattr(veh, "anti", None) or {}
        self.f_instant = float(np.clip(anti.get("anti_squat", 0.0) or 0.0, 0.0, 0.95))
        self.k_lt = veh.m * veh.h / veh.L                        # N of rear load per m/s^2
        self._a = 0.0                                            # last solved acceleration (start of the next solve)
        self._k_tc = 0.2 * 2 * abs(Ck) * self.r                  # launch control: axle torque per unit slip error

    # ------------------------------------------------------------ pieces
    def engine_torque(self, w_e, throttle, cut, limit=None):
        """Crank torque. ``limit`` [rad/s]: a limiter (launch) that takes the torque away over ``launch.limiter_band``."""
        T = np.interp(w_e, self._w, self._T)
        Tf = np.interp(w_e, self._w, self._fric)
        if limit is not None:
            band = max(self.la.limiter_band, 1.0) * np.pi / 30
            throttle = throttle * np.clip(0.5 + (limit - w_e) / band, 0.0, 1.0)
        return np.where(cut, -Tf, throttle * T - (1 - throttle) * Tf)

    def slide_factor(self, vs):
        """Friction of a sliding tire against the tire data, by sliding speed [m/s]."""
        d = self.la.sliding_speed_decay
        if not d:
            return 1.0
        return 1.0 / (1.0 + max(abs(vs) - self.la.sliding_speed_ref, 0.0) / d)

    def mu_tire(self, kap, fz):
        """Fx / Fz of the tire curve at slip ratio ``kap`` and load ``fz`` (bilinear in the table)."""
        tab = self._mu_pos if kap >= 0 else self._mu_neg
        K, FZ = self._kap, self._fz
        a = min(abs(kap), K[-1])
        i = min(max(int(np.searchsorted(K, a)) - 1, 0), K.size - 2)
        f = min(max(fz, FZ[0]), FZ[-1])
        j = min(int((f - FZ[0]) / (FZ[1] - FZ[0])), FZ.size - 2)
        x = (a - K[i]) / (K[i + 1] - K[i])
        y = (f - FZ[j]) / (FZ[1] - FZ[0])
        mu = (tab[i, j] * (1 - x) * (1 - y) + tab[i + 1, j] * x * (1 - y) + tab[i, j + 1] * (1 - x) * y + tab[i + 1, j + 1] * x * y)
        return math.copysign(mu, kap)

    def peak_slip(self, fz=None):
        """Slip ratio of peak drive force at load ``fz`` (the static rear tire load if None)."""
        fz = self.W_r / 2 if fz is None else fz
        k = np.linspace(0.01, 0.4, 118)
        return float(k[int(np.argmax([self.mu_tire(q, fz) for q in k]))])

    def tire_fx(self, w, v, fz, u=None):
        """Force [N] and slip ratio of one rear tire. ``u``: its carcass deflection (transient slip u / sigma);
        None reads the steady slip (w r - v) / max(v, 1.5)."""
        vs = w * self.r - v
        kap = vs / max(abs(v), 1.5) if u is None else u / self.sigma
        kap = min(max(kap, -self.la.slip_max), self.la.slip_max)
        return self.mu_tire(kap, fz) * max(fz, 0.0) * self.slide_factor(vs), kap

    def rear_loads(self, ax, v=0.0, z=None, down=None):
        """Left and right rear tire loads [N] at acceleration ``ax``. ``z``: the lagged share of the load transfer
        (None: all of it at once). Anti-squat moves load through the links instead of the springs: it changes
        when the load arrives, not how much. ``down``: rear downforce [N] if already known."""
        dW = self.k_lt * ax
        Wr = self.W_r + (float(self.veh.aero(max(v, 0.0))[1]) if down is None else down)
        Wr += dW if z is None else self.f_instant * dW + z
        return Wr / 2, Wr / 2

    def solve_accel(self, x):
        """Acceleration, rear tire forces, slips and loads at state ``x``: the load depends on the acceleration
        and the force on the load, so the three are solved together (a contraction, started from the last
        solution: two passes)."""
        wL, wR, v, uL, uR, z = x[4], x[5], x[6], x[7], x[8], x[9]
        vp = max(v, 0.0)
        R = float(self.veh.resist(vp)) * math.tanh(v / 0.1)
        down = float(self.veh.aero(vp)[1])
        a = self._a
        for _ in range(2):
            fzL, fzR = self.rear_loads(a, v, z, down)
            FL, kL = self.tire_fx(wL, v, fzL, uL)
            FR, kR = (FL, kL) if (wR == wL and uR == uL) else self.tire_fx(wR, v, fzR, uR)
            a = (FL + FR - R) / self.m
        return a, FL, FR, kL, kR, fzL, fzR

    # ------------------------------------------------------------ ODE
    def clutch_hold_torque(self, x, gear, throttle, cut, limit=None):
        """Torque [N m, at the clutch shaft] a stuck clutch carries at state ``x`` (to compare with its capacity)."""
        N = self.ip * self.dt.gears[gear - 1] * self.dt.fd
        Te = float(self.engine_torque(x[0], throttle, cut, limit))
        T_hs = sum(self.wheel_torques(x))
        return self.ip * (Te - self.J_e * N * self._stuck_accel(Te, T_hs, N))

    def _stuck_accel(self, Te, T_hs, N):
        """Axle acceleration [rad/s^2] with the clutch stuck, ``N`` = crank / axle speed. The losses go by the torque the
        gears carry, not the engine's: in an ignition cut a crank that is being slowed down still drives the axle."""
        eta = self.eta if Te * self.J_a + self.J_e * N * T_hs >= 0 else 1 / self.eta      # the sign of the clutch torque
        return (eta * N * Te - T_hs) / (self.J_a + eta * N * N * self.J_e)

    def rhs(self, t, x, gear, throttle, cut, clutch_cap, limit=None, stuck=False, way=None):
        """``stuck``: the clutch is not slipping - crank and gearbox turn as one. ``way`` (+1 / -1): the direction of
        the slip over this step, +1 with the engine side faster (None: read from the speeds)."""
        w_e, w_a, thL, thR, wL, wR, v, uL, uR, z = x
        ig = self.dt.gears[gear - 1]
        w_in = w_a * self.dt.fd * ig                             # gearbox input shaft = clutch inner hub
        Te = float(self.engine_torque(w_e, throttle, cut, limit))
        TL = self.k * thL + self.c * (w_a - wL)
        TR = self.k * thR + self.c * (w_a - wR)
        a, FL, FR, _, _, _, _ = self.solve_accel(x)
        bd = self.pt.wheels.bearing_drag
        if stuck:
            N = self.ip * ig * self.dt.fd
            dwa = self._stuck_accel(Te, TL + TR, N)
            dwe = N * dwa
        else:
            Tcl = clutch_cap * (float(np.sign(w_e / self.ip - w_in)) if way is None else way)
            dwe = (Te - Tcl / self.ip) / self.J_e
            eta = self.eta if Tcl >= 0 else 1 / self.eta         # losses take from the drive and add to engine braking
            dwa = (eta * Tcl * ig * self.dt.fd - TL - TR) / self.J_a
        dwL = (TL - FL * self.r - bd * math.tanh(wL / 0.5)) / self.J_w
        dwR = (TR - FR * self.r - bd * math.tanh(wR / 0.5)) / self.J_w
        sm, sg, av = self.la.slip_max, self.sigma, abs(v)
        duL = (wL * self.r - v) - max(av, abs(wL * self.r - v) / sm) / sg * uL
        duR = (wR * self.r - v) - max(av, abs(wR * self.r - v) / sm) / sg * uR
        dz = ((1 - self.f_instant) * self.k_lt * a - z) / max(self.la.weight_transfer_tau, 1e-3)
        return np.array([dwe, dwa, w_a - wL, w_a - wR, dwL, dwR, a, duL, duR, dz])

    def wheel_torques(self, x):
        w_e, w_a, thL, thR, wL, wR = x[:6]
        return self.k * thL + self.c * (w_a - wL), self.k * thR + self.c * (w_a - wR)

    def _step(self, t, x, h, n, *args):
        """``n`` classical Runge-Kutta steps over ``h`` (the inputs are held over a control step)."""
        hs = h / n
        for i in range(n):
            f = lambda xx: self.rhs(t, xx, *args)
            k1 = f(x)
            k2 = f(x + 0.5 * hs * k1)
            k3 = f(x + 0.5 * hs * k2)
            k4 = f(x + hs * k3)
            x = x + hs / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            self._a = float(k4[6])
        return x

    def _clutch_step(self, t, x, h, n, gear, throttle, cut, cap, limit, stuck):
        """``_step`` with the clutch free to stick and slip: ``n`` steps over ``h``, one that ends the slip cut at that
        instant. Returns the state and whether the clutch is stuck."""
        N = self.dt.gears[gear - 1] * self.dt.fd
        slip = lambda y: y[0] / self.ip - y[1] * N
        for _ in range(n):
            left = h / n
            while left > 1e-9:
                dw = slip(x)
                if stuck or abs(dw) < 1e-6:                      # no slip: it holds, or starts to slip the way it is pushed
                    hold = self.clutch_hold_torque(x, gear, throttle, cut, limit)
                    stuck, dw = abs(hold) <= cap, 0.0
                    if stuck:
                        x = self._step(t, x, left, 1, gear, throttle, cut, cap, limit, True)
                        break
                    way = math.copysign(1.0, hold)
                else:
                    way = math.copysign(1.0, dw)
                y = self._step(t, x, left, 1, gear, throttle, cut, cap, limit, False, way)
                if dw * slip(y) >= 0.0:                          # still slipping the same way (or just broken loose)
                    x = y
                    break
                part = left * dw / (dw - slip(y))                # the slip ends inside the step
                x = self._step(t, x, part, 1, gear, throttle, cut, cap, limit, False, way)
                x[0] = x[1] * N * self.ip
                left -= part
        return x, stuck

    def clutch_torque(self, x, gear, throttle, cut, cap, limit, stuck):
        """Torque [N m, at the clutch shaft] through the clutch at state ``x``."""
        if stuck:
            return self.clutch_hold_torque(x, gear, throttle, cut, limit)
        return cap * float(np.sign(x[0] / self.ip - x[1] * self.dt.fd * self.dt.gears[gear - 1]))

    # ------------------------------------------------------------ maneuvers
    def launch_and_shifts(self, t_end=5.0, shift_rpm=None, launch_rpm=None, dt_out=0.002,
                          traction_control=True, tc_target_slip=None, tc_gain=2.0, throttle=None, distance=None):
        """Standing start and full-throttle upshifts.

        ``traction_control=False``: as driven - full throttle on the launch limiter (``launch_rpm``), the clutch
        let go, the rear tires spinning; 2nd is taken when the slip is down to ``launch.first_shift_slip``.
        ``traction_control=True``: the controlled launch - the clutch slipped to hold the launch rpm and the
        engine torque cut when the rear slip ratio passes ``tc_target_slip`` (None: the slip of peak force).
        ``throttle``: a function of time [s] -> 0..1 (as driven only; None = full throttle).
        ``distance`` [m]: stop there instead of at ``t_end`` (which then only bounds the run)."""
        pt, la = self.pt, self.la
        lr = (launch_rpm or pt.engine.launch_rpm) * np.pi / 30
        sr = shift_rpm or self.dt.shift_rpms(self.veh.m, self.veh.resist)
        sr = np.atleast_1d(sr) * np.pi / 30
        if sr.size == 1:
            sr = np.repeat(sr, self.dt.n_gears - 1)
        if tc_target_slip is None:
            tc_target_slip = self.peak_slip()
        x = np.zeros(self.NX)
        x[0] = lr
        self._a = 0.0
        gear, t, cut_until, swap_at = 1, 0.0, -1.0, None
        locked = False
        T_out, X, CH = [], [], {k: [] for k in ("gear", "clutch_T", "engine_T", "Fx_L", "Fx_R", "slip_L", "slip_R",
                                                   "ax", "cut", "clutch_slip_rpm", "throttle", "Fz_L", "Fz_R")}
        thr, cap, stuck = 1.0, 0.0, False
        h = dt_out
        n_sub = max(1, int(math.ceil(h / 5e-4)))                 # peak shaft torque within 2 % of ten times finer steps
        s = 0.0
        while t < t_end and (distance is None or s < distance):
            cut = t < cut_until
            if swap_at is not None and t >= swap_at:
                gear, swap_at, stuck = gear + 1, None, False            # the dogs engage: the clutch slips to the new ratio
            ig = self.dt.gears[gear - 1]
            dw = x[0] / self.ip - x[1] * self.dt.fd * ig
            limit = None
            if traction_control:
                kap = max(x[7], x[8]) / self.sigma                      # the worst rear wheel
                if not locked and gear == 1:
                    # launch control: the clutch passes what the tires carry now plus a correction toward the slip
                    # of peak force, and no more than the engine makes on the limiter (less as the rpm is pulled down)
                    _, FL, FR, _, _, _, _ = self.solve_accel(x)
                    T_axle = (FL + FR) * self.r + self._k_tc * (tc_target_slip - kap)
                    band = max(la.limiter_band, 1.0) * np.pi / 30
                    Te = float(self.engine_torque(x[0], 1.0, False))
                    want = float(np.clip(min(T_axle / (self.eta * ig * self.dt.fd), Te * self.ip + 0.8 * (x[0] - lr + band)),
                                         0.0, self.T_cap))
                    cap = cap + (want - cap) * min(h / 0.03, 1.0)       # 30 ms clutch actuator
                    thr, limit = 1.0, lr
                    if dw < 30.0 and t > 0.3:                           # caught up (the limiter holds the engine just above)
                        locked = True
                else:
                    # traction control: ignition cut on slip past the target
                    thr_t = float(np.clip(1.0 - tc_gain * (kap - tc_target_slip) / tc_target_slip, 0.05, 1.0))
                    thr = thr + (thr_t - thr) * min(h / 0.02, 1.0)      # 20 ms actuation lag
                    cap = self.T_cap
            else:
                # as driven: the clutch let go, the engine on the launch limiter while in 1st
                thr = 1.0 if throttle is None else float(np.clip(throttle(t), 0.0, 1.0))
                cap = self.T_cap * min(t / max(la.clutch_release_time, 1e-3), 1.0)
                limit = lr if gear == 1 else None
                locked = locked or (abs(dw) < 2.0 and t > la.clutch_release_time)
            x, stuck = self._clutch_step(t, x, h, n_sub, gear, thr, cut, cap, limit, stuck)
            s += x[6] * h
            t += h
            a, FL, FR, kL, kR, fzL, fzR = self.solve_accel(x)
            if gear < self.dt.n_gears and locked and not cut and swap_at is None:
                # as driven in 1st the engine sits on the limiter, so the rpm alone says nothing: the driver takes
                # 2nd once the car has caught up with the wheels
                hooked = traction_control or gear > 1 or (max(kL, kR) <= la.first_shift_slip and x[6] > 2.0)
                if hooked and x[0] >= min(sr[gear - 1], lr - 0.5 * la.limiter_band * np.pi / 30 if gear == 1 else np.inf):
                    cut_until = t + pt.gearbox.upshift_time
                    swap_at = t + 0.5 * pt.gearbox.upshift_time
            ig = self.dt.gears[gear - 1]
            dw = x[0] / self.ip - x[1] * self.dt.fd * ig
            T_out.append(t); X.append(x.copy())
            CH["gear"].append(gear); CH["clutch_T"].append(self.clutch_torque(x, gear, thr, cut, cap, limit, stuck))
            CH["engine_T"].append(float(self.engine_torque(x[0], thr, cut, limit))); CH["Fx_L"].append(FL); CH["Fx_R"].append(FR)
            CH["throttle"].append(thr)
            CH["slip_L"].append(kL); CH["slip_R"].append(kR); CH["ax"].append(a); CH["cut"].append(cut)
            CH["Fz_L"].append(fzL); CH["Fz_R"].append(fzR)
            CH["clutch_slip_rpm"].append(dw * 30 / np.pi * self.ip)
        X = np.array(X)
        ch = {k: np.array(v) for k, v in CH.items()}
        ch["rpm"] = X[:, 0] * 30 / np.pi
        ch["v"] = X[:, 6]
        ch["v_wheel"] = X[:, 4] * self.r
        ch["T_hs_L"], ch["T_hs_R"] = self.wheel_torques(X.T)
        ch["s"] = np.r_[0, np.cumsum(0.5 * (X[1:, 6] + X[:-1, 6]) * np.diff(T_out))]
        return TransientResult(np.array(T_out), X, ch)

    def torque_response(self, torque, t_end=2.5, gear=1, dt_out=0.002):
        """The car from rest in ``gear`` with the clutch closed and the crank torque given: ``torque`` is a
        function of time [s] -> N m. No engine, limiter or shifts: the driveline, tires and load transfer alone
        (what ``fsae_pt.vdkernel`` compares with the EV launch simulation's vehicle model)."""
        N = self.ip * self.dt.gears[gear - 1] * self.dt.fd
        x = np.zeros(self.NX)
        self._a = 0.0
        saved = self.engine_torque
        T_out, X, CH = [], [], {k: [] for k in ("ax", "Fx_L", "Fx_R", "slip_L", "Fz_L", "engine_T")}
        t, h = 0.0, dt_out
        n_sub = max(1, int(math.ceil(h / 5e-4)))
        try:
            while t < t_end - 1e-12:
                Tq = float(torque(t))
                self.engine_torque = lambda w, thr, cut, limit=None, _T=Tq: _T
                x[0] = x[1] * N
                x = self._step(t, x, h, n_sub, gear, 1.0, False, self.T_cap, None, True)
                t += h
                a, FL, FR, kL, _, fzL, _ = self.solve_accel(x)
                T_out.append(t); X.append(x.copy())
                for k, q in zip(CH, (a, FL, FR, kL, fzL, Tq)):
                    CH[k].append(q)
        finally:
            self.engine_torque = saved
        X = np.array(X)
        ch = {k: np.array(q) for k, q in CH.items()}
        ch["rpm"], ch["v"], ch["v_wheel"] = X[:, 0] * 30 / np.pi, X[:, 6], X[:, 4] * self.r
        ch["s"] = np.r_[0, np.cumsum(0.5 * (X[1:, 6] + X[:-1, 6]) * np.diff(T_out))]
        return TransientResult(np.array(T_out), X, ch)

    def launch_times(self, distances=(20.0, 75.0), **kw):
        """Time from rest to each distance [s] (``launch_and_shifts`` keywords; as driven unless told otherwise)."""
        kw.setdefault("traction_control", False)
        r = self.launch_and_shifts(t_end=kw.pop("t_end", 12.0), distance=max(distances) + 0.5, **kw)
        return {d: float(np.interp(d, r.ch["s"], r.t)) for d in distances}, r

    def natural_frequency_hz(self, gear=1):
        """First torsional mode: halfshafts (2 in parallel) between the reflected driveline and wheels+car."""
        ig = self.dt.gears[gear - 1]
        J_drive = self.J_a + self.J_e * (self.ip * ig * self.dt.fd) ** 2
        J_load = 2 * self.J_w + self.m * self.r ** 2
        k = 2 * self.k
        return float(np.sqrt(k * (1 / J_drive + 1 / J_load)) / (2 * np.pi))
