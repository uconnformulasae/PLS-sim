"""Predictive (model-predictive) driver: follows an optimal lap in the time domain.

The time-domain replay checks that an optimal lap can be driven: the optimizer's inputs, run forward in time
from its start, with a driver correcting the drift. A minimum-time lap runs the tires on their force peak and
the torques on their limits, so it is open-loop unstable and any single-channel feedback (line, heading, speed,
wheel slip) either tips a tire over its peak or asks for torque the car does not have (2026 autocross, full
multibody model: the simple driver spins in the 290 m weave at every gain setting tried; a time-varying LQR
fails at 70 m, its corrections clipped at the torque limits).

This driver does what a driver at the limit does: it looks ahead. Every ``dt_ctrl`` seconds it solves a short
optimal-control problem from the car's actual state - the same model, Radau collocation and scaling as the lap
optimizer (``ocp.LapOCP``), over the next ``horizon`` metres - that keeps the car on the optimal lap (state and
input tracking) within the steering, brake and powertrain limits, and applies its first input until the next
update (a receding horizon). Its inputs are the optimal lap's wherever the car is on it, so a replay that
finishes close to the optimal time shows the lap is drivable, not only consistent.

    drv = PredictiveDriver(model, track, res)          # res: ocp.OCPResult (s_mesh, x_mesh, u_mesh)
    u = drv(x, s, u_prev)                              # input to hold for the next dt_ctrl seconds
"""
from __future__ import annotations

import math
import time

import casadi as ca
import numpy as np

# tracking weights per state (name or prefix), in the lap optimizer's scaled units (ocp._SCALES); other states 0
# (2026 autocross, multibody, with the last-plan fallback: 1.4 % and 0.15 m. Tried and worse: n 40 / xi 10, 2.2 % and
#  1.0 m - the plan fights the tire limit; a 30 m look-ahead, 0.75 m; v 5 / r 5, 0.48 m - the 0.35-0.51 m these
#  showed came from failed plans at the hairpin entry falling back to the lap's open-loop input, not the weights)
TRACK_WEIGHTS = {"n": 10.0, "xi": 5.0, "u": 2.0, "v": 1.0, "r": 1.0, "omega": 0.1}
INPUT_WEIGHT = 0.1        # deviation from the optimal input (scaled)
RATE_WEIGHT = 0.05        # input change per interval (scaled), the first against the input being held
PEDAL_OVERLAP = 5.0       # drive x brake (scaled): one pedal at a time. 0.05 (the lap optimizer's w_both_pedals) until
#   2026-12-30: plans then held full drive against 450 N m of brake in the hairpins (2.25 s of the 2026 autocross
#   replay with both pedals over 100 N m). Replays of that lap (stored log-fit engine, multibody, 400 iterations):
#     0.05: 1.6 %, 0.16 m, 2.25 s overlap | 0.5: 1.6 %, 0.21 m, 0.30 s | 2: 1.2 %, 0.36 m, 0.45 s
#     5: 1.4 %, 0.19 m, none | 10: 0.7 %, 0.28 m, none | 20: 2.4 %, 0.24 m, none
#   The scatter is run-to-run sensitivity at the two hairpins, larger than the weight's own effect; from 5 up the
#   overlap is gone and no plan fails. ``pedal_overlap`` overrides it.
TERMINAL = 10.0           # end-of-horizon state weight, times TRACK_WEIGHTS


class PredictiveDriver:
    """Receding-horizon tracking of an optimal lap (``res``: ``ocp.OCPResult`` of ``model`` on ``track``).

    ``horizon`` [m] look-ahead, split into intervals of the lap's mesh spacing over ``refine``; ``degree`` Radau points per
    interval; ``steer_max_deg`` / ``steer_rate`` [rad/s] as the lap optimizer; ``weights`` override
    ``TRACK_WEIGHTS``; ``refine`` plan intervals per lap interval (2: 1 m on a 2 m lap; at 1 the plan's inputs cannot
    follow a steering reversal the lap makes inside one interval, and the car over-slows the hairpins);
    ``second_look``: when a warm-started plan took more IPOPT iterations than this, or its cost jumped, plan again from
    the lap itself and keep the cheaper (None: never; without it a poor local plan braked late at 208 m of the 2026
    autocross, 0.54 m wide); ``pedal_overlap`` overrides ``PEDAL_OVERLAP``; ``max_iter`` IPOPT iterations per update (warm-started from the last plan). 400 since
    2026-12-30: at 150, two plans ran out at the 360 m hairpin entry of the 2026 autocross (stored log-fit engine,
    multibody), the restarted plans over-braked and the replay came out 2.8 % and 0.84 m off; at 400, 1.6 % and
    0.16 m, in the same wall time. With ``refine`` 2 and ``second_look`` 30 (2026-12-30, IC, log-fit engine): autocross
    38.185 s against 38.112 s (0.2 %, 0.04 m), endurance lap 124.126 s against 123.934 s (0.2 %, 0.08 m), no failed plan.
    Tried and removed (2026-12-30): plan intervals placed on the lap's own mesh instead of starting at the car. With
    2 m intervals it took the loss at the 360 m hairpin from 0.34 s to 0.02 s but ran 0.32 m wide at 230 m (1.8 %);
    with ``refine`` 2 it made the autocross replay worse, 3.6 % and 0.89 m at 231 m against 0.2 % and 0.04 m."""

    def __init__(self, model, track, res, horizon=20.0, degree=3, steer_max_deg=25.0, steer_rate=2.0,
                 weights=None, max_iter=400, v_min=1.0, pedal_overlap=None,
                 refine=2, second_look=30):
        from .ocp import _scale
        t0 = time.time()
        self.model, self.track = model, track
        self.S, self.X, self.U = (np.asarray(a, float) for a in (res.s_mesh, res.x_mesh, res.u_mesh))
        self.L = float(self.S[-1])
        self.closed = bool(getattr(res, "closed", track.closed))
        self.refine, self.second_look = int(refine), second_look
        self.h_lap = float(np.mean(np.diff(self.S)))
        h = self.h_lap / self.refine                   # one plan interval
        N = max(2, int(round(horizon / h)))
        self.N, self.h, self.d = N, h, degree
        nx, nu, nz = model.nx, model.nu, model.nz
        xn, un = list(model.x_names), list(model.u_names)
        self.xn, self.un = xn, un
        self.sx, self.su, self.sz = _scale(xn), _scale(un), _scale(model.z_names)
        tau = np.r_[0.0, ca.collocation_points(degree, "radau")]
        C, D = np.zeros((degree + 1, degree + 1)), np.zeros(degree + 1)
        for j in range(degree + 1):
            p = np.poly1d([1.0])
            for r in range(degree + 1):
                if r != j:
                    p *= np.poly1d([1.0, -tau[r]]) / (tau[j] - tau[r])
            D[j] = p(1.0)
            dp = np.polyder(p)
            for r in range(degree + 1):
                C[j, r] = dp(tau[r])
        self.tau = tau
        nc = N * degree
        self.road = hasattr(model, "f_space_road")
        # ---- parameters: start state, references, curvature / road at the collocation points, held input
        P_x0 = ca.MX.sym("x0", nx)
        P_xr = ca.MX.sym("xr", nx, N + 1)
        P_ur = ca.MX.sym("ur", nu, N)
        P_k = ca.MX.sym("k", 1, nc)
        P_rd = ca.MX.sym("rd", 3, nc)
        P_up = ca.MX.sym("up", nu)
        P_dt = ca.MX.sym("dt", 1, N)                      # time per interval along the reference (rate limit)
        # ---- variables (scaled)
        Xk = ca.MX.sym("Xk", nx, N + 1)
        Xc = ca.MX.sym("Xc", nx, nc)
        Zc = ca.MX.sym("Zc", nz, nc)
        Uv = ca.MX.sym("U", nu, N)
        sx, su, sz = (ca.DM(v) for v in (self.sx, self.su, self.sz))
        Xk_, Xc_, Zc_, U_ = ca.diag(sx) @ Xk, ca.diag(sx) @ Xc, ca.diag(sz) @ Zc, ca.diag(su) @ Uv
        Ucol = ca.horzcat(*[ca.repmat(U_[:, k], 1, degree) for k in range(N)])
        if self.road:
            dxds, _dtds, g = model.f_space_road.map(nc)(Xc_, Ucol, Zc_, P_k, P_rd)
        else:
            dxds, _dtds, g = model.f_space.map(nc)(Xc_, Ucol, Zc_, P_k)
        cons, lbg, ubg = [], [], []

        def add(e, lo, hi):
            e = ca.vec(e)
            cons.append(e)
            lbg.append(np.full(e.shape[0], lo, float))
            ubg.append(np.full(e.shape[0], hi, float))

        add(Xk[:, 0] - P_x0 / sx, 0.0, 0.0)
        for k in range(N):
            xs = [Xk_[:, k]] + [Xc_[:, k * degree + j] for j in range(degree)]
            for j in range(1, degree + 1):
                xp = sum(C[r, j] * xs[r] for r in range(degree + 1))
                add((xp - h * dxds[:, k * degree + j - 1]) / sx, 0.0, 0.0)
            add((sum(D[r] * xs[r] for r in range(degree + 1)) - Xk_[:, k + 1]) / sx, 0.0, 0.0)
        add(g / ca.repmat(sz, 1, nc), 0.0, 0.0)
        if getattr(model, "h_path", None) is not None:
            hp = (model.h_path_road.map(nc)(Xc_, Ucol, Zc_, P_k, P_rd) if self.road and hasattr(model, "h_path_road")
                  else model.h_path.map(nc)(Xc_, Ucol, Zc_, P_k))
            add(hp / 300.0, -np.inf, 0.0)
        elif hasattr(model, "drive_limit"):              # lumped axle model: force limit from the powertrain
            add(model.drive_limit(Xc_, Ucol) / 1000.0, -np.inf, 0.0)
        i_d = un.index("delta")
        dU = ca.horzcat(U_[:, :1] - P_up, U_[:, 1:] - U_[:, :-1])
        add((dU[i_d, :] - steer_rate * P_dt) / 0.05, -np.inf, 0.0)
        add((-dU[i_d, :] - steer_rate * P_dt) / 0.05, -np.inf, 0.0)
        # ---- tracking cost
        w = {**TRACK_WEIGHTS, **(weights or {})}
        q = ca.DM([w.get(nm, w.get(nm.split("_")[0], 0.0)) for nm in xn])
        J = 0
        for k in range(1, N + 1):
            e = Xk[:, k] - P_xr[:, k] / sx
            J += (TERMINAL if k == N else 1.0) * ca.sum1(q * e * e)
        eu = Uv - ca.diag(1.0 / su) @ P_ur
        J += INPUT_WEIGHT * ca.sumsqr(eu)
        J += RATE_WEIGHT * ca.sumsqr(ca.diag(1.0 / su) @ dU)
        i_dr = un.index("T_drive") if "T_drive" in un else un.index("F_drive")
        i_br = un.index("T_brake") if "T_brake" in un else un.index("F_brake")
        Ud = Uv[i_dr, :]
        w_ov = PEDAL_OVERLAP if pedal_overlap is None else float(pedal_overlap)
        J += w_ov * ca.sum2(0.5 * (Ud + ca.sqrt(Ud * Ud + 1e-4)) * Uv[i_br, :])
        wv = ca.vertcat(ca.vec(Xk), ca.vec(Xc), ca.vec(Zc), ca.vec(Uv))
        pv = ca.vertcat(P_x0, ca.vec(P_xr), ca.vec(P_ur), ca.vec(P_k), ca.vec(P_rd), P_up, ca.vec(P_dt))
        self.lbg, self.ubg = np.concatenate(lbg), np.concatenate(ubg)
        # ---- bounds
        xlo, xhi = np.full(nx, -np.inf), np.full(nx, np.inf)
        xlo[xn.index("u")] = v_min
        ulo, uhi = np.full(nu, -np.inf), np.full(nu, np.inf)
        dmax = math.radians(steer_max_deg)
        ulo[i_d], uhi[i_d] = -dmax, dmax
        brk = un.index("T_brake") if "T_brake" in un else un.index("F_brake")
        drv = un.index("T_drive") if "T_drive" in un else un.index("F_drive")
        ulo[brk] = 0.0
        if un[drv] == "F_drive":
            ulo[drv] = 0.0
        self.i_d, self.i_br, self.i_dr = i_d, brk, drv
        self.lbw = np.concatenate([np.tile(xlo / self.sx, N + 1), np.tile(xlo / self.sx, nc),
                                   np.full(nz * nc, -np.inf), np.tile(ulo / self.su, N)])
        self.ubw = np.concatenate([np.tile(xhi / self.sx, N + 1), np.tile(xhi / self.sx, nc),
                                   np.full(nz * nc, np.inf), np.tile(uhi / self.su, N)])
        self.ulo, self.uhi = ulo, uhi
        expand = True                                  # a short horizon expands to SX in ~0.5 GB even for the multibody model (the lap optimizer cannot: ~45 MB per interval)
        self.solver = ca.nlpsol("mpc", "ipopt", {"x": wv, "f": J, "g": ca.vertcat(*cons), "p": pv},
                                {"expand": expand, "print_time": False,
                                 "ipopt": {"max_iter": max_iter, "print_level": 0, "tol": 1e-4,
                                           "acceptable_tol": 1e-2, "acceptable_iter": 2,
                                           "mu_strategy": "adaptive", "warm_start_init_point": "yes",
                                           "mu_init": 1e-3, "sb": "yes"}})
        self.nw = wv.shape[0]
        self._w = None
        self._s_last = None
        self._lam = None
        self._plan = None                              # last converged plan: (s at its start, inputs nu x N)
        self.solves, self.failures, self.seconds = 0, 0, 0.0
        self.second_looks, self.replaced, self._f_last = 0, 0, np.inf   # re-plans from the lap, and how many were better
        self.build_seconds = time.time() - t0

    # ------------------------------------------------------------------ references
    def _wrap(self, s):
        s = np.asarray(s, float)
        return np.mod(s, self.L) if self.closed else np.clip(s, 0.0, self.L)

    def _ref(self, s0):
        """References along the horizon from ``s0``: N intervals of the plan spacing starting at the car."""
        N, h = self.N, self.h
        per = self.L if self.closed else None
        raw = s0 + h * np.arange(N + 1)
        ki = np.minimum((self._wrap(raw[:-1] + 0.5 * h) / self.h_lap).astype(int), self.U.shape[1] - 1)   # the lap's input at mid-interval
        sk = self._wrap(raw)
        xr = np.array([np.interp(sk, self.S, self.X[i], period=per) for i in range(self.X.shape[0])])
        ur = self.U[:, ki]
        s_col = self._wrap(raw[:-1, None] + h * self.tau[None, 1:]).ravel()
        kc = np.interp(s_col, self.track.s, self.track.kappa, period=per)
        if self.road:
            from .ocp import road_at
            rd = road_at(self.track, s_col, self.closed)
        else:
            rd = np.tile(np.array([[0.0], [0.0], [1.0]]), (1, s_col.size))
        i_u = self.xn.index("u")
        dt = h / np.maximum(0.5 * (xr[i_u, :-1] + xr[i_u, 1:]), 1.0)
        return xr, ur, kc, rd, dt, s_col

    def _guess(self, x0, xr, ur, kc, rd):
        """Cold start: the reference itself, started from the car's state, with the algebraic states solved."""
        nx, nz, N, d = self.model.nx, self.model.nz, self.N, self.d
        Xk = xr.copy()
        Xk[:, 0] = x0
        Xc = np.repeat(xr[:, 1:], d, axis=1)
        Zc = np.zeros((nz, N * d))
        for c in range(N * d):
            kw = {"road": rd[:, c]} if self.road else {}
            try:
                Zc[:, c] = np.asarray(self.model.solve_algebraic(Xc[:, c], ur[:, c // d], float(kc[c]), **kw)).ravel()
            except Exception:
                pass
        return np.concatenate([(Xk / self.sx[:, None]).ravel("F"), (Xc / self.sx[:, None]).ravel("F"),
                               (Zc / self.sz[:, None]).ravel("F"), (ur / self.su[:, None]).ravel("F")])

    def _shift(self, w, ds):
        """The last plan moved on by ``ds`` metres: every trajectory interpolated along the horizon (the inputs
        taken from the interval each new one starts in); past the end, the last point held."""
        f = ds / self.h
        if f <= 1e-9:
            return w
        nx, nz, nu, N, d = self.model.nx, self.model.nz, self.model.nu, self.N, self.d
        a = 0
        Xk = w[a:a + nx * (N + 1)].reshape(nx, N + 1, order="F"); a += nx * (N + 1)
        Xc = w[a:a + nx * N * d].reshape(nx, N * d, order="F"); a += nx * N * d
        Zc = w[a:a + nz * N * d].reshape(nz, N * d, order="F"); a += nz * N * d
        Uv = w[a:a + nu * N].reshape(nu, N, order="F")
        pk = np.arange(N + 1, dtype=float)
        pc = (np.arange(N)[:, None] + self.tau[None, 1:]).ravel()

        def move(A, pos):
            return np.array([np.interp(pos + f, pos, row) for row in A])

        Xk, Xc, Zc = move(Xk, pk), move(Xc, pc), move(Zc, pc)
        Uv = Uv[:, np.minimum((np.arange(N) + f).astype(int), N - 1)]
        return np.concatenate([Xk.ravel("F"), Xc.ravel("F"), Zc.ravel("F"), Uv.ravel("F")])

    # ------------------------------------------------------------------ one update
    def __call__(self, x, s, u_prev):
        """Input to hold from state ``x`` at distance ``s`` (``u_prev``: the input held until now)."""
        xr, ur, kc, rd, dt, _ = self._ref(s)
        x = np.asarray(x, float)
        p = np.concatenate([x, xr.ravel("F"), ur.ravel("F"), kc, rd.ravel("F"), np.asarray(u_prev, float), dt])
        t0 = time.time()
        sol = None
        if self._w is not None:                        # warm start: the last plan moved on, with its multipliers
            w0 = self._shift(self._w, s - self._s_last)
            w0[:self.model.nx] = x / self.sx
            sol = self._solve(w0, p, self._lam)
            if sol is not None and self.second_look is not None:
                f = float(sol["f"])
                if self.solver.stats()["iter_count"] > self.second_look or f > 2.0 * self._f_last + 0.1:
                    # a struggling warm start can settle on a poor local plan and every later one inherits it:
                    # plan again from the lap itself and drive the cheaper of the two
                    alt = self._solve(self._guess(x, xr, ur, kc, rd), p, None)
                    self.second_looks += 1
                    if alt is not None and float(alt["f"]) < f:
                        sol = alt
                        self.replaced += 1
        if sol is None:                                # cold start: the optimal lap from the car's state
            sol = self._solve(self._guess(x, xr, ur, kc, rd), p, None)
        self.seconds += time.time() - t0
        self.solves += 1
        if sol is None:
            # no converged plan: never apply an unconverged one - keep driving the last converged plan where the
            # car is on it (it reaches ``horizon`` ahead), else the lap's own input
            self.failures += 1
            self._w = None
            if self._plan is not None:
                ds = s - self._plan[0]
                if self.closed:
                    ds %= self.L
                k = int(ds // self.h)
                if 0 <= k < self.N:
                    return self._plan[1][:, k].copy()
            return np.clip(ur[:, 0], self.ulo, self.uhi)
        self._f_last = float(sol["f"])
        w = np.asarray(sol["x"]).ravel()
        self._w, self._s_last = w, s
        self._lam = (np.asarray(sol["lam_x"]).ravel(), np.asarray(sol["lam_g"]).ravel())
        nx, nz, nu, N, d = self.model.nx, self.model.nz, self.model.nu, self.N, self.d
        a = nx * (N + 1) + nx * N * d + nz * N * d
        self._plan = (s, (w[a:a + nu * N].reshape(N, nu) * self.su).T)
        return w[a:a + nu] * self.su

    def _solve(self, w0, p, lam):
        """One IPOPT solve; None unless it converged (an unconverged plan is never driven)."""
        kw = {"lam_x0": lam[0], "lam_g0": lam[1]} if lam is not None else {}
        sol = self.solver(x0=w0, p=p, lbx=self.lbw, ubx=self.ubw, lbg=self.lbg, ubg=self.ubg, **kw)
        st = self.solver.stats()
        ok = st["success"] or st["return_status"] == "Solved_To_Acceptable_Level"
        return sol if ok and np.all(np.isfinite(np.asarray(sol["x"]))) else None
