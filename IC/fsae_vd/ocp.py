"""Minimum-lap-time optimal control with the multibody chassis (step 4).

Finds the fastest way around a track for a chassis model written in path coordinates
(``chassis_sym.ChassisModel`` or ``chassis_corner_sym.CornerChassisModel``): the speed profile,
racing line, steering, drive and brake all come out of one optimization, instead of being
imposed by the quasi-steady forward/backward solver.

    minimize    lap time = integral over s of dt/ds = 1 / s_dot
    subject to  dx/ds = f_space(x, u, z, kappa(s))      the chassis equations (Radau collocation)
                g(x, u, z) = 0                          algebraic load-transfer variables
                |n| <= half width - half track - margin  stay on the track
                |delta| <= delta_max, |d delta/dt| <= steer rate
                T_min(omega) <= T_drive <= T_max(omega) powertrain (h_path), brakes >= 0
                x(L) = x(0) on a closed track (a flying, periodic lap), x(0) given on an open one

Discretization: N intervals in s, piecewise-constant inputs, Radau IIA collocation of degree d
(stiff-accurate, so the fast tire / wheel-spin / suspension modes stay stable at meter-scale
steps). Every variable is scaled to order one. The NLP is solved with IPOPT (exact Hessian,
MUMPS), warm-started from the model's own steady-state trim at every point of its own speed plan
(``driver_guess.plan_profile``, ``start="plan"``, the default; ``SteadyState``: slip angles, body slip, ride,
wheel speeds, steer and pedal for that speed, curvature and acceleration), so the start nearly satisfies
the dynamics and no quasi-steady lap is needed. Alternatives: a lap the model drives itself on its own
limits (``driver_guess``, ``start="driver"``), or the same trims along the quasi-steady lap
(``start="trim"``, kept to verify against the quasi-steady sim); ``MBSettings.warm_start`` takes the same
names. A result can also warm start a finer mesh
(``solve(guess=...)`` interpolates across meshes).

Results carry ``constr_viol`` (largest scaled constraint violation), ``success`` (violation
<= 1e-6: a dynamically consistent lap) and ``optimal`` (IPOPT certified a local optimum).
On the 702 m 2026 autocross: lumped-axle model ~400 IPOPT iterations (~7 min), corner model ~700
(~30 min); the lap time changes 0.05 % from a 2 m to a 1 m mesh.

Track limits: a track with boundaries (``Track.w_left`` / ``w_right`` per station, e.g. from
``track.from_boundaries`` on the cone lines) is driven inside them; a bare center line gets one
constant half width (``OCPOptions.half_width``). Where the real course is set by cones (slaloms),
a constant corridor is wider than the cones allow and the optimal line straightens the slalom,
so give the cone corridor where it matters. Road: when the track has elevation, banking or a
surface grip map, the models' ``*_road`` functions get (grade, bank, grip) at every collocation
point - gravity along and across a tilted plane, less load on the tires, scaled friction - and the
warm start is the model's trim on that road at the quasi-steady speed (which is on the same road,
``lapsim.RoadEnvelope``). Crests and dips (vertical curvature) are not modeled.
"""
from __future__ import annotations

import dataclasses as dc
import math
import os
import time

import casadi as ca
import numpy as np
import pandas as pd

from .chassis_sym import ROAD_FLAT
from .units import G0

# typical magnitudes used to scale the decision variables (by name prefix)
_SCALES = {"n": 1.0, "xi": 0.2, "u": 20.0, "v": 1.0, "r": 1.0, "z": 0.01, "zd": 0.1, "theta": 0.01, "thetad": 0.1,
           "phi": 0.02, "phid": 0.2, "alpha": 0.05, "zu": 0.005, "zud": 0.1, "ux": 0.01, "uy": 0.01, "omega": 100.0, "omegad_diff": 5.0, "twist": 0.02,
           "delta": 0.2, "F_drive": 1000.0, "F_brake": 2000.0, "T_drive": 300.0, "T_brake": 500.0,
           "Fx_sum": 2000.0, "ax": 10.0, "ay": 15.0, "Fy_front": 2000.0,
           # full-car multibody model (fsae_mbd.car_sym): wheel travel, its rate, and the accelerations
           "tr": 0.01, "trd": 0.1, "ud": 10.0, "vd": 5.0, "zdd": 2.0, "phidd": 5.0, "thetadd": 5.0, "rd": 2.0,
           "trdd": 20.0, "omegad": 100.0}


def road_at(track, s, closed=None):
    """(3, len(s)) array of the track's grade, banking [rad] and surface grip at distances ``s``
    (0, 0, 1 where the track has none)."""
    if not hasattr(track, "at"):
        return np.tile(np.array(ROAD_FLAT)[:, None], (1, np.size(s)))
    return np.vstack([track.at("grade", s, 0.0), track.at("bank", s, 0.0), track.at("grip", s, 1.0)])


class SteadyState:
    """Steady-state trim of a path-coordinate chassis model at speed u on curvature kappa with
    longitudinal acceleration ax, held on the center line (n = xi = 0, r = u kappa).

    Unknowns: every state except n, xi, u, r and the rates (zd, thetad, phid, zud_*), which are 0,
    plus the steer, one longitudinal input (drive or brake, chosen by ``drive``) and the algebraic
    variables. Equations: the u row (= ax), every rate / slip / wheel-speed row (= 0) and g = 0.
    Solved by Newton, warm-started from the previous point along the track."""

    def __init__(self, model):
        self.m = m = model
        xn, un = list(m.x_names), list(m.u_names)
        pairs = dict(getattr(m, "rate_pairs", {}))          # speed -> position the model names itself
        rates = {nm for nm in xn if nm.endswith("d") and nm[:-1] in xn} | \
                {nm for nm in xn if nm.startswith("zud_")} | set(pairs)
        pos = {nm[:-1] for nm in rates if nm.endswith("d") and nm not in pairs} | \
              {nm.replace("zud_", "zu_") for nm in rates if nm.startswith("zud_")} | set(pairs.values())
        fixed = {"n", "xi", "u", "r"} | rates
        self.free = [i for i, nm in enumerate(xn) if nm not in fixed]
        self.eq_rows = [i for i, nm in enumerate(xn) if nm not in ({"n", "xi"} | pos)]
        self.i_u, self.i_r = xn.index("u"), xn.index("r")
        self.i_d = un.index("delta")
        self.i_dr = un.index("T_drive" if "T_drive" in un else "F_drive")
        self.i_br = un.index("T_brake" if "T_brake" in un else "F_brake")
        nf = len(self.free)
        y = ca.SX.sym("y", nf + 2 + m.nz)                 # free states, delta, longitudinal input, z
        p = ca.SX.sym("p", 7)                   # u, kappa, ax, drive (1) / brake (0), road (grade, bank, grip)
        x = ca.SX.zeros(m.nx)
        for j, i in enumerate(self.free):
            x[i] = y[j]
        x[self.i_u] = p[0]
        x[self.i_r] = p[0] * p[1]
        u = ca.SX.zeros(m.nu)
        u[self.i_d] = y[nf]
        u[self.i_dr] = p[3] * y[nf + 1]
        u[self.i_br] = (1 - p[3]) * y[nf + 1]
        z = y[nf + 2:]
        xd, g = m.f_time_road(x, u, z, p[1], p[4:]) if hasattr(m, "f_time_road") else m.f_time(x, u, z, p[1])
        res = ca.vertcat(xd[self.eq_rows[0]] - p[2], *[xd[i] for i in self.eq_rows[1:]], g)
        assert res.shape[0] == y.shape[0], (res.shape, y.shape)
        self.nf = nf
        self._fx = ca.Function("ss_x", [y, p], [x, u, z])
        # rows normalized by their Jacobian row norm at a typical cornering point: Newton's step is unchanged,
        # but its line search measures every row alike (with the split axle the side-gear row is ~500x stiffer
        # than the rest - 1 g m^2 of gear - and the unscaled merit crawled at alpha = 1/128 to max_iter)
        Jf = ca.Function("ss_jac", [y, p], [ca.jacobian(res, y)])
        y_ref = self.initial_y(10.0, 0.02)
        J0 = np.asarray(Jf(y_ref, [10.0, 0.02, 0.0, 1.0, *ROAD_FLAT]))
        rn = np.linalg.norm(J0, axis=1)
        rn = np.where(np.isfinite(rn) & (rn > 0), rn, 1.0)
        self.row_scale = 1.0 / rn
        F = ca.Function("ss_res", [y, p], [res * ca.DM(self.row_scale)])
        self._root = ca.rootfinder("ss", "newton", F, {"max_iter": 60, "abstol": 1e-10, "error_on_fail": True})

    def initial_y(self, u0, kappa):
        m = self.m
        x0 = m.static_state(u0, kappa) if hasattr(m, "static_state") else np.zeros(m.nx)
        y = np.zeros(self.nf + 2 + m.nz)
        y[:self.nf] = x0[self.free]
        y[self.nf] = m.veh.L * kappa
        return y

    def trim(self, u, kappa, ax, drive, y_prev=None, min_scale=0.6, road=ROAD_FLAT):
        """Robust trim: Newton from ``y_prev``; failing that, a continuation from 30 % of the speed
        on a fresh start; failing that, the same at a lower target speed (the quasi-steady speed
        can exceed this model's limit). Returns (x, u_in, z, y, speed_scale) or None."""
        f = 1.0
        while f >= min_scale - 1e-9:
            for dr in (drive, not drive):
                if y_prev is not None:
                    out = self.solve(u * f, kappa, ax * f * f, dr, y_prev, road)
                    if out is not None:
                        return (*out, f)
                y = self.initial_y(0.3 * u * f, kappa)
                ok = True
                for c in np.linspace(0.3, 1.0, 8):
                    out = self.solve(u * f * c, kappa, ax * (f * c) ** 2, dr, y, road)
                    if out is None:
                        ok = False
                        break
                    y = out[3]
                if ok:
                    return (*out, f)
            f -= 0.04
        return None

    def solve(self, u, kappa, ax, drive, y0, road=ROAD_FLAT):
        """Returns (x, u_in, z, y) or None when Newton fails. ``ax``: dv/dt along the path (with
        gravity, as in the quasi-steady lap); ``road``: (grade, bank, grip)."""
        pv = [u, kappa, ax, 1.0 if drive else 0.0, *[float(r) for r in road]]
        try:
            y = np.asarray(self._root(y0, pv)).ravel()
        except RuntimeError:
            return None
        if not np.all(np.isfinite(y)) or y[self.nf + 1] < -1e-6 or np.max(np.abs(y)) > 1e5:
            return None                         # (|y| > 1e5: diverged onto a non-physical root)
        x, uu, z = (np.asarray(v).ravel() for v in self._fx(y, pv))
        return x, uu, z, y


def _scale(names):
    out = []
    for nm in names:
        key = nm if nm in _SCALES else nm.split("_")[0]
        out.append(_SCALES.get(key, 1.0))
    return np.array(out, float)


class _IterationHook(ca.Callback):
    """IPOPT iteration callback: calls ``fn(iteration, objective, x, g)`` every iteration when set;
    a True return stops the solve (status User_Requested_Stop). Lets a UI show progress and stop."""

    def __init__(self, nx, ng):
        ca.Callback.__init__(self)
        self.nx, self.ng, self.fn, self.k = nx, ng, None, 0
        self.construct("lap_iteration", {})

    def get_n_in(self):
        return ca.nlpsol_n_out()

    def get_n_out(self):
        return 1

    def get_name_in(self, i):
        return ca.nlpsol_out(i)

    def get_name_out(self, i):
        return "stop"

    def get_sparsity_in(self, i):
        n = ca.nlpsol_out(i)
        if n == "f":
            return ca.Sparsity.scalar()
        if n in ("x", "lam_x"):
            return ca.Sparsity.dense(self.nx)
        if n in ("g", "lam_g"):
            return ca.Sparsity.dense(self.ng)
        return ca.Sparsity(0, 0)

    def eval(self, arg):
        self.k += 1
        if self.fn is None:
            return [0]
        try:
            stop = self.fn(self.k, float(arg[1]), np.asarray(arg[0]).ravel(), np.asarray(arg[2]).ravel())
        except Exception:                      # a UI error must never kill the solve
            stop = False
        return [1 if stop else 0]


def _violation(w, g, lbw, ubw, lbg, ubg):
    """Largest scaled violation of the NLP: (overall, constraint rows, variable bounds)."""
    vg = float(np.max(np.r_[lbg - g, g - ubg, 0.0]))
    vw = float(np.max(np.r_[lbw - w, w - ubw, 0.0]))
    return max(vg, vw), vg, vw


@dc.dataclass
class OCPOptions:
    n_intervals: int | None = None     # default: track length / ds
    ds: float = 2.0                    # m per interval when n_intervals is None
    degree: int = 3                    # Radau collocation points per interval
    half_width: float = 1.75           # m, center line to track edge when the track has no boundaries
    use_track_bounds: bool = True      # use the track's own w_left(s) / w_right(s) when it has them
    margin: float = 0.10               # m kept from the edge (cones)
    steer_max_deg: float = 25.0        # road-wheel steer
    steer_rate: float = 2.0            # rad/s at the road wheels
    v_min: float = 1.0                 # m/s floor (s_dot must stay positive)
    v0: float | None = None            # open track: start speed (None = free)
    closed: bool | None = None         # None: from the track
    w_input_rate: float = 1e-3         # weight on (scaled) input changes per interval [s per unit^2]
    w_both_pedals: float = 0.05        # weight on drive x brake overlap (scaled); stops brake-steer tricks
    max_iter: int = 3000
    tol: float = 1e-6
    print_level: int = 0
    linear_solver: str = "mumps"
    settle: tuple | None = None        # (iterations, relative change): stop once the lap time has moved less than this
                                       # over that many iterations, at the next iterate with violation <= 1e-6;
                                       # None: the model's ``ocp_settle`` if it has one, else off (IPOPT's own test)
    build_solver: bool = True          # False: only the problem's functions (``lap_sensitivity``), no solver
    expand: bool | None = None         # expand the whole NLP to SX (fast evaluation, memory ~ N x model size);
                                       # None: the model's ``ocp_expand`` if it has one, else True


@dc.dataclass
class OCPResult:
    time: float                     # lap time [s]
    df: pd.DataFrame                # states, inputs and channels at the mesh points
    success: bool
    status: str                     # IPOPT return status
    iterations: int
    solve_seconds: float
    build_seconds: float
    qss_time: float | None
    notes: list

    def save(self, path):
        """Everything a later run needs to start from or differentiate this lap (``lap_sensitivity``)."""
        np.savez_compressed(path, w=self._w, lam_g=getattr(self, "_lam_g", np.zeros(0)), x_mesh=self.x_mesh,
                            lam_x=getattr(self, "_lam_x", np.zeros(0)), u_mesh=self.u_mesh, s_mesh=self.s_mesh,
                            closed=self.closed, time=self.time, success=self.success, status=self.status,
                            iterations=self.iterations, solve_seconds=self.solve_seconds, viol=self.constr_viol)
        self.df.to_pickle(str(path) + ".df.pkl")

    @classmethod
    def load(cls, path):
        d = np.load(path)
        r = cls(float(d["time"]), pd.read_pickle(str(path) + ".df.pkl"), bool(d["success"]), str(d["status"]),
                int(d["iterations"]), float(d["solve_seconds"]), 0.0, None, [])
        r._w, r._lam_g, r._lam_x = d["w"], d["lam_g"], d["lam_x"]
        r.x_mesh, r.u_mesh, r.s_mesh, r.closed = d["x_mesh"], d["u_mesh"], d["s_mesh"], bool(d["closed"])
        r.constr_viol, r.optimal = float(d["viol"]), r.success
        return r


class LapOCP:
    """Build once for a model, track and options; ``solve(qss)`` runs IPOPT."""

    def __init__(self, model, track, opts: OCPOptions | None = None):
        self.model, self.track = model, track
        self.o = o = opts or OCPOptions()
        t0 = time.time()
        self.closed = track.closed if o.closed is None else o.closed
        L = float(track.length)
        N = o.n_intervals or max(int(round(L / o.ds)), 10)
        self.N, self.L = N, L
        self.s_mesh = np.linspace(0.0, L, N + 1)
        self.h = L / N
        d = o.degree
        tau = np.r_[0.0, ca.collocation_points(d, "radau")]
        C, D, B = np.zeros((d + 1, d + 1)), np.zeros(d + 1), np.zeros(d + 1)
        for j in range(d + 1):
            p = np.poly1d([1.0])
            for r in range(d + 1):
                if r != j:
                    p *= np.poly1d([1.0, -tau[r]]) / (tau[j] - tau[r])
            D[j] = p(1.0)
            dp = np.polyder(p)
            for r in range(d + 1):
                C[j, r] = dp(tau[r])
            B[j] = np.polyint(p)(1.0)
        self.tau, self.C, self.D, self.B = tau, C, D, B
        # curvature at every collocation point
        s_col = (self.s_mesh[:-1, None] + self.h * tau[None, 1:]).ravel()
        self.s_col = s_col
        k_col = np.interp(s_col, track.s, track.kappa, period=L if self.closed else None)
        self.k_col = k_col
        # road at every collocation point: grade, banking, surface grip (used when the track has any
        # and the model has the road equations; else the flat-road functions, exactly as before)
        self.road_col = road_at(track, s_col, self.closed)
        has_road = bool(np.any(self.road_col != np.array(ROAD_FLAT)[:, None]))
        self.use_road = has_road and hasattr(model, "f_space_road")
        self._expand = o.expand if o.expand is not None else bool(getattr(model, "ocp_expand", True))
        nx, nu, nz = model.nx, model.nu, model.nz
        self.sx, self.su, self.sz = _scale(model.x_names), _scale(model.u_names), _scale(model.z_names)
        self.notes = []
        # ---- decision variables (scaled)
        Xk = ca.MX.sym("Xk", nx, N + 1)        # mesh states
        Xc = ca.MX.sym("Xc", nx, N * d)        # collocation states
        Zc = ca.MX.sym("Zc", nz, N * d)
        U = ca.MX.sym("U", nu, N)
        self._vars = (Xk, Xc, Zc, U)
        sx, su, sz = (ca.DM(v) for v in (self.sx, self.su, self.sz))
        Xk_, Xc_, Zc_, U_ = (ca.diag(sx) @ Xk, ca.diag(sx) @ Xc, ca.diag(sz) @ Zc, ca.diag(su) @ U)
        Ucol = ca.horzcat(*[ca.repmat(U_[:, k], 1, d) for k in range(N)])
        dxds, dtds, g = self._map("f_space", Xc_, Ucol, Zc_)
        if has_road and not self.use_road:
            self.notes.append("track has grade / banking / grip data, but this model has no road equations: "
                              "solved on a flat road with grip 1")
        elif self.use_road:
            gr, bk, gp = self.road_col
            self.notes.append(f"road from the track: grade {100 * gr.min():+.1f} to {100 * gr.max():+.1f} %, banking "
                              f"{np.degrees(bk.min()):+.1f} to {np.degrees(bk.max()):+.1f} deg, grip {gp.min():.2f} "
                              f"to {gp.max():.2f} (tilted plane: no crests / dips)")
        cons, lbg, ubg = [], [], []

        def add(e, lo, hi):
            e = ca.vec(e)
            cons.append(e)
            lbg.append(np.broadcast_to(lo, e.shape[0]).astype(float))
            ubg.append(np.broadcast_to(hi, e.shape[0]).astype(float))

        # collocation equations (scaled by the state scale) and continuity
        J = 0
        for k in range(N):
            xs = [Xk_[:, k]] + [Xc_[:, k * d + j] for j in range(d)]
            for j in range(1, d + 1):
                xp = sum(C[r, j] * xs[r] for r in range(d + 1))
                add((xp - self.h * dxds[:, k * d + j - 1]) / sx, 0.0, 0.0)
            add((sum(D[r] * xs[r] for r in range(d + 1)) - Xk_[:, k + 1]) / sx, 0.0, 0.0)
            J = J + self.h * sum(B[j] * dtds[k * d + j - 1] for j in range(1, d + 1))
        add(g / ca.repmat(sz, 1, N * d), 0.0, 0.0)
        # powertrain / drive limits at the collocation points
        n0 = sum(l.size for l in lbg)
        if getattr(model, "h_path", None) is not None:
            add(self._map("h_path", Xc_, Ucol, Zc_) / 300.0, -np.inf, 0.0)
        elif hasattr(model, "drive_limit"):
            add(model.drive_limit(Xc_, Ucol) / 1000.0, -np.inf, 0.0)
        self.rows_power = (n0, sum(l.size for l in lbg))          # where those limits sit in g (``torque_price``)
        # steering rate: |d delta| <= rate * dt, dt ~ h * dt/ds at the interval start
        idx_d = list(model.u_names).index("delta")
        dt_k = ca.horzcat(*[dtds[k * d] for k in range(N)]) * self.h
        dU = U_[:, 1:] - U_[:, :-1]
        dt_mid = dt_k[:-1]
        add((dU[idx_d, :] - o.steer_rate * dt_mid) / 0.05, -np.inf, 0.0)
        add((-dU[idx_d, :] - o.steer_rate * dt_mid) / 0.05, -np.inf, 0.0)
        # boundary conditions
        if self.closed:
            add((Xk_[:, -1] - Xk_[:, 0]) / sx, 0.0, 0.0)
        # regularization: input changes and pedal overlap
        dUs = (U[:, 1:] - U[:, :-1])
        if self.closed:
            dUs = ca.horzcat(dUs, U[:, :1] - U[:, -1:])
        J = J + o.w_input_rate * ca.sumsqr(dUs)
        names = list(model.u_names)
        drv = names.index("T_drive") if "T_drive" in names else names.index("F_drive")
        brk = names.index("T_brake") if "T_brake" in names else names.index("F_brake")
        Ud = U[drv, :]
        Ud_pos = 0.5 * (Ud + ca.sqrt(Ud * Ud + 1e-4))      # smooth max(drive, 0): no kink at the bound
        J = J + o.w_both_pedals * ca.sum2(Ud_pos * U[brk, :])
        self.J = J
        w = ca.vertcat(ca.vec(Xk), ca.vec(Xc), ca.vec(Zc), ca.vec(U))
        self.w = w
        self.nlp = {"x": w, "f": J, "g": ca.vertcat(*cons)}
        self.lbg, self.ubg = np.concatenate(lbg), np.concatenate(ubg)
        # variable bounds
        xlo, xhi = np.full(nx, -np.inf), np.full(nx, np.inf)
        xn = list(model.x_names)
        # lateral limits of the car's center at every mesh and collocation point: the track's own
        # boundaries when it has them, else one half width; less half the car and the cone margin
        i_n = xn.index("n")
        clear = 0.5 * max(model.veh.tf, model.veh.tr) + o.margin
        s_n = np.r_[self.s_mesh, s_col]
        self.track_bounds = bool(o.use_track_bounds and getattr(track, "has_boundaries", False))
        if self.track_bounds:
            n_lo, n_hi = track.n_limits(s_n, clear)
            tight = float(np.mean(n_hi - n_lo < 0.1))
            if tight > 0:
                self.notes.append(f"track corridor narrower than the car + margin over {100 * tight:.0f} % of the "
                                  f"lap - held on its middle there")
        else:
            lim_n = o.half_width - clear
            n_lo, n_hi = np.full(s_n.size, -lim_n), np.full(s_n.size, lim_n)
        mid = 0.5 * (n_lo + n_hi)                      # keep at least +-5 cm so the problem has an interior
        self.n_lo, self.n_hi = np.minimum(n_lo, mid - 0.05), np.maximum(n_hi, mid + 0.05)
        self.n_max = float(np.max(np.maximum(self.n_hi, -self.n_lo)))
        xlo[xn.index("u")] = o.v_min
        xlo[xn.index("xi")], xhi[xn.index("xi")] = -1.0, 1.0
        ulo, uhi = np.full(nu, -np.inf), np.full(nu, np.inf)
        dmax = math.radians(o.steer_max_deg)
        ulo[idx_d], uhi[idx_d] = -dmax, dmax
        ulo[brk] = 0.0
        if names[drv] == "F_drive":
            ulo[drv] = 0.0
        lbw = [np.tile(xlo / self.sx, N + 1), np.tile(xlo / self.sx, N * d), np.full(nz * N * d, -np.inf),
               np.tile(ulo / self.su, N)]
        ubw = [np.tile(xhi / self.sx, N + 1), np.tile(xhi / self.sx, N * d), np.full(nz * N * d, np.inf),
               np.tile(uhi / self.su, N)]
        self.lbw, self.ubw = np.concatenate(lbw), np.concatenate(ubw)
        self._n_idx = np.r_[np.arange(N + 1) * nx + i_n, (N + 1) * nx + np.arange(N * d) * nx + i_n]
        self.lbw[self._n_idx] = self.n_lo / self.sx[i_n]
        self.ubw[self._n_idx] = self.n_hi / self.sx[i_n]
        self._fix_start = None
        # a model may ask for a looser optimality tolerance (``ipopt_tol``) when its last iterations only polish
        # the duals (fsae_mbd: the lap time is settled to < 0.01 % long before 1e-6); feasibility stays strict
        tol = max(o.tol, float(getattr(model, "ipopt_tol", 0.0) or 0.0))
        expand = self._expand
        opts_ip = {"expand": expand, "print_time": False,
                   "ipopt": {"max_iter": o.max_iter, "tol": tol, "print_level": o.print_level,
                             "linear_solver": o.linear_solver, "mu_strategy": "adaptive",
                             "acceptable_tol": 1e-4, "acceptable_iter": 10,
                             "acceptable_constr_viol_tol": 1e-6, "mumps_mem_percent": 4000,
                             # IPOPT's default (1e-4) would stop at a lap that ``success`` (<= 1e-6) rejects
                             "constr_viol_tol": 1e-7}}
        self._hook = _IterationHook(w.shape[0], self.lbg.shape[0])
        opts_ip["iteration_callback"] = self._hook
        self.solver = ca.nlpsol("lap", "ipopt", self.nlp, opts_ip) if o.build_solver else None
        self.build_seconds = time.time() - t0

    def _map(self, name, X, U, Z):
        """Model function ``name`` at every collocation point (with the track's road when used)."""
        n = self.N * self.o.degree
        k = ca.DM(self.k_col).T
        # unexpanded NLP (``expand`` False): evaluate the mapped model and its derivatives on every core
        par = () if getattr(self, "_expand", True) else ("thread", os.cpu_count() or 1)
        if self.use_road:
            return getattr(self.model, name + "_road").map(n, *par)(X, U, Z, k, ca.DM(self.road_col))
        return getattr(self.model, name).map(n, *par)(X, U, Z, k)

    def guess_from_model(self, res, src_model):
        """Warm start from a lap of another chassis model on this track (e.g. the corner model's lap for the
        full multibody model): states and inputs matched by name; wheel travel and its rate from the source's
        ``travel`` channel; anything else at its static value. Feed the return value to ``solve(guess=...)``."""
        from types import SimpleNamespace
        m, src = self.model, list(src_model.x_names)
        S, X, df = np.asarray(res.s_mesh), np.asarray(res.x_mesh), res.df
        per = self.L if self.closed else None
        u = X[src.index("u")]
        x_st = m.static_state(float(np.mean(u))) if hasattr(m, "static_state") else np.zeros(m.nx)
        rows = []
        for i, nm in enumerate(m.x_names):
            c = nm.split("_")[-1]
            if nm in src:
                rows.append(X[src.index(nm)])
            elif nm.startswith(("tr_", "trd_")) and f"travel_{c}" in df:
                tr = np.interp(S, df["s"].to_numpy(), df[f"travel_{c}"].to_numpy(), period=per)
                rows.append(tr if nm.startswith("tr_") else np.gradient(tr, S) * u)
            else:
                rows.append(np.full(S.shape, x_st[i]))
        U = np.asarray(res.u_mesh)
        if list(getattr(src_model, "u_names", m.u_names)) != list(m.u_names):
            su = list(src_model.u_names)
            U = np.vstack([U[su.index(nm)] if nm in su else np.zeros(U.shape[1]) for nm in m.u_names])
        return SimpleNamespace(x_mesh=np.vstack(rows), u_mesh=U, s_mesh=S)

    # ------------------------------------------------------------------ guess
    def initial_guess(self, qss=None, trim=True):
        """Mesh and collocation states, algebraic variables and inputs from the quasi-steady lap
        (or a constant 10 m/s if none), on the center line. With ``trim`` (default) every point is
        the model's own steady state at that speed, curvature and acceleration (``SteadyState``:
        slip angles, body slip, ride, wheel speeds, steer, pedal), so the start is close to
        satisfying the dynamics; without it, free-rolling wheels with zero slip."""
        m, N, d = self.model, self.N, self.o.degree
        L = self.L
        if qss is not None:
            sq = np.asarray(qss.s, float) - float(qss.s[0])
            vq, axq = np.asarray(qss.v, float), np.asarray(qss.ax, float)
        else:
            sq, vq, axq = np.array([0.0, L]), np.array([10.0, 10.0]), np.zeros(2)
        per = L if self.closed else None
        veh = m.veh
        names = list(m.u_names)
        zn = list(m.z_names)

        def conditions(s):
            v = max(float(np.interp(s, sq, vq, period=per)), self.o.v_min + 0.5)
            k = float(np.interp(s, self.track.s, self.track.kappa, period=per))
            ax = float(np.interp(s, sq, axq, period=per))
            return v, k, ax

        def simple(s):
            v, k, ax = conditions(s)
            x = m.static_state(v, k) if hasattr(m, "static_state") else np.zeros(m.nx)
            if not hasattr(m, "static_state"):
                x[2], x[4] = v, v * k
            uu = np.zeros(m.nu)
            uu[names.index("delta")] = veh.L * k
            F = veh.m * ax + 0.5 * 0.5 * veh.aero_model.rho * v * v * 1.2      # rough drag allowance
            R = veh.cfg.tires.tire_radius
            lon = (R if "T_drive" in names else 1.0)
            uu[names.index("T_drive" if "T_drive" in names else "F_drive")] = max(F, 0.0) * lon
            uu[names.index("T_brake" if "T_brake" in names else "F_brake")] = max(-F, 0.0) * lon
            zz = np.zeros(m.nz)
            if "ax" in zn:
                zz[zn.index("ax")] = ax
            if "ay" in zn:
                zz[zn.index("ay")] = v * v * k
            if "Fx_sum" in zn:
                zz[zn.index("Fx_sum")] = veh.m * ax
            if "Fy_front" in zn:
                zz[zn.index("Fy_front")] = veh.m * v * v * k * veh.b / veh.L
            return x, uu, zz

        s_all = np.r_[self.s_mesh, self.s_col]
        order = np.argsort(s_all, kind="stable")
        pts = {}
        ss = SteadyState(m) if trim else None
        y_prev = None
        self.trim_failures = 0
        for idx in order:
            s = float(s_all[idx])
            out = None
            if ss is not None:
                v, k, ax = conditions(s)
                road = road_at(self.track, np.array([s]))[:, 0] if self.use_road else ROAD_FLAT
                gt = -G0 * road[0] / math.sqrt(1.0 + road[0] ** 2)            # gravity along the path
                F = veh.m * (ax - gt) + 0.5 * veh.aero_model.rho * v * v * 1.2
                out = ss.trim(v, k, ax, F >= 0, y_prev, road=road)
            if out is not None:
                x, uu, zz, y_prev, _ = out
            else:
                self.trim_failures += ss is not None
                x, uu, zz = simple(s)
            pts[idx] = (x, uu, zz)
        nm = N + 1
        Xk = np.column_stack([pts[i][0] for i in range(nm)])
        Xc = np.column_stack([pts[nm + i][0] for i in range(N * d)])
        Zc = np.column_stack([pts[nm + i][2] for i in range(N * d)])
        U = np.column_stack([np.mean([pts[nm + k * d + j][1] for j in range(d)], axis=0) for k in range(N)])
        return Xk, Xc, Zc, U

    def trims(self, profile):
        """The model's steady state at every mesh point for the speeds of ``profile`` (s, v, ax): (states, inputs)."""
        Xk, _Xc, _Zc, U = self.initial_guess(profile, trim=True)
        return Xk, U

    def interpolate_guess(self, res):
        """Warm start from a result on another mesh (e.g. a coarser one): states interpolated in s,
        inputs taken at each new interval's midpoint, algebraic variables re-solved."""
        m, N, d = self.model, self.N, self.o.degree
        S, X, U0 = np.asarray(res.s_mesh), np.asarray(res.x_mesh), np.asarray(res.u_mesh)
        per = self.L if self.closed else None
        Xk = np.vstack([np.interp(self.s_mesh, S, X[i], period=per) for i in range(m.nx)])
        Xc = np.vstack([np.interp(self.s_col, S, X[i], period=per) for i in range(m.nx)])
        h0 = S[-1] / U0.shape[1]
        mid = 0.5 * (self.s_mesh[:-1] + self.s_mesh[1:])
        U = U0[:, np.minimum((mid / h0).astype(int), U0.shape[1] - 1)]
        kc = np.interp(self.s_col, self.track.s, self.track.kappa, period=per)
        Zc = np.zeros((m.nz, N * d))
        z = np.zeros(m.nz)
        for i in range(N * d):
            try:
                z = m.solve_algebraic(Xc[:, i], U[:, i // d], float(kc[i]), z,
                                      **({"road": self.road_col[:, i]} if self.use_road else {}))
            except RuntimeError:
                pass
            Zc[:, i] = z
        return Xk, Xc, Zc, U

    def _pack(self, Xk, Xc, Zc, U):
        sx, su, sz = self.sx[:, None], self.su[:, None], self.sz[:, None]
        return np.concatenate([(Xk / sx).ravel(order="F"), (Xc / sx).ravel(order="F"),
                               (Zc / sz).ravel(order="F"), (U / su).ravel(order="F")])

    def _unpack(self, w):
        m, N, d = self.model, self.N, self.o.degree
        nx, nz, nu = m.nx, m.nz, m.nu
        i = 0
        out = []
        for rows, cols, sc in ((nx, N + 1, self.sx), (nx, N * d, self.sx), (nz, N * d, self.sz), (nu, N, self.su)):
            out.append(np.reshape(w[i:i + rows * cols], (rows, cols), order="F") * sc[:, None])
            i += rows * cols
        return out

    # ------------------------------------------------------------------ solve
    def solve(self, qss=None, guess=None, x0=None, n_limit=None, progress=None, profile=None) -> OCPResult:
        """``qss``: quasi-steady LapResult for the warm start (and comparison); ``profile``: any speed profile
        (s, v, ax: e.g. ``driver_guess.plan_profile``, the model's own speed plan) for the trims in place of
        ``qss``, which is then only the comparison; ``guess``: a previous
        OCPResult (same or another mesh); ``x0``: start state for an open track (overrides v0);
        ``n_limit``: lateral-offset bound [m] for this solve instead of the track width;
        ``progress(iteration, lap_time_estimate, constraint_violation) -> stop?`` is called every
        IPOPT iteration (return True to stop the solve)."""
        m = self.model
        if guess is not None and hasattr(guess, "_w") and len(guess._w) == len(self.lbw):
            w0 = guess._w
        elif guess is not None and hasattr(guess, "x_mesh"):
            w0 = self._pack(*self.interpolate_guess(guess))
        else:
            w0 = self._pack(*self.initial_guess(profile if profile is not None else qss))
        lbw, ubw = self.lbw.copy(), self.ubw.copy()
        if n_limit is not None:
            sn = self.sx[list(m.x_names).index("n")]       # +-n_limit, kept inside the corridor
            lim = float(n_limit)
            lbw[self._n_idx] = np.clip(-lim, self.n_lo, self.n_hi) / sn
            ubw[self._n_idx] = np.clip(lim, self.n_lo, self.n_hi) / sn
        if not self.closed:
            nx = m.nx
            if x0 is None and self.o.v0 is not None:
                x0 = m.static_state(self.o.v0) if hasattr(m, "static_state") else None
                if x0 is None:
                    x0 = np.zeros(nx)
                    x0[2] = self.o.v0
            if x0 is not None:
                lbw[:nx] = ubw[:nx] = np.asarray(x0, float) / self.sx
                w0[:nx] = lbw[:nx]
        w0 = np.clip(w0, lbw, ubw)
        self._hook.k = 0
        settle = self.o.settle if self.o.settle is not None else getattr(m, "ocp_settle", None)
        state = {"f": [], "flat": False, "stopped": False}
        if progress is not None or settle:
            lbg_, ubg_, lbw_, ubw_ = self.lbg, self.ubg, lbw, ubw
            if settle and getattr(self, "_g_fun", None) is None:
                self._g_fun = ca.Function("lap_g", [self.nlp["x"]], [self.nlp["g"]])

            def hook(k, f, x, g):
                v = _violation(x, g, lbw_, ubw_, lbg_, ubg_)[0]
                stop = bool(progress(k, f, v)) if progress is not None else False
                if settle and not stop:
                    n, rel = settle
                    hist = state["f"]
                    hist.append(f)
                    if len(hist) > n and abs(hist[-1] - hist[-1 - n]) <= rel * abs(hist[-1]):
                        state["flat"] = True
                    if state["flat"]:
                        # the same measure as ``success`` below (constraint rows AND variable bounds), with the
                        # rows recomputed at x: the ``g`` IPOPT hands the callback is not always g(x) (unexpanded
                        # NLP, fsae_mbd: 4e-8 reported vs 5e-8 true; on the 2026 autocross <= 1e-6 reported vs
                        # 7.3e-6 true), so trusting it stopped at a lap the success check then rejected
                        v = _violation(x, np.asarray(self._g_fun(x)).ravel(), lbw_, ubw_, lbg_, ubg_)[0]
                        if v <= 1e-6:
                            state["stopped"] = True
                            return True
                return stop
            self._hook.fn = hook
        else:
            self._hook.fn = None
        t0 = time.time()
        try:
            sol = self.solver(x0=w0, lbx=lbw, ubx=ubw, lbg=self.lbg, ubg=self.ubg)
        finally:
            self._hook.fn = None
        dt = time.time() - t0
        st = self.solver.stats()
        w = np.asarray(sol["x"]).ravel()
        g = np.asarray(sol["g"]).ravel()
        viol, viol_g, viol_w = _violation(w, g, lbw, ubw, self.lbg, self.ubg)
        Xk, Xc, Zc, U = self._unpack(w)
        res = self._result(Xk, Xc, Zc, U, st, dt, qss)
        res.constr_viol, res.constr_viol_rows, res.constr_viol_bounds = viol, viol_g, viol_w
        # optimal: IPOPT certified a local optimum; success: the lap satisfies every constraint and
        # the dynamics (a usable lap, possibly not fully optimized when IPOPT stalled)
        res.optimal = res.status in ("Solve_Succeeded", "Solved_To_Acceptable_Level")
        if state["stopped"]:
            n, rel = settle
            res.status = "Lap_Time_Settled"
            res.optimal = True
            res.notes.append(f"stopped once the lap time moved < {rel:.0e} (relative) over {n} iterations, at a "
                             f"feasible iterate (IPOPT's dual tolerance not reached)")
        # Invalid_Number_Detected: IPOPT met a NaN / inf (usually in the start) and returned it untouched
        res.success = viol <= 1e-6 and np.isfinite(res.time) and res.status != "Invalid_Number_Detected"
        if viol > 1e-6:
            res.notes.append(f"constraint violation {viol:.2e} (scaled; constraint rows {viol_g:.1e}, variable bounds "
                             f"{viol_w:.1e}) - the lap is not dynamically consistent")
        elif not res.optimal:
            res.notes.append(f"feasible lap, but IPOPT stopped with {res.status} - optimality not certified")
        res._w = w
        res._lam_g, res._lam_x = np.asarray(sol["lam_g"]).ravel(), np.asarray(sol["lam_x"]).ravel()
        res.x_mesh, res.u_mesh, res.s_mesh = Xk, U, self.s_mesh.copy()
        res.closed = self.closed
        return res

    def solve_steady(self, qss=None, tol=1e-5) -> OCPResult:
        """The fastest steady lap of a circle on its center line: the highest speed at which the model holds
        constant speed, steer, body slip and ride (its grip limit), as a lap of this problem. For the skidpad:
        a free optimization of a closed circle leaves the steady state and pumps throttle and steer for a lower
        time, which nobody drives. The speed is found by continuation on ``SteadyState`` (relative ``tol``) and
        the lap is checked against every constraint of the optimizer, so ``constr_viol`` means the same."""
        m = self.model
        k = np.asarray(self.track.kappa, float)
        kappa = float(np.mean(k))
        if not self.closed or np.ptp(k) > 1e-6 * abs(kappa) or self.use_road:
            raise ValueError("solve_steady needs a closed flat circle (constant curvature)")
        t0 = time.time()
        ss = SteadyState(m)
        xn = list(m.x_names)
        i_u, i_v, i_xi = xn.index("u"), xn.index("v"), xn.index("xi")

        def at(u, y):
            """Steady state at forward speed u: yaw rate = path speed x curvature, heading off by the body slip."""
            kk, out = kappa, None
            for _ in range(12):
                out = ss.solve(u, kk, 0.0, True, y)
                if out is None:
                    return None
                y = out[3]
                new = kappa * math.hypot(1.0, out[0][i_v] / u)
                if abs(new - kk) < 1e-12 * abs(kappa):
                    break
                kk = new
            x = out[0].copy()
            x[i_xi] = -math.atan2(x[i_v], u)
            w = self._pack(*(np.tile(np.asarray(c, float)[:, None], (1, n)) for c, n in
                             ((x, self.N + 1), (x, self.N * self.o.degree), (out[2], self.N * self.o.degree), (out[1], self.N))))
            v = _violation(w, np.asarray(self._g_fun(w)).ravel(), self.lbw, self.ubw, self.lbg, self.ubg)
            return (w, v, y) if v[0] <= 1e-6 else None         # past the steer, drive or road limits: not a lap

        if getattr(self, "_g_fun", None) is None:
            self._g_fun = ca.Function("lap_g", [self.nlp["x"]], [self.nlp["g"]])
        u, du, n = 3.0, 1.0, 0
        best = at(u, ss.initial_y(u, kappa))
        if best is None:
            raise RuntimeError(f"no steady state on the circle at {u:g} m/s")
        while du > tol * u:                                     # step up to the last speed that has a steady state
            n += 1
            nxt = at(u + du, best[2])
            if nxt is None:
                du *= 0.5
            else:
                u, best = u + du, nxt
        w, viol, _ = best
        Xk, Xc, Zc, U = self._unpack(w)
        res = self._result(Xk, Xc, Zc, U, {"return_status": "Steady_State_Limit", "success": True, "iter_count": n},
                           time.time() - t0, qss)
        res.constr_viol, res.constr_viol_rows, res.constr_viol_bounds = viol
        res.optimal = res.success = True
        res.notes.append(f"steady circle of {1 / abs(kappa):.2f} m: the highest speed with a steady state")
        res._w, res.x_mesh, res.u_mesh, res.s_mesh, res.closed = w, Xk, U, self.s_mesh.copy(), True
        return res

    def solve_staged(self, qss=None, x0=None, widths=(0.1, None), guess=None, profile=None):
        """Continuation on the track width: solve near the center line (where the quasi-steady warm
        start is close to feasible), then re-solve with each wider bound warm-started from the
        last. ``None`` = the full track width. Returns the last result; ``.stages`` holds all."""
        res, stages, total = None, [], 0.0
        for w in widths:
            res = self.solve(qss=qss if res is None else None, guess=guess if res is None else res, x0=x0, n_limit=w,
                             profile=profile if res is None else None)
            total += res.solve_seconds
            stages.append(res)
        res.stages = stages
        res.solve_seconds = total
        res.qss_time = stages[0].qss_time
        res.iterations = sum(r.iterations for r in stages)
        return res

    def _result(self, Xk, Xc, Zc, U, st, dt, qss):
        m, N, d = self.model, self.N, self.o.degree
        # lap time from the collocation quadrature
        kc = np.interp(self.s_col, self.track.s, self.track.kappa, period=self.L if self.closed else None)
        Ucol = np.repeat(U, d, axis=1)
        dtds = np.asarray(self._map("f_space", Xc, Ucol, Zc)[1]).ravel()
        T = float(sum(self.h * self.B[j] * dtds[k * d + j - 1] for k in range(N) for j in range(1, d + 1)))
        # channels at the last collocation point of each interval (= the next mesh point for Radau)
        rows = []
        names_out = m.outputs.name_out()
        outs = self._map("outputs", Xc, Ucol, Zc)
        t_acc = 0.0
        for k in range(N):
            i = k * d + d - 1
            t_acc += float(sum(self.h * self.B[j] * dtds[k * d + j - 1] for j in range(1, d + 1)))
            row = {"s": self.s_mesh[k + 1], "t": t_acc, "kappa_track": kc[i],
                   "n_min": self.n_lo[k + 1], "n_max": self.n_hi[k + 1]}
            if self.use_road:
                row.update(zip(("grade", "bank", "grip"), self.road_col[:, i]))
            row.update({nm: Xc[j, i] for j, nm in enumerate(m.x_names)})
            row.update({nm: U[j, k] for j, nm in enumerate(m.u_names)})
            for nm, val in zip(names_out, outs):
                val = np.asarray(val)
                if val.shape[0] == 1:
                    row[nm] = float(val[0, i])
                elif val.shape[0] == 4:
                    for c_, cn in enumerate(("fl", "fr", "rl", "rr")):
                        row[f"{nm}_{cn}"] = float(val[c_, i])
            rows.append(row)
        df = pd.DataFrame(rows)
        df["speed"] = np.hypot(df["u"], df["v"])
        status = st.get("return_status", "")
        ok = bool(st.get("success", False)) or status in ("Solve_Succeeded", "Solved_To_Acceptable_Level")
        return OCPResult(T, df, ok, status, int(st.get("iter_count", -1)), dt, self.build_seconds,
                         None if qss is None else float(qss.time), list(self.notes))


def lagrangian(ocp, res):
    """J + lambda' g of ``ocp`` at the solved point of ``res`` (its variables and multipliers)."""
    if getattr(ocp, "_lag_fun", None) is None:
        lam = ca.MX.sym("lam", ocp.nlp["g"].shape[0])
        ocp._lag_fun = ca.Function("lag", [ocp.nlp["x"], lam], [ocp.nlp["f"] + ca.dot(lam, ocp.nlp["g"])])
    return float(ocp._lag_fun(res._w, res._lam_g))


def torque_price(ocp, res):
    """What drive torque is worth at every collocation point of an optimal lap: the powertrain limit's multipliers.
    Returns dict(w: rear axle speed [rad/s], drive: s of lap time gained per N m more axle torque available there,
    coast: the same per N m more engine braking / regen). First order (``lap_sensitivity`` for one parameter; this one
    prices any change of the torque curve at once)."""
    m = ocp.model
    if getattr(m, "h_path", None) is None:
        raise ValueError("torque_price needs a model with the powertrain limit in h_path (corner or full multibody)")
    a, b = ocp.rows_power
    lam = res._lam_g[a:b].reshape(-1, ocp.N * ocp.o.degree, order="F") / 300.0        # the scale of the h_path rows
    if lam.shape[0] != 2:
        raise ValueError("torque_price: this powertrain has a limit per motor (hub layout), only one axle torque is priced")
    _, Xc, Zc, U = ocp._unpack(res._w)
    out = ocp._map("outputs", Xc, np.repeat(U, ocp.o.degree, axis=1), Zc)
    w = np.asarray(out[m.outputs.name_out().index("omega_axle")]).ravel()
    return {"w": w, "drive": np.maximum(lam[0], 0.0), "coast": np.maximum(lam[1], 0.0)}


def lap_sensitivity(res, make_ocp, dp):
    """d(lap time) / dp of an optimal lap without solving again: at the optimum the change of the Lagrangian with a
    parameter is the change of the optimal time (envelope theorem), whatever the driver then does differently.
    ``make_ocp(delta)``: the same problem (track, mesh, options) for the car with the parameter moved by ``delta``;
    built with ``OCPOptions(build_solver=False)`` it takes seconds. Central difference, first order: good for changes
    small enough that the same limits stay active."""
    if not len(getattr(res, "_lam_g", ())):
        raise ValueError("this lap has no multipliers (solved before they were kept, or a steady circle)")
    return (lagrangian(make_ocp(dp), res) - lagrangian(make_ocp(-dp), res)) / (2 * dp)


def drive_limit_for(model, powertrain):
    """Attach a drive-force limit to a ``chassis_sym.ChassisModel`` (inputs F_drive, F_brake):
    F_drive <= T_max(u / r) / r from a ``powertrain_sym.PowertrainSym``."""
    def limit(X, Ucol):
        u = X[2, :]
        w = u / powertrain.r
        return Ucol[1, :] - powertrain.T_max(w) / powertrain.r
    model.drive_limit = limit
    return model


def mbd_ratio_key(veh):
    """Grip-scaling key for the full multibody model: "mbd" once calibrated (``calibrate_lambda_skidpad``),
    until then the corner model's ratio (same tires, same transient slip)."""
    ratios = veh.cfg.tires.lambda_mu_model_ratio or {}
    return "mbd" if "mbd" in ratios else "corner"


def min_time_lap(veh, track, model="corner", opts: OCPOptions | None = None, qss=None, flying=None, staged=False,
                 start="plan", **model_kw):
    """One call: build the model ("mbd" = ``fsae_mbd.car_sym.MBChassisModel``, the full-car multibody model;
    "corner" = ``CornerChassisModel``, "axle" = ``ChassisModel`` with
    the powertrain force limit), the starting lap, and solve (``staged``: center line first, then the full
    width; not faster on the 500 m test lap so far). ``start`` (the optimizer's starting lap): "plan"
    (default) = the model's steady-state trims along its own speed plan (``driver_guess.plan_profile``);
    "driver" = a lap driven by the model itself (``driver_guess``); "trim" = the same trims along the
    quasi-steady lap (kept for the verification against the quasi-steady sim); "steady" = no optimization, the
    fastest steady state on a circle (``LapOCP.solve_steady``). "plan" and "driver" run no
    quasi-steady solve unless ``qss`` is given for the comparison. Returns (OCPResult, LapOCP)."""
    from .powertrain_sym import PowertrainSym
    opts = opts or OCPOptions()
    closed = track.closed if opts.closed is None else opts.closed
    from .vehicle import for_model
    if model == "corner":            # each model with its own grip scaling (tires.lambda_mu_model_ratio)
        from .chassis_corner_sym import CornerChassisModel
        m = CornerChassisModel(for_model(veh, "corner"), saturate_drive=False, **model_kw)
    elif model == "mbd":            # full-car multibody (fsae_mbd); grip scaling: its own ratio, else the corner model's
        from fsae_mbd.car_sym import MBChassisModel
        m = MBChassisModel(for_model(veh, mbd_ratio_key(veh)), saturate_drive=False, **model_kw)
    elif model == "axle":
        from .chassis_sym import ChassisModel
        vm = for_model(veh, "axle")
        m = ChassisModel(vm, **model_kw)
        pt = PowertrainSym.from_vehicle(vm)
        if pt is not None:
            drive_limit_for(m, pt)
    else:
        m = model
    if start not in ("trim", "plan", "driver", "steady"):
        raise ValueError("start is 'trim', 'plan', 'driver' or 'steady'")
    if qss is None and start == "trim":
        flying = closed if flying is None else flying
        from .lapsim import solve as qss_solve          # legacy/qss
        qss = qss_solve(track, veh, veh.ggv(n_v=20, n_ay=10), v0=opts.v0 if opts.v0 is not None else 0.0,
                        flying=flying)
    ocp = LapOCP(m, track, opts)
    if start == "steady":            # a circle at its steady grip limit: no optimization (LapOCP.solve_steady)
        return ocp.solve_steady(qss), ocp
    guess = profile = None
    v0_open = None if closed else (opts.v0 if opts.v0 is not None else 1.0)
    if start == "plan":
        from .driver_guess import plan_profile
        profile = plan_profile(m, track, v0=v0_open)
    elif start == "driver":
        from .driver_guess import driver_guess
        guess = driver_guess(m, track, v0=v0_open, steer_rate=opts.steer_rate, steer_max_deg=opts.steer_max_deg)
    if staged and ocp.n_max > 0.2:
        return ocp.solve_staged(qss, guess=guess, profile=profile), ocp
    return ocp.solve(qss, guess=guess, profile=profile), ocp



def calibrate_lambda_skidpad(veh, t_target, model="corner", half_width=0.75, ds=1.0, qss=None, tol=0.002,
                             max_iter=6, progress=None, start="steady", radius=None, **model_kw):
    """``tires.lambda_mu`` for one lap model (``"corner"`` or ``"axle"``) such that its minimum-time skidpad
    (one circle of ``radius``, default ``events.skidpad_driven_radius`` (the GPS radius of the logged runs) or else
    ``events.skidpad_radius``, within a lane of +-``half_width``, as driven) takes the logged
    ``t_target`` [s]. ``model="mbd"`` (full multibody) too; ``model_kw`` go to the model (e.g.
    ``driveline="halfshafts"``). The corner model's value is ``tires.lambda_mu`` itself (the reference,
    fsae_pt.calibrate.build_car(skidpad_time=...)); every other model is fitted to the same logged time, so every
    model reproduces that event. Secant on t ~ 1/sqrt(lambda_mu), from the model's current value. Put
    lambda_mu / tires.lambda_mu in ``tires.lambda_mu_model_ratio[model]``. ``start``: as
    ``min_time_lap``; default "steady": the steady circle on the driven radius (``half_width`` unused), as the drivers
    drove it. The free optimization ("plan") pumps throttle and steer inside the lane and gains 4 % of lap time over
    the steady circle (2026-12-25: 5.094 against 5.311 s at the same grip), which fits the grip too low. Returns (lambda_mu, time [s], history)."""
    import copy
    from .track import circle
    ev = veh.cfg.events
    R = float(radius or ev.skidpad_driven_radius or ev.skidpad_radius)
    tr = circle(R, 0.25)
    if qss is None and start == "trim":
        from .lapsim import solve as qss_solve          # legacy/qss
        qss = qss_solve(tr, veh, veh.ggv(n_v=20, n_ay=10), v0=None, flying=True)
    opts = OCPOptions(ds=ds, half_width=half_width)
    base = float(veh.cfg.tires.lambda_mu)
    ratios = veh.cfg.tires.lambda_mu_model_ratio or {}
    # start from the model's own ratio; the full multibody model from the corner model's (same tires)
    lam = base * float(ratios.get(model, ratios.get("corner", 1.0) if model == "mbd" else 1.0))
    hist = []
    for _ in range(max_iter):
        v = copy.copy(veh)
        v.cfg = veh.cfg.copy()
        v.cfg.tires.lambda_mu_model_ratio = {**(veh.cfg.tires.lambda_mu_model_ratio or {}), model: lam / base}
        res, _ = min_time_lap(v, tr, model, opts, qss=qss, start=start, **model_kw)
        if not res.success:
            raise RuntimeError(f"{model} skidpad OCP failed at lambda_mu {lam:.4f}: {res.status}")
        hist.append((lam, res.time))
        if progress:
            progress(f"lambda_mu {lam:.4f}: {res.time:.3f} s (target {t_target:.3f})")
        if abs(res.time / t_target - 1) < tol:
            break
        lam *= (res.time / t_target) ** 2
    return lam, res.time, hist
