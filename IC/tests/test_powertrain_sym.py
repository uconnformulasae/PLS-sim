"""Smooth powertrain limits (step 3) against the numpy powertrain models, and in the corner model."""
import sys
from pathlib import Path

import numpy as np
import pytest

ca = pytest.importorskip("casadi")

import fsae_vd as vd
from fsae_vd.chassis_corner_sym import CornerChassisModel, simulate
from fsae_vd.powertrain_sym import PowertrainSym, SmoothPWL
from fsae_vd.units import G0

ROOT = Path(__file__).resolve().parents[1]
CFG = ROOT / "configs" / "ct17_baseline.yaml"
PT = ROOT / "configs" / "ct17_powertrain.yaml"
EV_ROOT = ROOT.parent / "EV"


@pytest.fixture(scope="module")
def ic_veh():
    import fsae_pt as fp
    return fp.PTVehicle(vd.load_config(CFG), fp.load_pt_config(PT))


@pytest.fixture(scope="module")
def ic_pt(ic_veh):
    return PowertrainSym.from_vehicle(ic_veh)


@pytest.fixture(scope="module")
def ev_veh():
    if str(EV_ROOT) not in sys.path:
        sys.path.insert(0, str(EV_ROOT))
    ev = pytest.importorskip("fsae_ev")
    cfg, evc, bcfg, _ = ev.load_car()
    return ev.EVVehicle(cfg, evc, bcfg)


def _away_from_jumps(w, y, guard=4.0):
    """Mask of points farther than ``guard`` rad/s from a step in y (gear change, clutch lock-up,
    rev limiter): the smooth fit rounds those over a few rad/s on purpose."""
    jumps = w[:-1][np.abs(np.diff(y)) > 0.03 * np.max(np.abs(y))]
    return np.all(np.abs(w[:, None] - jumps[None, :]) > guard, axis=1) if jumps.size else np.ones_like(w, bool)


def _slip_limited(drive=True, target=0.12, band=0.04):
    """Driver with a simple traction / regen slip limit (full request scaled down near the target slip)."""
    def ctrl(t, x, ch):
        k = ch["slip_ratio"][2:]
        if drive:
            return [0.0, ch["T_drive_max"][0] * float(np.clip((target - k.max()) / band, 0, 1)), 0.0]
        return [0.0, ch["T_drive_min"][0] * float(np.clip((target + k.min()) / band, 0, 1)), 0.0]
    return ctrl


# ------------------------------------------------------------------ fitting
def test_smooth_pwl():
    x = np.linspace(0, 10, 200)
    y = np.minimum(2 * x, 8.0) - 0.5 * np.maximum(x - 7, 0)
    f = SmoothPWL(x, y, knots=np.linspace(0.5, 9.5, 19), width=0.2)
    assert f.max_err < 0.1
    s = ca.SX.sym("s")
    assert float(ca.Function("f", [s], [f(s)])(3.3)) == pytest.approx(float(f(3.3)), abs=1e-12)


# ------------------------------------------------------------------ IC
def test_ic_envelope_matches_drivetrain(ic_veh, ic_pt):
    dt = ic_veh.dt
    w = ic_pt.omega
    v = w * ic_pt.r
    F = dt.forces_all_gears(v)
    meq = np.array([dt.equivalent_mass(k, ic_veh.m) for k in range(1, dt.n_gears + 1)])
    best = np.argmax(F / meq[:, None], axis=0)
    best = np.where((F.max(0) <= 0) & (v > 20.0), dt.n_gears - 1, best)          # on the rev limit: top gear
    T_ref = F[best, np.arange(v.size)] * ic_pt.r
    ok = _away_from_jumps(w, T_ref) & (T_ref > 0)
    assert np.max(np.abs(ic_pt.T_max(w[ok]) - T_ref[ok])) < 0.02 * T_ref.max()
    assert np.all(ic_pt.T_min(w[ok]) < 0)                                       # engine braking
    gear = best + 1
    I_ref = np.array([sum(v_ for k_, v_ in dt.rotating_inertia_at_wheel(int(g)).items() if k_ != "wheels_axle")
                      for g in gear])
    ok_i = _away_from_jumps(w, I_ref) & (v > dt.launch_lockup_speed() + 1.0)
    assert np.max(np.abs(ic_pt.I_driveline(w[ok_i]) - I_ref[ok_i])) < 0.05 * I_ref.max()


def test_ic_driveline_inertia_stays_inside_the_table(ic_pt):
    """No ringing at the clutch lock-up and the gear changes (a least-squares fit went negative there)."""
    w, I = ic_pt.data["omega"], ic_pt.data["I_driveline"]
    fit = ic_pt.f_I(np.linspace(w[0], w[-1], 5000))
    assert fit.min() > 0.99 * I.min() and fit.max() < 1.01 * I.max()
    ok = _away_from_jumps(w, I)
    assert np.max(np.abs(ic_pt.I_driveline(w[ok]) - I[ok])) < 0.02 * I.max()


def test_ic_fuel_flow_matches_engine(ic_veh, ic_pt):
    dt, eng = ic_veh.dt, ic_veh.engine
    for w in (60.0, 100.0, 140.0):
        g = int(np.interp(w, ic_pt.omega, ic_pt.store["gear"]).round())
        rpm = float(dt.rpm(w * ic_pt.r, g))
        for Tc in (12.0, 25.0, 40.0):
            T6, _ = dt.transmit(np.array([Tc]), np.array([rpm]), np.array([g]))
            ref = float(eng.operating_point(np.array([rpm]), np.array([Tc]))["m_fuel"][0])
            got = float(ic_pt.P_source(w, float(T6[0]))) / ic_pt.store["lhv"]
            assert got == pytest.approx(ref, rel=0.06)


def test_ic_full_throttle_acceleration(ic_veh):
    """Straight-line acceleration in the corner model = axle torque / (mass + rotating inertia)."""
    M = CornerChassisModel(ic_veh)
    assert M.pt.kind == "ic"
    t, X, U, C = simulate(M, M.static_state(10.0), _slip_limited(), 3.0, dt=0.01)
    n = 0
    for prev, ch in zip(C[49::50], C[50::50]):
        assert ch["T_drive"][0] <= ch["T_drive_max"][0] + 1.0
        settling = np.abs(ch["slip_ratio"][2:] - prev["slip_ratio"][2:]).max() > 1e-3      # over one step
        if ch["T_drive"][0] < 0.99 * ch["T_drive_max"][0] or ch["slip_ratio"][2:].max() > 0.08 or settling:
            continue                       # slip limiter active (its band starts at 0.08 slip): the wheels spin up or
                                           # down, the formula (no wheel spin acceleration) does not hold
        n += 1
        Iw = 2 * M.inertia[0] + 2 * M.inertia[2] + ch["I_driveline"][0]
        exp = (ch["T_drive"][0] / M.pt.r - ch["drag"][0]) / (M.m + Iw / M.pt.r ** 2)
        assert ch["ax"][0] == pytest.approx(exp, rel=0.05)
    assert n >= 3
    assert X[-1, 2] > 25.0


# ------------------------------------------------------------------ EV
def test_ev_envelope_and_accumulator_power(ev_veh):
    P = PowertrainSym.from_vehicle(ev_veh)
    T = ev_veh.tables0
    ep = ev_veh.ep
    for v in (8.0, 15.0, 22.0, 30.0):
        i = T.idx(v)
        w = v / P.r
        Tax = T.T[i] * ep.G * ep.eta
        assert float(P.T_max(w)) == pytest.approx(Tax, rel=0.02)
        assert float(P.P_source(w, Tax)) == pytest.approx(T.P_acc[i], rel=1e-3)     # same loss equations
        assert T.P_acc[i] <= T.p_limit * 1.0001
    rpm = np.array([1500.0, 5000.0])
    Tm = np.array([-60.0, 120.0])
    wa = rpm * np.pi / 30 / ep.G
    Ta = np.where(Tm > 0, Tm * ep.G * ep.eta, Tm * ep.G / ep.eta)
    ref = ep.motor.p_dc(Tm, rpm, P.store["motor_temp"]) + ep.p_aux
    np.testing.assert_allclose(P.P_source(wa, Ta), ref, rtol=1e-3)


def test_ev_regen_depends_on_soc(ev_veh):
    full = PowertrainSym.from_vehicle(ev_veh)                 # start SOC above regen.max_soc: no regen
    assert np.allclose(full.data["T_min"], 0.0)
    st = ev_veh.ep.initial_state()
    st.soc = 0.6
    part = PowertrainSym.from_vehicle(ev_veh, ev_state=st)
    assert part.data["T_min"].min() < -100.0


def test_ev_corner_model_drive_and_regen(ev_veh):
    st = ev_veh.ep.initial_state()
    st.soc = 0.6
    M = CornerChassisModel(ev_veh, powertrain=PowertrainSym.from_vehicle(ev_veh, ev_state=st))
    t, X, U, C = simulate(M, M.static_state(10.0), _slip_limited(), 2.0, dt=0.01)
    p_lim = M.pt.store["p_limit"]
    assert max(c["P_source"][0] for c in C) <= p_lim * 1.01
    assert X[-1, 2] > 20.0
    t, X2, U2, C2 = simulate(M, X[-1], _slip_limited(drive=False), 1.0, dt=0.01)
    assert C2[-1]["P_source"][0] < 0                                # regen returns energy
    assert C2[-1]["ax"][0] < -2.0


# ------------------------------------------------------------------ hub motors (fsae_ev layouts)
def _hub_veh(layout, **sets):
    if str(EV_ROOT) not in sys.path:
        sys.path.insert(0, str(EV_ROOT))
    ev = pytest.importorskip("fsae_ev")
    cfg, evc, bcfg, _ = ev.load_car()
    evc.drivetrain.layout = layout
    for k, v in sets.items():
        evc.set(k.replace("__", "."), v)
    return ev.EVVehicle(cfg, evc, bcfg)


def test_hub_motors_envelope_is_all_motors():
    veh = _hub_veh("awd_hub")
    P = PowertrainSym.from_vehicle(veh)
    T, ep = veh.tables0, veh.ep
    assert P.store["n"] == 4 and float(P.I_driveline(40.0)) == pytest.approx(ep.I_dl, rel=1e-6)
    for v in (8.0, 15.0, 25.0):
        i = T.idx(v)
        w, Tax = v / P.r, T.F[i] * ep.r
        assert float(P.T_max(w)) == pytest.approx(Tax, rel=0.02)
        assert float(P.P_source(w, Tax)) == pytest.approx(T.P_acc[i], rel=1e-3)     # four motors' losses
        assert float(P.operating_point(w, Tax)["motor_torque"]) == pytest.approx(T.T[i], rel=1e-6)


def test_hub_motors_corner_model_drives_the_right_wheels():
    from fsae_vd.multibody import hub_torques
    assert hub_torques((0.0, 1.0), 100.0, [900.0, 700.0, 1200.0, 400.0]) == pytest.approx([0, 0, 75.0, 25.0], abs=0.1)
    assert hub_torques((0.3, 0.0), 100.0, [900.0, 700.0, 1200.0, 400.0]) == pytest.approx([15.0, 15.0, 35.0, 35.0])
    for layout, front in (("rear_hub", False), ("awd_hub", True)):
        veh = _hub_veh(layout)
        st = veh.ep.initial_state()
        st.soc = 0.6
        M = CornerChassisModel(veh, powertrain=PowertrainSym.from_vehicle(veh, ev_state=st), driveline="halfshafts")
        assert M.driveline == "rigid" and M.diff is None and M.tan_squat == M.tan_lift
        assert sum(M.dl_share) == pytest.approx(1.0) and (M.dl_share[0] > 0) == front
        t, X, U, C = simulate(M, M.static_state(10.0), _slip_limited(), 1.5, dt=0.01)
        assert max(c["P_source"][0] for c in C) <= M.pt.store["p_limit"] * 1.01
        assert X[-1, 2] > 14.0
        fx = np.array([c["Fx"] for c in C[20:]])
        assert (fx[:, :2].mean() > 200.0) == front                     # the front tires pull only with front motors
        assert fx[:, 2:].mean() > 200.0
        t, X2, U2, C2 = simulate(M, X[-1], _slip_limited(drive=False), 0.6, dt=0.01)
        assert C2[-1]["P_source"][0] < 0 and C2[-1]["ax"][0] < -1.0     # regen at the driven wheels
        assert (C2[-1]["Fx"][0] < -50.0) == front


def test_hub_motors_time_domain_chassis():
    from fsae_vd.multibody import Chassis
    C = Chassis(_hub_veh("awd_hub"))
    assert C.hub == (None, 1.0) and not any("no powertrain limit" in n for n in C.notes)
    assert C._Fd.max() < 6000.0                                          # the motors' force, not the 1e5 fallback
    assert not any("no powertrain limit" in n for n in Chassis(_hub_veh("single")).notes)


# ------------------------------------------------------------------ interface
def test_simple_powertrain_and_constraints():
    cfg = vd.load_config(CFG)
    cfg.powertrain.max_power = 60e3
    M = CornerChassisModel(vd.Vehicle(cfg))
    assert M.pt.kind == "simple"
    w = 20.0 / M.pt.r
    assert float(M.pt.T_max(w)) * w == pytest.approx(60e3, rel=0.02)
    x = M.static_state(20.0)
    for T, sign in ((5000.0, 1), (100.0, -1)):
        u = [0.0, T, 0.0]
        z = M.solve_algebraic(x, u)
        h = np.asarray(M.h_path(x, u, z, 0.0)).ravel()
        assert np.sign(h[0]) == sign and h[1] < 0
        ch = M.channels(x, u, z)
        assert ch["T_drive"][0] <= ch["T_drive_max"][0] + 1.0          # saturated in the dynamics
    P, dEds = (float(v) for v in M.energy_rate(x, [0.0, 300.0, 0.0], M.solve_algebraic(x, [0.0, 300.0, 0.0]), 0.0))
    assert dEds == pytest.approx(P / 20.0, rel=0.02)


def test_derivatives_finite_with_powertrain(ic_veh):
    M = CornerChassisModel(ic_veh)
    X, U, Z = ca.SX.sym("x", M.nx), ca.SX.sym("u", M.nu), ca.SX.sym("z", M.nz)
    dxds, dtds, g = M.f_space(X, U, Z, 0.0)
    out = ca.vertcat(dxds, dtds, g, M.h_path(X, U, Z, 0.0), M.energy_rate(X, U, Z, 0.0)[0])
    J = ca.Function("J", [X, U, Z], [ca.jacobian(out, ca.vertcat(X, U, Z))])
    for v, om_scale, T in ((10.0, 1.0, 400.0), (0.3, 0.0, 0.0), (25.0, 1.0, -150.0), (38.5, 1.0, 300.0)):
        x = M.static_state(max(v, 0.5))
        x[27:31] *= om_scale
        assert np.all(np.isfinite(np.asarray(J(x, [0.0, T, 0.0], [0.0, 0.0]))))


def test_ic_fuel_at_closed_throttle_follows_the_logs(ic_veh, ic_pt):
    """The ECU keeps fueling at closed throttle and cuts above about 10 000 rpm (2026 logs). The optimizer's fuel model
    has the same flow in the gear it is in, away from the shifts."""
    e = ic_veh.engine
    rate = e.overrun_fuel(np.array([7500.0, 8500.0, 11500.0])) / e.fuel.rho * 1e6
    assert rate[0] == pytest.approx(1.56) and rate[1] > rate[0] and rate[2] < 0.5
    assert np.allclose(e.operating_point(np.array([8500.0]), -5.0)["m_fuel"], e.overrun_fuel(8500.0))
    want = e.overrun_fuel(ic_pt.store["rpm"])
    got = ic_pt.P_source(ic_pt.omega, np.full(ic_pt.omega.size, -50.0)) / ic_pt.store["lhv"]
    assert np.mean(np.abs(got - want)) < 0.05 * np.max(want)


def test_ic_overrun_fuel_cut_without_a_table():
    import fsae_pt as fp
    p = fp.load_pt_config(PT)
    p.engine.overrun_fuel_rpm, p.engine.overrun_fuel_rate = [], []
    veh = fp.PTVehicle(vd.load_config(CFG), p)
    assert veh.engine.overrun_fuel(8000.0) == 0.0 and veh.engine.overrun_fuel(3500.0) > 0.0
    pt = PowertrainSym.from_vehicle(veh)
    fast = pt.store["rpm"] > 6000                                    # near idle the engine still gets its idle flow
    fuel = pt.P_source(pt.omega, np.full(pt.omega.size, -50.0)) / pt.store["lhv"]
    assert np.all(np.abs(fuel[fast]) < 0.1 * veh.engine.idle_fuel())


def test_ic_fuel_changes_do_not_touch_the_torque(ic_veh):
    import fsae_pt as fp
    p = fp.load_pt_config(PT)
    p.engine.fuel_scale, p.engine.lambda_part = 0.8 * p.engine.fuel_scale, 1.0     # less fuel, whatever the stored scale is
    rpm = np.linspace(5000, 13000, 9)
    e = fp.PTVehicle(vd.load_config(CFG), p).engine
    assert np.allclose(e.torque_wot(rpm), ic_veh.engine.torque_wot(rpm))
    assert np.all(ic_veh.engine.operating_point(rpm, 25.0)["m_fuel"] > 1.15 * e.operating_point(rpm, 25.0)["m_fuel"])
