"""Corner-level CasADi chassis (step 2): kinematic maps, MF 6.1, tires, wheel spin, unsprung masses.

Each piece is checked against the numpy model it replaces; the whole car is checked against the
quasi-steady vehicle model (steady cornering) and against basic physics (equilibrium, ride
frequencies, braking pitch, lock-up)."""
from pathlib import Path

import numpy as np
import pytest

ca = pytest.importorskip("casadi")

import fsae_vd as vd
from fsae_vd.chassis_corner_sym import (CornerChassisModel, X_NAMES, I_OM, I_UX, I_UY, simulate)
from fsae_vd.mf61 import MF61, load_tir
from fsae_vd.mf61_sym import MF61Sym
from fsae_vd.units import G0

ROOT = Path(__file__).resolve().parents[1]
CFG = ROOT / "configs" / "ct17_baseline.yaml"
TIRS = [ROOT / "data" / "ttc" / "ct17_43075_LC0_rim8_mf61.tir"]      # fitted to the real TTC data (baseline, 8 in rim)


@pytest.fixture(scope="module")
def veh():
    cfg = vd.load_config(CFG)
    cfg.powertrain.max_power = 60e3
    return vd.Vehicle(cfg)


@pytest.fixture(scope="module")
def model(veh):
    return CornerChassisModel(veh)


@pytest.fixture(scope="module")
def model_cold(veh):
    """Tires at the start temperature, so grip and pressure equal a fresh tire_dynamic.CornerTire."""
    return CornerChassisModel(veh, tire_temp_C=veh.cfg.tire_dynamics.start_temp_C)


def _cornering(model, v=15.0, steer=0.05, t_end=5.0):
    ctrl = lambda t, x, ch: [min(t, 1.0) * steer, max(0.0, 300 * (v - x[2]) + 60), 0.0]
    return simulate(model, model.static_state(v), ctrl, t_end, dt=0.02)


# ------------------------------------------------------------------ pieces
@pytest.mark.parametrize("tir", TIRS, ids=lambda p: p.stem)
def test_mf61_sym_matches_numpy(tir):
    m = MF61(load_tir(tir))
    s = MF61Sym(m.c)
    rng = np.random.default_rng(0)
    for _ in range(200):
        k, a = rng.uniform(-0.3, 0.3), rng.uniform(-0.25, 0.25)
        fz, g = rng.uniform(200, 3000), rng.uniform(-0.05, 0.05)
        if abs(k) < 0.01 or abs(a) < 0.01:          # away from the smoothed sign switches
            continue
        for fn in ("fx", "fy"):
            ref = float(getattr(m, fn)(k, a, fz, g))
            assert float(getattr(s, fn)(k, a, fz, g)) == pytest.approx(ref, rel=1e-3, abs=0.5)


def test_kinematic_maps(model, veh):
    for km, axle in zip(model.km, (veh.Af, veh.Ar)):
        assert km.source == "hardpoints"
        assert max(km.err.values()) < 0.01                       # cubic fits within 1 % of each curve's range
        assert float(km.camber(0.0)) == pytest.approx(0.0, abs=1e-12)
        assert float(km.rc(0.0)) == pytest.approx(float(axle.rc(0.0)), abs=1e-3)
        assert float(km.camber(0.03)) == pytest.approx(float(axle.dcamber(0.03)), abs=0.02)
        assert km.mr0 == pytest.approx(axle.mr_d, rel=0.01)
        assert float(km.mr(0.04)) > float(km.mr(-0.04))          # CT17 linkage is rising-rate


def test_similarity_tire_matches_steady_forces(model, veh):
    from fsae_vd.tire_dynamic import SteadyForces
    ref = SteadyForces(veh)
    rng = np.random.default_rng(2)
    for _ in range(100):
        k, a = rng.uniform(-0.4, 0.4), rng.uniform(-0.3, 0.3)
        fz, gam = rng.uniform(200, 2500), rng.uniform(-3, 3)
        # skip the bands where the NLP smoothing of sign / abs of alpha, kappa and camber is active (by design
        # not exact; with eps -> 0 the MF path matches SteadyForces exactly)
        if abs(a) < max(0.01, 3 * model.sm.angle) or abs(k) < 3 * model.sm.ratio \
                or abs(np.radians(gam)) < 3 * model.sm.angle:
            continue
        fx_r, fy_r = ref.forces(k, a, fz, gam, None, 0.9)
        fx, fy, *_ = model.tire.forces(k, a, fz, gam, None, 0.9)
        assert float(fx) == pytest.approx(fx_r, rel=5e-3, abs=2.0)
        assert float(fy) == pytest.approx(fy_r, rel=5e-3, abs=2.0)


def test_wheel_and_carcass_match_corner_tire(model_cold, veh):
    """Slip-state and wheel-spin derivatives equal tire_dynamic.CornerTire.rates at the same corner
    velocity, load and camber (ideal ABS / traction control off)."""
    from fsae_vd.tire_dynamic import make_corners
    M = model_cold
    corners, _ = make_corners(veh)
    x = M.static_state(18.0)
    x[4], x[3] = 0.4, -0.2                                      # yaw rate, side slip
    x[I_UX:I_UX + 4] = [-0.004, -0.004, 0.006, 0.007]           # carcass deflections -> slips
    x[I_UY:I_UY + 4] = [0.010, 0.012, 0.008, 0.009]
    x[I_OM:I_OM + 4] *= [0.98, 0.985, 1.01, 1.02]
    u = [0.03, 150.0, 200.0]
    z = M.solve_algebraic(x, u)
    ch = M.channels(x, u, z)
    xd = np.asarray(M.f_time(x, u, z, 0.0)[0]).ravel()
    Tb = [200 * M.bias / 2] * 2 + [200 * (1 - M.bias) / 2] * 2
    sh = ch["Fz"][2] / (ch["Fz"][2] + ch["Fz"][3] + 1.0)
    Td = [0, 0, 150 * sh, 150 * (1 - sh)]
    for i, ct in enumerate(corners):
        assert ct.mu_T == pytest.approx(M.mu_T) and ct.p == pytest.approx(M.p[i])
        dux, duy, dw, o = ct.rates(x[I_UX + i], x[I_UY + i], x[I_OM + i], ch["vxw"][i], ch["vyw"][i],
                                   ch["Fz"][i], ch["lean"][i], Td[i], Tb[i], ideal_abs=False, ideal_tc=False)
        assert ch["Fx"][i] == pytest.approx(o[0], rel=0.01, abs=2.0)
        assert ch["Fy"][i] == pytest.approx(o[1], rel=0.01, abs=2.0)
        assert xd[I_UX + i] == pytest.approx(dux, rel=0.01, abs=0.01)
        assert xd[I_UY + i] == pytest.approx(duy, rel=0.01, abs=0.01)
        assert xd[I_OM + i] == pytest.approx(dw, rel=0.03, abs=1.0)


# ------------------------------------------------------------------ whole car
def test_static_equilibrium(model, veh):
    x = model.static_state(0.0)                 # standstill: no aero and no camber thrust (it needs rolling;
                                                # rolling, the static camber's opposed thrusts jack the car slightly)
    u = [0.0, 0.0, 0.0]
    z = model.solve_algebraic(x, u)
    xd = np.asarray(model.f_time(x, u, z, 0.0)[0]).ravel()
    for name in ("zd", "thetad", "phid") + tuple(n for n in X_NAMES if n.startswith("zud_")):
        assert abs(xd[X_NAMES.index(name)]) < 0.05, name             # accelerations of the position states
    ch = model.channels(x, u, z)
    assert ch["Fz"].sum() == pytest.approx(veh.m * G0, rel=1e-3)
    assert ch["Fz"][:2].sum() / ch["Fz"].sum() == pytest.approx(veh.ff, abs=1e-3)


def test_ride_frequencies(model, veh):
    """Undamped modes of the linearized model: heave near the configured ride frequency, wheel hop
    near sqrt((wheel rate + tire rate) / unsprung mass)."""
    x0 = model.static_state(10.0)
    u0 = [0.0, 0.0, 0.0]
    z0 = model.solve_algebraic(x0, u0)
    X, U, Z = ca.SX.sym("x", model.nx), ca.SX.sym("u", model.nu), ca.SX.sym("z", model.nz)
    xd, g = model.f_time(X, U, Z, 0.0)
    J = ca.Function("J", [X, U, Z], [ca.jacobian(xd, X), ca.jacobian(xd, Z), ca.jacobian(g, X), ca.jacobian(g, Z)])
    fx, fz, gx, gz = (np.array(a) for a in J(x0, u0, z0))
    A = fx - fz @ np.linalg.solve(gz, gx)
    pos = [X_NAMES.index(n) for n in ("z", "theta", "phi")] + list(range(11, 15))
    acc = [X_NAMES.index(n) for n in ("zd", "thetad", "phid")] + list(range(15, 19))
    f = np.sort(np.sqrt(np.abs(np.linalg.eigvals(-A[np.ix_(acc, pos)]))) / (2 * np.pi))
    ride = 0.5 * (veh.Rf.ride_frequency + veh.Rr.ride_frequency)
    assert f[0] == pytest.approx(ride, rel=0.10)
    hop = np.sqrt((veh.Rf.wheel_rate + veh.Rf.tire_rate) / veh.mu_f) / (2 * np.pi)
    assert np.all(np.abs(f[3:] / hop - 1) < 0.15)
    assert np.max(np.linalg.eigvals(A).real) < 1e-6                  # no unstable mode in a straight line


def test_steady_cornering_matches_quasi_static(model, veh):
    t, X, U, C = _cornering(model)
    ch, x = C[-1], X[-1]
    ay = ch["ay"][0]
    assert 0.5 * G0 < ay < 1.2 * G0
    st = veh.state(np.array(x[2]), np.array(0.0), np.array(ay))
    qss = st["Fz"]
    # left turn: right wheels (fr, rr) are the outside ones
    for got, key in zip(ch["Fz"], ("fi", "fo", "ri", "ro")):
        assert got == pytest.approx(float(qss[key]), rel=0.03)
    assert np.degrees(x[9]) == pytest.approx(float(st["roll_deg"]), rel=0.10)
    assert ch["travel"][1] > 0 > ch["travel"][0]                     # outside in bump, inside in droop


def test_braking_pitch_and_lockup(model):
    t, X, U, C = simulate(model, model.static_state(20.0), lambda t, x, c: [0, 0, min(t / 0.2, 1) * 600.0], 0.6,
                          dt=0.01)
    ch = C[-1]
    assert ch["ax"][0] < -0.8 * G0
    assert np.degrees(X[-1, X_NAMES.index("theta")]) > 0.2           # nose down
    assert ch["Fz"][0] > model.Fz0[0] * 1.2 and ch["Fz"][2] < model.Fz0[2] * 0.8
    assert np.all(ch["slip_ratio"] < 0) and np.all(ch["slip_ratio"] > -0.1)   # braking, not locked
    t, X, U, C = simulate(model, model.static_state(20.0), lambda t, x, c: [0, 0, min(t / 0.1, 1) * 2500.0], 0.6,
                          dt=0.01)
    assert np.all(C[-1]["slip_ratio"] < -0.9)                        # too much torque: wheels lock


def test_mf61_tire_vehicle():
    cfg = vd.load_config(CFG)
    cfg.tires.model, cfg.tires.tir_file = "mf61", str(TIRS[0])
    M = CornerChassisModel(vd.Vehicle(cfg))
    assert type(M.tire).__name__ == "_MFTire"
    t, X, U, C = _cornering(M, t_end=3.0)
    assert C[-1]["ay"][0] > 0.5 * G0
    assert C[-1]["Fz"][1] > C[-1]["Fz"][0]


def test_derivatives_finite_at_switch_points(model):
    X, U, Z, K = ca.SX.sym("x", model.nx), ca.SX.sym("u", model.nu), ca.SX.sym("z", model.nz), ca.SX.sym("k")
    dxds, dtds, g = model.f_space(X, U, Z, K)
    J = ca.Function("J", [X, U, Z, K], [ca.jacobian(ca.vertcat(dxds, dtds, g), ca.vertcat(X, U, Z))])
    x0 = model.static_state(10.0)
    cases = [(x0, [0, 0, 0], [0, 0], 0.0)]
    x1 = x0.copy(); x1[I_OM:I_OM + 4] = 0.0                                   # stopped (locked) wheels
    cases.append((x1, [0, 0, 1500], [-10, 0], 0.0))
    x2 = x0.copy(); x2[11] = -0.05; x2[9] = 0.1                               # a lifted wheel, large roll
    cases.append((x2, [0.2, 400, 400], [0, 15], 0.05))
    x3 = x0.copy(); x3[2] = 0.2; x3[I_OM:I_OM + 4] = 1.0                      # crawling
    cases.append((x3, [0, 0, 0], [0, 0], 0.0))
    for c in cases:
        assert np.all(np.isfinite(np.asarray(J(*c))))
