"""Full-car multibody model in the optimizer (roadmap F09, ``fsae_mbd.car_sym.MBChassisModel``).

Checked against the numpy time-domain car (``fsae_mbd.MultibodyCar``, the reference: the same mechanics,
so the same accelerations from the same state), against the previous step (the 31-state corner model),
and in the optimizer (steady-state trim, minimum-time skidpad)."""
from pathlib import Path

import numpy as np
import pytest

ca = pytest.importorskip("casadi")

import fsae_vd as vd
import fsae_mbd as mbd
from fsae_mbd.car import I_T, I_U, I_UX, NX
from fsae_mbd.car_sym import MBChassisModel, X_NAMES
from fsae_mbd.spatial import cross, euler_to_quat, quat_to_matrix

CFG = Path(__file__).resolve().parents[1] / "configs" / "ct17_baseline.yaml"
G0 = 9.80665


@pytest.fixture(scope="module")
def veh():
    cfg = vd.load_config(CFG)
    cfg.powertrain.max_power = 60e3
    return vd.Vehicle(cfg)


@pytest.fixture(scope="module")
def pair(veh):
    """The numpy car and the CasADi model on the same corner model, tire friction off (the numpy car's
    tire is the non-smooth numpy one, the CasADi model's the smooth symbolic one)."""
    car = mbd.MultibodyCar(veh, friction=0.0)
    return car, MBChassisModel(veh, corner_model=car.cm, friction=0.0)


def _state(rng):
    v = dict(z=rng.normal(0, 0.004), phi=rng.normal(0, 0.015), theta=rng.normal(0, 0.01), u=15 + rng.normal(0, 2),
             v=rng.normal(0, 0.5), zd=rng.normal(0, 0.05), phid=rng.normal(0, 0.3), thetad=rng.normal(0, 0.3),
             r=rng.normal(0, 0.5))
    tr, trd = rng.normal(0, 0.004, 4), rng.normal(0, 0.1, 4)
    om = (v["u"] / 0.2) * (1 + rng.normal(0, 0.03, 4))
    ux, uy = rng.normal(0, 0.005, 4), rng.normal(0, 0.005, 4)
    return v, tr, trd, om, ux, uy


def test_static_equilibrium(pair, veh):
    _, m = pair
    x = m.static_state(0.0)
    z = m.solve_algebraic(x, [0.0, 0.0, 0.0])
    assert np.max(np.abs(z[:10])) < 0.05                          # body and travel at rest
    fz = m.channels(x, [0.0, 0.0, 0.0], z)["Fz"]
    assert fz.sum() == pytest.approx(veh.m * G0, rel=1e-3)
    assert (fz[0] + fz[1]) / fz.sum() == pytest.approx(veh.b / veh.L, rel=1e-3)


def test_same_accelerations_as_numpy_car(pair):
    """From random states with every wheel on the ground: CG and angular accelerations, travel and wheel
    spin accelerations match the Kane assembly of MultibodyCar."""
    car, m = pair
    rng = np.random.default_rng(7)
    xn = list(X_NAMES)
    done = 0
    for _ in range(12):
        v, tr, trd, om, ux, uy = _state(rng)
        uin = np.array([rng.normal(0, 0.05), 150.0, 50.0])
        xs = np.zeros(m.nx)
        for k, val in v.items():
            xs[xn.index(k)] = val
        for i, c in enumerate(mbd.CORNERS):
            for nm, arr in (("tr", tr), ("trd", trd), ("omega", om), ("ux", ux), ("uy", uy)):
                xs[xn.index(f"{nm}_{c}")] = arr[i]
        zs = m.solve_algebraic(xs, uin)
        if m.channels(xs, uin, zs)["Fz"].min() < 200:              # near lift-off the smoothing differs
            continue
        q = euler_to_quat(v["phi"], v["theta"], 0.0)
        R = quat_to_matrix(q)
        Vh = np.array([v["u"], v["v"], -v["zd"]])
        th, pd, td_, rr = v["theta"], v["phid"], v["thetad"], v["r"]
        Wh = np.array([pd * np.cos(th), td_, rr - pd * np.sin(th)])
        xc = np.zeros(NX)
        xc[0:3] = [0, 0, car.hs - v["z"]]
        xc[3:7] = q
        xc[I_T:I_T + 4] = tr
        xc[I_U:I_U + 3], xc[I_U + 3:I_U + 6] = R.T @ Vh, R.T @ Wh
        xc[I_U + 6:I_U + 10], xc[I_U + 10:I_U + 14] = trd, om
        xc[I_UX:I_UX + 4], xc[I_UX + 4:I_UX + 8] = ux, uy
        xdc = car.rates(xc, uin)
        a_ref = R @ (xdc[I_U:I_U + 3] + cross(xc[I_U + 3:I_U + 6], xc[I_U:I_U + 3]))
        al_ref = R @ xdc[I_U + 3:I_U + 6]
        a = np.array([zs[0] - v["v"] * rr, zs[1] + v["u"] * rr, -zs[2]])
        dW = np.array([zs[3] * np.cos(th) - pd * np.sin(th) * td_, zs[4],
                       zs[5] - zs[3] * np.sin(th) - pd * np.cos(th) * td_])
        al = dW + np.cross([0, 0, rr], Wh)
        assert np.allclose(a, a_ref, atol=0.02 + 0.005 * np.abs(a_ref).max())
        assert np.allclose(al, al_ref, atol=0.02 + 0.005 * np.abs(al_ref).max())
        trdd_ref = xdc[I_U + 6:I_U + 10]
        assert np.allclose(zs[6:10], trdd_ref, atol=0.5 + 0.005 * np.abs(trdd_ref).max())
        om_ref = xdc[I_U + 10:I_U + 14]
        assert np.allclose(zs[10:14], om_ref, atol=0.05 + 0.005 * np.abs(om_ref).max())
        done += 1
    assert done >= 4


def test_steady_state_trim_matches_corner_model(veh):
    """14 m/s on R 20 m: the trimmed full-car model holds the same steady turn as the corner model, with a
    little more lateral load transfer (the wheels' gyroscopic moment, which the corner model lacks)."""
    from fsae_vd.chassis_corner_sym import CornerChassisModel
    from fsae_vd.ocp import SteadyState
    vc = vd.for_model(veh, "corner")
    cm = CornerChassisModel(vc, saturate_drive=False)
    m = MBChassisModel(vc, corner_model=cm, saturate_drive=False)
    out_m = SteadyState(m).trim(14.0, 1 / 20.0, 0.0, True)
    out_c = SteadyState(cm).trim(14.0, 1 / 20.0, 0.0, True)
    assert out_m is not None and out_c is not None and out_m[4] == 1.0
    x, u, z, _, _ = out_m
    xd, g = (np.asarray(a).ravel() for a in m.f_time(x, u, z, 1 / 20.0))
    assert np.max(np.abs(g)) < 1e-6
    assert np.max(np.abs(xd[list(X_NAMES).index("u"):])) < 1e-4          # every speed and slip state steady
    chm, chc = m.channels(x, u, z, 1 / 20.0), cm.channels(*out_c[:3], 1 / 20.0)
    assert chm["ay"][0] == pytest.approx(chc["ay"][0], rel=0.01)
    lt = lambda fz: (fz[1] + fz[3]) - (fz[0] + fz[2])                       # right minus left
    assert lt(chm["Fz"]) == pytest.approx(lt(chc["Fz"]), rel=0.10)
    assert lt(chm["Fz"]) > lt(chc["Fz"])
    assert u[0] == pytest.approx(out_c[1][0], rel=0.15)                    # similar steer


@pytest.mark.slow
def test_skidpad_full_multibody(veh):
    """Minimum-time skidpad with the full multibody model: dynamically consistent, within 1 % of the corner
    model (same tires and grip scaling), rolling right in a left turn (about 1 minute)."""
    from fsae_vd.ocp import OCPOptions, min_time_lap
    from fsae_vd.track import circle
    tr = circle(veh.cfg.events.skidpad_radius, 0.25)
    qss = vd.solve(tr, veh, veh.ggv(n_v=20, n_ay=10), flying=True)
    o = OCPOptions(ds=1.0, half_width=0.75)
    rm, _ = min_time_lap(veh, tr, "mbd", o, qss=qss)
    rc, _ = min_time_lap(veh, tr, "corner", o, qss=qss)
    assert rm.success and rc.success
    assert rm.time == pytest.approx(rc.time, rel=0.01)
    assert np.degrees(rm.df["phi"]).mean() > 0.5
    assert (rm.df["Fz_fr"] > rm.df["Fz_fl"]).all()
