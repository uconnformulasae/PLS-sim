"""Road grade, banking and surface grip in the chassis models, the optimizer and the replay."""
from pathlib import Path

import numpy as np
import pytest

ca = pytest.importorskip("casadi")

import fsae_vd as vd
from fsae_vd.chassis_corner_sym import CornerChassisModel
from fsae_vd.chassis_sym import ChassisModel, ROAD_FLAT
from fsae_vd.ocp import LapOCP, OCPOptions, drive_limit_for, road_at
from fsae_vd.powertrain_sym import PowertrainSym
from fsae_vd.track import circle, straight
from fsae_vd.units import G0
from fsae_vd.validate_mb import replay

CFG = Path(__file__).resolve().parents[1] / "configs" / "ct17_baseline.yaml"


@pytest.fixture(scope="module")
def veh():
    cfg = vd.load_config(CFG)
    cfg.powertrain.max_power = 60e3
    return vd.Vehicle(cfg)


@pytest.fixture(scope="module")
def axle(veh):
    return drive_limit_for(ChassisModel(veh), PowertrainSym.from_vehicle(veh))


@pytest.fixture(scope="module")
def corner(veh):
    return CornerChassisModel(veh, saturate_drive=False)


def _x0(m, u0=15.0):
    return m.static_state(u0) if hasattr(m, "static_state") else np.r_[0.0, 0.0, u0, np.zeros(m.nx - 3)]


def _xdot(m, x, road, u=(0.0, 0.0, 0.0), kappa=0.0):
    z = m.solve_algebraic(x, u, kappa, road=road)
    xd, g = m.f_time_road(x, u, z, kappa, ca.DM(road))
    assert float(ca.norm_inf(g)) < 1e-6
    return np.asarray(xd).ravel(), z


@pytest.mark.parametrize("which", ["axle", "corner"])
def test_gravity_on_a_slope(which, request):
    m = request.getfixturevalue(which)
    xn = list(m.x_names)
    iu, iv, izd = xn.index("u"), xn.index("v"), xn.index("zd")
    x = _x0(m)
    flat, z0 = _xdot(m, x, ROAD_FLAT)
    old = np.asarray(m.f_time(x, [0, 0, 0], z0, 0.0)[0]).ravel()
    assert np.allclose(flat, old, atol=1e-12)                         # flat road: the 4-argument functions
    up, z1 = _xdot(m, x, (0.06, 0.0, 1.0))
    assert up[iu] - flat[iu] == pytest.approx(-G0 * 0.06 / np.hypot(1, 0.06), abs=0.02)
    assert up[iv] == pytest.approx(0.0, abs=1e-6)
    bank, z2 = _xdot(m, x, (0.0, 0.08, 1.0))                          # left edge lower: pulled to the left
    assert bank[iv] - flat[iv] == pytest.approx(G0 * np.sin(0.08), abs=0.02)
    # the load-transfer variables hold the specific force: coasting, gravity does not change them
    zn = list(m.z_names)
    for z in (z1, z2):
        assert z[zn.index("ax")] == pytest.approx(z0[zn.index("ax")], abs=0.02)
        assert z[zn.index("ay")] == pytest.approx(0.0, abs=0.02)
    steep, _ = _xdot(m, x, (0.0, 0.5, 1.0))                           # less weight on the springs: the body rises
    assert steep[izd] - flat[izd] == pytest.approx(G0 * (np.cos(0.5) - 1.0), abs=0.05)      # z is + down


@pytest.mark.parametrize("which", ["axle", "corner"])
def test_heading_error_rotates_gravity(which, request):
    m = request.getfixturevalue(which)
    xn = list(m.x_names)
    x = _x0(m)
    x[xn.index("xi")] = 0.3
    flat, _ = _xdot(m, x, ROAD_FLAT)
    up, _ = _xdot(m, x, (0.05, 0.0, 1.0))
    gt = -G0 * 0.05 / np.hypot(1, 0.05)
    assert up[xn.index("u")] - flat[xn.index("u")] == pytest.approx(gt * np.cos(0.3), abs=0.02)
    assert up[xn.index("v")] - flat[xn.index("v")] == pytest.approx(-gt * np.sin(0.3), abs=0.02)


def test_grip_scales_the_tires(corner):
    i = list(corner.x_names).index("uy_fl")

    def peak(road):                                   # largest lateral force over a sweep of slip angle
        best = np.zeros(4)
        for uy in np.linspace(0.002, 0.06, 30):
            x = _x0(corner)
            x[i:i + 4] = -uy
            best = np.maximum(best, np.abs(corner.channels(x, [0, 0, 0], road=road)["Fy"]))
        return best

    assert np.allclose(peak((0.0, 0.0, 0.8)), 0.8 * peak(ROAD_FLAT), rtol=0.02)


def test_road_at_defaults():
    tr = circle(9.125)
    assert np.allclose(road_at(tr, tr.s[:5]), np.array(ROAD_FLAT)[:, None])
    r = road_at(tr.with_surface(z=0.03 * tr.s, bank=0.02, grip=0.9), [1.0, 5.0])
    assert np.allclose(r, [[0.03, 0.03], [0.02, 0.02], [0.9, 0.9]])


# ------------------------------------------------------------------ optimizer
@pytest.fixture(scope="module")
def skidpad(veh, axle):
    tr = circle(veh.cfg.events.skidpad_radius, 0.25)
    qss = vd.solve(tr, veh, veh.ggv(n_v=20, n_ay=10), flying=True)
    o = OCPOptions(ds=1.0, half_width=0.75)
    return tr, qss, o, LapOCP(axle, tr, o).solve(qss)


def test_ocp_surface_grip(axle, skidpad):
    tr, qss, o, flat = skidpad
    ocp = LapOCP(axle, tr.with_surface(grip=0.8), o)
    assert ocp.use_road and any("road from the track" in n for n in ocp.notes)
    low = ocp.solve(qss)
    assert flat.success and low.success
    assert low.time / flat.time == pytest.approx(0.8 ** -0.5, rel=0.03)        # v ~ sqrt(mu g R)
    assert "grip" in low.df and "grip" not in flat.df


def test_ocp_banking_and_replay(axle, skidpad):
    tr, qss, o, flat = skidpad
    banked = tr.with_surface(bank=np.radians(5.0))                              # left turn, left edge lower: helps
    res = LapOCP(axle, banked, o).solve(qss)
    assert res.success and res.time < 0.99 * flat.time
    against = LapOCP(axle, tr.with_surface(bank=-np.radians(5.0)), o).solve(qss)
    assert against.success and against.time > 1.01 * flat.time
    rp = replay(axle, banked, res)                                              # the replay drives the same road
    assert rp.completed and rp.time == pytest.approx(res.time, rel=0.02)


def test_ocp_uphill_straight(axle, veh):
    tr = straight(100.0)
    qss = vd.solve(tr, veh, veh.ggv(n_v=20, n_ay=10), v0=10.0)
    o = OCPOptions(ds=2.0, v0=10.0, half_width=1.0)
    flat = LapOCP(axle, tr, o).solve(qss)
    up = LapOCP(axle, tr.with_surface(z=0.08 * tr.s), o).solve(qss)
    down = LapOCP(axle, tr.with_surface(z=-0.08 * tr.s), o).solve(qss)
    assert flat.success and up.success and down.success
    assert down.time < flat.time < up.time
    assert up.df["u"].iloc[-1] < flat.df["u"].iloc[-1] < down.df["u"].iloc[-1]
