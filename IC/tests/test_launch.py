"""The launch simulator (fsae_pt.dynamics.DrivelineModel): the standing start as the drivers do it against the logged
launches, the controlled launch, the car's own tire in it, and the team's EV launch simulation as an independent check."""
from pathlib import Path

import numpy as np
import pytest

import fsae_pt as fp
import fsae_vd as vd
from fsae_pt import vdkernel as VK
from fsae_pt.dynamics import DrivelineModel

ROOT = Path(__file__).resolve().parents[1]


def make(**pt):
    cfg = vd.load_config(ROOT / "configs" / "ct17_baseline.yaml")
    ptc = fp.load_pt_config(ROOT / "configs" / "ct17_powertrain.yaml")
    for k, v in pt.items():
        ptc.set(k.replace("__", "."), v)
    return fp.PTVehicle(cfg, ptc)


@pytest.fixture(scope="module")
def dm():
    return DrivelineModel(make())


@pytest.fixture(scope="module")
def driven(dm):
    return dm.launch_times(traction_control=False)


@pytest.fixture(scope="module")
def controlled(dm):
    return dm.launch_times(traction_control=True)


def at(r, key, t):
    return float(np.interp(t, r.t, r.ch[key]))


# ------------------------------------------------------------------ as driven
def test_launch_as_driven_matches_the_logged_launches(driven):
    """2026 acceleration logs, four launches: 0-20 m in 2.51-2.73 s and 75 m in 4.90-5.20 s (accelerometer and GPS)."""
    times, r = driven
    assert 2.35 < times[20.0] < 2.75
    assert 4.75 < times[75.0] < 5.20
    assert 26.0 < float(np.interp(75.0, r.ch["s"], r.ch["v"])) < 28.0      # logged 26.8-27.4 m/s at the line


def test_launch_as_driven_spins_the_tires_on_the_limiter(dm, driven):
    _, r = driven
    lr = dm.pt.engine.launch_rpm
    assert at(r, "slip_L", 0.3) > 1.0                                       # wheels far ahead of the car
    for t in (0.5, 1.0, 1.5):
        assert abs(at(r, "rpm", t) - lr) < 150.0                            # logged: 12 150-12 300 rpm held
    assert at(r, "ax", 0.5) < at(r, "ax", 1.5)                              # grip comes back as the sliding speed falls
    i = int(np.argmax(r.ch["gear"] > 1))                                    # 2nd: logged at 15-16 m/s, 2.1-2.3 s
    assert 14.0 < r.ch["v"][i] < 16.6 and 1.9 < r.t[i] < 2.7


def test_controlled_launch_holds_the_slip_and_is_faster(dm, driven, controlled):
    td, _ = driven
    tc, r = controlled
    assert tc[20.0] < td[20.0] - 0.1 and tc[75.0] < td[75.0] - 0.1
    k, first = r.ch["slip_L"], r.ch["gear"] == 1
    assert k[(r.t > 0.3) & first].max() < 2.0 * dm.peak_slip() and k[r.t > 0.3].min() > -0.025
    over = (r.t > 0.3) & (k > 2.0 * dm.peak_slip())                         # the jolt of a shift: a few ms (Simscape: 0.17)
    assert over.sum() * (r.t[1] - r.t[0]) < 0.02 and k[r.t > 0.3].max() < 0.22


def test_sliding_friction_slows_the_launch():
    """Without the fall of friction with sliding speed the same launch is quicker than any logged one."""
    t, _ = DrivelineModel(make(launch__sliding_speed_decay=None)).launch_times(distances=(20.0,))
    assert t[20.0] < 2.35


def test_clutch_sticks_and_slips(dm, controlled):
    """Stuck: no slip at all. Slipping: its whole capacity. The swing of the halfshafts after a shift is not damped away
    (finer steps 537, the MATLAB / Simscape driveline 547 N m; a smoothed clutch gave 436)."""
    _, r = controlled
    cap, dw = dm.T_cap, r.ch["clutch_slip_rpm"]
    late = r.t > 1.85                                                       # the launch over: locked, but for the shifts
    assert np.mean(np.abs(dw[late]) < 1e-6) > 0.97
    assert np.abs(r.ch["clutch_T"]).max() <= cap * (1 + 1e-9)
    w_a = 60.0                                                              # slipping either way: all of the capacity
    for way in (1, -1):
        x = np.array([(w_a * dm.dt.fd * dm.dt.gears[1] + way * 5.0) * dm.ip, w_a, 0, 0, w_a, w_a, w_a * dm.r, 0, 0, 0])
        assert dm.clutch_torque(x, 2, 1.0, False, cap, None, False) == pytest.approx(way * cap)
    assert 520.0 < r.ch["T_hs_L"].max() < 570.0


@pytest.mark.parametrize("twist", [0.05, -0.05])
def test_losses_never_add_power_with_the_clutch_stuck(dm, twist):
    """In an ignition cut the engine only drags, but a crank that is being slowed down still drives the axle: the losses
    follow the torque in the gears. Power into the rotating parts = engine + halfshafts - losses, losses >= 0."""
    N, wa = dm.ip * dm.dt.gears[1] * dm.dt.fd, 60.0
    x = np.array([wa * N, wa, twist, twist, wa, wa, wa * dm.r, 0, 0, 0])
    d = dm.rhs(0.0, x, 2, 1.0, True, dm.T_cap, None, True)
    Te = float(dm.engine_torque(x[0], 1.0, True))
    lost = Te * x[0] - sum(dm.wheel_torques(x)) * wa - (dm.J_e * x[0] * d[0] + dm.J_a * wa * d[1])
    through = abs(dm.clutch_hold_torque(x, 2, 1.0, True)) * x[0] / dm.ip
    assert 0.0 < lost <= (1 / dm.eta - 1) * through * (1 + 1e-6)


# ------------------------------------------------------------------ tire and loads
def test_the_cars_own_tire_is_used(dm):
    veh = dm.veh
    assert dm.full_tire
    fz = dm.W_r / 2
    for k in (0.03, 0.08, 0.15):                                            # inside the tire data: the MF 6.1 curve itself
        assert dm.mu_tire(k, fz) == pytest.approx(float(veh.tire.m.fx0(k, fz, 0.0, veh.p_r)) / fz, rel=0.01)
    kd = dm.la.slip_data_max                                                # past it: held, not the curve's tail
    assert dm.mu_tire(5.0, fz) == pytest.approx(dm.mu_tire(kd, fz), rel=1e-6)
    assert dm.mu_tire(5.0, fz) > float(veh.tire.m.fx0(5.0, fz, 0.0, veh.p_r)) / fz
    assert dm.slide_factor(1.0) == 1.0 and dm.slide_factor(15.0) < 0.8
    assert 0.04 <= dm.sigma <= 0.5


def test_load_transfer_arrives_in_two_parts(dm):
    """The whole transfer m a h / L in the end; the anti-squat share at once, the rest lagging."""
    r = dm.torque_response(lambda t: 30.0, t_end=1.5)
    a, v = r.ch["ax"][-1], r.ch["v"][-1]
    veh = dm.veh
    full = dm.W_r + float(veh.aero(v)[1]) + veh.m * a * veh.h / veh.L
    assert 2 * r.ch["Fz_L"][-1] == pytest.approx(full, rel=0.01)
    assert 0.3 < dm.f_instant < 0.6                                         # CT-17 rear anti-squat, from the hardpoints
    i = int(np.searchsorted(r.t, 0.03))                                     # early: less than the full transfer
    assert 2 * r.ch["Fz_L"][i] < dm.W_r + veh.m * r.ch["ax"][i] * veh.h / veh.L - 20.0


# ------------------------------------------------------------------ the EV launch simulation's vehicle model
@pytest.fixture(scope="module")
def vdk():
    try:
        exe = VK.build()
    except RuntimeError as e:
        pytest.skip(f"vdkernel does not compile here: {e}")
    if exe is None:
        pytest.skip("no vdkernel checkout beside this repository (or no C++ compiler)")
    return exe


def test_vdkernel_agrees_while_the_tires_grip(vdk):
    dm = DrivelineModel(make(launch__sliding_speed_decay=None))              # its tire has no fall with sliding speed
    for T in (20.0, 35.0):
        _, vk, d = VK.compare(dm, T, t_end=2.0)
        v, vv = d["speed_end"]
        s, sv = d["distance_end"]
        assert vv == pytest.approx(v, rel=0.01) and sv == pytest.approx(s, rel=0.015)
        assert d["speed_rms"] < 0.12
        assert vk["kappa"].iloc[-1] < 0.08


def test_vdkernel_tire_is_a_fit_of_ours(vdk):
    """Its slip curve has three shape numbers and a linear load sensitivity: close to the MF 6.1 curve, not it."""
    dm = DrivelineModel(make())
    tp = VK.tire_parameters(dm)
    assert tp["fit_rms"] < 0.04
    assert tp["tire_mu_peak"] == pytest.approx(dm.mu_x, rel=0.02)
    assert 0.0 < tp["tire_load_sens"] < 0.3
    _, _, d = VK.compare(DrivelineModel(make(launch__sliding_speed_decay=None)), 60.0, t_end=2.0)     # tires spinning
    v, vv = d["speed_end"]
    assert vv == pytest.approx(v, rel=0.08)


# ------------------------------------------------------------------ the standing start ahead of the multibody lap
def test_acceleration_event_with_a_standing_start():
    """MBSettings.launch: the launch simulator to the hand-over (2nd gear, tires gripping), the lap from there."""
    from fsae_vd import mb_study as MB
    veh = make()
    S = MB.Study(veh.cfg, veh.ptc, None, root=ROOT)
    st = MB.MBSettings(model="axle", ds=1.0, replay=False, compare_logs=False)
    roll = S.run("acceleration", st)
    assert roll.launch is None and roll.time == roll.ocp.time
    r = S.run("acceleration", MB.MBSettings(model="axle", ds=1.0, replay=False, compare_logs=False, launch="driven"))
    L = r.launch
    assert L["mode"] == "driven" and 1.9 < L["time"] < 3.0 and 12.0 < L["s"] < 30.0 and 14.0 < L["v"] < 18.0
    assert r.track.length == pytest.approx(75.0 - L["s"], abs=0.5)
    assert r.time == pytest.approx(L["time"] + r.ocp.time)
    assert r.ocp.success
    assert 4.7 < r.time < 5.2                                               # logged 4.90-5.20 s
    assert r.time > roll.time + 0.3                                         # the rolling, gripping start is the car's potential
    assert float(r.ocp.x_mesh[2, 0]) == pytest.approx(L["v"], rel=1e-6)                             # the lap starts at the hand-over speed
