"""The rear axle's parts: the launch model with calculated wheel inertias, losses on engine braking, driveline spin
inertia from the powertrain config's own parts, and a differential that locks instead of creeping."""
import contextlib
import io
import math
import sys
from pathlib import Path

import numpy as np
import pytest

import fsae_pt as fp
import fsae_vd as vd
from fsae_pt.dynamics import DrivelineModel
from fsae_vd import wheel

ROOT = Path(__file__).resolve().parents[1]


def make(**pt):
    cfg = vd.load_config(ROOT / "configs" / "ct17_baseline.yaml")
    ptc = fp.load_pt_config(ROOT / "configs" / "ct17_powertrain.yaml")
    for k, v in pt.items():
        ptc.set(k.replace("__", "."), v)
    return fp.PTVehicle(cfg, ptc)


@pytest.fixture(scope="module")
def veh():
    return make()


# ------------------------------------------------------------------ launch model
def test_launch_runs_with_calculated_inertias(veh):
    assert veh.ptc.wheels.rear_corner_inertia is None                    # the CT-17 config: calculated
    m = DrivelineModel(veh)
    assert m.J_w == pytest.approx(veh.dt.corner_inertia[1] + veh.ptc.halfshaft.inertia / 2)
    r = m.launch_and_shifts(t_end=1.0)
    assert r.ch["v"][-1] > 8.0


def test_given_inertia_still_wins():
    m = DrivelineModel(make(wheels__rear_corner_inertia=0.31))
    assert m.J_w == pytest.approx(0.31 + m.pt.halfshaft.inertia / 2)


@pytest.mark.parametrize("sign", [1, -1])
def test_losses_take_from_drive_and_add_to_engine_braking(veh, sign):
    """Axle torque from the clutch torque: less than the ideal ratio on power, more than it on overrun."""
    m = DrivelineModel(veh)
    ig, cap = m.dt.gears[1], 50.0
    wa = 60.0
    we = (wa * m.dt.fd * ig + sign * 100.0) * m.ip                       # clutch slipping hard: T_clutch = +- cap
    d = m.rhs(0.0, np.array([we, wa, 0, 0, wa, wa, wa * m.r, 0, 0, 0]), 2, 1.0, False, cap)
    ratio = d[1] * m.J_a / (sign * cap * ig * m.dt.fd)
    assert ratio == pytest.approx(m.eta if sign > 0 else 1 / m.eta, rel=1e-6)


# ------------------------------------------------------------------ driveline inertia
def test_driveline_share_is_the_sum_of_the_parts(veh):
    p = veh.ptc
    share = wheel.driveline_share(veh.cfg, veh)
    assert 2 * share == pytest.approx(p.differential.inertia + p.final_drive.sprocket_inertia + 2 * p.halfshaft.inertia)
    # the lap's rear axle and the powertrain's own equivalent mass now count the same parts
    cf, cr = veh.dt.corner_inertia
    f, r = wheel.spin_inertias(veh.cfg, veh)
    assert 2 * f + 2 * r == pytest.approx(veh.dt.rotating_inertia_at_wheel(1)["wheels_axle"])
    assert r == pytest.approx(cr + share)


def test_a_given_driveline_inertia_wins(veh):
    cfg = veh.cfg.copy()
    cfg.tire_dynamics.driveline_inertia_rear = 0.07
    assert wheel.driveline_share(cfg, veh) == 0.07


def test_ev_driveline_is_not_counted_twice():
    sys.path.insert(0, str(ROOT.parent / "EV"))
    ev = pytest.importorskip("fsae_ev")
    cfg, evc, bcfg, _ = ev.load_car()
    v = ev.EVVehicle(cfg, evc, bcfg)
    assert wheel.driveline_share(v.cfg, v) == 0.0                        # it is in the motor side's I_dl
    assert v.ep.I_dl > evc.drivetrain.inertia


# ------------------------------------------------------------------ differential
def test_differential_locks_with_little_creep():
    """Up to half its lock torque the pack holds the wheels within 0.3 rad/s of each other, and never passes the limit."""
    from fsae_vd.chassis_corner_sym import drexler_torques
    diff, T = (43.0, 0.3, 0.5), 200.0
    lim = 43.0 + 0.3 * math.sqrt(T * T + 1)
    _, _, a, b = drexler_torques(diff, T, 60.0, 60.3, math.sqrt, math.tanh)
    assert a - b > 0.5 * lim and a + b == pytest.approx(T)               # the slower (left) wheel gets more
    _, _, a, b = drexler_torques(diff, T, 60.0, 65.0, math.sqrt, math.tanh)
    assert a - b == pytest.approx(lim, rel=1e-6)


def test_turn_in_matches_a_locked_pack(veh, monkeypatch):
    ca = pytest.importorskip("casadi")                                   # noqa: F841
    from fsae_vd import chassis_corner_sym as C
    v = vd.for_model(veh, "corner")

    def yaw(k):
        monkeypatch.setattr(C.drexler_torques, "__defaults__", (k,))
        m = C.CornerChassisModel(v)
        steer = lambda t, x, ch: (math.radians(3.5) * min(max((t - 0.3) / 0.2, 0.0), 1.0), 120.0, 0.0)
        t, X, _, _ = C.simulate(m, m.static_state(12.0), steer, 1.5)
        return X[:, m.x_names.index("r")]
    locked, used = yaw(6000.0), yaw(C.K_LOCK)
    assert np.max(np.abs(used - locked)) < 0.035 * locked.max()
    assert used[-1] == pytest.approx(locked[-1], rel=2e-3)


def test_multibody_simulator_is_stable_with_the_lock(veh):
    """Rear wheels started 1 rad/s apart: the pack pulls them together without ringing at the 1 ms step."""
    from fsae_mbd.car import MultibodyCar
    I_OM = 21                                                            # fl, fr, rl, rr wheel speeds
    car = MultibodyCar(vd.for_model(veh, "mbd"))
    x = car.static_state(12.0)
    x[I_OM + 2] += 0.5
    x[I_OM + 3] -= 0.5
    _, X, _, _ = car.simulate(x, lambda t, y, ch: (0.0, 50.0, 0.0), 0.1, every=1)
    d = X[:, I_OM + 3] - X[:, I_OM + 2]
    assert np.max(np.abs(d[20:])) < 0.05
    assert np.std(np.diff(d[-30:])) < 1e-3


def test_launch_model_scales_every_loss(veh):
    k = veh.ptc.gearbox.loss_scale                                       # the stored scale (the hub-dyno fit)
    a, b, c = (DrivelineModel(make(gearbox__loss_scale=x)).eta for x in (0.0, k, 1.5 * k))
    assert a == pytest.approx(1.0) and b == pytest.approx(DrivelineModel(veh).eta) and c < b < 1.0
