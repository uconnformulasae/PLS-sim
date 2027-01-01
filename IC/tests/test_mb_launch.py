"""The standing start on the multibody chassis itself (fsae_vd.mb_launch): engine and clutch on the chassis model's
diff carrier, its own rear tires spinning. On the corner model (the full multibody car takes the same code path)."""
from pathlib import Path

import numpy as np
import pytest

import fsae_pt as fp
import fsae_vd as vd
from fsae_pt.dynamics import DrivelineModel
from fsae_vd import mb_launch as ML
from fsae_vd.vehicle import for_model

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def car():
    cfg = vd.load_config(ROOT / "configs" / "ct17_baseline.yaml")
    ptc = fp.load_pt_config(ROOT / "configs" / "ct17_powertrain.yaml")
    veh = fp.PTVehicle(cfg, ptc)
    dm = DrivelineModel(veh)
    return veh, dm, ML.MBLaunch(ML.chassis(for_model(veh, "corner"), "corner"), dm, "corner")


@pytest.fixture(scope="module")
def driven(car):
    return car[2].run(8.0, distance=75.0)


@pytest.fixture(scope="module")
def controlled(car):
    return car[2].run(8.0, distance=75.0, traction_control=True)


def test_as_driven_is_near_the_logged_launches_and_the_launch_simulator(car, driven):
    _, dm, _ = car
    t20, t75 = driven.time_to(20.0), driven.time_to(74.99)
    assert 2.30 < t20 < 2.75                                   # logged 2.51-2.73 s
    assert 4.70 < t75 < 5.20                                   # logged 4.90-5.20 s
    t, _ = dm.launch_times()
    assert abs(t20 - t[20.0]) < 0.12 and abs(t75 - t[75.0]) < 0.15


def test_as_driven_spins_the_tires_with_the_engine_on_the_limiter(car, driven):
    _, dm, _ = car
    d = driven.trace
    first = d[(d.t > 0.3) & (d.t < 1.5)]
    assert first.slip.max() > 0.5                              # far past the tire's peak
    assert first.rpm.min() > dm.pt.engine.launch_rpm - 400 and first.stuck.all()      # clutch closed, wheels at the limiter
    up = d[d.gear > 1]
    assert 1.8 < up.t.iloc[0] < 2.6 and 14.0 < up.v.iloc[0] < 17.0                   # logged: 2nd at 15-16 m/s
    assert d.slip.iloc[-1] < 0.08                              # hooked up by the finish


def test_the_load_comes_from_the_suspension(car, driven):
    veh, dm, L = car
    d = driven.trace
    static = d.Fz_rl.iloc[0]
    assert static == pytest.approx(dm.W_r / 2, rel=0.05)
    mid = d[(d.t > 0.5) & (d.t < 1.5)]
    want = dm.W_r / 2 + 0.5 * dm.k_lt * mid.ax.mean()          # the rigid-car load transfer
    assert mid.Fz_rl.mean() == pytest.approx(want, rel=0.08)
    assert np.allclose(d.Fz_rl, d.Fz_rr, rtol=1e-3, atol=1.0)  # straight ahead: the car stays symmetric


def test_controlled_launch_holds_the_slip_and_is_faster(driven, controlled):
    c = controlled.trace
    assert c[(c.t > 0.3) & (c.gear == 1)].slip.max() < 0.15
    assert controlled.time_to(74.99) < driven.time_to(74.99) - 0.15
    assert controlled.time_to(20.0) < driven.time_to(20.0) - 0.15


def test_handover_is_in_second_gear_with_the_tires_gripping(car, driven):
    _, dm, _ = car
    i = ML.handover(driven, dm.pt.gearbox.upshift_time)
    row = driven.trace.iloc[i]
    assert row.gear == 2 and abs(row.slip) < 0.08 and 12.0 < row.s < 30.0
    assert driven.x.shape == (len(driven.trace), car[2].nx)


def test_the_laps_tire_is_unchanged_by_the_option(car):
    """``sliding_friction`` off (every lap) is the tire as before; on, a gripping tire is the same to 1e-4."""
    veh = for_model(car[0], "corner")
    from fsae_vd.chassis_corner_sym import CornerChassisModel
    a = CornerChassisModel(veh, saturate_drive=False, powertrain=None)
    b = CornerChassisModel(veh, saturate_drive=False, powertrain=None, sliding_friction=(0.2, 2.2, 38.0))
    assert a.slide is None
    x = a.static_state(15.0)
    u = [0.0, 150.0, 0.0]
    fa = np.asarray(a.f_time(x, u, a.solve_algebraic(x, u), 0.0)[0]).ravel()
    fb = np.asarray(b.f_time(x, u, b.solve_algebraic(x, u), 0.0)[0]).ravel()
    assert np.allclose(fa, fb, rtol=1e-4, atol=1e-4)


def test_study_uses_the_chassis_model_for_the_standing_start(car):
    from fsae_vd import mb_study as MB
    veh = car[0]
    S = MB.Study(veh.cfg, veh.ptc, None, root=ROOT)
    L = S.launch("driven", MB.MBSettings(model="corner"))
    assert L["source"] == "multibody (corner)" and L["x"] is not None and 4.7 < L["run_time"] < 5.2
    assert 1.9 < L["time"] < 3.0 and 14.0 < L["v"] < 18.0
    assert S.launch("driven", MB.MBSettings(model="axle"))["source"] == "launch simulator"
    assert S.launch("driven", MB.MBSettings(model="corner", launch_model="simulator"))["source"] == "launch simulator"


def test_the_lap_starts_from_the_launchs_chassis_state(car):
    """The hand-over gives the lap the car as the standing start leaves it (squat, wheel speeds, carcass slip), matched
    by name onto the lap's model (rigid rear axle: the split axle's own states are left out)."""
    from fsae_vd import mb_study as MB
    veh = car[0]
    S = MB.Study(veh.cfg, veh.ptc, None, root=ROOT)
    st = MB.MBSettings(model="corner")
    L = S.launch("driven", st)
    m = S.model(st)
    x0 = S.handover_state(m, L)
    nm, have = list(m.x_names), dict(zip(L["x_names"], L["x"]))
    assert "twist_rl" in have and "twist_rl" not in nm and len(x0) == m.nx
    assert all(x0[j] == have[n] for j, n in enumerate(nm))
    steady = m.static_state(L["v"])
    assert x0[nm.index("u")] == pytest.approx(L["v"]) and abs(x0[nm.index("n")]) < 1e-9
    assert x0[nm.index("omega_rl")] > 1.01 * steady[nm.index("omega_rl")]      # still driving hard: the rears turn faster
    assert x0[nm.index("zu_rl")] != steady[nm.index("zu_rl")]                  # and the car is not at its static ride
    assert S.handover_state(m, S.launch("driven", MB.MBSettings(model="axle"))) is None      # the simulator has no chassis state
    assert S.handover_state(m, None) is None
