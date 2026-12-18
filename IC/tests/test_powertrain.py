"""Powertrain checks that need no logged data (physics sanity + coupling to fsae_vd)."""
import numpy as np
import pytest

import fsae_pt as fp
from fsae_vd import load_config
from fsae_vd.identification import tire_from_two_points
from fsae_vd.track import circle, from_xy

CFG, PT = "configs/ct17_baseline.yaml", "configs/ct17_powertrain.yaml"


def _car(**pt_changes):
    c = load_config(CFG)
    c.tires.mu0, c.tires.mu_fz = tire_from_two_points(222.4, 550, 1112, 2600)
    c.tires.lambda_mu = 0.55
    p = fp.load_pt_config(PT)
    for k, v in pt_changes.items():
        p.set(k, v)
    return c, p


def test_restrictor_choked_flow():
    p = fp.load_pt_config(PT)
    e = fp.Engine(p)
    # 20 mm, Cd 0.95: m* = Cd A p0 sqrt(g/(R T0)) (2/(g+1))^3
    A = np.pi * 0.01 ** 2
    ref = 0.95 * A * p.ambient.pressure * np.sqrt(1.4 / (287.05 * (p.ambient.temperature + 273.15))) * (2 / 2.4) ** 3
    assert abs(e.choked_flow() / ref - 1) < 1e-9
    w = e.wot(np.arange(4000, 14001, 500))
    assert np.all(w["m_air"] <= e.choked_flow() * 1.0001)            # never above the sonic limit
    assert np.all(np.diff(w["map"]) < 0)                               # plenum pressure falls with rpm


def test_part_load_inverts_wot():
    e = fp.Engine(fp.load_pt_config(PT))
    rpm = np.array([6000.0, 9000.0, 12000.0])
    w = e.wot(rpm)
    op = e.operating_point(rpm, 0.5 * w["torque"])
    assert np.allclose(op["torque"], 0.5 * w["torque"])
    assert np.all((op["throttle"] > 0.2) & (op["throttle"] < 0.9))
    assert np.all(op["bsfc_g_kwh"] > np.nanmin(w["bsfc_g_kwh"]))      # part load is less efficient


def test_driveline_energy_balance():
    c, p = _car()
    veh = fp.PTVehicle(c, p)
    T6, L = veh.dt.transmit(np.full(5, 40.0), np.full(5, 10000.0), np.arange(1, 6))
    assert np.allclose(L.power_in - sum(L.losses.values()), L.power_out)
    eff = L.power_out / L.power_in
    assert np.all((eff > 0.85) & (eff < 0.97))


def test_gear_kinematics_and_inertia():
    c, p = _car()
    dt = fp.PTVehicle(c, p).dt
    v = dt.v_at(p.engine.rev_limit, 3)
    assert abs(dt.rpm(v, 3) - p.engine.rev_limit) < 1e-6
    m = [dt.equivalent_mass(k, 279.4) for k in range(1, 7)]
    assert all(a > b for a, b in zip(m, m[1:]))                        # rotating mass largest in 1st
    assert dt.equivalent_mass(1, 279.4, clutch_slipping=True) < m[0]


def test_diff_bias_limits():
    c, p = _car()
    d = fp.Differential(p)
    L = d.locking_coef()
    assert np.isclose(d.tbr(), (1 + L) / (1 - L))
    p30 = p.copy()
    p30.differential.drive_ramp_deg = 30
    assert fp.Differential(p30).tbr() > d.tbr()                       # shallower ramp angle = more locking
    D, ci, co = np.array([2000.0]), np.array([700.0]), np.array([1500.0])
    Fi, Fo, ok = d.split(D, ci, co, np.array([500.0]), np.array([1100.0]), np.array([0.05]), 0.2)
    assert np.isclose(Fi + Fo, D) and Fi <= ci + 1e-6 and ok
    po = p.copy()
    po.differential.type = "open"
    _, _, ok_open = fp.Differential(po).split(D, ci, co, np.array([500.0]), np.array([1100.0]), np.array([0.05]), 0.2)
    assert not ok_open                                                  # open diff limited to 2 x inside wheel


def test_diff_scalar_split_holds_the_lock_limit():
    """Time-domain split: once the inside tire saturates, the outside wheel gets no more than the plate pack can
    hold (torque bias ratio), so the axle delivers less than asked; below saturation it matches the vectorized split."""
    _, p = _car()
    d, r = fp.Differential(p), 0.2
    Fi, Fo, dT = d.split_scalar(3000.0, 300.0, 1600.0, 200.0, 1200.0, 0.08, r)
    assert Fi == pytest.approx(300.0)
    assert Fo - Fi <= d.lock_torque_scalar((Fi + Fo) * r) / r + 1e-6       # at the lock limit, not beyond it
    assert Fi + Fo < 3000.0 and dT == pytest.approx((Fi - Fo) * r)
    a, b, _ = d.split_scalar(1200.0, 900.0, 1600.0, 600.0, 1100.0, 0.05, r)
    A, B, ok = d.split(np.array([1200.0]), np.array([900.0]), np.array([1600.0]), np.array([600.0]),
                       np.array([1100.0]), np.array([0.05]), r)
    assert ok[0] and a == pytest.approx(A[0], abs=0.5) and b == pytest.approx(B[0], abs=0.5) and a + b == pytest.approx(1200.0, abs=0.1)


def test_events_and_coupled_frame():
    c, p = _car()
    th = np.linspace(0, 2 * np.pi, 400)
    r = 60 + 25 * np.sin(3 * th)
    tr = from_xy(r * np.cos(th), r * np.sin(th))
    c.events.endurance_distance = 3 * tr.length
    res = fp.run_events_pt(c, p, tracks={"autocross": tr, "endurance": tr})
    assert set(res.times) == {"acceleration", "skidpad", "autocross", "endurance"}
    assert 3.8 < res.times["acceleration"] < 5.5
    f = res.laps["autocross"].frame()
    for col in ("Fz_ro", "roll_deg", "damper_ri", "gear", "rpm", "throttle", "T_halfshaft_outer", "m_fuel_g_s", "limit"):
        assert col in f
    assert f["rpm"].max() <= p.engine.rev_limit * 1.01
    assert len(res.endurance) == 3 and (res.endurance["fuel_L"] > 0).all()


def test_shorter_shift_time_is_faster():
    times = []
    for ut in (0.05, 0.15):
        c, p = _car(**{"gearbox.upshift_time": ut})
        veh = fp.PTVehicle(c, p)
        times.append(fp.lapsim_pt.accel_run(veh, veh.traction_ggv()).summary["fsae_time_s"])
    assert times[0] < times[1]
