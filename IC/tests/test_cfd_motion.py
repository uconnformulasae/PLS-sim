import numpy as np
import pytest

from fsae_cfd.motion import Atmosphere, VehicleMotion, motion_from_lap_state


def test_standard_atmosphere():
    a = Atmosphere(101325.0, 15.0, 0.0)
    assert a.density == pytest.approx(1.225, rel=1e-3)
    assert a.viscosity == pytest.approx(1.789e-5, rel=5e-3)
    assert Atmosphere.michigan().density == pytest.approx(1.12, abs=0.01)   # ct17_baseline aero note


def test_straight_freestream_and_wheel_spin():
    m = VehicleMotion(speed=20.0)
    assert np.allclose(m.freestream(np.zeros(3)), [20, 0, 0])
    om = m.wheel_spin((0, 0.6, 0.2), (0, 1, 0), 0.2)
    # top of a rolling wheel moves forward (-x) at V relative to the axle
    assert np.cross(om, [0, 0, 0.2])[0] == pytest.approx(-20.0)
    assert m.yaw_rate == 0 and m.rotation_center() is None


def test_left_corner_kinematics():
    m = VehicleMotion(speed=12.0, corner_radius=9.125)
    assert m.yaw_rate == pytest.approx(12 / 9.125)
    c = m.rotation_center()
    assert c[1] == pytest.approx(m.cg[1] - 9.125)          # turn center on the driver's left (-y)
    # the turn center is stationary in the inertial frame
    assert np.allclose(m.frame_velocity(c), 0, atol=1e-12)
    sl, sr = m.steer_angles()
    assert sl > sr > 0                                      # left (inner) wheel steers more
    # wheels: contact patches roll without slip relative to the moving ground
    for y in (-0.6, 0.6):
        cen = np.array([0.0, y, 0.2])
        om = m.wheel_spin(cen, (0, 1, 0), 0.2)
        assert np.linalg.norm(np.cross(om, [0, 0, -0.2]) - m.ground_velocity(cen - [0, 0, 0.2]) * [1, 0, 0]) < 1e-9


def test_sideslip_and_wind():
    m = VehicleMotion(speed=10.0, sideslip_deg=5.0)
    assert m.flow_yaw_deg() == pytest.approx(5.0)
    w = VehicleMotion(speed=10.0, wind_speed=5.0, wind_from_deg=90.0)
    assert w.airspeed() == pytest.approx(np.hypot(10, 5))
    assert w.flow_yaw_deg() == pytest.approx(-np.degrees(np.arctan(0.5)))


def test_motion_from_lap_state():
    m = motion_from_lap_state(15.0, ay=1.5 * 9.81)
    assert m.corner_radius == pytest.approx(15 ** 2 / (1.5 * 9.81))
    assert m.lateral_acceleration == pytest.approx(1.5 * 9.81)
