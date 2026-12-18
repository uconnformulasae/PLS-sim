"""The car's motion through still (or windy) air, and the air itself.

The flow is solved in the car's frame. For straight running that frame is inertial and the
air simply streams past. In a steady corner the frame rotates with the car at the yaw rate
Omega = V / R about the turn center, so the solver adds Coriolis and centrifugal forces and
the far-field air velocity varies across the box (w = wind - V_frame(x), with V_frame(x) the
velocity of a car-fixed point at x). The ground moves under the car at -V_frame(x), and each
wheel spins so its contact patch has zero velocity relative to the road.

Car axes: x rearward, y to the driver's right, z up; origin at the front axle on the ground.
Sign conventions (ISO 8855 meanings):
    sideslip_deg  beta > 0: the CG velocity points to the left of the nose
    corner_radius R > 0: left turn (yaw rate > 0, turn center on the driver's left)
    wind_from_deg 0 = head wind, 90 = wind from the driver's right
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from .geometry.car import Attitude

R_DRY = 287.058
R_VAP = 461.495


@dataclass
class Atmosphere:
    pressure_pa: float = 101325.0
    temperature_c: float = 20.0
    relative_humidity: float = 0.0

    @classmethod
    def michigan(cls):
        """2026 Michigan ambient used by the CT17 configs: 95.9 kPa (engine-off MAP), 25 C."""
        return cls(95900.0, 25.0, 0.5)

    @property
    def temperature_k(self):
        return self.temperature_c + 273.15

    def vapor_pressure(self):
        T = self.temperature_c
        p_sat = 611.21 * np.exp((18.678 - T / 234.5) * (T / (257.14 + T)))   # Buck (1996)
        return self.relative_humidity * p_sat

    @property
    def density(self):
        pv = self.vapor_pressure()
        return (self.pressure_pa - pv) / (R_DRY * self.temperature_k) + pv / (R_VAP * self.temperature_k)

    @property
    def viscosity(self):
        """Dynamic viscosity, Sutherland's law [Pa s]."""
        T = self.temperature_k
        return 1.716e-5 * (T / 273.15) ** 1.5 * (273.15 + 110.4) / (T + 110.4)

    @property
    def kinematic_viscosity(self):
        return self.viscosity / self.density

    def describe(self):
        return (f"p = {self.pressure_pa / 1000:.1f} kPa, T = {self.temperature_c:.1f} C, RH = {100 * self.relative_humidity:.0f} %"
                f" -> rho = {self.density:.4f} kg/m^3, nu = {self.kinematic_viscosity:.3e} m^2/s")


@dataclass
class VehicleMotion:
    speed: float                          # CG speed over the ground [m/s]
    sideslip_deg: float = 0.0
    corner_radius: float | None = None    # [m] at the CG; None = straight
    wind_speed: float = 0.0
    wind_from_deg: float = 0.0
    dz_front: float = 0.0                 # ride-height changes (attitude), see geometry.car.Attitude
    dz_rear: float = 0.0
    roll_deg: float = 0.0
    steer_deg: float | None = None        # mean road-wheel steer; None = kinematic from the radius
    ackermann: float = 0.92               # ct17_baseline steering.ackermann_fraction
    cg: tuple = (0.728, 0.0, 0.279)
    wheelbase: float = 1.5494
    track_front: float = 1.1938

    # ------------------------------------------------------------------ kinematics
    @property
    def yaw_rate(self):
        """Omega_z [rad/s], + = left turn (counter-clockwise from above)."""
        if self.corner_radius is None or not np.isfinite(self.corner_radius) or self.corner_radius == 0:
            return 0.0
        return self.speed / self.corner_radius

    @property
    def lateral_acceleration(self):
        return self.speed * abs(self.yaw_rate)

    def v_cg(self):
        b = np.radians(self.sideslip_deg)
        return self.speed * np.array([-np.cos(b), -np.sin(b), 0.0])

    def wind(self):
        a = np.radians(self.wind_from_deg)
        return self.wind_speed * np.array([np.cos(a), -np.sin(a), 0.0])

    def frame_velocity(self, P):
        """Inertial velocity of car-fixed points P (..., 3), expressed in car axes."""
        P = np.asarray(P, float)
        om = self.yaw_rate
        r = P - np.asarray(self.cg, float)
        v = np.broadcast_to(self.v_cg(), P.shape).copy()
        v[..., 0] += -om * r[..., 1]
        v[..., 1] += om * r[..., 0]
        return v

    def freestream(self, P):
        """Air velocity relative to the car at far-field points P."""
        return self.wind() - self.frame_velocity(P)

    def ground_velocity(self, P):
        return -self.frame_velocity(P)

    def rotation_center(self):
        """Turn center (x, y) in car axes (None when straight)."""
        om = self.yaw_rate
        if om == 0:
            return None
        v = self.v_cg()
        c = np.asarray(self.cg, float)
        return c + np.cross([0.0, 0.0, 1.0], v) / om

    def airspeed(self):
        """Relative air speed at the CG (reference speed for the coefficients)."""
        return float(np.linalg.norm(self.freestream(np.asarray(self.cg, float))))

    def flow_yaw_deg(self):
        """Angle of the relative wind at the CG from the car's x axis (+ = air moving to the right)."""
        w = self.freestream(np.asarray(self.cg, float))
        return float(np.degrees(np.arctan2(w[1], w[0])))

    def steer_angles(self):
        """(left, right) front road-wheel steer [deg], + = left."""
        if self.steer_deg is not None:
            return self.steer_deg, self.steer_deg
        if self.yaw_rate == 0:
            return 0.0, 0.0
        R = self.corner_radius
        L, t = self.wheelbase, self.track_front
        mean = np.degrees(np.arctan(L / R))
        # left turn: the left wheel is the inner one
        inner = np.degrees(np.arctan(L / (abs(R) - 0.5 * t))) * np.sign(R)
        outer = np.degrees(np.arctan(L / (abs(R) + 0.5 * t))) * np.sign(R)
        a = self.ackermann
        left = (inner if R > 0 else outer)
        right = (outer if R > 0 else inner)
        return a * left + (1 - a) * mean, a * right + (1 - a) * mean

    def attitude(self):
        sl, sr = self.steer_angles()
        return Attitude(self.dz_front, self.dz_rear, self.roll_deg, sl, sr)

    def wheel_spin(self, center, axis, radius):
        """Spin vector of a rolling wheel (car frame): contact patch moves with the ground."""
        center = np.asarray(center, float)
        a = np.asarray(axis, float) / np.linalg.norm(axis)
        contact = center - np.array([0.0, 0.0, radius])
        vg = self.ground_velocity(contact)
        heading = np.cross(a, [0.0, 0.0, 1.0])           # rearward direction of the wheel plane
        om = -np.dot(vg, heading) / radius
        return om * a

    def describe(self):
        s = f"V = {self.speed:.2f} m/s ({self.speed * 3.6:.1f} km/h, {self.speed * 2.23694:.1f} mph)"
        if self.yaw_rate:
            s += f", corner R = {self.corner_radius:.1f} m ({'left' if self.corner_radius > 0 else 'right'}), " \
                 f"yaw rate {np.degrees(self.yaw_rate):.1f} deg/s, ay = {self.lateral_acceleration / 9.81:.2f} g"
        if self.sideslip_deg:
            s += f", sideslip {self.sideslip_deg:+.1f} deg"
        if self.wind_speed:
            s += f", wind {self.wind_speed:.1f} m/s from {self.wind_from_deg:.0f} deg"
        if self.dz_front or self.dz_rear or self.roll_deg:
            s += f", ride height {1000 * self.dz_front:+.1f} / {1000 * self.dz_rear:+.1f} mm, roll {self.roll_deg:+.2f} deg"
        s += f"; relative wind at CG {self.airspeed():.2f} m/s at {self.flow_yaw_deg():+.2f} deg"
        return s

    def with_(self, **kw):
        return replace(self, **kw)


def motion_from_lap_state(speed, ay=0.0, yaw_rate=None, sideslip_deg=0.0, **kw):
    """Steady-state motion from lap-sim / logger channels: speed [m/s], lateral acceleration
    ay [m/s^2, + = left turn] (or yaw rate [rad/s]), sideslip [deg]."""
    if yaw_rate is None:
        yaw_rate = ay / speed if speed > 0 else 0.0
    R = speed / yaw_rate if abs(yaw_rate) > 1e-9 else None
    return VehicleMotion(speed=speed, sideslip_deg=sideslip_deg, corner_radius=R, **kw)
