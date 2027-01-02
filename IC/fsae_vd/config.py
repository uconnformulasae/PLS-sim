"""Vehicle configuration.

All variable aspects of the car live here, grouped by subsystem. The baseline
values come from the team's suspension white paper / design binder and are
loaded from ``configs/ct17_baseline.yaml``; edit that file (or call
``cfg.set("front.spring_rate", "300 lbf/in")``) to change the car.

A value of ``None`` means "not recorded". Each analysis checks the values it
needs and raises :class:`MissingDataError` listing exactly what to supply,
instead of silently assuming a number.
"""
from __future__ import annotations

import copy
import dataclasses as dc
from pathlib import Path
from typing import Any, Optional

import yaml

from .units import parse_quantity
from .yamlfile import load_yaml


class MissingDataError(RuntimeError):
    """Raised when an analysis needs a value that has not been supplied."""


def F(default=None, note: str = "", source: str = "", unit: str = ""):
    """Config field with documentation metadata."""
    return dc.field(default=default, metadata={"note": note, "source": source, "unit": unit})


def FL(default_factory, note="", source="", unit=""):
    return dc.field(default_factory=default_factory,
                    metadata={"note": note, "source": source, "unit": unit})


# ---------------------------------------------------------------------------
@dc.dataclass
class Mass:
    mass_no_driver: Optional[float] = F(None, "vehicle mass without driver", "B67", "kg")
    driver_mass: Optional[float] = F(None, "driver mass", "B67", "kg")
    front_weight_fraction: Optional[float] = F(None, "static front weight fraction (with driver)", "B67", "-")
    left_weight_fraction: float = F(0.5, "static left weight fraction", "B67", "-")
    cg_height: Optional[float] = F(None, "CG height", "N, B67", "m")
    unsprung_mass_front: Optional[float] = F(None, "unsprung mass per front corner", "MISSING", "kg")
    unsprung_mass_rear: Optional[float] = F(None, "unsprung mass per rear corner", "MISSING", "kg")
    unsprung_cg_height: Optional[float] = F(None, "unsprung CG height (default: tire radius)", "", "m")
    yaw_inertia: Optional[float] = F(None, "yaw inertia Iz (transient only)", "MISSING", "kg*m^2")
    roll_inertia: Optional[float] = F(None, "sprung-mass roll inertia Ixx about its CG (transient only)", "MISSING", "kg*m^2")
    pitch_inertia: Optional[float] = F(None, "sprung-mass pitch inertia Iyy about its CG (transient only)", "MISSING", "kg*m^2")
    chassis_torsional_stiffness: Optional[float] = F(None, "frame torsional stiffness between the axles (None = rigid)", "fsae_frame beam model", "N*m/rad")

    @property
    def total(self) -> float:
        return self.mass_no_driver + self.driver_mass


@dc.dataclass
class Geometry:
    wheelbase: Optional[float] = F(None, "wheelbase", "N, B7", "m")
    track_front: Optional[float] = F(None, "front track", "N, B7", "m")
    track_rear: Optional[float] = F(None, "rear track", "N, B7", "m")


@dc.dataclass
class Tires:
    model: str = F("pacejka_simple", "'pacejka_simple' (peak mu + MF lateral) or 'mf61' (full Magic Formula 6.1)", "", "")
    tir_file: Optional[str] = F(None, "MF 6.1 .tir property file (fit_mf61 writes one from TTC data)", "MISSING", "")
    tir_zero_slip_offsets: bool = F(False, "MF 6.1: keep the .tir's force offsets at zero slip (ply-steer, conicity); False = off, as for mirrored left/right tires", "", "")
    tire_radius: Optional[float] = F(None, "loaded/unloaded radius", "B22 (8 in)", "m")
    width: Optional[float] = F(None, "tread width", "B10", "m")
    # the wheel the tire is mounted on (fsae_vd.wheel: rim spin inertia, hub face, upright clearance)
    rim_name: Optional[str] = F(None, "wheel make and model", "team", "")
    rim_diameter: Optional[float] = F(None, "rim (bead seat) diameter", "team", "m")
    rim_width: Optional[float] = F(None, "rim width, bead seat to bead seat", "team", "m")
    rim_offset: Optional[float] = F(None, "rim offset ET: hub face from the rim's center plane, + outboard", "team", "m")
    rim_mass: Optional[float] = F(None, "mass of one rim (no tire, valve or nuts)", "team", "kg")
    # spin inertia of one wheel corner = tire + rim (from rim_mass) + hub / rotor (fsae_vd.wheel.corner_inertia)
    tire_spin_inertia: Optional[float] = F(None, "spin inertia of one tire (no rim)", "binder", "kg*m^2")
    hub_rotor_inertia_front: Optional[float] = F(None, "spin inertia of a front hub, bearings, brake rotor and nuts", "ASSUMED", "kg*m^2")
    hub_rotor_inertia_rear: Optional[float] = F(None, "spin inertia of a rear hub, bearings, brake rotor and nuts", "ASSUMED", "kg*m^2")
    # peak friction model  mu(Fz, gamma) = lambda_mu * (mu0 + mu_fz*(Fz-Fz0)) * (1 - k_gamma*(gamma-gamma_opt)^2)
    mu0: Optional[float] = F(None, "peak lateral mu at Fz0 (from TTC fit or logged g-g)", "TTC / log", "-")
    mu_fz: Optional[float] = F(None, "load sensitivity d(mu)/dFz", "TTC / log", "1/N")
    fz0: float = F(1000.0, "reference load for mu0", "", "N")
    mux_over_muy: float = F(1.0, "longitudinal/lateral peak mu ratio (friction ellipse)", "TTC", "-")
    gamma_opt_deg: Optional[float] = F(None, "inclination angle of peak grip", "TTC", "deg")
    k_gamma: Optional[float] = F(None, "grip loss per (deg)^2 from gamma_opt", "TTC", "1/deg^2")
    cornering_stiffness_per_load: Optional[float] = F(None, "C_alpha/Fz (for understeer gradient)", "TTC", "1/rad")
    pneumatic_trail: Optional[float] = F(None, "pneumatic trail", "MISSING", "m")
    lambda_mu: float = F(1.0, "track/rig grip scaling, calibrated from logged data", "calibration", "-")
    lambda_mu_model_ratio: dict = FL(dict, "per lap model ('corner', 'axle', 'mbd', 'qss'): its lambda_mu / lambda_mu (lambda_mu = "
                                     "the corner model's fit, ratio 1), each model calibrated to the same logged skidpad "
                                     "(ocp.calibrate_lambda_skidpad)", "calibration", "-")
    rolling_resistance: Optional[float] = F(None, "Crr (from coast-down)", "log", "-")
    pressure_front: Optional[float] = F(None, "hot pressure front", "setup sheet", "Pa")
    pressure_rear: Optional[float] = F(None, "hot pressure rear", "setup sheet", "Pa")
    # vertical stiffness table: pressures (Pa), loads (N), rates (N/m)
    kt_pressures: list = FL(list, "tire stiffness table pressures", "B13", "Pa")
    kt_loads: list = FL(list, "tire stiffness table loads", "B13", "N")
    kt_rates: list = FL(list, "tire stiffness table rates [pressure][load]", "B13", "N/m")
    ttc_file: Optional[str] = F(None, "TTC tire data .csv for fitting", "", "")


@dc.dataclass
class Axle:
    """One axle's suspension. Everything here can be changed independently front/rear."""
    rod_type: str = F("pull", "'pull' or 'push'", "B67", "")
    rod_angle_deg: Optional[float] = F(None, "pull/push-rod angle from vertical (rocker plane)", "B59/62 derived", "deg")
    rocker_force_ratio: Optional[float] = F(None, "F_damper/F_rod = l_p sin(beta)/(l_d sin(alpha))", "B59 derived", "-")
    rocker_lp: Optional[float] = F(None, "rocker pull-rod-side arm", "MISSING", "m")
    rocker_ld: Optional[float] = F(None, "rocker damper-side arm", "MISSING", "m")
    rocker_alpha_deg: Optional[float] = F(None, "damper arm angle to line of action", "MISSING", "deg")
    rocker_beta_deg: Optional[float] = F(None, "rod arm angle to line of action", "MISSING", "deg")
    rod_length: Optional[float] = F(None, "rod length (buckling check, push rod)", "MISSING", "m")
    rod_od: Optional[float] = F(None, "rod tube OD", "MISSING", "m")
    rod_id: Optional[float] = F(None, "rod tube ID", "MISSING", "m")
    rod_E: float = F(200e9, "rod Young's modulus (steel)", "", "Pa")
    motion_ratio: Optional[float] = F(None, "motion ratio value", "B67", "-")
    motion_ratio_convention: str = F("wheel/damper", "'wheel/damper' or 'damper/wheel'", "B62", "")
    spring_rate: Optional[float] = F(None, "coil spring rate", "B49", "N/m")
    spring_preload: Optional[float] = F(None, "spring preload", "B49", "m")
    damper_static_length: Optional[float] = F(None, "damper eye-to-eye at static", "B22", "m")
    damper_stroke_available: Optional[float] = F(None, "usable damper stroke", "MISSING", "m")
    damping_ratio_bump: Optional[float] = F(None, "fraction of critical, jounce", "B67", "-")
    damping_ratio_rebound: Optional[float] = F(None, "fraction of critical, rebound", "B67", "-")
    damper_fv_file: Optional[str] = F(None, "damper force-velocity .csv (dyno)", "", "")
    arb_blade_length: Optional[float] = F(None, "ARB effective blade length", "B43-45", "m")
    arb_torsion_length: Optional[float] = F(None, "ARB torsion length", "B43", "m")
    arb_od: Optional[float] = F(None, "ARB tube OD", "B43", "m")
    arb_id: Optional[float] = F(None, "ARB tube ID", "B43", "m")
    arb_wall: Optional[float] = F(None, "ARB tube wall thickness (when set, wins over arb_id: ID = OD - 2 wall; "
                                         "OD/2 = solid bar)", "B43 derived", "m")
    arb_G: float = F(80e9, "ARB shear modulus", "B43 (reproduces k_arb)", "Pa")
    arb_E: float = F(200e9, "ARB Young's modulus (steel)", "", "Pa")
    arb_density: float = F(7850.0, "ARB tube/blade density (steel)", "", "kg/m^3")
    arb_yield_strength: Optional[float] = F(460e6, "ARB tube tensile yield (shear yield = this/sqrt 3)",
                                            "ASSUMED (4130 normalized)", "Pa")
    arb_blade_width: Optional[float] = F(None, "ARB blade width (flat blade, not resisting the bend); null = blade "
                                               "treated as rigid", "MISSING", "m")
    arb_blade_thickness: Optional[float] = F(None, "ARB blade thickness in the drop-link load direction", "MISSING", "m")
    arb_blade_E: Optional[float] = F(None, "blade Young's modulus (null = arb_E)", "", "Pa")
    arb_blade_yield_strength: Optional[float] = F(None, "blade tensile yield (null = arb_yield_strength)", "", "Pa")
    arb_design_roll_deg: float = F(2.0, "body roll at which ARB stress / safety factor is checked", "ASSUMED", "deg")
    arb_motion_ratio: Optional[float] = F(None, "ARB blade-tip travel per wheel travel", "MISSING", "-")
    arb_roll_stiffness: Optional[float] = F(None, "override: ARB roll stiffness at the wheels", "", "N*m/deg")
    static_camber_deg: Optional[float] = F(None, "static camber (negative = top in)", "N, B67", "deg")
    static_toe_deg: float = F(0.0, "static toe (+ in)", "B67", "deg")
    roll_center_height: Optional[float] = F(None, "static roll-center height", "N (confirmed)", "m")
    fvsa_length: Optional[float] = F(None, "front-view swing-arm length", "B19 derived", "m")
    caster_deg: Optional[float] = F(None, "caster", "N, B67", "deg")
    kpi_deg: Optional[float] = F(None, "king-pin inclination", "B67", "deg")
    scrub_radius: Optional[float] = F(None, "scrub radius", "B67", "m")
    mechanical_trail: Optional[float] = F(None, "kinematic/mechanical trail", "B67", "m")
    svsa_length: Optional[float] = F(None, "side-view swing-arm length", "B19/22", "m")
    hardpoints: Optional[dict] = F(None, "front-view hardpoints {UBJ,LBJ,UI,LI,CP}: [y,z] m, left side, y outboard", "MISSING", "m")
    ride_height: Optional[float] = F(None, "static ride height (reference point)", "B49", "m")
    hardpoint_file: Optional[str] = F(None, "OptimumK hardpoint export (.csv); drives the kinematics when given", "CT17 files", "")
    use_hardpoint_rc: bool = F(True, "take roll-center height from the hardpoints instead of roll_center_height", "", "")
    use_hardpoint_motion_ratio: bool = F(True, "take motion ratio from the hardpoints instead of motion_ratio", "", "")
    use_hardpoint_anti: bool = F(True, "take anti-dive/lift/squat from the hardpoints", "", "")


@dc.dataclass
class Anti:
    anti_dive: Optional[float] = F(None, "front anti-dive fraction", "N (confirmed 50%)", "-")
    anti_lift: Optional[float] = F(None, "rear anti-lift fraction (braking)", "B19", "-")
    anti_squat: Optional[float] = F(None, "rear anti-squat fraction", "N, B19", "-")


@dc.dataclass
class Steering:
    ackermann_fraction: Optional[float] = F(None, "Ackermann fraction (1 = 100%)", "N 92% / B67 99%", "-")
    steer_ratio: Optional[float] = F(None, "steering-wheel angle / road-wheel angle", "B67", "-")
    steering_arm: Optional[float] = F(None, "steering arm length", "B67", "m")
    pinion_radius: Optional[float] = F(None, "pinion effective radius", "B55", "m")
    rack_efficiency: Optional[float] = F(None, "rack efficiency", "B55", "-")
    ujoint_efficiency: Optional[float] = F(None, "U-joint efficiency", "B55", "-")
    ujoint_angle_deg: Optional[float] = F(None, "column U-joint operating angle", "B56", "deg")
    wheel_radius: Optional[float] = F(None, "steering-wheel radius", "B55", "m")


@dc.dataclass
class Aero:
    model: str = F("components", "'components' (attitude-sensitive wings + body, fsae_vd.aero) or 'constant' "
                   "(fixed ClA_front / ClA_rear / CdA, the original model)", "", "")
    rho: Optional[float] = F(1.225, "air density; null -> from ambient_pressure / ambient_temperature_C", "", "kg/m^3")
    ambient_pressure: Optional[float] = F(None, "ambient pressure (sets rho when rho is null)", "logs", "Pa")
    ambient_temperature_C: Optional[float] = F(None, "ambient temperature in deg C (sets rho when rho is null)", "logs", "degC")
    reference_area: Optional[float] = F(None, "frontal area that CL / CD in the binder refer to", "aero binder", "m^2")
    calib_ClA: Optional[float] = F(None, "whole-car ClA the component model is scaled to (measured)", "aero binder", "m^2")
    calib_CdA: Optional[float] = F(None, "whole-car CdA the component model is scaled to (measured)", "aero binder", "m^2")
    calib_speed: Optional[float] = F(None, "speed of the calibration measurement (ride height solved there)", "aero binder", "m/s")
    calib_front_fraction: Optional[float] = F(None, "downforce center of pressure as front-axle fraction", "aero binder", "-")
    calib_front_axle_share: Optional[float] = F(None, "measured front-axle share of the aero load (includes the rearward transfer "
                                                "from drag); used when calib_front_fraction is null", "team measurement", "-")
    components: dict = FL(dict, "front_wing / rear_wing / body: CFD split, position, sensitivities (see fsae_vd.aero)",
                          "aero binder + ASSUMED sensitivities", "")
    ground_effect: Optional[list] = F(None, "front-wing ground effect [[h/c, CL/CL_max], ...] (default: published shape)",
                                      "", "")
    drs: dict = FL(dict, "{enabled, cl_ratio, cd_ratio, max_ay}: rear-wing DRS (not fitted to CT-17)", "aero binder", "")
    aero_iterations: int = F(30, "most passes of the aero <-> ride height / roll / slip angle loop (it stops sooner once "
                             "converged to aero_tolerance)", "", "")
    aero_tolerance: float = F(0.05e-3, "the aero <-> ride height loop is converged when no wheel's travel (heave, pitch "
                              "and roll) changes by more than this between passes", "", "m")
    attitude_map: Optional[str] = F(None, "CFD attitude table (web/export_cfd_loads.py: each saved run's drop at each axle "
                                    "and its loads per component); the model's ride-height and pitch response is fitted "
                                    "to it, held at the edge of the runs' range. null: the model's own sensitivities",
                                    "fsae_cfd runs", "")
    reference_ride_height_front: Optional[float] = F(None, "front static ride height the aero data (CFD, coast-down) was taken at; "
                                                     "a different front.ride_height lowers / raises the car in the aero model. "
                                                     "null: no static offset", "B49 (setup of the aero runs)", "m")
    reference_ride_height_rear: Optional[float] = F(None, "rear static ride height the aero data was taken at (as the front)",
                                                    "B49 (setup of the aero runs)", "m")

    def density(self):
        """Air density: rho if given, else from the ambient pressure and temperature (dry air)."""
        if self.rho is not None:
            return self.rho
        if self.ambient_pressure is None or self.ambient_temperature_C is None:
            return 1.225
        return self.ambient_pressure / (287.058 * (self.ambient_temperature_C + 273.15))
    ClA_front: Optional[float] = F(None, "front-axle downforce coefficient x area", "B65 derived", "m^2")
    ClA_rear: Optional[float] = F(None, "rear-axle downforce coefficient x area", "B65 derived", "m^2")
    ref_speed: Optional[float] = F(None, "speed of a measured downforce point", "B65 (35 mph)", "m/s")
    ref_downforce_front: Optional[float] = F(None, "front-axle downforce at ref_speed", "B65", "N")
    ref_downforce_rear: Optional[float] = F(None, "rear-axle downforce at ref_speed", "B65", "N")
    CdA: Optional[float] = F(None, "drag coefficient x area (coast-down fit)", "MISSING / log", "m^2")

    def cla(self):
        """(ClA_front, ClA_rear); derived from the reference downforce point if not given directly."""
        if self.ClA_front is not None and self.ClA_rear is not None:
            return self.ClA_front, self.ClA_rear
        if None in (self.ref_speed, self.ref_downforce_front, self.ref_downforce_rear):
            return None
        q = 0.5 * self.density() * self.ref_speed ** 2
        return self.ref_downforce_front / q, self.ref_downforce_rear / q
    aero_map_file: Optional[str] = F(None, ".csv: front_rh, rear_rh, ClA_f, ClA_r, CdA", "B66 (as data)", "")
    settings: dict = FL(dict, "wing settings: {name: {ClA_front, ClA_rear, CdA}}", "MISSING values", "")


@dc.dataclass
class Powertrain:
    kind: Optional[str] = F(None, "'EV' or 'ICE' (energy reporting only)", "confirm", "")
    max_power: Optional[float] = F(None, "max power at the wheels (or identified from accel log)", "MISSING / log", "W")
    max_drive_force: Optional[float] = F(None, "max tractive force from motor torque (or log)", "MISSING / log", "N")
    torque_curve_file: Optional[str] = F(None, ".csv: rpm, torque_Nm (motor/engine)", "MISSING", "")
    final_drive_ratio: Optional[float] = F(None, "overall ratio motor->wheel", "32T rear sprocket (B49); drive sprocket MISSING", "-")
    drivetrain_efficiency: Optional[float] = F(None, "mechanical efficiency", "MISSING", "-")
    regen_fraction: float = F(0.0, "fraction of braking energy recovered (EV)", "", "-")
    diff: str = F("load_proportional", "'load_proportional' (splits drive by wheel load, notes), 'equal' or 'open'", "notes", "")


@dc.dataclass
class Brakes:
    front_bias: Optional[float] = F(None, "front brake force fraction", "B19", "-")
    max_decel: Optional[float] = F(None, "optional cap on deceleration", "B19 (1.88 g design case)", "m/s^2")
    # brake torque per unit line pressure, per wheel (dynamic tire / braking simulator). Give these
    # directly (or fit them from a log: tire_dynamic.fit_brake_torque), or give the hardware below.
    torque_per_bar_front: Optional[float] = F(None, "brake torque per wheel per unit front line pressure", "log fit / hardware", "N*m/Pa")
    torque_per_bar_rear: Optional[float] = F(None, "brake torque per wheel per unit rear line pressure", "log fit / hardware", "N*m/Pa")
    piston_area_front: Optional[float] = F(None, "caliper piston area acting on ONE pad, front", "MISSING", "m^2")
    piston_area_rear: Optional[float] = F(None, "caliper piston area acting on ONE pad, rear", "MISSING", "m^2")
    pad_mu: Optional[float] = F(None, "pad-rotor friction coefficient", "MISSING", "-")
    rotor_radius_front: Optional[float] = F(None, "effective (pad center) rotor radius, front", "MISSING", "m")
    rotor_radius_rear: Optional[float] = F(None, "effective (pad center) rotor radius, rear", "MISSING", "m")
    rear_pressure_ratio: Optional[float] = F(None, "rear/front line pressure slope (balance bar)", "log fit", "-")
    rear_pressure_offset: float = F(0.0, "rear line pressure at zero front pressure", "log fit", "Pa")
    # corner hardware (brakes.py: pad pressure, rotor temperature). Front values measured from the
    # corner CAD with tools/cad/brake_corner.py.
    pad_area_front: Optional[float] = F(None, "friction area of ONE pad, front", "CAD", "m^2")
    pad_area_rear: Optional[float] = F(None, "friction area of ONE pad, rear", "MISSING", "m^2")
    rotor_outer_radius_front: Optional[float] = F(None, "rotor outer radius, front", "CAD", "m")
    rotor_outer_radius_rear: Optional[float] = F(None, "rotor outer radius, rear", "MISSING", "m")
    rotor_thickness_front: Optional[float] = F(None, "rotor thickness, front", "CAD", "m")
    rotor_thickness_rear: Optional[float] = F(None, "rotor thickness, rear", "MISSING", "m")
    rotor_mass_front: Optional[float] = F(None, "mass of one front rotor", "CAD volume x density", "kg")
    rotor_mass_rear: Optional[float] = F(None, "mass of one rear rotor", "MISSING", "kg")
    rotor_area_front: Optional[float] = F(None, "air-cooled surface of one front rotor (both faces + edges)", "CAD", "m^2")
    rotor_area_rear: Optional[float] = F(None, "air-cooled surface of one rear rotor", "MISSING", "m^2")
    rotor_specific_heat: float = F(470.0, "rotor specific heat (steel ~470, gray iron ~500)", "ASSUMED steel", "J/(kg*K)")
    rotor_heat_fraction: float = F(0.90, "share of the friction heat that goes into the rotor (rest: pads, caliper)", "ASSUMED", "-")
    rotor_emissivity: float = F(0.55, "rotor surface emissivity (radiation)", "ASSUMED oxidized steel", "-")
    rotor_h0: Optional[float] = F(None, "rotor convection at standstill", "log fit (brakes.fit_rotor_cooling)", "W/(m^2*K)")
    rotor_h1: Optional[float] = F(None, "rotor convection speed term: h = h0 + h1 * v^0.8", "log fit", "W/(m^2*K) per (m/s)^0.8")
    # pedal box
    master_cylinder_area_front: Optional[float] = F(None, "front master cylinder bore area", "MISSING", "m^2")
    master_cylinder_area_rear: Optional[float] = F(None, "rear master cylinder bore area", "MISSING", "m^2")
    pedal_ratio: Optional[float] = F(None, "pedal mechanical ratio (foot force -> balance bar force)", "MISSING", "-")
    balance_bar_front: Optional[float] = F(None, "share of the balance-bar force on the front master cylinder", "MISSING", "-")

    def torque_gains(self):
        """(front, rear) brake torque per wheel per Pa of line pressure, or None if unknown."""
        if self.torque_per_bar_front is not None and self.torque_per_bar_rear is not None:
            return self.torque_per_bar_front, self.torque_per_bar_rear
        hw = (self.piston_area_front, self.piston_area_rear, self.pad_mu, self.rotor_radius_front, self.rotor_radius_rear)
        if all(v is not None for v in hw):
            af, ar, mu, rf, rr = hw
            return 2 * af * mu * rf, 2 * ar * mu * rr          # two pad faces per rotor
        return None


@dc.dataclass
class TireDynamics:
    """Deformation, slip dynamics, wheel spin and temperature of the tire (tire_dynamic.py).

    Values tagged ASSUMED are typical 10-inch FSAE tire numbers so the model runs; replace them
    with measured ones (TTC transient data, IR tread temperatures, wheel-speed logs) when you can."""
    slip_stiffness_per_load: float = F(30.0, "longitudinal slip stiffness C_kappa/Fz (simple tire model)", "ASSUMED", "-")
    carcass_kx: float = F(175e3, "longitudinal carcass stiffness at nominal pressure (sets relaxation length)", "ASSUMED", "N/m")
    carcass_ky: float = F(70e3, "lateral carcass stiffness at nominal pressure (sets relaxation length)", "ASSUMED", "N/m")
    carcass_cx: float = F(0.0, "longitudinal carcass damping at standstill, faded to none at V_CARCASS (5 m/s), where rolling damps the carcass (multibody and corner models)", "ASSUMED", "N*s/m")
    carcass_slip_max: float = F(0.0, "slip ratio at which a sliding tire stops stretching its carcass near standstill (faded as carcass_cx; 0 = no limit)", "ASSUMED", "-")
    carcass_pressure_exponent: float = F(0.5, "carcass stiffness ~ (p/p_nom)^n", "ASSUMED", "-")
    relaxation_min: float = F(0.04, "lower bound on relaxation length (also keeps the 2 ms multibody step stable)", "", "m")
    sliding_friction_ratio: float = F(0.80, "locked-wheel / peak friction (simple tire model)", "ASSUMED", "-")
    rolling_radius_fraction: float = F(1 / 3, "effective rolling radius Re = R0 - f * vertical deflection", "ASSUMED (Pacejka)", "-")
    patch_length_factor: float = F(0.90, "contact length / geometric chord 2*sqrt(2 R0 dz)", "ASSUMED", "-")
    patch_width_fraction: float = F(0.85, "contact width / tread width", "ASSUMED", "-")
    wheel_inertia_front: Optional[float] = F(None, "spin inertia per front wheel; None = calculated: tire + rim + hub / rotor (fsae_vd.wheel)", "calculated", "kg*m^2")
    wheel_inertia_rear: Optional[float] = F(None, "spin inertia per rear wheel incl. driveline share; None = calculated (fsae_vd.wheel)", "calculated", "kg*m^2")
    driveline_inertia_rear: Optional[float] = F(None, "driveline spin inertia carried by each rear wheel (half-shaft, diff and sprocket share); None = calculated from the powertrain config's parts (fsae_vd.wheel)", "calculated", "kg*m^2")
    # thermal (two nodes: tread surface and carcass)
    thermal: bool = F(True, "track tread / carcass temperature", "", "")
    ambient_temp_C: float = F(25.0, "ambient air temperature", "event day", "C")
    track_temp_C: float = F(35.0, "track surface temperature", "event day", "C")
    start_temp_C: float = F(25.0, "tire (surface and carcass) temperature at the start", "", "C")
    optimum_temp_C: float = F(60.0, "tread temperature of peak grip", "ASSUMED (LC0 window)", "C")
    temp_window_C: float = F(30.0, "temperature offset at which grip has dropped by grip_temp_loss", "ASSUMED", "C")
    grip_temp_loss: float = F(0.15, "fractional grip loss at optimum +/- temp_window", "ASSUMED", "-")
    grip_temp_min: float = F(0.70, "lowest grip factor from temperature", "ASSUMED", "-")
    pressure_ref_temp_C: float = F(50.0, "carcass temperature at which tires.pressure_* were measured", "setup sheet (hot)", "C")
    heat_cap_surface: float = F(600.0, "tread surface layer heat capacity", "ASSUMED", "J/K")
    heat_cap_carcass: float = F(9000.0, "carcass + inflation air heat capacity", "ASSUMED", "J/K")
    g_surface_carcass: float = F(25.0, "surface-carcass conductance", "ASSUMED", "W/K")
    h_air_0: float = F(10.0, "surface-air convection at rest", "ASSUMED", "W/m^2/K")
    h_air_v: float = F(6.0, "surface-air convection gain x v^0.8", "ASSUMED", "W/m^2/K")
    area_air: float = F(0.30, "tread area exposed to air", "ASSUMED", "m^2")
    h_road: float = F(3000.0, "contact patch - road conductance per patch area", "ASSUMED", "W/m^2/K")
    g_carcass_air: float = F(8.0, "carcass - ambient conductance (sidewall, rim)", "ASSUMED", "W/K")
    heat_to_tire_fraction: float = F(0.5, "share of contact sliding power that heats the tire", "ASSUMED", "-")
    hysteresis_coef: float = F(0.010, "carcass hysteresis power / (Fz * v)", "ASSUMED", "-")


@dc.dataclass
class Adjust:
    """Current state of the trackside adjustments (relative to the design / hardpoint file)."""
    camber_shim_front: float = F(0.0, "change in the shim stack at the upper bracket from the pack fitted at the static "
                                      "camber (+ = shims added = more positive camber, - = shims taken out)", "notes", "m")
    camber_shim_rear: float = F(0.0, "", "notes", "m")
    tie_rod_front: float = F(0.0, "tie-rod length change (toe)", "notes", "m")
    tie_rod_rear: float = F(0.0, "rear toe-link length change", "notes", "m")
    pull_rod_front: float = F(0.0, "pull-rod length change (longer = lower)", "notes", "m")
    pull_rod_rear: float = F(0.0, "", "notes", "m")
    wing_setting: Optional[str] = F(None, "name of an entry in aero.settings", "notes", "")


@dc.dataclass
class Adjustability:
    """What the car can physically be set to. A null range means 'not recorded':
    that feature is left out of the setup optimization and reported as missing."""
    spring_rates: list = FL(list, "available spring rates", "notes: 150-400 in steps of 50 (unit assumed lbf/in)", "N/m")
    arb_blades: list = FL(list, "available ARB blade lengths", "B43-45", "m")
    arb_can_disconnect: bool = F(False, "may the ARB be disconnected", "not recorded", "")
    shim_thicknesses: list = FL(list, "individual shim thicknesses", "N: 0.02, 0.03 (in)", "m")
    camber_shim_range: Optional[list] = F(None, "[min, max] change in shim stack relative to baseline (only used when "
                                                 "shims_installed / shims_max are not recorded)", "MISSING", "m")
    shims_installed: list = FL(list, "number of shims of each shim_thicknesses size fitted at the static camber",
                               "Haley 2026-12-04: 3 x 0.020 in + 1 x 0.030 in at -1.25 deg", "")
    shims_max: Optional[int] = F(None, "most shims the upper bracket takes", "Haley 2026-12-04: about 10", "")
    tie_rod_range: Optional[list] = F(None, "[min, max] tie-rod length change", "MISSING", "m")
    tie_rod_step: Optional[float] = F(None, "tie-rod adjustment step (e.g. thread pitch per turn)", "MISSING", "m")
    pull_rod_range: Optional[list] = F(None, "[min, max] pull-rod length change", "MISSING", "m")
    pull_rod_step: Optional[float] = F(None, "pull-rod adjustment step", "MISSING", "m")
    pressure_range: Optional[list] = F(None, "[min, max] hot pressure", "MISSING (factory minimum)", "Pa")
    pressure_step: Optional[float] = F(None, "pressure adjustment step", "MISSING", "Pa")
    wing_settings: list = FL(list, "names of wing settings in aero.settings", "notes / setup sheets", "")


@dc.dataclass
class Events:
    accel_length: float = F(75.0, "acceleration length (FSAE rules)", "rules", "m")
    skidpad_radius: float = F(9.125, "skidpad driven-line radius (15.25 m inner dia + 1.5 m)", "rules", "m")
    skidpad_driven_radius: Optional[float] = F(None, "radius the drivers actually drove (GPS of the logged runs): the "
                                               "circle the grip is calibrated on. None -> skidpad_radius", "LOG", "m")
    autocross_track: Optional[str] = F(None, ".csv (x,y) or (s,curvature), or a logged .xrk/.xrz/.csv", "MISSING", "")
    endurance_track: Optional[str] = F(None, "as above", "MISSING", "")
    endurance_distance: float = F(22000.0, "endurance total distance (FSAE rules)", "rules", "m")
    # best times for scoring (Tmin). None -> inferred or not scored
    tmin_accel: Optional[float] = F(None, "", "", "s")
    tmin_skidpad: Optional[float] = F(None, "", "", "s")
    tmin_autocross: Optional[float] = F(None, "", "", "s")
    tmin_endurance: Optional[float] = F(None, "", "", "s")


@dc.dataclass
class SimSettings:
    ds: float = F(0.5, "distance step", "", "m")
    v_grid_max: float = F(40.0, "max speed of GGV grid", "", "m/s")
    n_v: int = F(30, "GGV speed points", "", "")
    n_ay: int = F(25, "GGV lateral points", "", "")
    limit_tol: float = F(0.0, "GGV limit search: stop halving once the bracket is narrower than this (0: all 40 "
                         "halvings, the reference). Set by a run's fidelity, see web/bridge FIDELITY", "", "m/s^2")
    load_transfer_iterations: int = F(6, "fixed-point iterations for load transfer", "", "")
    cornering_drag: bool = F(True, "tire cornering drag (Fy sin(slip angle)) in the resistance; needs "
                             "tires.cornering_stiffness_per_load or an MF 6.1 tire", "", "")
    max_stability_loss: Optional[float] = F(0.03, "optimizer hard limit: a setup whose least stability margin on any lap "
                                            "((b C_r - a C_f) / (L (C_f + C_r)), tires' cornering stiffness at their loads) "
                                            "is more than this below the car as built is rejected (e.g. aero balance jumping "
                                            "forward under braking). null: no relative limit", "", "-")
    min_stability_margin: Optional[float] = F(None, "optimizer hard limit on the least stability margin itself (absolute; "
                                              "at the friction limit the car as built is already negative under trail "
                                              "braking, so use max_stability_loss unless this is set against the baseline)",
                                              "", "-")
    slip_spread: bool = F(True, "per-axle grip loss when the inner and outer tires run different slip angles "
                          "(Ackermann, static toe, bump steer); needs tires.cornering_stiffness_per_load or an MF 6.1 "
                          "tire", "", "")


@dc.dataclass
class CarConfig:
    name: str = "car"
    mass: Mass = dc.field(default_factory=Mass)
    geometry: Geometry = dc.field(default_factory=Geometry)
    tires: Tires = dc.field(default_factory=Tires)
    tire_dynamics: TireDynamics = dc.field(default_factory=TireDynamics)
    front: Axle = dc.field(default_factory=Axle)
    rear: Axle = dc.field(default_factory=Axle)
    anti: Anti = dc.field(default_factory=Anti)
    steering: Steering = dc.field(default_factory=Steering)
    aero: Aero = dc.field(default_factory=Aero)
    powertrain: Powertrain = dc.field(default_factory=Powertrain)
    brakes: Brakes = dc.field(default_factory=Brakes)
    events: Events = dc.field(default_factory=Events)
    adjust: Adjust = dc.field(default_factory=Adjust)
    adjustability: Adjustability = dc.field(default_factory=Adjustability)
    sim: SimSettings = dc.field(default_factory=SimSettings)

    # ------------------------------------------------------------------ access
    def get(self, path: str):
        obj = self
        for part in path.split("."):
            obj = getattr(obj, part)
        return obj

    def set(self, path: str, value):
        """Set a value by dotted path, e.g. cfg.set('rear.spring_rate', '275 lbf/in').
        A new ambient pressure or temperature also sets the air density (aero.rho) that follows from it."""
        *parents, leaf = path.split(".")
        obj = self
        for part in parents:
            obj = getattr(obj, part)
        if not hasattr(obj, leaf):
            raise AttributeError(f"no config field '{path}'")
        setattr(obj, leaf, _convert(leaf, value))
        a = self.aero
        if obj is a and leaf.startswith("ambient_") and None not in (a.ambient_pressure, a.ambient_temperature_C):
            a.rho = None
            a.rho = a.density()
        return self

    def copy(self) -> "CarConfig":
        return copy.deepcopy(self)

    def require(self, *paths: str, purpose: str = ""):
        """Raise MissingDataError naming every listed field that is None."""
        missing = [p for p in paths if self.get(p) is None]
        if missing:
            raise MissingDataError(
                f"{purpose or 'This analysis'} needs: " + ", ".join(missing)
                + ". Add them to the config file or identify them from logged data.")

    def missing_report(self):
        """List every None field with its note and source tag."""
        rows = []
        for sec in dc.fields(self):
            sub = getattr(self, sec.name)
            if not dc.is_dataclass(sub):
                continue
            for f in dc.fields(sub):
                if getattr(sub, f.name) is None:
                    rows.append((f"{sec.name}.{f.name}", f.metadata.get("note", ""),
                                 f.metadata.get("source", ""), f.metadata.get("unit", "")))
        return rows

    def to_dict(self) -> dict:
        return dc.asdict(self)


# ---------------------------------------------------------------------------
def _convert(key: str, value):
    return parse_quantity(value, angle_field=key.endswith("_deg"),
                          accel_field=key in ("max_decel",))


def _fill(dc_obj, data: dict, where: str):
    names = {f.name: f for f in dc.fields(dc_obj)}
    for k, v in (data or {}).items():
        if k not in names:
            raise KeyError(f"unknown config key '{where}.{k}'")
        cur = getattr(dc_obj, k)
        if dc.is_dataclass(cur):
            _fill(cur, v, f"{where}.{k}")
        elif k == "hardpoints" and v is not None:
            setattr(dc_obj, k, {p: [parse_quantity(c) for c in xy] for p, xy in v.items()})
        elif k == "settings":
            setattr(dc_obj, k, {n: {kk: parse_quantity(vv) for kk, vv in (d or {}).items()} for n, d in (v or {}).items()})
        elif k == "components":
            setattr(dc_obj, k, {n: {kk: _convert(kk, vv) for kk, vv in (d or {}).items()} for n, d in (v or {}).items()})
        elif k == "drs":
            setattr(dc_obj, k, {kk: parse_quantity(vv, accel_field=(kk == "max_ay")) for kk, vv in (v or {}).items()})
        elif k == "lambda_mu_model_ratio":
            setattr(dc_obj, k, {str(n): float(x) for n, x in (v or {}).items() if x is not None})
        elif k == "kt_rates":
            setattr(dc_obj, k, [[parse_quantity(c) for c in row] for row in v])
        else:
            setattr(dc_obj, k, _convert(k, v))


_DICT_VALUED = ("hardpoints", "settings", "components", "drs", "lambda_mu_model_ratio")


def _dotted(d, prefix=""):
    """Dotted keys of the values in a config dict (dict-valued fields count as one value)."""
    for k, v in (d or {}).items():
        if isinstance(v, dict) and k not in _DICT_VALUED:
            yield from _dotted(v, f"{prefix}{k}.")
        else:
            yield f"{prefix}{k}"


def load_config(path: str | Path) -> CarConfig:
    """Load a vehicle config. A file with `base: <other.yaml>` is an OVERLAY: the base file
    (path relative to this one, itself possibly an overlay) is loaded first and only the
    values listed here replace it (e.g. configs/ct18_baseline.yaml on top of ct17_baseline.yaml).
    `confirmed: [dotted.keys]` marks overlay values that are real measurements; the rest are
    placeholders. cfg.overlay records {'base', 'listed', 'confirmed', 'source'} (None if no base)."""
    data = load_yaml(path) or {}
    name = data.pop("name", Path(path).stem)
    base_file = data.pop("base", None)
    confirmed = list(data.pop("confirmed", None) or [])
    if base_file is not None:
        base_file = (Path(path).parent / base_file).resolve()
        cfg = load_config(base_file)
        aero = data.get("aero") or {}
        if "rho" not in aero and ("ambient_pressure" in aero or "ambient_temperature_C" in aero):
            cfg.aero.rho = None                    # re-derive density from the new ambient below
    else:
        cfg = CarConfig()
    cfg.name = name
    _fill(cfg, data, "cfg")
    listed = list(_dotted(data))
    bad = [k for k in confirmed if k not in listed]
    if bad:
        raise KeyError(f"{Path(path).name}: `confirmed` names {bad}, which are not values in this file")
    cfg.overlay = None if base_file is None else {"base": str(base_file), "listed": listed,
                                                  "confirmed": confirmed, "source": str(Path(path).resolve())}
    if cfg.aero.rho is None:                       # density from the measured ambient
        cfg.aero.rho = cfg.aero.density()
    base = Path(path).parent
    # make relative file paths relative to the config file
    for sec, key in [("tires", "ttc_file"), ("tires", "tir_file"), ("aero", "aero_map_file"), ("aero", "attitude_map"), ("powertrain", "torque_curve_file"),
                     ("events", "autocross_track"), ("events", "endurance_track"),
                     ("front", "damper_fv_file"), ("rear", "damper_fv_file"),
                     ("front", "hardpoint_file"), ("rear", "hardpoint_file")]:
        val = getattr(getattr(cfg, sec), key)
        if val and not Path(val).is_absolute():
            setattr(getattr(cfg, sec), key, str((base / val).resolve()))
    return cfg


def _plain(o):
    import numpy as np
    if isinstance(o, dict):
        return {k: _plain(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_plain(v) for v in o]
    if isinstance(o, np.generic):
        return o.item()
    return o


def save_config(cfg: CarConfig, path: str | Path):
    """Write the configuration (SI units) to YAML, e.g. a recommended setup."""
    d = _plain(cfg.to_dict())
    with open(path, "w") as fh:
        yaml.safe_dump(d, fh, sort_keys=False)
