"""Every value of the car you can change, grouped by subsystem, with the unit it is shown in.

A parameter key says where the value lives:

    vd.<section>.<field>              the vehicle-dynamics config (configs/ct17_baseline.yaml), e.g. vd.front.spring_rate
    vd.aero.components.<part>.<key>   one entry of an aero component (front_wing / rear_wing / body)
    vd.aero.drs.<key>                 the DRS what-if
    pt.<section>.<field>              the powertrain config (configs/ct17_powertrain.yaml), e.g. pt.final_drive.rear_sprocket
    susp.<axle>.<what>                the suspension design (fsae_susp): hard-point moves, A-arm angles, upright, rocker, tubes
    special.<what>                    whole-car changes that are not one config value (wings off, added mass, frame stiffness,
                                      track set, tire file)

``SUBSYSTEMS`` holds the curated list per subsystem (what the notebooks show). ``all_params()`` adds every other numeric /
text / switch value of both configs, so nothing the lap simulation reads is out of reach (``find("spring")``).
In the panels a value is typed in the display unit (``Param.unit``); in code, ``Variant`` changes take SI numbers,
strings with units ("300 lbf/in"), or for ``susp.*`` keys millimeters / degrees / kg.
"""
from __future__ import annotations

import dataclasses as dc
import math
from pathlib import Path

from fsae_vd.units import G0, _parse_unit_expr

ROOT = Path(__file__).resolve().parents[1]
AXLES = ("front", "rear")


@dc.dataclass
class Param:
    key: str
    label: str
    unit: str = ""              # display unit (what the box shows and takes)
    scale: float = 1.0          # SI value = display value * scale
    step: float = 0.1
    kind: str = "num"           # num | int | choice | bool | list | text
    options: tuple = ()
    group: str = ""
    note: str = ""

    @property
    def title(self):
        return f"{self.label} [{self.unit}]" if self.unit else self.label

    # display <-> stored
    def to_display(self, v):
        if v is None:
            return None
        if self.kind == "num":
            return float(v) / self.scale
        if self.kind == "int":
            return int(round(float(v)))
        if self.kind == "list":
            return ", ".join(f"{float(x) / self.scale:g}" for x in v)
        return v

    def from_display(self, d):
        """What goes into Variant.changes for a value typed in the display unit."""
        if self.kind == "num":
            return None if d is None else float(d) * self.scale
        if self.kind == "int":
            return int(d)
        if self.kind == "list":
            txt = str(d).strip().strip("[]")
            return [float(x) * self.scale for x in txt.replace(";", ",").split(",") if x.strip()]
        return d


def _sc(unit):
    """SI factor of a display unit."""
    if unit in ("", "-", "%", "deg", "degC", "C", "rpm", "teeth"):
        return {"%": 0.01}.get(unit, 1.0)
    if unit == "g":
        return G0
    if unit == "N*m/deg":            # stiffness per degree -> per radian (the 'deg' unit token is 1 in fsae_vd.units)
        return 180.0 / math.pi
    try:
        return _parse_unit_expr(unit)
    except ValueError:                   # 1/rad, 1/N, W/K ...: stored in the unit shown
        return 1.0


def P(key, label, unit="", step=0.1, kind="num", options=(), note="", scale=None):
    if key.startswith("susp."):          # the suspension design takes mm / deg / kg as they are
        scale = 1.0
    return Param(key, label, unit, _sc(unit) if scale is None else scale, step, kind, tuple(options), "", note)


def axle_pair(tmpl, label, unit="", step=0.1, kind="num", options=(), note=""):
    """The same field on both axles: tmpl has {a} for the axle."""
    return [P(tmpl.format(a=a), f"{a} {label}", unit, step, kind, options, note) for a in AXLES]


# ---------------------------------------------------------------------------------------------- suspension points
try:
    from fsae_susp.design import POINTS, MATERIALS, MEMBERS
except Exception:                       # keep the catalog importable on its own
    POINTS, MATERIALS, MEMBERS = {}, {}, ()

POINT_GROUPS = {
    "lower A-arm": ("CHAS_LowFor", "CHAS_LowAft", "UPRI_LowPnt"),
    "upper A-arm": ("CHAS_UppFor", "CHAS_UppAft", "UPRI_UppPnt"),
    "tie rod / toe link": ("CHAS_TiePnt", "UPRI_TiePnt"),
    "pull / push rod and rocker": ("NSMA_PPAttPnt", "ROCK_RodPnt", "ROCK_CoiPnt", "CHAS_RocPiv", "CHAS_RocAxi", "CHAS_AttPnt"),
    "anti-roll bar": ("NSMA_UBarAttPnt", "UBAR_AttPnt", "CHAS_PivPnt"),
}


def point_moves(axles=AXLES, groups=None):
    """susp.<axle>.move.<POINT>.d<x|y|z> [mm] for the points of the chosen groups (all by default)."""
    out = []
    for a in axles:
        for g, pts in POINT_GROUPS.items():
            if groups and g not in groups:
                continue
            for p in pts:
                what = POINTS.get(p, ("", p))[1]
                for d, word in (("dx", "forward"), ("dy", "outboard"), ("dz", "up")):
                    prm = P(f"susp.{a}.move.{p}.{d}", f"{a} {p} {d} ({word}) - {what}", "mm", 1.0)
                    prm.group = f"{a} {g}"
                    out.append(prm)
    return out


def _grp(name, params):
    for p in params:
        if not p.group:
            p.group = name
    return params


# ---------------------------------------------------------------------------------------------- subsystems
def _mass():
    return (_grp("whole car", [
        P("vd.mass.mass_no_driver", "car mass without driver", "kg", 0.5),
        P("vd.mass.driver_mass", "driver mass", "kg", 1.0),
        P("vd.mass.front_weight_fraction", "front weight", "%", 0.5),
        P("vd.mass.left_weight_fraction", "left weight", "%", 0.5),
        P("vd.mass.cg_height", "CG height", "in", 0.1),
    ]) + _grp("unsprung", [
        P("vd.mass.unsprung_mass_front", "unsprung mass per front corner", "kg", 0.1),
        P("vd.mass.unsprung_mass_rear", "unsprung mass per rear corner", "kg", 0.1),
        P("vd.mass.unsprung_cg_height", "unsprung CG height", "in", 0.1),
    ]) + _grp("add / remove a part (moves mass, CG and weight split)", [
        P("special.added_mass.kg", "mass added (negative = removed)", "kg", 0.5),
        P("special.added_mass.x", "its position behind the front axle", "in", 1.0),
        P("special.added_mass.z", "its height above the ground", "in", 0.5),
    ]) + _grp("wheelbase and track", [
        P("vd.geometry.wheelbase", "wheelbase", "in", 0.5),
        P("vd.geometry.track_front", "front track", "in", 0.5),
        P("vd.geometry.track_rear", "rear track", "in", 0.5),
    ]) + _grp("transient only (multibody)", [
        P("vd.mass.yaw_inertia", "yaw inertia", "kg*m^2", 1.0),
        P("vd.mass.roll_inertia", "roll inertia", "kg*m^2", 1.0),
        P("vd.mass.pitch_inertia", "pitch inertia", "kg*m^2", 1.0),
    ]))


def _hardpoints():
    arms = []
    for a in AXLES:
        arms += _grp(f"{a} A-arms (whole-arm changes)", [
            P(f"susp.{a}.lower_arm_angle", f"{a} lower A-arm included angle", "deg", 1.0,
              note="slides the frame pickups along the arm's pivot axis: wheel motion unchanged, leg loads and mass change"),
            P(f"susp.{a}.upper_arm_angle", f"{a} upper A-arm included angle", "deg", 1.0),
            P(f"susp.{a}.lower_arm_inboard.dz", f"{a} lower A-arm, both frame pickups up", "mm", 1.0),
            P(f"susp.{a}.upper_arm_inboard.dz", f"{a} upper A-arm, both frame pickups up", "mm", 1.0),
            P(f"susp.{a}.lower_arm_inboard.dy", f"{a} lower A-arm, both frame pickups outboard", "mm", 1.0),
            P(f"susp.{a}.upper_arm_inboard.dy", f"{a} upper A-arm, both frame pickups outboard", "mm", 1.0),
        ])
    upr = []
    for a in AXLES:
        upr += _grp(f"{a} upright and wheel", [
            P(f"susp.{a}.kpi", f"{a} kingpin inclination", "deg", 0.5),
            P(f"susp.{a}.caster", f"{a} caster", "deg", 0.5),
            P(f"susp.{a}.camber", f"{a} static camber", "deg", 0.25),
            P(f"susp.{a}.toe", f"{a} static toe (+ in)", "deg", 0.05),
            P(f"susp.{a}.half_track", f"{a} half track (arms lengthen with it)", "mm", 5.0),
        ])
    return arms + upr + point_moves()


def _rods_rockers():
    out = []
    for a in AXLES:
        out += _grp(f"{a} rod and rocker", [
            P(f"susp.{a}.rod_type", f"{a} rod type", kind="choice", options=("pull", "push")),
            P(f"susp.{a}.rod_angle", f"{a} rod angle from vertical", "deg", 1.0),
            P(f"susp.{a}.rod_arm", f"{a} rocker rod arm", "mm", 1.0),
            P(f"susp.{a}.damper_arm", f"{a} rocker damper arm", "mm", 1.0),
            P(f"susp.{a}.rocker_angle", f"{a} angle between rocker arms", "deg", 1.0),
            P(f"susp.{a}.rocker.dx", f"{a} whole rocker forward", "mm", 1.0),
            P(f"susp.{a}.rocker.dy", f"{a} whole rocker outboard", "mm", 1.0),
            P(f"susp.{a}.rocker.dz", f"{a} whole rocker up", "mm", 1.0),
        ])
    return out


def _springs():
    out = []
    for a in AXLES:
        out += _grp(f"{a} spring and damper", [
            P(f"vd.{a}.spring_rate", f"{a} spring rate", "lbf/in", 25.0),
            P(f"vd.{a}.spring_preload", f"{a} spring preload", "in", 0.05),
            P(f"vd.{a}.damping_ratio_bump", f"{a} damping ratio, bump", "", 0.05),
            P(f"vd.{a}.damping_ratio_rebound", f"{a} damping ratio, rebound", "", 0.05),
            P(f"vd.{a}.damper_stroke_available", f"{a} damper stroke", "mm", 1.0),
            P(f"vd.{a}.ride_height", f"{a} ride height", "in", 0.125),
        ])
        out += _grp(f"{a} anti-roll bar", [
            P(f"vd.{a}.arb_blade_length", f"{a} ARB blade length", "in", 0.1),
            P(f"vd.{a}.arb_torsion_length", f"{a} ARB torsion length", "in", 0.5),
            P(f"vd.{a}.arb_od", f"{a} ARB tube OD", "mm", 0.5),
            P(f"vd.{a}.arb_id", f"{a} ARB tube ID", "mm", 0.5),
            P(f"vd.{a}.arb_roll_stiffness", f"{a} ARB roll stiffness override (at the wheels)", "N*m/deg", 10.0, scale=1.0),
        ])
    out += _grp("anti geometry (used when the hard points do not set it)", [
        P("vd.anti.anti_dive", "anti-dive", "%", 5.0),
        P("vd.anti.anti_lift", "anti-lift", "%", 5.0),
        P("vd.anti.anti_squat", "anti-squat", "%", 5.0),
    ])
    return out


def _members():
    out = []
    mats = tuple(MATERIALS) or ("steel",)
    for a in AXLES:
        for m in (MEMBERS or ("lower_arm", "upper_arm", "tie_rod", "rod")):
            out += _grp(f"{a} tubes", [
                P(f"susp.{a}.member.{m}.od", f"{a} {m.replace('_', ' ')} OD", "mm", 0.5),
                P(f"susp.{a}.member.{m}.wall", f"{a} {m.replace('_', ' ')} wall", "mm", 0.1),
                P(f"susp.{a}.member.{m}.material", f"{a} {m.replace('_', ' ')} material", kind="choice", options=mats),
            ])
        out += _grp(f"{a} upright", [P(f"susp.{a}.upright_mass_change", f"{a} wheel assembly mass change per corner", "kg", 0.05)])
    return out


def _tir_files():
    return tuple(str(p.relative_to(ROOT)) for p in sorted((ROOT / "data" / "ttc").glob("*.tir")))


def _tires():
    return (_grp("grip and model", [
        P("vd.tires.lambda_mu", "grip scale (track / rig)", "", 0.01, note="calibrated to the skidpad; change it to ask 'what if the tires had x % more grip'"),
        P("vd.tires.model", "tire model", kind="choice", options=("mf61", "pacejka_simple")),
        P("special.tir_file", "MF 6.1 .tir file", kind="choice", options=_tir_files()),
        P("vd.tires.mux_over_muy", "longitudinal / lateral grip ratio", "", 0.02),
        P("vd.tires.cornering_stiffness_per_load", "cornering stiffness / load", "1/rad", 1.0),
    ]) + _grp("size and pressure", [
        P("vd.tires.tire_radius", "tire radius", "in", 0.1),
        P("vd.tires.width", "tread width", "in", 0.25),
        P("vd.tires.pressure_front", "front hot pressure", "psi", 0.5),
        P("vd.tires.pressure_rear", "rear hot pressure", "psi", 0.5),
    ]) + _grp("simple tire model (tire model = pacejka_simple)", [
        P("vd.tires.mu0", "peak mu at reference load", "", 0.02),
        P("vd.tires.mu_fz", "load sensitivity", "1/N", 1e-5),
        P("vd.tires.fz0", "reference load", "N", 50.0),
        P("vd.tires.gamma_opt_deg", "camber of peak grip", "deg", 0.25),
        P("vd.tires.k_gamma", "grip loss per deg^2 off that camber", "1/deg^2", 0.001),
    ]) + _grp("rolling resistance", [
        P("vd.tires.rolling_resistance", "rolling resistance Crr", "", 0.002),
        P("pt.resistance.assumed_Crr", "Crr used when the above is empty", "", 0.002),
    ]) + _grp("tire dynamics and temperature (detail tab; transient models)", [
        P("vd.tire_dynamics.optimum_temp_C", "tread temperature of peak grip", "degC", 5.0),
        P("vd.tire_dynamics.temp_window_C", "temperature window", "degC", 5.0),
        P("vd.tire_dynamics.grip_temp_loss", "grip loss at the window edge", "", 0.01),
        P("vd.tire_dynamics.start_temp_C", "start temperature", "degC", 5.0),
        P("vd.tire_dynamics.track_temp_C", "track temperature", "degC", 5.0),
        P("vd.tire_dynamics.ambient_temp_C", "air temperature", "degC", 5.0),
        P("vd.tire_dynamics.slip_stiffness_per_load", "slip stiffness / load", "", 1.0),
        P("vd.tire_dynamics.carcass_kx", "carcass stiffness, longitudinal", "kN/m", 5.0),
        P("vd.tire_dynamics.carcass_ky", "carcass stiffness, lateral", "kN/m", 5.0),
        P("vd.tire_dynamics.sliding_friction_ratio", "locked / peak friction", "", 0.02),
        P("vd.tire_dynamics.wheel_inertia_front", "front wheel spin inertia", "kg*m^2", 0.01),
        P("vd.tire_dynamics.wheel_inertia_rear", "rear wheel spin inertia", "kg*m^2", 0.01),
    ]))


def _aero():
    out = _grp("whole car", [
        P("vd.aero.calib_ClA", "ClA (downforce x area)", "m^2", 0.05),
        P("vd.aero.calib_CdA", "CdA (drag x area)", "m^2", 0.05),
        P("vd.aero.calib_front_axle_share", "aero load on the front axle", "%", 1.0),
        P("vd.aero.model", "aero model", kind="choice", options=("components", "constant")),
        P("special.wings_off", "wings off (body only)", kind="bool"),
        P("vd.aero.drs.enabled", "DRS (what-if)", kind="bool"),
        P("vd.aero.drs.max_ay", "DRS open below lateral", "g", 0.05),
    ]) + _grp("air", [
        P("vd.aero.ambient_pressure", "ambient pressure", "kPa", 0.5),
        P("vd.aero.ambient_temperature_C", "ambient temperature", "degC", 2.0),
    ])
    for part, nice in (("front_wing", "front wing"), ("rear_wing", "rear wing"), ("body", "body")):
        rows = [P(f"vd.aero.components.{part}.cfd_downforce", f"{nice} CFD downforce (sets the split)", "lbf", 1.0),
                P(f"vd.aero.components.{part}.cfd_drag", f"{nice} CFD drag", "lbf", 1.0),
                P(f"vd.aero.components.{part}.z", f"{nice} drag-line height", "in", 0.5),
                P(f"vd.aero.components.{part}.dClA_dalpha", f"{nice} ClA per deg of pitch", "m^2", 0.005),
                P(f"vd.aero.components.{part}.yaw_drag_10deg", f"{nice} drag rise at 10 deg yaw", "", 0.01)]
        if part != "body":
            rows += [P(f"vd.aero.components.{part}.x_from_front_axle", f"{nice} position ahead of the front axle", "in", 1.0),
                     P(f"vd.aero.components.{part}.span", f"{nice} span", "in", 0.5),
                     P(f"vd.aero.components.{part}.yaw_loss_10deg", f"{nice} downforce lost at 10 deg yaw", "", 0.01),
                     P(f"vd.aero.components.{part}.mass", f"{nice} mass", "lb", 0.5)]
        if part == "front_wing":
            rows += [P("vd.aero.components.front_wing.ground_clearance", "front wing ground clearance", "in", 0.25),
                     P("vd.aero.components.front_wing.chord", "front wing main chord", "mm", 10.0)]
        out += _grp(nice, rows)
    return out


def _engine():
    return (_grp("engine", [
        P("pt.engine.torque_scale", "torque scale (tune)", "", 0.01, note="0.932 = the 2026 logs over the dyno curve; endurance tune x 0.973"),
        P("pt.engine.rev_limit", "rev limit", "rpm", 100, kind="int"),
        P("pt.engine.launch_rpm", "launch rpm", "rpm", 100, kind="int"),
        P("pt.engine.min_drive_rpm", "lowest usable rpm", "rpm", 100, kind="int"),
        P("pt.engine.compression_ratio", "compression ratio", "", 0.1),
        P("pt.engine.eta_indicated", "indicated efficiency", "", 0.01),
        P("pt.engine.lambda_wot", "lambda at full throttle", "", 0.01),
        P("pt.engine.lambda_part", "lambda at part load", "", 0.01),
        P("pt.engine.ve", "VE table (at the VE rpm points)", kind="list"),
        P("pt.engine.ve_rpm", "VE table rpm points", "rpm", kind="list"),
        P("pt.engine.fmep_a", "friction MEP constant [kPa]", "", 1.0),
        P("pt.engine.fmep_b", "friction MEP per piston speed [kPa/(m/s)]", "", 0.5),
        P("pt.engine.fmep_c", "friction MEP per piston speed^2 [kPa/(m/s)^2]", "", 0.05),
        P("pt.engine.exhaust_back_pressure", "exhaust back pressure", "kPa", 1.0),
        P("pt.engine.crank_inertia", "crank inertia", "kg*m^2", 0.001),
        P("pt.engine.overrun_fuel_cut", "overrun fuel cut", kind="bool"),
        P("pt.engine.fuel_scale", "fuel flow scale", "", 0.01),
    ]) + _grp("intake and exhaust tuning", [
        P("pt.intake.restrictor_diameter", "restrictor diameter", "mm", 0.5),
        P("pt.intake.restrictor_cd", "restrictor discharge coefficient", "", 0.01),
        P("pt.intake.diffuser_recovery", "diffuser pressure recovery", "", 0.05),
        P("pt.intake.plenum_volume", "plenum volume", "L", 0.25),
        P("pt.intake.loss_coef", "filter + throttle loss coefficient [Pa/(kg/s)^2]", "", 100.0),
        P("pt.engine.intake_runner_length", "intake runner length", "in", 0.25),
        P("pt.engine.exhaust_primary_length", "exhaust primary length", "mm", 10.0),
        P("pt.engine.tuning_amplitude", "VE gain of one tuned wave", "", 0.01),
    ]) + _grp("fuel and air", [
        P("pt.fuel.type", "fuel", kind="choice", options=("gasoline", "e85")),
        P("pt.fuel.start_fill", "fuel at the start", "L", 0.1),
        P("pt.ambient.pressure", "ambient pressure", "kPa", 0.5),
        P("pt.ambient.temperature", "ambient temperature", "degC", 2.0),
        P("pt.ambient.intake_temp_rise", "intake air above ambient", "degC", 1.0),
    ]))


def _drivetrain():
    return (_grp("gearing", [
        P("pt.final_drive.front_sprocket", "front sprocket", "teeth", 1, kind="int"),
        P("pt.final_drive.rear_sprocket", "rear sprocket", "teeth", 1, kind="int"),
        P("pt.gearbox.primary_ratio", "primary ratio", "", 0.01),
        P("pt.gearbox.gear_ratios", "gear ratios 1st..6th", kind="list"),
        P("pt.gearbox.shift_rpm", "upshift rpm (empty / 0 = best)", "rpm", 100),
        P("pt.gearbox.lowest_running_gear", "lowest gear after the launch", "", 1, kind="int"),
        P("pt.gearbox.upshift_time", "upshift time", "ms", 5.0),
    ]) + _grp("differential", [
        P("pt.differential.type", "differential", kind="choice", options=("drexler", "open", "spool", "ideal")),
        P("pt.differential.preload", "preload", "N*m", 5.0),
        P("pt.differential.drive_ramp_deg", "drive ramp angle", "deg", 5.0),
        P("pt.differential.coast_ramp_deg", "coast ramp angle", "deg", 5.0),
        P("pt.differential.friction_faces", "friction faces", "", 1, kind="int"),
        P("pt.differential.plate_mu", "plate friction", "", 0.01),
        P("pt.differential.efficiency", "efficiency", "", 0.005),
    ]) + _grp("losses and inertia", [
        P("pt.gearbox.primary_efficiency", "primary gear efficiency", "", 0.005),
        P("pt.gearbox.mesh_efficiency", "gear mesh efficiency", "", 0.005),
        P("pt.gearbox.loss_scale", "all driveline losses x", "", 0.05),
        P("pt.final_drive.chain_artic_coef", "chain articulation loss coefficient", "", 0.01),
        P("pt.halfshaft.cv_angle_deg", "CV joint angle", "deg", 1.0),
        P("pt.halfshaft.cv_efficiency", "CV joint efficiency", "", 0.001),
        P("pt.clutch.torque_capacity", "clutch torque capacity", "N*m", 5.0),
        P("pt.clutch.inertia", "clutch inertia", "kg*m^2", 0.001),
        P("pt.gearbox.output_inertia", "gearbox output inertia", "kg*m^2", 0.001),
        P("pt.final_drive.sprocket_inertia", "rear sprocket + diff carrier inertia", "kg*m^2", 0.001),
        P("pt.differential.inertia", "differential inertia", "kg*m^2", 0.001),
        P("pt.wheels.rear_corner_inertia", "rear corner inertia", "kg*m^2", 0.01),
        P("pt.wheels.front_corner_inertia", "front corner inertia", "kg*m^2", 0.01),
        P("pt.wheels.rolling_radius_factor", "rolling radius / tire radius", "", 0.005),
        P("pt.wheels.bearing_drag", "bearing drag per wheel", "N*m", 0.05),
        P("pt.wheels.slip_stiffness_per_load", "longitudinal slip stiffness / load", "", 1.0),
    ]))


def _cooling():
    return (_grp("radiator and fan", [
        P("pt.cooling.ua_ref", "radiator UA at reference flow", "W/K", 50.0),
        P("pt.cooling.air_flow_ref", "reference air flow", "m^3/s", 0.05),
        P("pt.cooling.duct_ratio", "core face speed / car speed", "", 0.05),
        P("pt.cooling.core_width", "core width", "mm", 10.0),
        P("pt.cooling.core_height", "core height", "mm", 10.0),
        P("pt.cooling.fan_flow", "fan flow", "m^3/s", 0.02),
        P("pt.cooling.fan_on_temp", "fan on", "degC", 1.0),
        P("pt.cooling.fan_off_temp", "fan off", "degC", 1.0),
    ]) + _grp("coolant, pump, engine heat", [
        P("pt.cooling.thermostat_open", "thermostat opens", "degC", 1.0),
        P("pt.cooling.thermostat_full", "thermostat fully open", "degC", 1.0),
        P("pt.cooling.pump_type", "pump", kind="choice", options=("electric", "mechanical")),
        P("pt.cooling.pump_flow", "electric pump flow [L/min]", "", 5.0),
        P("pt.cooling.heat_to_coolant", "fuel energy to coolant", "", 0.01),
        P("pt.cooling.heat_to_oil", "fuel energy to oil", "", 0.01),
        P("pt.cooling.thermal_mass_coolant", "coolant + block thermal mass", "J/K", 1000.0),
        P("pt.cooling.thermal_mass_oil", "oil thermal mass", "J/K", 500.0),
        P("pt.cooling.oil_to_coolant_ua", "oil-to-water cooler UA", "W/K", 25.0),
        P("pt.cooling.start_temp", "coolant at the start", "degC", 5.0),
        P("pt.engine.derate_start_temp", "ECU starts pulling timing at", "degC", 1.0),
        P("pt.engine.derate_per_degC", "torque lost per degC above that", "", 0.001),
    ]) + _grp("12 V electrical", [
        P("pt.electrical.alternator_max_power", "alternator max power", "W", 10.0),
        P("pt.electrical.alternator_efficiency", "alternator efficiency", "", 0.05),
        P("pt.electrical.alternator_drag", "alternator drag", "N*m", 0.05),
        P("pt.electrical.battery_capacity_ah", "battery capacity [Ah]", "", 0.2),
        P("pt.electrical.start_soc", "battery charge at the start", "", 0.05),
        P("pt.cooling.fan_power", "fan power", "W", 5.0),
    ]))


def _brakes():
    return (_grp("balance and limit", [
        P("vd.brakes.front_bias", "front brake force share", "%", 1.0),
        P("vd.brakes.max_decel", "deceleration cap (empty = tire limited)", "g", 0.05),
        P("vd.brakes.rear_pressure_ratio", "rear / front line pressure", "", 0.02),
        P("vd.brakes.rear_pressure_offset", "rear line pressure at zero front", "bar", 0.1),
    ]) + _grp("hardware", [
        P("vd.brakes.torque_per_bar_front", "front torque per wheel per bar", "N*m/bar", 0.1),
        P("vd.brakes.torque_per_bar_rear", "rear torque per wheel per bar", "N*m/bar", 0.1),
        P("vd.brakes.piston_area_front", "front piston area (one pad)", "mm^2", 10.0),
        P("vd.brakes.piston_area_rear", "rear piston area (one pad)", "mm^2", 10.0),
        P("vd.brakes.pad_mu", "pad friction", "", 0.02),
        P("vd.brakes.rotor_radius_front", "front effective rotor radius", "mm", 1.0),
        P("vd.brakes.rotor_radius_rear", "rear effective rotor radius", "mm", 1.0),
    ]) + _grp("rotor temperature", [
        P("vd.brakes.rotor_mass_front", "front rotor mass", "kg", 0.02),
        P("vd.brakes.rotor_mass_rear", "rear rotor mass", "kg", 0.02),
        P("vd.brakes.rotor_area_front", "front rotor cooled area", "m^2", 0.002),
        P("vd.brakes.rotor_specific_heat", "rotor specific heat [J/(kg K)]", "", 10.0),
        P("vd.brakes.rotor_heat_fraction", "heat into the rotor", "", 0.02),
        P("vd.brakes.rotor_emissivity", "rotor emissivity", "", 0.05),
        P("vd.brakes.rotor_h0", "rotor convection at rest", "", 1.0),
        P("vd.brakes.rotor_h1", "rotor convection speed term", "", 1.0),
    ]) + _grp("pedal box", [
        P("vd.brakes.master_cylinder_area_front", "front master cylinder area", "mm^2", 10.0),
        P("vd.brakes.master_cylinder_area_rear", "rear master cylinder area", "mm^2", 10.0),
        P("vd.brakes.pedal_ratio", "pedal ratio", "", 0.1),
        P("vd.brakes.balance_bar_front", "balance bar front share", "%", 1.0),
    ]) + _grp("engine braking / regen", [
        P("vd.powertrain.regen_fraction", "braking energy recovered (EV)", "", 0.05),
    ]))


def _frame():
    return _grp("frame", [
        P("special.frame_stiffness", "frame torsional stiffness (0 = rigid)", "N*m/deg", 100.0,
          note="a soft frame pulls the load-transfer split towards the weight split"),
        P("special.added_mass.kg", "frame mass change", "kg", 0.5),
        P("special.added_mass.x", "its position behind the front axle", "in", 1.0),
        P("special.added_mass.z", "its height above the ground", "in", 0.5),
        P("vd.mass.cg_height", "car CG height", "in", 0.1),
    ])


def _steering():
    return _grp("steering", [
        P("vd.steering.ackermann_fraction", "Ackermann", "%", 5.0),
        P("vd.steering.steer_ratio", "steering ratio", "", 0.1),
        P("vd.steering.steering_arm", "steering arm", "mm", 1.0),
        P("vd.steering.pinion_radius", "pinion radius", "in", 0.05),
        P("vd.steering.rack_efficiency", "rack efficiency", "", 0.02),
        P("vd.steering.ujoint_efficiency", "U-joint efficiency", "", 0.02),
        P("vd.steering.ujoint_angle_deg", "U-joint angle", "deg", 1.0),
        P("vd.steering.wheel_radius", "steering wheel radius", "in", 0.25),
    ]) + _grp("alignment (trackside)", [
        P("vd.front.static_toe_deg", "front static toe", "deg", 0.05),
        P("vd.rear.static_toe_deg", "rear static toe", "deg", 0.05),
        P("vd.front.static_camber_deg", "front static camber", "deg", 0.25),
        P("vd.rear.static_camber_deg", "rear static camber", "deg", 0.25),
        P("vd.adjust.camber_shim_front", "front camber shim", "in", 0.01),
        P("vd.adjust.camber_shim_rear", "rear camber shim", "in", 0.01),
        P("vd.adjust.tie_rod_front", "front tie-rod length change", "mm", 0.5),
        P("vd.adjust.tie_rod_rear", "rear toe-link length change", "mm", 0.5),
        P("vd.adjust.pull_rod_front", "front pull-rod length change", "mm", 0.5),
        P("vd.adjust.pull_rod_rear", "rear pull-rod length change", "mm", 0.5),
    ])


def _track_sets():
    try:
        from fsae_vd.track_sets import list_track_sets
        ts = list_track_sets()
        return tuple(ts["track_set"]) if hasattr(ts, "columns") else tuple(ts)
    except Exception:
        return ("ic_2026",)


def _events():
    return _grp("tracks", [
        P("special.track_set", "track set", kind="choice", options=_track_sets()),
        P("vd.events.accel_length", "acceleration length", "m", 1.0),
        P("vd.events.skidpad_radius", "skidpad radius", "m", 0.1),
        P("vd.events.endurance_distance", "endurance distance", "km", 0.5),
    ]) + _grp("scoring", [
        P("vd.events.tmin_accel", "fastest acceleration (Tmin)", "s", 0.05),
        P("vd.events.tmin_skidpad", "fastest skidpad (Tmin)", "s", 0.05),
        P("vd.events.tmin_autocross", "fastest autocross (Tmin)", "s", 0.5),
        P("vd.events.tmin_endurance", "fastest endurance (Tmin)", "s", 5.0),
        P("pt.scoring.co2_min_per_lap", "lowest CO2 per lap (efficiency)", "kg", 0.005),
        P("pt.scoring.ef_min", "efficiency factor of the worst team", "", 0.01),
        P("pt.scoring.ef_max", "best efficiency factor", "", 0.01),
    ]) + _grp("solver", [
        P("vd.sim.ds", "distance step", "m", 0.1),
        P("vd.sim.n_v", "GGV speed points", "", 1, kind="int"),
        P("vd.sim.n_ay", "GGV lateral points", "", 1, kind="int"),
        P("vd.sim.load_transfer_iterations", "load-transfer iterations", "", 1, kind="int"),
        P("vd.sim.cornering_drag", "tire cornering drag", kind="bool"),
    ])


SUBSYSTEMS = {
    "mass_cg": ("Mass, CG, wheelbase and track", _mass),
    "suspension_geometry": ("Suspension geometry: A-arms, hard points, upright", _hardpoints),
    "rods_rockers": ("Pull / push rods and rockers", _rods_rockers),
    "springs_dampers_arb": ("Springs, dampers, anti-roll bars, anti geometry", _springs),
    "members": ("Suspension tubes, materials, upright mass", _members),
    "tires": ("Tires", _tires),
    "aero": ("Aerodynamics", _aero),
    "engine": ("Engine, intake, fuel", _engine),
    "drivetrain": ("Gearing, differential, driveline", _drivetrain),
    "cooling_electrical": ("Cooling and 12 V electrical", _cooling),
    "brakes": ("Brakes", _brakes),
    "frame": ("Frame", _frame),
    "steering_alignment": ("Steering and alignment", _steering),
    "events_scoring": ("Events, tracks, scoring, solver", _events),
}


def subsystem(name) -> list:
    """The curated parameters of one subsystem (fresh Param objects)."""
    if name not in SUBSYSTEMS:
        raise KeyError(f"subsystems: {', '.join(SUBSYSTEMS)}")
    return mark_effect(SUBSYSTEMS[name][1]())


# ---------------------------------------------------------------------------------------------- everything else
def _auto(obj, prefix, group):
    """Every other field, shown in the unit it is stored in (scale 1: what you type is what the config gets)."""
    out = []
    for f in dc.fields(obj):
        v = getattr(obj, f.name)
        key = f"{prefix}.{f.name}"
        if dc.is_dataclass(v):
            out += _auto(v, key, f"{group} / {f.name}" if group else f.name)
            continue
        if isinstance(v, dict) or f.name in ("name", "hardpoints"):
            continue
        unit = (f.metadata.get("unit", "") if f.metadata else "").strip()
        if isinstance(v, bool):
            kind = "bool"
        elif isinstance(v, int):
            kind = "int"
        elif isinstance(v, (list, tuple)):
            if not v or not all(isinstance(x, (int, float)) for x in v):
                continue
            kind = "list"
        elif isinstance(v, str):
            kind = "text"
        elif isinstance(v, (float, type(None))):
            kind = "num"
        else:
            continue
        note = f.metadata.get("note", "") if f.metadata else ""
        out.append(Param(key, f"{f.name}: {note}" if note else f.name, unit, 1.0, 0.1, kind, (), group or prefix, ""))
    return out


def all_params(cfg=None, ptc=None) -> list:
    """Every parameter: the curated ones of every subsystem, then every other field of both configs."""
    if cfg is None or ptc is None:
        import fsae_vd as vd
        from fsae_pt.config import load_pt_config
        cfg = cfg or vd.load_config(ROOT / "configs" / "ct17_baseline.yaml")
        ptc = ptc or load_pt_config(ROOT / "configs" / "ct17_powertrain.yaml")
    seen, out = set(), []
    for name in SUBSYSTEMS:
        for p in subsystem(name):
            if p.key not in seen:
                seen.add(p.key)
                out.append(p)
    for p in _auto(cfg, "vd", "") + _auto(ptc, "pt", ""):
        if p.key not in seen:
            seen.add(p.key)
            p.group = "all values / " + p.group
            out.append(p)
    return mark_effect(out)


def find(text, cfg=None, ptc=None) -> list:
    """Parameters whose key or label contains ``text`` (case-insensitive)."""
    t = text.lower()
    return [p for p in all_params(cfg, ptc) if t in p.key.lower() or t in p.label.lower()]


def table(params) -> "pd.DataFrame":
    import pandas as pd
    return pd.DataFrame([{"key": p.key, "label": p.label, "unit": p.unit, "kind": p.kind, "group": p.group, "note": p.note}
                         for p in params]).set_index("key")


# ---------------------------------------------------------------------------------------------- does it move the lap?
_WHY_NOT = {
    "vd.tire_dynamics.": "tire dynamics / temperature: transient and detail models only, not the quasi-steady lap",
    "vd.brakes.": "brake hardware: brake balance and rotor temperature (detail tab); the lap is tire-limited",
    "damping_ratio": "dampers: quasi-steady lap has no damper rates (multibody only)",
    "vd.steering.": "steering hardware: steering effort only",
    "pt.cooling.": "cooling: only matters once the coolant passes the derate temperature (endurance)",
    "pt.engine.derate": "derate: only matters once the coolant passes the derate temperature",
    "vd.front.rocker": "set by the hard-point files: change the rocker in 'Pull / push rods and rockers'",
    "vd.rear.rocker": "set by the hard-point files: change the rocker in 'Pull / push rods and rockers'",
    "motion_ratio": "set by the hard-point files (use_hardpoint_motion_ratio)",
    "roll_center_height": "set by the hard-point files (use_hardpoint_rc)",
    "fvsa_length": "set by the hard-point files",
    "vd.anti.": "set by the hard-point files (use_hardpoint_anti)",
    "caster_deg": "set by the hard-point files: change it in 'Suspension geometry'",
    "kpi_deg": "set by the hard-point files: change it in 'Suspension geometry'",
    "pt.scoring.": "efficiency scoring constants: no change while efficiency scores 0",
    "pt.electrical.": "12 V system: battery state only",
    "pt.fuel.": "fuel load: tank / start fill do not change the car's mass in the model",
}


def lap_effect() -> dict:
    """{key: 'yes' | 'no' | 'error'} from fsae_compare/lap_effect.csv (tools/checks/audit_lap_effect.py)."""
    import csv
    p = Path(__file__).with_name("lap_effect.csv")
    if not p.exists():
        return {}
    with open(p) as f:
        return {r["key"]: r["moves_lap"] for r in csv.DictReader(f)}


def why_no_effect(key):
    for k, why in _WHY_NOT.items():
        if k in key:
            return why
    return "no change to any event time or score when nudged 10 % on the car as built"


def mark_effect(params):
    """Add 'does not move the quasi-steady lap: <why>' to the note of every parameter the audit found inert."""
    eff = lap_effect()
    for p in params:
        if eff.get(p.key) == "no" and "NO LAP EFFECT" not in p.note:
            p.note = (f"NO LAP EFFECT on the car as built ({why_no_effect(p.key)})" + (f"; {p.note}" if p.note else ""))
    return params
