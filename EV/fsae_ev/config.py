"""EV configuration: the electric powertrain file, the vehicle overlay on the IC car,
and the table that says which inputs are still placeholders.

    cfg, evc, bcfg, status = load_car()          # EV/configs/ct17ev_*.yaml + the accumulator config
    evc.set("drivetrain.rear_sprocket", 40)       # change anything
    cfg.set("mass.mass_no_driver", "245 kg")
"""
from __future__ import annotations

import copy
import dataclasses as dc
from pathlib import Path
from typing import Optional

import pandas as pd
import yaml

from ._paths import EV_ROOT, LAPSIM_ROOT  # noqa: F401  (sets the import path)

import fsae_vd as vd
from fsae_vd.units import parse_quantity
from fsae_pt.config import Differential as DifferentialCfg, Wheels as WheelsCfg
from fsae_vd.yamlfile import load_yaml

_TEXT = {"name", "type", "model", "config_file", "sag_branches", "torque_curve_file", "layout"}
LAYOUTS = ("single", "rear_hub", "awd_hub")     # drivetrain.layout -> (front motors, rear motors)
LAYOUT_MOTORS = {"single": (0, 1), "rear_hub": (0, 2), "awd_hub": (2, 2)}
LAYOUT_NAMES = {"single": "one motor, chain, differential (rear drive)", "rear_hub": "two rear hub motors",
                "awd_hub": "four hub motors (all-wheel drive)"}
VEHICLE_FILE = EV_ROOT / "configs" / "ct17ev_vehicle.yaml"
POWERTRAIN_FILE = EV_ROOT / "configs" / "ct17ev_powertrain.yaml"
TRACK_SET = EV_ROOT / "configs" / "tracks" / "ev_2026.yaml"


@dc.dataclass
class Motor:
    name: str = "motor"
    peak_torque: float = 230.0               # N m
    continuous_torque: float = 120.0         # N m
    peak_power: float = 100e3                # W mechanical
    max_rpm: float = 6500.0
    corner_rpm: float = 4500.0               # at rated_voltage
    rated_voltage: float = 520.0             # V dc
    kt: float = 0.60                         # N m / A rms
    phase_resistance: float = 0.012          # ohm at 20 degC
    iron_loss_1: float = 1.2                 # W / (rad/s)
    iron_loss_2: float = 0.0035              # W / (rad/s)^2
    rotor_inertia: float = 0.042             # kg m^2
    torque_curve_file: Optional[str] = None
    thermal_mass: float = 6000.0             # J/K
    ua_coolant: float = 60.0                 # W/K
    coolant_temp: float = 40.0               # degC
    start_temp: float = 40.0
    derate_start_temp: float = 110.0
    derate_end_temp: float = 130.0


@dc.dataclass
class Inverter:
    name: str = "inverter"
    max_phase_current: float = 400.0         # A rms
    max_dc_current: float = 250.0            # A
    min_dc_voltage: float = 300.0            # V
    loss_const: float = 150.0                # W
    loss_per_amp: float = 2.2                # W / A rms


@dc.dataclass
class Accumulator:
    config_file: str = "../fsae_ev_bms/configs/ev_accumulator.yaml"
    start_soc: float = 0.98
    soc_min: float = 0.05
    start_temp: float = 25.0
    sag_branches: str = "r0+r1"


@dc.dataclass
class Drivetrain:
    layout: str = "single"                   # 'single' | 'rear_hub' | 'awd_hub' (the hub layouts use the `hub` section)
    type: str = "chain"
    front_sprocket: Optional[float] = 12
    rear_sprocket: Optional[float] = 42
    ratio: Optional[float] = None
    efficiency: float = 0.96
    inertia: float = 0.03                    # kg m^2 at the axle
    chain_pitch: float = 0.015875            # m (520 chain), for the chain tension channel
    ratio_options: list = dc.field(default_factory=lambda: [3.0, 3.25, 3.5, 3.75, 4.0, 4.25])

    @property
    def overall(self) -> float:
        if self.ratio:
            return float(self.ratio)
        if not (self.front_sprocket and self.rear_sprocket):
            raise ValueError("drivetrain: give ratio, or front_sprocket and rear_sprocket")
        return float(self.rear_sprocket) / float(self.front_sprocket)


def _hub_motor():
    """Placeholder hub motor: a small high-speed PMSM of the class FSAE hub-motor cars run."""
    return Motor(name="PLACEHOLDER hub PMSM", peak_torque=21.0, continuous_torque=9.8, peak_power=35e3,
                 max_rpm=20000.0, corner_rpm=13000.0, rated_voltage=520.0, kt=0.26, phase_resistance=0.135,
                 iron_loss_1=0.05, iron_loss_2=1.2e-4, rotor_inertia=2.74e-4, thermal_mass=1600.0, ua_coolant=25.0)


def _hub_inverter():
    return Inverter(name="PLACEHOLDER (one per motor)", max_phase_current=105.0, max_dc_current=80.0,
                    min_dc_voltage=300.0, loss_const=40.0, loss_per_amp=2.0)


@dc.dataclass
class Hub:
    """The hub-motor option (drivetrain.layout = rear_hub / awd_hub): one motor, inverter and planetary
    reduction per driven wheel, no chain and no differential. Unused with layout = single."""
    motor: Motor = dc.field(default_factory=_hub_motor)
    inverter: Inverter = dc.field(default_factory=_hub_inverter)
    ratio: float = 13.0                      # planetary reduction, motor : wheel
    efficiency: float = 0.95                 # motor shaft -> wheel
    inertia: float = 0.002                   # kg m^2 at the wheel, per corner: planet carrier and gears
    ratio_options: list = dc.field(default_factory=lambda: [11.0, 12.0, 13.0, 14.0, 15.0, 16.0])
    regen_max_torque: float = 15.0           # N m per motor
    # torque distribution (the controller)
    torque_vectoring: float = 1.0            # left/right: 0 = equal torque, 1 = in proportion to wheel load
    front_torque_share: Optional[float] = None   # awd_hub: share of the drive on the front axle; None = by axle load
    front_regen_share: float = 1.0           # awd_hub: share of the FRONT axle's braking force the motors may supply
    # mass against the single-motor car (taken out: motor, inverter, chain, sprockets, differential, halfshafts)
    removed_mass: float = 29.0               # kg, sprung
    removed_x: float = 0.85                  # where it sat: 0 = front axle, 1 = rear axle
    removed_height: float = 0.25             # m
    corner_mass: float = 6.0                 # kg UNSPRUNG added per driven corner: motor, planetary, upright changes
    inverter_mass: float = 3.0               # kg sprung added per motor: its inverter, cables, cooling
    inverter_x: float = 0.75
    inverter_height: float = 0.30            # m


@dc.dataclass
class Regen:
    enabled: bool = True
    max_torque: float = 80.0                 # N m
    max_power: float = 30e3                  # W into the accumulator
    min_speed: float = 5 / 3.6               # m/s
    fade_speed: float = 15 / 3.6             # m/s
    rear_brake_share: float = 1.0
    max_soc: float = 0.97


@dc.dataclass
class LV:
    aux_power: float = 350.0                 # W
    dcdc_efficiency: float = 0.90


@dc.dataclass
class Strategy:
    power_limit: Optional[float] = None      # W at the accumulator
    endurance_power_limit: Optional[float] = None
    torque_limit: Optional[float] = None     # N m
    max_speed: Optional[float] = None        # m/s


@dc.dataclass
class Endurance:
    driver_change_s: float = 180.0


@dc.dataclass
class Scoring:
    energy_min_per_lap: Optional[float] = None   # J (give it as "0.25 kWh")
    t_min_lap: Optional[float] = None
    ef_min: float = 0.10
    ef_max: float = 0.85


@dc.dataclass
class EVConfig:
    name: str = "ev_powertrain"
    confirmed: list = dc.field(default_factory=list)
    motor: Motor = dc.field(default_factory=Motor)
    inverter: Inverter = dc.field(default_factory=Inverter)
    accumulator: Accumulator = dc.field(default_factory=Accumulator)
    drivetrain: Drivetrain = dc.field(default_factory=Drivetrain)
    hub: Hub = dc.field(default_factory=Hub)
    differential: DifferentialCfg = dc.field(default_factory=DifferentialCfg)
    wheels: WheelsCfg = dc.field(default_factory=WheelsCfg)
    regen: Regen = dc.field(default_factory=Regen)
    lv: LV = dc.field(default_factory=LV)
    strategy: Strategy = dc.field(default_factory=Strategy)
    endurance: Endurance = dc.field(default_factory=Endurance)
    scoring: Scoring = dc.field(default_factory=Scoring)
    source: Optional[str] = None
    listed: list = dc.field(default_factory=list)      # keys present in the YAML

    def get(self, path):
        obj = self
        for p in path.split("."):
            obj = getattr(obj, p)
        return obj

    def set(self, path, value):
        """e.g. evc.set('drivetrain.rear_sprocket', 40); evc.set('strategy.power_limit', '60 kW')."""
        *parents, leaf = path.split(".")
        obj = self
        for p in parents:
            obj = getattr(obj, p)
        if not hasattr(obj, leaf):
            raise AttributeError(f"no EV powertrain field '{path}'")
        setattr(obj, leaf, _conv(leaf, value))
        return self

    def copy(self):
        return copy.deepcopy(self)

    # -- the active drive: the central motor (layout single) or the hub motors
    @property
    def layout(self) -> str:
        lay = str(self.drivetrain.layout or "single").strip().lower()
        if lay not in LAYOUTS:
            raise ValueError(f"drivetrain.layout must be one of {LAYOUTS}, not '{self.drivetrain.layout}'")
        return lay

    @property
    def is_hub(self) -> bool:
        return self.layout != "single"

    @property
    def motors(self) -> tuple:
        """(motors on the front axle, motors on the rear axle)."""
        return LAYOUT_MOTORS[self.layout]

    @property
    def drive_motor(self) -> Motor:
        return self.hub.motor if self.is_hub else self.motor

    @property
    def drive_inverter(self) -> Inverter:
        return self.hub.inverter if self.is_hub else self.inverter


def apply_layout_mass(cfg, evc):
    """The vehicle config with the hub layout's mass changes: the single-motor driveline taken out, a motor and
    planetary added at each driven corner (unsprung) and an inverter per motor (sprung). Mass, front weight
    fraction, CG height, unsprung masses and (when given) the yaw inertia follow. Returns (cfg copy, notes);
    layout = single returns cfg unchanged."""
    if not evc.is_hub:
        return cfg, []
    h, m = evc.hub, cfg.mass
    nf, nr = evc.motors
    cfg = cfg.copy()
    m = cfg.mass
    M0, ff0, z0 = m.total, m.front_weight_fraction, m.cg_height
    z_u = m.unsprung_cg_height or cfg.tires.tire_radius
    # (mass, x as a fraction of the wheelbase behind the front axle, height, half track for the yaw inertia)
    parts = [(-h.removed_mass, h.removed_x, h.removed_height, 0.0),
             (nf * h.corner_mass, 0.0, z_u, cfg.geometry.track_front / 2),
             (nr * h.corner_mass, 1.0, z_u, cfg.geometry.track_rear / 2),
             ((nf + nr) * h.inverter_mass, h.inverter_x, h.inverter_height, 0.0)]
    M1 = M0 + sum(p[0] for p in parts)
    ff1 = (M0 * ff0 + sum(p[0] * (1 - p[1]) for p in parts)) / M1
    m.mass_no_driver = m.mass_no_driver + (M1 - M0)
    m.front_weight_fraction = ff1
    m.cg_height = (M0 * z0 + sum(p[0] * p[2] for p in parts)) / M1
    if nf:
        m.unsprung_mass_front = (m.unsprung_mass_front or 0.0) + h.corner_mass
    m.unsprung_mass_rear = (m.unsprung_mass_rear or 0.0) + h.corner_mass
    if m.yaw_inertia is not None:                         # point masses about the new CG
        L = cfg.geometry.wheelbase
        x0, x1 = (1 - ff0) * L, (1 - ff1) * L
        iz = m.yaw_inertia + M0 * (x0 - x1) ** 2 + sum(p[0] * ((p[1] * L - x1) ** 2 + p[3] ** 2) for p in parts)
        m.yaw_inertia = max(iz, 0.1 * m.yaw_inertia)
    notes = [f"layout {evc.layout} ({LAYOUT_NAMES[evc.layout]}): mass {M0:.1f} -> {M1:.1f} kg, front weight "
             f"{100 * ff0:.1f} -> {100 * ff1:.1f} %, CG height {1e3 * z0:.0f} -> {1e3 * m.cg_height:.0f} mm, "
             f"+{h.corner_mass:.1f} kg unsprung per driven corner (hub.* mass values are PLACEHOLDERS)"]
    return cfg, notes


def _conv(key, v):
    if key in _TEXT:
        return None if v is None else str(v)
    return parse_quantity(v, angle_field=key.endswith("_deg"))


def _fill(obj, data, where, listed):
    names = {f.name for f in dc.fields(obj)}
    for k, v in (data or {}).items():
        if k not in names:
            raise KeyError(f"unknown EV powertrain key '{where}{k}'")
        cur = getattr(obj, k)
        if dc.is_dataclass(cur):
            _fill(cur, v, f"{where}{k}.", listed)
        else:
            setattr(obj, k, _conv(k, v))
            listed.append(f"{where}{k}")


def _dotted_keys(d, prefix=""):
    for k, v in (d or {}).items():
        if isinstance(v, dict):
            yield from _dotted_keys(v, f"{prefix}{k}.")
        else:
            yield f"{prefix}{k}"


def load_ev_config(path=POWERTRAIN_FILE) -> EVConfig:
    path = Path(path)
    data = load_yaml(path) or {}
    name = data.pop("name", path.stem)
    confirmed = list(data.pop("confirmed", None) or [])
    base = data.pop("base", None)
    if base is not None:                            # overlay: the base powertrain, then this file's values
        evc = load_ev_config((path.parent / base).resolve())
        evc.name, evc.source = name, str(path)
        changed = set(_dotted_keys(data))      # a value changed here is no longer the base's confirmed one
        evc.confirmed = [k for k in evc.confirmed if k not in changed] + confirmed
    else:
        evc = EVConfig(name=name, confirmed=confirmed, source=str(path))
    _fill(evc, data, "", evc.listed)
    evc.listed[:] = list(dict.fromkeys(evc.listed))
    for sec, key in (("accumulator", "config_file"), ("motor", "torque_curve_file")):
        f = getattr(getattr(evc, sec), key)
        if f and not Path(f).is_absolute():
            setattr(getattr(evc, sec), key, str((path.parent / f).resolve()))
    _check_confirmed(evc.confirmed, evc.listed, path)
    return evc


def _check_confirmed(confirmed, listed, path):
    bad = [k for k in confirmed if k not in listed]
    if bad:
        raise KeyError(f"{Path(path).name}: `confirmed` names {bad}, which are not values in this file")


# --------------------------------------------------------------------------- vehicle overlay
def _flatten(d, prefix=""):
    for k, v in (d or {}).items():
        if isinstance(v, dict) and prefix.count(".") < 1 and k not in ("components", "settings", "drs", "hardpoints"):
            yield from _flatten(v, f"{prefix}{k}.")
        else:
            yield f"{prefix}{k}", v


def load_ev_vehicle(path=VEHICLE_FILE):
    """The EV's vehicle-dynamics config: the IC car's file (`base`) with this file's values on top.
    Returns (CarConfig, overlay) where overlay = {'listed': [...], 'confirmed': [...], 'base': path}."""
    path = Path(path)
    data = load_yaml(path) or {}
    name = data.pop("name", path.stem)
    confirmed = list(data.pop("confirmed", None) or [])
    base = data.pop("base", None)
    if base is None:
        raise KeyError(f"{path.name}: `base` (the vehicle config this file overlays) is missing")
    base = (path.parent / base).resolve()
    cfg = vd.load_config(base)
    cfg.name = name
    listed = []
    for key, val in _flatten(data):
        leaf = key.rsplit(".", 1)[-1]
        if isinstance(val, str) and (leaf.endswith("_file") or leaf.endswith("_track")) and not Path(val).is_absolute():
            val = str((path.parent / val).resolve())
        cfg.set(key, val)
        listed.append(key)
    if "aero.rho" in listed:                       # a density in the file wins over its ambient
        cfg.set("aero.rho", dict(_flatten(data))["aero.rho"])
    _check_confirmed(confirmed, listed, path)
    return cfg, {"listed": listed, "confirmed": confirmed, "base": str(base), "source": str(path)}


# --------------------------------------------------------------------------- status of the inputs
def input_status(cfg, overlay, evc: EVConfig, bcfg=None) -> pd.DataFrame:
    """One row per EV input: its value and whether it is confirmed or still a placeholder."""
    rows = []
    for k in overlay["listed"]:
        v = cfg.get(k)
        st = "confirmed" if k in overlay["confirmed"] else ("MISSING" if v is None else
                                                             "setting" if isinstance(v, str) else "PLACEHOLDER")
        rows.append({"file": Path(overlay["source"]).name, "key": k, "value_SI": v, "status": st})
    for k in evc.listed:
        v = evc.get(k)
        optional = v is None or k.split(".")[0] in ("strategy", "scoring") or k.endswith(("name", "type", "_options", "layout"))
        st = "confirmed" if k in evc.confirmed else ("setting" if optional else "PLACEHOLDER")
        rows.append({"file": Path(evc.source or "powertrain").name, "key": k, "value_SI": v, "status": st})
    if bcfg is not None:
        for sec in ("pack", "cell", "limits", "thermal"):
            for f in dc.fields(getattr(bcfg, sec)):
                v = getattr(getattr(bcfg, sec), f.name)
                if isinstance(v, (int, float, str)) and not isinstance(v, bool):
                    rows.append({"file": Path(getattr(bcfg, "source", "accumulator") or "accumulator").name,
                                 "key": f"{sec}.{f.name}", "value_SI": v, "status": "ASSUMED (see that file)"})
    return pd.DataFrame(rows)


def status_counts(status: pd.DataFrame) -> dict:
    s = status[~status["status"].str.startswith("ASSUMED")]
    return {"confirmed": int((s["status"] == "confirmed").sum()),
            "placeholder": int((s["status"] == "PLACEHOLDER").sum()),
            "missing": int((s["status"] == "MISSING").sum())}


def load_car(vehicle=VEHICLE_FILE, powertrain=POWERTRAIN_FILE, track_set=TRACK_SET):
    """(cfg, evc, bcfg, status): vehicle config, EV powertrain config, accumulator config, input-status table.
    The track set's autocross / endurance files are applied to cfg.events."""
    import fsae_ev_bms as bms
    from fsae_vd.track_sets import load_track_set
    cfg, overlay = load_ev_vehicle(vehicle)
    evc = load_ev_config(powertrain)
    bcfg = bms.load_battery_config(evc.accumulator.config_file)
    if track_set:
        load_track_set(track_set, root=LAPSIM_ROOT).apply(cfg)
    return cfg, evc, bcfg, input_status(cfg, overlay, evc, bcfg)
