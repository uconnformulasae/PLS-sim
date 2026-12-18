"""Battery configuration (pack topology, cell model, sensors, filter tuning, logger channels).

Loaded from ``configs/ct17_battery.yaml``; change anything with
``cfg.set("cell.r0", 0.006)``. Values may be SI numbers or strings with units
("6 mOhm", "4.6 Ah", "2 mV", "50 mA"). Temperatures are degC.

Terminology: a *cell* here is one series element as the BMS sees it, i.e. a
parallel group of ``pack.parallel`` physical cells. Cell parameters in the file
are for ONE physical cell; the group values (capacity x Np, resistance / Np)
are formed internally.
"""
from __future__ import annotations

import copy
import dataclasses as dc
from pathlib import Path
from typing import Optional

import numpy as np
import yaml

from fsae_vd.units import parse_quantity

from .chemistry import OCV, PRESETS


@dc.dataclass
class Pack:
    series: int = 4                      # cells (parallel groups) in series
    parallel: int = 1                    # physical cells per group
    interconnect_resistance: float = 0.0  # ohm, busbars + fuses + wiring between pack terminals and cells
    name: str = "pack"


@dc.dataclass
class Cell:
    chemistry: str = "lfp"
    capacity_ah: Optional[float] = None
    r0: Optional[float] = None           # ohm at t_ref, ohmic
    r1: Optional[float] = None           # ohm, fast RC (charge transfer)
    tau1: Optional[float] = None         # s
    r2: Optional[float] = None           # ohm, slow RC (diffusion); 0 -> 1-RC model
    tau2: Optional[float] = None         # s
    hyst_m: Optional[float] = None       # V, dynamic hysteresis amplitude
    hyst_m0: Optional[float] = None      # V, instantaneous hysteresis on current sign change
    hyst_gamma: Optional[float] = None   # -, hysteresis rate (1/gamma ~ SOC swing to settle)
    eta_charge: Optional[float] = None   # coulombic efficiency on charge
    ea_r: Optional[float] = None         # J/mol, Arrhenius activation energy for R0/R1/R2
    t_ref: float = 25.0                  # degC at which r0/r1/r2 are given
    v_min: Optional[float] = None
    v_max: Optional[float] = None
    docv_dt: Optional[float] = None      # V/K entropic OCV coefficient
    ocv_soc: Optional[list] = None       # override the preset OCV table
    ocv_v: Optional[list] = None
    r0_soc: Optional[list] = None        # optional R0 multiplier vs SOC (rises at low SOC)
    r0_soc_factor: Optional[list] = None
    capacity_scale: Optional[list] = None  # per-cell capacity multipliers (cell-to-cell spread), len = series
    r0_scale: Optional[list] = None        # per-cell R0 multipliers
    t_max: float = 60.0                  # degC warning limit

    def resolved(self):
        """Preset values with every explicit entry in this section overriding them."""
        if self.chemistry not in PRESETS:
            raise ValueError(f"unknown chemistry '{self.chemistry}' (choose from {list(PRESETS)})")
        out = dict(PRESETS[self.chemistry])
        for f in dc.fields(self):
            v = getattr(self, f.name)
            if v is not None:
                out[f.name] = v
        return out


@dc.dataclass
class Sensors:
    cell_voltage_noise: float = 2e-3     # V, 1-sigma per cell-voltage sample (BMS ADC)
    pack_voltage_noise: float = 20e-3    # V, 1-sigma pack voltage sample
    current_noise: float = 0.1           # A, 1-sigma white noise per current sample
    current_offset: float = 0.0          # A, known offset (e.g. from io.offset_from_window at key-off); prior mean
    current_bias_std: float = 0.2        # A, 1-sigma of the offset around that value
    current_bias_walk: float = 1e-3      # A/sqrt(s), drift of the offset
    current_gain_error: float = 0.0      # fraction, known gain correction applied to current (I *= 1+g)
    voltage_delay: float = 0.0           # s, voltage samples lag the current samples by this much
    current_sign: float = 1.0            # set -1 if the logged current is positive on charge


@dc.dataclass
class Filter:
    method: str = "iekf"                 # 'ekf' | 'iekf' (iterated) | 'ukf'
    iekf_iterations: int = 3
    initial_soc: Optional[float] = None  # None -> from the first rest voltage via OCV^-1
    initial_soc_std: Optional[float] = None  # None -> from voltage noise / OCV slope + hysteresis
    estimate_bias: bool = True           # current-sensor offset as a state
    estimate_r0: bool = True             # per-cell R0 multiplier as a state (ageing / temperature error)
    soc_walk: float = 1e-6               # 1/sqrt(s), unmodeled SOC drift (self-discharge, gain error)
    v_rc_walk: float = 2e-4              # V/sqrt(s), RC-voltage model error
    hyst_walk: float = 5e-3              # 1/sqrt(s)
    r0_walk: float = 2e-3                # 1/sqrt(s) on the R0 multiplier
    r0_mult_std: float = 0.15            # initial 1-sigma of the R0 multiplier
    estimate_capacity: Optional[object] = None  # capacity multiplier: True (estimated), 'consider' (uncertainty
                                         # carried, never adjusted - Schmidt filter), False; None = chemistry default
                                         # (True for NMC; 'consider' for LFP, whose flat OCV cannot separate it from SOC)
    capacity_std: float = 0.05           # prior 1-sigma of the capacity (5 % of nominal)
    model_error: Optional[float] = None  # V, slowly varying voltage-model error (Gauss-Markov state); None = chemistry
    model_error_tau: Optional[float] = None  # s, its correlation time
    capacity_walk: float = 1e-6          # 1/sqrt(s)
    init_hypotheses: int = 15            # post-run: initial-SOC grid points (x3 hysteresis states) scored by
                                         # likelihood before the final pass; 0 = off. Fixes flat-OCV (LFP) starts
    gate_probability: float = 0.9999     # innovation chi-square gate (outlier rejection)
    max_rejections: int = 5              # consecutive rejections before the gate reopens (re-convergence)
    adaptive_r: bool = False             # innovation-based measurement-noise adaptation
    adaptive_forgetting: float = 0.995
    smoother_iterations: int = 2         # post-run: iterated extended RTS smoother passes
    ukf_alpha: float = 1e-1
    ukf_beta: float = 2.0
    ukf_kappa: float = 0.0


@dc.dataclass
class Channels:
    """Raw logger channel names. Strings are exact names; 're:' prefix means a regex
    whose first group is the 1-based cell / sensor index."""
    pack_voltage: Optional[str] = None
    pack_current: Optional[str] = None
    cell_voltage: Optional[str] = "re:^cell[ _]?v(?:olt(?:age)?)?[ _]?(\\d+)$"
    cell_temp: Optional[str] = "re:^cell[ _]?t(?:emp)?[ _]?(\\d+)$"
    pack_temp: Optional[str] = None
    rpm: Optional[str] = None
    units: dict = dc.field(default_factory=dict)   # raw name -> unit, overrides the logger's unit


@dc.dataclass
class CurrentModel:
    """Battery current from the electrical model when no current sensor is logged."""
    enabled: bool = True
    noise: float = 3.0                   # A, 1-sigma model error per sample
    bias_walk: float = 0.3               # A/sqrt(s), slowly varying model error (absorbed by the bias state)
    charge_voltage: float = 14.2         # V, regulator set point (charging stops above this)
    charge_resistance: float = 0.05      # ohm, regulator + wiring source resistance when charging


@dc.dataclass
class Thermal:
    ambient: float = 25.0                # degC, used when no cell temperature is logged
    cell_mass: float = 0.07              # kg per physical cell (lumped model, only without sensors)
    cell_cp: float = 1000.0              # J/(kg K)
    h_area: float = 0.05                 # W/K per physical cell to the air


@dc.dataclass
class BatteryConfig:
    name: str = "battery"
    pack: Pack = dc.field(default_factory=Pack)
    cell: Cell = dc.field(default_factory=Cell)
    sensors: Sensors = dc.field(default_factory=Sensors)
    filter: Filter = dc.field(default_factory=Filter)
    channels: Channels = dc.field(default_factory=Channels)
    current_model: CurrentModel = dc.field(default_factory=CurrentModel)
    thermal: Thermal = dc.field(default_factory=Thermal)
    source: str = ""

    def set(self, path: str, value):
        sec, _, key = path.partition(".")
        obj = getattr(self, sec)
        if not hasattr(obj, key):
            raise KeyError(path)
        setattr(obj, key, _parse(key, value))
        return self

    def copy(self):
        return copy.deepcopy(self)

    def params(self) -> "CellParams":
        return CellParams.from_config(self)


_NO_PARSE = {"chemistry", "name", "method", "pack_voltage", "pack_current", "cell_voltage", "cell_temp",
             "pack_temp", "rpm", "units"}


def _parse(key, v):
    if key in _NO_PARSE:
        return v
    if key == "capacity_ah" and isinstance(v, str):
        return parse_quantity(v) / 3600.0
    return parse_quantity(v)


def load_battery_config(path: str | Path) -> BatteryConfig:
    path = Path(path)
    raw = yaml.safe_load(path.read_text()) or {}
    cfg = BatteryConfig(name=raw.get("name", path.stem), source=str(path))
    for sec in ("pack", "cell", "sensors", "filter", "channels", "current_model", "thermal"):
        obj = getattr(cfg, sec)
        names = {f.name for f in dc.fields(obj)}
        for k, v in (raw.get(sec) or {}).items():
            if k not in names:
                raise KeyError(f"{path.name}: unknown key '{sec}.{k}'")
            setattr(obj, k, _parse(k, v))
    return cfg


def save_battery_config(cfg: BatteryConfig, path: str | Path):
    d = {"name": cfg.name}
    for sec in ("pack", "cell", "sensors", "filter", "channels", "current_model", "thermal"):
        d[sec] = dc.asdict(getattr(cfg, sec))
    Path(path).write_text(yaml.safe_dump(d, sort_keys=False))


# --------------------------------------------------------------------------- per-group parameters
@dc.dataclass
class CellParams:
    """Resolved per-series-element (parallel group) parameters, arrays of length N."""
    n: int
    q: np.ndarray            # As, group capacity
    r0: np.ndarray           # ohm at t_ref
    r1: np.ndarray
    tau1: float
    r2: np.ndarray
    tau2: float
    m: float
    m0: float
    gamma: float
    eta_c: float
    ea: float
    t_ref: float
    v_min: float
    v_max: float
    t_max: float
    ocv: OCV
    r0_soc: Optional[np.ndarray] = None
    r0_soc_f: Optional[np.ndarray] = None
    r_ic: float = 0.0
    model_error: float = 0.0
    model_error_tau: float = 120.0
    estimate_capacity: object = False

    @classmethod
    def from_config(cls, cfg: BatteryConfig):
        c = cfg.cell.resolved()
        ns, npar = int(cfg.pack.series), int(cfg.pack.parallel)
        cap = np.full(ns, c["capacity_ah"] * 3600.0 * npar)
        if c.get("capacity_scale") is not None:
            cap = cap * np.asarray(c["capacity_scale"], float)
        r0 = np.full(ns, c["r0"] / npar)
        if c.get("r0_scale") is not None:
            r0 = r0 * np.asarray(c["r0_scale"], float)
        return cls(n=ns, q=cap, r0=r0, r1=np.full(ns, c["r1"] / npar), tau1=float(c["tau1"]),
                   r2=np.full(ns, c["r2"] / npar), tau2=float(c["tau2"]), m=float(c["hyst_m"]),
                   m0=float(c["hyst_m0"]), gamma=float(c["hyst_gamma"]), eta_c=float(c["eta_charge"]),
                   ea=float(c["ea_r"]), t_ref=float(c["t_ref"]), v_min=float(c["v_min"]), v_max=float(c["v_max"]),
                   t_max=float(c.get("t_max", 60.0)),
                   ocv=OCV(c["ocv_soc"], c["ocv_v"], c.get("docv_dt", 0.0) or 0.0, float(c["t_ref"])),
                   r0_soc=None if c.get("r0_soc") is None else np.asarray(c["r0_soc"], float),
                   r0_soc_f=None if c.get("r0_soc_factor") is None else np.asarray(c["r0_soc_factor"], float),
                   r_ic=float(cfg.pack.interconnect_resistance),
                   model_error=float(c.get("model_error", 0.0) or 0.0),
                   model_error_tau=float(c.get("model_error_tau", 120.0) or 120.0),
                   estimate_capacity=c.get("estimate_capacity", False))
