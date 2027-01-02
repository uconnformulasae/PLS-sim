"""fsae_batt - battery-pack state estimation (Kalman filtering) for the FSAE car.

Live, during a run:
    import fsae_batt as fb
    cfg = fb.load_battery_config("configs/ct17_battery.yaml")
    est = fb.PackEstimator(cfg)                     # feed est.current(), est.cell_voltages(), ...
    fb.live.run_dashboard(cfg, fb.live.UDPSource(port=5005))

After the run:
    data = fb.load_battery_log("data/logs/run.xrk", cfg)
    res = fb.estimate(data, cfg)                    # forward filter + iterated RTS smoother
    print(fb.summary(res)); fb.plots_batt.overview(res)

Command line: python tools/studies/battery.py post|live|validate  (see README, "Battery state estimation").
"""
from .config import BatteryConfig, CellParams, load_battery_config, save_battery_config
from .chemistry import OCV, PRESETS, arrhenius
from .cell import simulate
from .filters import CellBankFilter, rts_smooth
from .io import BatteryData, load_battery_log, read_raw, from_raw, model_current
from .estimator import PackEstimator, BatteryResult, estimate, summary, initial_soc
from . import identify, live, plots_batt

__all__ = ["BatteryConfig", "CellParams", "load_battery_config", "save_battery_config", "OCV", "PRESETS",
           "arrhenius", "simulate", "CellBankFilter", "rts_smooth", "BatteryData", "load_battery_log", "read_raw",
           "from_raw", "model_current", "PackEstimator", "BatteryResult", "estimate", "summary", "initial_soc",
           "identify", "live", "plots_batt"]
