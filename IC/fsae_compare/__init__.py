"""fsae_compare - change any part of the car in several distinct ways at once and see which is best.

    import fsae_compare as FC
    study = FC.Study.baseline(ROOT, TS)                         # the calibrated car as built (about 10 s)
    cmp = study.compare([
        FC.Variant("lower arm pickups down 10 mm", {"susp.front.lower_arm_inboard.dz": -10}),
        FC.Variant("upper ball joint up 5 mm",     {"susp.front.move.UPRI_UppPnt.dz": 5}),
    ])
    cmp.summary(); cmp.best(); cmp.plot_deltas(); cmp.plot_laps("autocross")
    FC.detail(cmp, "suspension_geometry")                       # the subsystem's own tables and figures

    FC.ComparePanel(study, "suspension_geometry").show()        # the same with boxes: one column per variant

    study.sweep("vd.front.spring_rate", ["250 lbf/in", "300 lbf/in", "350 lbf/in"]).plot_sweep()
    study.grid("pt.final_drive.front_sprocket", [10, 11, 12], "pt.final_drive.rear_sprocket", [30, 31, 32]).plot_grid()

Parameters: FC.catalog.SUBSYSTEMS (curated per subsystem), FC.catalog.all_params() / FC.catalog.find("camber") (every value).
Notebooks: notebooks/compare/ (written by tools/notebooks/make_compare_notebooks.py).
"""
from . import catalog
from .catalog import Param, SUBSYSTEMS, subsystem, all_params, find
from .study import (Study, Variant, Comparison, build, run_variant, save_set, load_set, list_sets, current_value,
                    OBJECTIVES, EVENTS)
from .details import detail
from . import plots
from .panel import ComparePanel

__all__ = ["catalog", "Param", "SUBSYSTEMS", "subsystem", "all_params", "find", "Study", "Variant", "Comparison", "build",
           "run_variant", "save_set", "load_set", "list_sets", "current_value", "OBJECTIVES", "EVENTS", "detail", "plots",
           "ComparePanel"]
