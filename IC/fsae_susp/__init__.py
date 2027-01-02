"""fsae_susp - the suspension team's side of the lap simulation.

An editable suspension design (hard points, upright, A-arms, pull / push rod, rocker, tubes and
materials), run through the lap simulation of fsae_vd / fsae_pt:

    import fsae_susp as SU
    car = SU.baseline_car(ROOT, TS)                         # the calibrated car as built
    D = SU.SuspensionDesign.from_config(car.cfg)            # its suspension, editable
    D.move("front", "UPRI_UppPnt", dz="5 mm")
    r = SU.run(D, car)                                      # events, vehicle-dynamics numbers, link loads
    r.metrics, r.kin, r.peaks, r.checks

SU.Panel(car).show() is the same thing with boxes and buttons (notebooks/suspension/0_quick_panel).

Notebooks: notebooks/suspension/ (written by tools/notebooks/make_suspension_notebooks.py).
"""
from .design import (SuspensionDesign, AxleDesign, MATERIALS, POINTS, LINKS, MEMBERS, add_material, list_designs,
                     write_optimumk, DESIGNS)
from .loads import Influence, link_forces, load_case, member_check, peak_link_loads, lap_link_loads, wheel_forces
from .study import Car, Result, baseline_car, stored_car, run, compare, compare_kinematics, sweep, check, frame_check, metrics, kinematics_table, tidy
from .panel import Panel
from . import plots

__all__ = ["SuspensionDesign", "AxleDesign", "MATERIALS", "POINTS", "LINKS", "MEMBERS", "add_material", "list_designs",
           "write_optimumk", "DESIGNS", "Influence", "link_forces", "load_case", "member_check", "peak_link_loads",
           "lap_link_loads", "wheel_forces", "Car", "Result", "baseline_car", "stored_car", "run", "compare", "compare_kinematics",
           "sweep", "check", "frame_check", "metrics", "kinematics_table", "tidy", "Panel", "plots"]
