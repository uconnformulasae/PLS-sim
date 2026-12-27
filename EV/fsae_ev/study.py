"""The electric car on the multibody lap models: ``fsae_vd.mb_study.Study`` with the EV's vehicle.

    import fsae_ev as ev
    from fsae_vd import mb_study as MB
    S = ev.study_ev(*ev.load_car()[:3])
    S.run("autocross", MB.MBSettings(model="corner"))      # motor, inverter and accumulator limits; hub layouts too
    S.set("pt:strategy.endurance_power_limit", "45 kW")    # "pt:" paths are the EV powertrain config's

The motor's force is the start-of-event one (full pack, cool motor); the accumulator's charge and temperature are not
states of the multibody model yet (roadmap F17)."""
from __future__ import annotations

from ._paths import LAPSIM_ROOT


def study_ev(cfg, evc, bcfg, track_set=None):
    from fsae_vd.mb_study import Study
    from .vehicle_ev import EVVehicle
    return Study(cfg, evc, track_set, root=LAPSIM_ROOT, logs={},          # the 2026 logs are the IC car's
                 make_vehicle=lambda c, e: EVVehicle(c, e, bcfg))
