"""The quasi-steady-state (QSS) lap simulation, archived: history and verification only.

The predictive laps come from the transient multibody model (``fsae_vd.mb_study`` / ``fsae_vd.mb_events``); nothing on
that path imports this package (tests/test_qss_free.py). What still does, by the old module names:

    fsae_vd.lapsim      -> legacy.qss.lapsim        point-mass profile on the car's g-g-v envelope
    fsae_pt.lapsim_pt   -> legacy.qss.lapsim_pt     the same, stepped gear by gear
    fsae_ev.lapsim_ev   -> legacy.qss.lapsim_ev     the same, with the motor and accumulator

    * the website's live runs: the multibody optimizer needs IPOPT, which does not run in a browser
    * setup sweeps, aero and frame studies and the thermal / fuel / accumulator endurance runs, until the multibody
      model has those states (roadmap F16, F17, F22)
    * ``MBSettings(qss_check=True)`` and the qss_ golden laps: verification

Last commit with the solver in its original place: tag ``qss-final`` (branch ``archive/qss``).
"""
