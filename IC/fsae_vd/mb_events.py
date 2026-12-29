"""The four dynamic events on the multibody model, with FSAE points: the predictive event runner.

    from fsae_vd import mb_events
    res = mb_events.run_events_mb(study)                       # study: mb_study.Study (IC) or fsae_ev.study_ev (EV)
    res.table()                                                # time, points, grade per event
    res = mb_events.run_events_mb(study, events=("skidpad",), settings=MBSettings(model="corner"))

Every time is an optimal lap of the transient model driven back in the time domain (``mb_study.Study.run``: solve,
predictive-driver replay, trust grade); the quasi-steady solver is not used. ``score`` turns laps already solved into
points, so a finished run never has to be repeated.

Rules of the scoring
    * a grade-F lap (not dynamically consistent) gets no points: its time is not a lap time
    * points need the event's best time in the config (``events.tmin_*``)
    * endurance is the whole distance marched around one solved lap (``mb_endurance``): both starts from rest, coolant and
      fuel (IC) or charge, cell and motor temperature (EV) from lap to lap. Tire wear and temperature are not in it. A bare
      flying lap (no ``.endurance`` on its MBResult) still counts as that lap x the number of laps, which reads fast
    * skidpad is the steady grip limit on the circle the drivers drive (``events.skidpad_driven_radius``); a free
      optimization pumps throttle and steer for a lower time nobody drives (``MBSettings.skidpad_steady``)
"""
from __future__ import annotations

import contextlib
import dataclasses as dc

import numpy as np
import pandas as pd

from . import scoring
from .mb_study import MBSettings

EVENTS = ("acceleration", "skidpad", "autocross", "endurance")


COURSES = ("autocross", "endurance")      # their track files are the driven line: no racing line on top of it


def predictive_settings(event, **kw) -> MBSettings:
    """The predictive setup of ``event``: the full multibody car with its split rear axle, replayed by the predictive
    driver. The courses are held on the center line (the settings of the grade-A 2026 autocross), the skidpad on its driven
    circle; the acceleration has its cone lane. ``kw``: any MBSettings field on top."""
    return MBSettings(**{"model": "mbd", "driveline": "halfshafts", "center_line": event in COURSES,
                         "ds": 2.0 if event in COURSES else 1.0, **kw})


LEVELS = {"quick": "axle model (15 states): seconds to a few minutes; a first look, sweeps",
          "standard": "corner model (31 states): hardpoint kinematics, wheel spin, combined-slip tires",
          "predictive": "full multibody car, split rear axle, courses on their center line: the lap the event times and "
                        "points are taken from (an autocross takes hours)"}

@contextlib.contextmanager
def quiet():
    """Drop what the solver libraries write to the error stream while a block runs (notebooks: the steady-state
    searches print a warning for every start point they reject). CasADi writes through Python's sys.stderr, IPOPT
    and the integrators through the system one, so both are turned away. Python errors still raise as usual."""
    import io
    import os
    import sys
    with contextlib.redirect_stderr(io.StringIO()):
        try:
            keep, null = os.dup(2), os.open(os.devnull, os.O_WRONLY)
        except OSError:
            yield
            return
        os.dup2(null, 2)
        try:
            yield
        finally:
            os.dup2(keep, 2)
            os.close(keep)
            os.close(null)


def level_settings(level, event, base: MBSettings | None = None, **kw) -> MBSettings:
    """The settings of a level of detail for ``event``: "quick" (axle model), "standard" (corner model) or "predictive"
    (``predictive_settings``). ``base``: settings whose other fields (checks, limits) are kept; ``kw`` on top."""
    if level not in LEVELS:
        raise ValueError(f"level is one of {list(LEVELS)}, not {level!r}")
    course = event in COURSES
    lv = {"quick": dict(model="axle", driveline="rigid", center_line=False),
          "standard": dict(model="corner", driveline="rigid", center_line=False),
          "predictive": dict(model="mbd", driveline="halfshafts", center_line=course)}[level]
    return dc.replace(base or MBSettings(), ds=2.0 if course else 1.0, **lv, **kw)


@dc.dataclass
class MBEventResults:
    times: dict                 # event -> s (endurance: the whole distance)
    points: dict                # event -> points (events with a tmin and a usable lap)
    laps: dict                  # event -> mb_study.MBResult
    notes: list

    @property
    def grades(self):
        return {e: r.grade for e, r in self.laps.items()}

    def table(self) -> pd.DataFrame:
        rows = [{"event": e, "time_s": self.times.get(e, np.nan), "points": self.points.get(e, np.nan),
                 "grade": self.laps[e].grade, "model": self.laps[e].settings.model} for e in EVENTS if e in self.laps]
        return pd.DataFrame(rows).set_index("event") if rows else pd.DataFrame(columns=["time_s", "points", "grade", "model"])


def lap_energy_J(result) -> float:
    """Fuel or accumulator energy of a solved lap [J] (the ``P_source`` channel; nan when the model has none)."""
    df = result.df
    if "P_source" not in df:
        return float("nan")
    t, p = df["t"].to_numpy(float), df["P_source"].to_numpy(float)
    return float(np.sum(0.5 * (p[1:] + p[:-1]) * np.diff(t)))


def score(events_cfg, laps: dict) -> MBEventResults:
    """Times and points of solved laps ({event: MBResult}) against ``events_cfg`` (cfg.events)."""
    times, pts, notes = {}, {}, []
    for e, r in laps.items():
        if r.grade == "F" or not np.isfinite(r.time):
            notes.append(f"{e}: grade {r.grade}, no usable lap time - not scored")
            continue
        t = float(r.time)
        if e == "endurance":
            full = getattr(r, "endurance", None)
            if full is not None and not full.finished:
                notes += full.notes + [f"endurance: does not finish ({', '.join(f'{k} in lap {n}' for k, n in full.flags.items())}) - not scored"]
                continue
            n = max(1, int(round(events_cfg.endurance_distance / r.track.length)))
            t = full.time if full is not None else t * n
            notes += full.notes if full is not None else [f"endurance: {n} x one flying lap of {r.track.length:.0f} m (no standing starts, driver change or "
                         "lap-to-lap states)"]
        times[e] = t
        tmin = getattr(events_cfg, f"tmin_{'accel' if e == 'acceleration' else e}", None)
        if tmin:
            pts[e] = float(scoring.points(e, t, tmin))
        else:
            notes.append(f"{e}: no best time in the config (events.tmin_*) - not scored")
    return MBEventResults(times, pts, laps, notes)


def run_events_mb(study, events=EVENTS, settings: MBSettings | None = None, stage=None, level=None) -> MBEventResults:
    """Solve and score ``events``. ``settings``: one MBSettings for every event; else ``level`` ("quick", "standard",
    "predictive": ``level_settings`` per event; default predictive). Wall time on the full multibody model: about 2.5 h
    for the 2026 autocross with its replay; the acceleration about 20 min, the skidpad
    seconds. One event that fails does not lose the others."""
    laps, failed = {}, []
    for e in events:
        try:
            st = settings or (level_settings(level, e) if level else predictive_settings(e))
            say = (lambda t, e=e: stage(f"{e}: {t}")) if stage else None
            if e == "endurance" and st.model != "axle":            # the axle model has no torque limit to price: one lap x n
                from . import mb_endurance
                full = mb_endurance.run(study, st, stage=say)
                laps[e] = full.flying
                laps[e].endurance = full
            else:
                laps[e] = study.run(e, st, stage=say)
        except Exception as err:  # noqa: BLE001
            failed.append(f"{e}: failed ({type(err).__name__}: {err})")
    res = score(study.configs()[0].events, laps)
    res.notes = failed + res.notes
    return res
