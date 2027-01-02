"""What each setup value is worth on the multibody model: slopes of the lap time at one solved lap.

A setup sweep on the multibody model used to mean one optimal lap per value: hours each on the full car. At an optimal lap
the change of the problem's Lagrangian with a setup value IS the change of the best lap time (``ocp.lap_sensitivity``), with
the driver already re-optimized. That costs two rebuilds of the problem per value and no solve, and it sees what a
quasi-steady lap cannot: dampers, inertias, load transfer in time.

    from fsae_vd import mb_sensitivity as MS
    tab = MS.table(study, settings, lap, "autocross")            # lap: MBResult / OCPResult of that study, event, settings
    lib = MS.library(study, {"autocross": (settings, lap)})      # plain dict, for a JSON file
    MS.predict(lib, "autocross", {"front.spring_rate": 45e3})    # -> {"time": s, "change": s, "outside": [...]}

First order. Every row carries the range it may be used in (``reach`` steps of the setup table either way); outside it, or
where the best value of something is wanted, solve again (``mb_study.Study.sweep``): a slope says which way to go, not where
to stop. The skidpad is the steady limit of one circle and is simply solved again on both sides.

``improve`` is the setup search built on them: move every value along its slope within reach, solve that lap, keep the move
only if the lap confirms it, and shorten the reach when the slopes promised more than the lap gave. One solved lap per round
whatever the number of values, where the quasi-steady search needed hundreds of laps.
"""
from __future__ import annotations

import copy
import dataclasses as dc

import numpy as np
import pandas as pd

def _setup():
    """``mb_study.SETUP``, read when it is needed: ``predict`` does not need it, and the website's browser bundle has no
    ``mb_study`` (the optimizer does not run there)."""
    from .mb_study import SETUP
    return SETUP

REACH = 2.0              # steps of the setup table either way a slope may be used for


def _at(study, path, value):
    S = copy.copy(study)
    S.overrides = {**study.overrides, path: value}
    S._veh, S._models, S._ocps, S._last, S._qss, S.history = {}, {}, {}, {}, {}, []
    return S


def slope(study, settings, lap, event, path, dp):
    """d(lap time) / d(value) [s per SI unit] of one setup value at the solved lap; central difference over +-``dp``."""
    from .ocp import LapOCP, lap_sensitivity
    v0 = study.value(path)
    if v0 is None:
        raise ValueError(f"{path} has no value on this car")

    def make(d):
        S = _at(study, path, float(v0) + d)
        return LapOCP(S.model(settings), study.track(event), dc.replace(study.ocp_options(event, settings), build_solver=False))
    if event == "skidpad" and settings.skidpad_steady:
        a, b = (make(d).solve_steady() for d in (dp, -dp))
        if not (a.success and b.success):
            raise RuntimeError(f"steady circle did not solve beside {path}")
        return (a.time - b.time) / (2 * dp)
    return lap_sensitivity(getattr(lap, "ocp", lap), make, dp)


def table(study, settings, lap, event, paths=None, say=None) -> pd.DataFrame:
    """One row per setup value of ``mb_study.SETUP`` (or ``paths``): the value, the slope in s per step, its range."""
    rows = []
    for lab, path, unit, step in _setup():
        if (paths is not None and path not in paths) or (path.startswith("pt:") and study.ptc0 is None):
            continue
        try:
            v = study.value(path)
        except (AttributeError, KeyError):                    # a value of the other powertrain
            continue
        if v is None:
            continue
        if say:
            say(lab)
        dp = step * unit
        try:
            g = slope(study, settings, lap, event, path, dp)
            err = ""
        except Exception as e:  # noqa: BLE001                 # one value that cannot move does not lose the others
            g, err = np.nan, f"{type(e).__name__}: {e}"
        rows.append({"path": path, "setting": lab, "value": float(v), "step": dp, "slope": g, "s_per_step": g * dp, "error": err})
    return pd.DataFrame(rows).set_index("path") if rows else pd.DataFrame(columns=["setting", "value", "step", "slope", "s_per_step", "error"])


def library(study, solved, paths=None, say=None) -> dict:
    """{event: {"time", "model", "reach", "slopes": {path: {...}}}} for ``solved`` = {event: (settings, lap)}."""
    out = {}
    for event, (st, lap) in solved.items():
        t = table(study, st, lap, event, paths, (lambda q, e=event: say(f"{e}: {q}")) if say else None)
        out[event] = {"time": float(lap.time), "model": st.model, "reach": REACH,
                      "slopes": {p: {"setting": r.setting, "value": float(r.value), "step": float(r.step), "slope": float(r.slope)}
                                 for p, r in t.iterrows() if np.isfinite(r.slope)}}
    return out


def predict(lib, event, values) -> dict:
    """Lap time for changed setup ``values`` ({path: SI value}). ``outside``: values beyond the range of their slope
    (the time is still given, but it is an extrapolation); ``unknown``: paths the library has no slope for (not counted)."""
    e = lib[event]
    change, outside, unknown = 0.0, [], []
    for path, v in values.items():
        r = e["slopes"].get(path)
        if r is None:
            unknown.append(path)
            continue
        d = float(v) - r["value"]
        change += r["slope"] * d
        if abs(d) > e["reach"] * r["step"] * (1 + 1e-9):
            outside.append(path)
    return {"time": e["time"] + change, "change": change, "outside": outside, "unknown": unknown}


def adjustable(study) -> dict:
    """{path: allowed values} from the car's ``adjustability``: what can be set at the track and has a slope here.
    (Toe, ride height and pressure are left out until their ranges and steps are recorded: see docs/MISSING_DATA.md.)"""
    from .adjust import build_space
    feats, _ = build_space(study.vehicle().cfg)
    known = {p for _l, p, _u, _s in _setup()}
    return {f.path: [float(v) for v in f.values] for f in feats if f.path in known and len(f.values) > 1}


def _move(value, allowed, want):
    """The allowed value nearest to ``want``: a list = these values only, a (lo, hi) tuple = anything between."""
    if isinstance(allowed, tuple):
        return float(np.clip(want, *allowed))
    vals = [float(v) for v in allowed]
    ahead = [v for v in vals if (v - value) * (want - value) > 0]     # a coarse part (a spring) moves by its next step
    return min(ahead, key=lambda v: abs(v - want)) if ahead else float(value)


def improve(study, settings, event, space=None, rounds=4, reach=REACH, min_gain=1e-3, say=None) -> dict:
    """Search ``space`` ({path: list of values or (lo, hi)}, default ``adjustable``) for a quicker lap of ``event``.

    Each round: slopes at the current lap, every value moved by up to ``reach`` setup steps down its slope, one solved lap.
    The move is kept if the lap is quicker; otherwise, or when it gains under a quarter of what the slopes promised, the
    reach is halved. When a combined move of listed values fails, only the most promising one is tried next. Stops when
    the slopes promise less than ``min_gain`` [s]. Returns {"time", "start_time", "values", "history" (DataFrame), "lap"}.
    The study's own setup is left as it was."""
    say = say or (lambda _t: None)
    space = dict(adjustable(study) if space is None else space)
    if not space:
        raise ValueError("nothing to adjust: no recorded ranges in the car's adjustability, and no space given")
    unknown = [p for p in space if p not in {q for _l, q, _u, _s in _setup()}]
    if unknown:
        raise ValueError(f"no setup step known for {unknown}: add them to mb_study.SETUP")
    quick = dc.replace(settings, replay=False, mesh_check=False, compare_logs=False, qss_check=False,
                       warm_start="last" if settings.warm_start == "plan" else settings.warm_start)
    here = copy.copy(study)
    here.overrides, here._last, here._ocps, here._models, here._qss, here.history = dict(study.overrides), dict(study._last), {}, {}, {}, []
    here._veh = {}

    def lap_of(values):
        old = dict(here.overrides)
        for p, v in values.items():
            here.set(p, v)
        try:
            r = here.run(event, quick)
        except Exception as e:  # noqa: BLE001                   # a setup the car cannot hold is a refused move
            here.overrides = old
            say(f"no lap: {type(e).__name__}: {e}")
            return None
        if not r.ocp.success:
            here.overrides = old
            return None
        return r
    lap = lap_of({})
    if lap is None:
        raise RuntimeError(f"the starting setup has no solved {event}")
    start, rows, tab, tried, only = float(lap.time), [], None, set(), None
    for k in range(rounds):
        if tab is None:
            tab = table(here, quick, lap, event, tuple(space))
            tab = tab[np.isfinite(tab.slope)]
        new, promise = {}, {}
        for p, r in tab.iterrows():
            v = _move(r.value, space[p], r.value - np.sign(r.slope) * reach * r.step)
            gain = -r.slope * (v - r.value)
            if gain > 0 and v != r.value:
                new[p], promise[p] = v, gain
        if only is not None and new:                              # the combined move failed: the best single one left
            left = [p for p in sorted(promise, key=promise.get, reverse=True) if (p, new[p]) not in tried]
            new = {left[0]: new[left[0]]} if left else {}
            tried |= set(new.items())
        want = sum(promise[p] for p in new)
        if want < min_gain:
            break
        before = dict(here.overrides)
        say(f"round {k + 1}: " + ", ".join(f"{p} -> {v:.6g}" for p, v in new.items()) + f" (slopes: {want:.3f} s quicker)")
        r = lap_of(new)
        got = float(lap.time - r.time) if r is not None else np.nan
        keep = bool(got > 0)
        rows.append({"round": k + 1, "values": new, "promised": want, "gained": got, "kept": keep, "reach": reach})
        if keep:
            lap, tab, only, tried = r, None, None, set()
        else:
            here.overrides = before
            only = True
        if not keep or got < 0.25 * want:
            reach *= 0.5
    vals = {p: float(here.value(p)) for p in space}
    return {"event": event, "model": settings.model, "start_time": start, "time": float(lap.time), "values": vals,
            "changed": {p: v for p, v in vals.items() if v != float(study.value(p))},
            "history": pd.DataFrame(rows), "lap": lap}
