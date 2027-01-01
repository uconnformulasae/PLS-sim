"""Variants on the full multibody car: which laps are solved, which are priced, and one Result per variant.

    study = FC.Study.baseline(ROOT, TS)            # model="multibody" is the default
    cmp = study.compare(variants)                  # seconds per variant and event
    study.solve(cmp, "the best one")               # its own laps, to confirm it (a course: a long solve)

The skidpad is solved for every variant (about 4 s). The other events are priced from the lap of the car as built
(``fsae_vd.mb_price``: first order, a few seconds). Where that is not good enough - gearing, a big change of the torque
curve, another course - the acceleration is solved instead (about a minute) and a course is left empty, with the reason in
the checks, until it is solved.

Points are given at the pace the car was driven at (``mb_price.PACE``): the logged time, changed by the same fraction as the
solved lap. The solved laps themselves beat the events' best times, so every variant would score the maximum.
"""
from __future__ import annotations

import types
from pathlib import Path

import numpy as np
import pandas as pd

from fsae_vd import mb_price as MP
from fsae_vd.units import G0

HOW = ("auto", "solve")


class Lap:
    """A solved multibody lap with the names the comparison plots use."""

    def __init__(self, res):
        d = res.df
        self.res, self.time = res, float(res.time)
        self.s, self.t, self.v, self.ax, self.ay = (d[c].to_numpy(float) for c in ("s", "t", "speed", "ax", "ay"))
        self.state = {"roll_deg": d["roll_deg"].to_numpy(float), "pitch_deg": d["pitch_deg"].to_numpy(float)}
        self.pt = None


def lap_metrics(res) -> dict:
    d = res.df
    out = {"autocross peak lateral [g]": float(d.ay.abs().max() / G0), "autocross peak braking [g]": float(-d.ax.min() / G0),
           "autocross max roll [deg]": float(d.roll_deg.abs().max()), "autocross max pitch [deg]": float(d.pitch_deg.abs().max())}
    for nm, w in (("front", ("fl", "fr")), ("rear", ("rl", "rr"))):
        out[f"autocross max {nm} wheel travel [mm]"] = 1e3 * float(max(d[f"travel_{c}"].abs().max() for c in w))
        out[f"autocross lowest {nm} wheel load [N]"] = float(min(d[f"Fz_{c}"].min() for c in w))
    return out


class Runner:
    """The base laps of one car, and every variant measured against them."""

    def __init__(self, car, track_set, root, design=None, settings=None, folder=None, solve_missing=None, say=None):
        self.car, self.ts, self.root, self.design = car, track_set, Path(root), design
        self.settings, self.folder, self.solve_missing = settings or {}, folder, solve_missing
        self.say = say or (lambda _t: None)
        self._bases, self.why = {}, {}
        self.study = self._study(car.cfg, car.ptc)

    def _study(self, cfg, ptc, changes=()):
        from fsae_vd.mb_study import Study
        ts = self.ts
        own_course = [k for k in changes if k.startswith("vd.events.") or k == "special.track_set"]
        if "special.track_set" in own_course and changes["special.track_set"]:
            from fsae_vd.track_sets import load_track_set
            ts = load_track_set(changes["special.track_set"], root=self.root)
        S = Study(cfg, ptc, ts, root=self.root, logs={})
        if not own_course and hasattr(self, "study"):
            S._tracks = self.study._tracks
        return S

    def base(self, event):
        """The lap of the car as built (None when there is no usable one: ``why``)."""
        if event not in self._bases:
            try:
                self._bases[event] = MP.base(self.study, event, self.settings.get(event), self.solve_missing, self.folder, self.say)
            except MP.NoStoredLap as e:
                self._bases[event], self.why[event] = None, str(e)
        return self._bases[event]

    def event(self, event, study, as_built, how="auto"):
        """(lap time, solved lap or None, "solved" / "priced" / "rough" (priced, too large to trust) / reason it has no time)."""
        b = self.base(event)
        if b is None:
            return np.nan, None, self.why[event]
        if as_built:
            return b.time, b.lap, "solved"
        if how != "solve" and b.lap is not None:
            p = MP.price(b, study)
            if p.reliable:
                return b.time + p.change, None, "rough" if p.rough else "priced"
            if event not in MP.SOLVED:
                return np.nan, None, p.why
        r = MP.solve(b, study)
        return float(r.time), r, "solved"

    def run(self, variant, events, how="auto"):
        """One variant through the events: an fsae_susp Result (``laps`` holds only laps that were solved)."""
        import fsae_susp as SU
        from .study import build
        if how not in HOW:
            raise ValueError(f"how is one of {HOW}, not {how!r}")
        cfg, ptc, D = build(self.car, variant, self.design)
        S = self._study(cfg, ptc, variant.changes)
        as_built = not variant.changes and self.design is None
        times, points, laps, source, notes, table = {}, {}, {}, {}, [], None
        flying, moved = np.nan, False
        for e in events:
            t, lap, src = self.event(e, S, as_built, how)
            source[e] = src if src in ("solved", "priced", "rough") else "none"
            if source[e] == "none":
                notes.append(f"{e}: no time - {src}")
                continue
            if src == "rough":
                notes.append(f"{e}: a large change, so its price is rough (more than half of it can be wrong): solve it before choosing by it")
            if lap is not None and hasattr(lap, "df") and e != "skidpad":
                laps[e] = Lap(lap)
            b, ref = self.base(e), None
            if e == "endurance":
                flying = t
                r = MP.endurance(b, S, lap_time=t, lap=lap)
                table, ref = _endurance_table(r.laps), self._base_endurance().time
                notes += [n for n in r.notes[1:]]
                if not r.finished:
                    notes.append(f"endurance: does not finish ({', '.join(f'{k} in lap {n}' for k, n in r.flags.items())})")
                    times[e], points[e] = np.nan, 0.0
                    continue
                t = r.time
            times[e] = t
            pts = MP.points_at_pace(cfg.events, e, t, ref or b.time)
            if pts is not None:
                points[e] = pts
            moved = moved or abs(t / (ref or b.time) - 1) > 1e-9
        if variant.changes and times and not moved and "none" not in source.values():
            notes.append("no effect: the multibody car does not use what this variant changes")
        res = types.SimpleNamespace(vehicle=S.vehicle(), times=times, points=points, laps=laps, endurance=table, source=source)
        m = self._metrics(SU, res, D, events, flying, source)
        try:
            kin = SU.kinematics_table(res.vehicle)
        except Exception:
            kin = pd.DataFrame()
        r = SU.Result(variant.name, D, cfg, res, res.vehicle, m, kin, None, notes)
        r.ptc, r.variant, r.study = ptc, variant, S
        return r

    def _base_endurance(self):
        if getattr(self, "_end", None) is None:
            b = self.base("endurance")
            self._end = MP.endurance(b, self.study, lap=b.lap)
        return self._end

    @staticmethod
    def _metrics(SU, res, D, events, flying, source):
        from .study import _extra_metrics
        bare = types.SimpleNamespace(vehicle=res.vehicle, times=res.times, points=res.points, laps={})
        m = SU.metrics(bare, D, None)
        if np.isfinite(flying):
            m["endurance lap [s]"] = flying
        scored = [res.points.get(e, np.nan) for e in events]
        m["dynamic events total [pts]"] = float(np.sum(scored))          # an event without a time: no total to rank by
        if "autocross" in res.laps:
            for k, v in lap_metrics(res.laps["autocross"].res).items():
                m[k] = v
        for e, s in source.items():
            m[f"{e} lap"] = s
        for k, v in _extra_metrics(types.SimpleNamespace(laps={}, endurance=res.endurance, vehicle=res.vehicle), None).items():
            m[k] = v
        return m


def _endurance_table(laps: pd.DataFrame) -> pd.DataFrame:
    """The march's laps with the column names the comparison tables and plots read."""
    d = laps.rename(columns={"time_s": "lap_time_s", "coolant_C": "coolant_end_C", "oil_C": "oil_end_C", "fan_%": "fan_on_%"}).copy()
    if "torque_%" in d:
        d["derate_%"] = 100.0 - d["torque_%"]
    return d
