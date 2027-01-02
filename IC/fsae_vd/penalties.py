"""On-track and points penalties, applied to event times before scoring.

A penalty is a dict:
    {"event": "autocross", "kind": "cone", "count": 2, "reason": "two cones in the slalom"}
    {"event": "endurance", "kind": "off_course", "count": 1}
    {"event": "endurance", "kind": "time", "seconds": 35, "reason": "driver change overtime"}
    {"event": "overall",   "kind": "points", "points": 10, "reason": "late to tech"}
    {"event": "skidpad",   "kind": "dnf", "reason": "off course, run not counted"}
    {"event": "endurance", "kind": "dnf", "laps_done": 6, "laps_total": 10, "time_s": 799.949, "points": 15}
    {"event": "acceleration", "kind": "dna"}

A DNF keeps what the car did before it stopped (laps done of laps total, their time) and the
points the officials still gave: with ``points`` those are the event's score (and its efficiency
score stands), without them the event scores 0 and an endurance DNF loses efficiency. A DNA
(did not attempt) scores 0.

``seconds`` (time kinds) or ``points`` (points kind) override the default magnitude, so a team
can match whatever its year's rules or the officials actually gave. The defaults follow the
FSAE rules' dynamic-event penalties (cone down or out, off course, missed slalom); check them
against the rules of the competition you are scoring, like SCORING in scoring.py.

The lap sim never applies penalties: run_events / run_events_pt / run_events_ev score clean runs.
This module is only called on purpose (scoring a real competition result); the website uses it
only for a car's final results in the Garage, never for a simulated run.

The website's Garage uses the same table (assets/js/core/penalties.js in the
site repo): change both together.
"""
from __future__ import annotations

from .scoring import SCORING, points as event_points

EVENTS = ("acceleration", "skidpad", "autocross", "endurance")

# kind -> (label, default seconds per count by event; None = not a time penalty)
KINDS = {
    "cone":          ("Cone down or out (DOC)", {"acceleration": 2.0, "skidpad": 0.25, "autocross": 2.0, "endurance": 2.0}),
    "off_course":    ("Off course (OC)",        {"autocross": 20.0, "endurance": 20.0}),
    "missed_slalom": ("Missed slalom (= OC)",   {"autocross": 20.0, "endurance": 20.0}),
    "time":          ("Other time penalty",     {}),
    "points":        ("Points deduction",       None),
    "dnf":           ("DNF (did not finish)",   None),
    "dna":           ("DNA (did not attempt, 0 pts)", None),
}


def seconds(p: dict) -> float:
    """Seconds one penalty entry adds to its event's time (0 for points / DNF entries)."""
    kind = p.get("kind", "time")
    if kind not in KINDS:
        raise ValueError(f"unknown penalty kind {kind!r}; use one of {', '.join(KINDS)}")
    table = KINDS[kind][1]
    if table is None:
        return 0.0
    n = float(p.get("count", 1) or 0)
    if p.get("seconds") is not None:
        return n * float(p["seconds"])
    if p.get("event") not in table:
        raise ValueError(f"{KINDS[kind][0]} has no default for {p.get('event')!r}: give 'seconds'")
    return n * table[p["event"]]


def apply(times: dict, penalties: list, tmin: dict, other_points: dict | None = None) -> dict:
    """Penalized times and points.

    times         raw time per event (s), as the sim or the timing sheet gives them
    penalties     list of penalty dicts (see the module docstring)
    tmin          best time per event at the competition (s)
    other_points  points that are not recomputed here (efficiency, static events), by event

    Returns {"times", "points", "added_s", "deducted", "dnf", "total"}. Points deductions are
    taken from their event (or from the total when the event is "overall") and can go below zero.
    """
    times = {e: t for e, t in times.items() if t is not None}
    added = {e: 0.0 for e in times}
    deducted: dict[str, float] = {}
    dnf = set()
    kept: dict[str, float] = {}
    for p in penalties or []:
        e, kind = p.get("event"), p.get("kind", "time")
        if kind in ("dnf", "dna"):
            dnf.add(e)
            if kind == "dnf" and p.get("points") is not None:
                kept[e] = float(p["points"])
        elif kind == "points":
            deducted[e] = deducted.get(e, 0.0) + float(p.get("points", 0) or 0) * float(p.get("count", 1) or 1)
        elif e in added:
            added[e] += seconds(p)
    out_t = {e: (None if e in dnf else t + added[e]) for e, t in times.items()}
    pts = dict(other_points or {})
    for e, t in out_t.items():
        if e in SCORING:
            pts[e] = 0.0 if t is None else event_points(e, t, tmin[e])
    if "endurance" in dnf and "endurance" not in kept:
        pts["efficiency"] = 0.0          # no efficiency score without a finished endurance (unless the officials' points are given)
    for e in dnf:
        if e in EVENTS:
            out_t[e] = None
        pts[e] = kept.get(e, 0.0)
    for e, d in deducted.items():
        if e != "overall":
            pts[e] = pts.get(e, 0.0) - d
    total = sum(pts.values()) - deducted.get("overall", 0.0)
    return {"times": out_t, "points": pts, "added_s": added, "deducted": deducted, "dnf": sorted(dnf), "total": total}


def penalize(res, cfg, penalties: list) -> dict:
    """``apply`` on a sim result (run_events / run_events_pt / run_events_ev) with the car's own Tmin.

        res = run_events_pt(cfg, pt)
        penalize(res, cfg, [{"event": "autocross", "kind": "cone", "count": 1}])
    """
    ev = cfg.events
    tmin = {e: getattr(ev, f"tmin_{'accel' if e == 'acceleration' else e}", None) for e in EVENTS}
    times = {e: t for e, t in res.times.items() if e in EVENTS and tmin.get(e) is not None}
    other = {e: p for e, p in res.points.items() if e not in times}
    return apply(times, penalties, tmin, other)
