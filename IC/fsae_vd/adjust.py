"""Trackside-adjustment optimization for the CT17.

Builds the set of settings the car can physically reach (from
``cfg.adjustability``), searches it separately for each Michigan event, and
reports the best adaptation with its predicted time and points.

Search: exhaustive when the discrete space is small, otherwise coordinate
descent (try every value of one adjustment with the others fixed, cycle until
nothing improves) with random restarts, which suits a space of a few discrete
knobs and never returns a setup worse than the baseline.

``optimize_all_events_mb`` / ``optimize_event_mb`` do it on the multibody car (``mb_price``: every setting priced from one
solved lap, the pick confirmed by its own lap): use these. ``optimize_all_events`` / ``optimize_event`` drive the archived
quasi-steady lap; they stay for the website, where the multibody optimizer cannot run in the browser, and for checks.
"""
from __future__ import annotations

import dataclasses as dc
import itertools

import numpy as np
import pandas as pd

from .config import CarConfig, MissingDataError
from . import lapsim
from .optimize import evaluate
from .units import to_unit

EVENTS = ("acceleration", "skidpad", "autocross", "endurance")


@dc.dataclass
class Feature:
    name: str
    path: str
    values: list
    unit: str = ""

    def show(self, v):
        if isinstance(v, str) or v is None:
            return v
        return round(to_unit(v, self.unit), 4) if self.unit else v


def build_space(cfg: CarConfig):
    """Features that can be optimized now, and the ones left out (with the reason)."""
    a = cfg.adjustability
    feats, skipped = [], []
    if a.spring_rates:
        feats += [Feature("front spring", "front.spring_rate", list(a.spring_rates), "lbf/in"),
                  Feature("rear spring", "rear.spring_rate", list(a.spring_rates), "lbf/in")]
    else:
        skipped.append(("springs", "adjustability.spring_rates empty"))
    if a.arb_blades:
        blades = list(a.arb_blades) + ([0.0] if a.arb_can_disconnect else [])
        for nm, ax in (("front", cfg.front), ("rear", cfg.rear)):
            if ax.hardpoint_file or ax.arb_motion_ratio is not None:
                feats.append(Feature(f"{nm} ARB blade", f"{nm}.arb_blade_length", blades, "in"))
            else:
                skipped.append((f"{nm} ARB", "needs hardpoints or arb_motion_ratio"))
    if shim_pack_known(a):
        steps = shim_changes(a)
        feats += [Feature("front camber shims", "adjust.camber_shim_front", steps, "in"),
                  Feature("rear camber shims", "adjust.camber_shim_rear", steps, "in")]
    elif a.camber_shim_range and a.shim_thicknesses:
        steps = _shim_totals(a.shim_thicknesses, *a.camber_shim_range)
        feats += [Feature("front camber shims", "adjust.camber_shim_front", steps, "in"),
                  Feature("rear camber shims", "adjust.camber_shim_rear", steps, "in")]
    else:
        skipped.append(("camber shims", "adjustability.camber_shim_range not recorded"))
    if a.tie_rod_range and a.tie_rod_step:
        vals = list(np.arange(a.tie_rod_range[0], a.tie_rod_range[1] + 1e-9, a.tie_rod_step))
        feats += [Feature("front toe (tie-rod length)", "adjust.tie_rod_front", vals, "mm"),
                  Feature("rear toe (toe-link length)", "adjust.tie_rod_rear", vals, "mm")]
    else:
        skipped.append(("toe", "adjustability.tie_rod_range / tie_rod_step not recorded"))
    if a.pull_rod_range and a.pull_rod_step:
        vals = list(np.arange(a.pull_rod_range[0], a.pull_rod_range[1] + 1e-9, a.pull_rod_step))
        feats += [Feature("front ride height (pull-rod length)", "adjust.pull_rod_front", vals, "mm"),
                  Feature("rear ride height (pull-rod length)", "adjust.pull_rod_rear", vals, "mm")]
    else:
        skipped.append(("ride height", "adjustability.pull_rod_range / pull_rod_step not recorded"))
    ws = [w for w in a.wing_settings if all(cfg.aero.settings.get(w, {}).get(k) is not None
                                            for k in ("ClA_front", "ClA_rear", "CdA"))]
    if ws:
        feats.append(Feature("wing setting", "adjust.wing_setting", ws))
    else:
        skipped.append(("wing angle", "aero.settings has no ClA/CdA values per setting"))
    mf_p = False
    if cfg.tires.model == "mf61" and cfg.tires.tir_file:
        from .mf61 import load_tir
        co = load_tir(cfg.tires.tir_file)
        mf_p = any(abs(co.get(k, 0.0)) > 0 for k in ("PPY1", "PPY2", "PPY3", "PPY4", "PPX1", "PPX3"))
    if a.pressure_range and a.pressure_step and mf_p:
        vals = list(np.arange(a.pressure_range[0], a.pressure_range[1] + 1e-6, a.pressure_step))
        feats += [Feature("front tire pressure (hot)", "tires.pressure_front", vals, "psi"),
                  Feature("rear tire pressure (hot)", "tires.pressure_rear", vals, "psi")]
    elif a.pressure_range and a.pressure_step:
        skipped.append(("tire pressure", "grip effect of pressure needs an MF 6.1 tire fitted to data at "
                                         "several pressures (tires.model = 'mf61')"))
    else:
        skipped.append(("tire pressure", "adjustability.pressure_range / pressure_step not recorded"))
    skipped.append(("dampers", "quasi-steady model: damping does not change steady-state lap time"))
    return feats, skipped


# ------------------------------------------------------------------ camber shim packs
def shim_pack_known(a) -> bool:
    """True when the pack fitted at the static camber and the bracket's limit are recorded."""
    return bool(a.shim_thicknesses) and len(a.shims_installed or []) == len(a.shim_thicknesses) and bool(a.shims_max)


def shim_stack(a, counts) -> float:
    """Stack thickness [m] of ``counts`` shims of each ``a.shim_thicknesses`` size."""
    return float(sum(int(n) * float(t) for n, t in zip(counts, a.shim_thicknesses)))


def shim_packs(a):
    """Every pack the upper bracket takes (0 .. shims_max shims in all): [(counts, change in stack thickness [m]
    from the pack fitted at the static camber)]. A negative change means shims taken out (more negative camber)."""
    if not shim_pack_known(a):
        return []
    base = shim_stack(a, a.shims_installed)
    out = []
    for counts in itertools.product(range(int(a.shims_max) + 1), repeat=len(a.shim_thicknesses)):
        if sum(counts) <= int(a.shims_max):
            out.append((tuple(counts), round(shim_stack(a, counts) - base, 7)))
    return out


def shim_changes(a):
    """The distinct stack-thickness changes the bracket can reach, sorted [m]."""
    return sorted({d for _, d in shim_packs(a)})


def shim_change_range(a):
    """(least, most) change in stack thickness [m]: every shim out, the bracket full of the thickest shims."""
    ch = shim_changes(a)
    return (ch[0], ch[-1]) if ch else None


def shim_counts_for(a, change):
    """The pack that gives ``change`` [m] (closest, then fewest shims swapped from the fitted pack), or None."""
    packs = shim_packs(a)
    if not packs:
        return None
    base = list(a.shims_installed)
    return min(packs, key=lambda p: (round(abs(p[1] - change), 7), sum(abs(c - b) for c, b in zip(p[0], base))))[0]


def _shim_totals(thicknesses, lo, hi, n_max=8):
    tot = set()
    for counts in itertools.product(range(-n_max, n_max + 1), repeat=len(thicknesses)):
        t = sum(c * th for c, th in zip(counts, thicknesses))
        if lo - 1e-9 <= t <= hi + 1e-9:
            tot.add(round(t, 7))
    return sorted(tot)


# ------------------------------------------------------------------ on the multibody car
def _spread(values, n=6):
    """At most ``n`` of the values, evenly over the list with both ends."""
    if len(values) <= n:
        return list(values)
    return [values[i] for i in sorted({int(round(q)) for q in np.linspace(0, len(values) - 1, n)})]


def optimize_event_mb(study, event, feats=None, confirm=None, base=None, min_gain=1e-3, min_clearance=0.005, say=None):
    """Best reachable setup for one event on ``study``'s multibody car (``mb_study.Study``).

    Each setting is tried at up to six values over its range, then at the neighbors of the best, the others held, until nothing
    improves. The skidpad is solved every time; the other events are priced from the car's own lap (first order).
    ``confirm``: solve the chosen setup and keep it only if that lap is quicker, else go half way back (default: on for
    the acceleration, off for the courses, where a lap takes long: their result then says "priced"). A setting that gains less
    than ``min_gain`` [s] stays as it is. A solved lap that comes closer to the ground than ``min_clearance`` [m] is refused; a
    priced one has no motion of its own to check, and the notes say so. The car as it is set now is the baseline, also where its value is not in the list."""
    import copy
    from . import mb_price as MP
    say = say or (lambda _t: None)
    if feats is None:
        feats, _ = build_space(study.vehicle().cfg)
    if not feats:
        raise MissingDataError("no adjustable features with recorded ranges")
    confirm = event in MP.SOLVED if confirm is None else confirm
    b = base or MP.base(study, event)
    now = {f.path: study.value(f.path) for f in feats}
    # a number left empty in the config is its zero (no shim change); anything else keeps None = as built
    key = lambda v: tuple(sorted((p, q) for p, q in v.items() if q != now[p]))
    cache, laps = {(): float(b.time)}, {}

    def car(values):
        S = copy.copy(study)
        S.overrides = {**study.overrides, **{p: q for p, q in values.items() if q != now[p]}}
        S._veh, S._models, S._ocps, S._last, S._qss, S.history = {}, {}, {}, {}, {}, []
        return S

    def clears(S, r):
        low = [q for q in MP.clearance(S, r) if np.isfinite(q)]
        return not low or min(low) >= min_clearance

    def time_of(values):
        k = key(values)
        if k not in cache:
            try:
                if b.lap is None:
                    S = car(values)
                    r = MP.solve(b, S)
                    cache[k] = float(r.time) if clears(S, r) else np.inf
                else:
                    p = MP.price(b, car(values))
                    cache[k] = b.time + p.change if p.reliable else np.inf
            except MissingDataError:
                raise
            except Exception as e:  # noqa: BLE001                    # a setup the car cannot hold is not a candidate
                say(f"{event}: {k}: {type(e).__name__}: {e}")
                cache[k] = np.inf
        return cache[k]

    best = dict(now)
    for _ in range(3):
        before = time_of(best)
        for f in feats:
            vals = list(f.values)
            t = {q: time_of({**best, f.path: q}) for q in _spread(vals)}
            q = min(t, key=t.get)
            i = vals.index(q)
            near = vals if len(vals) <= 6 else vals[max(0, i - 2):i + 3]
            t.update({q: time_of({**best, f.path: q}) for q in near})
            q = min(t, key=t.get)
            if t[q] < time_of(best) - 1e-9:
                best[f.path] = q
                say(f"{event}: {f.name} -> {f.show(q)} {f.unit} ({t[q] - b.time:+.3f} s)")
        if before - time_of(best) < min_gain:
            break
    for f in feats:                                                   # keep what is on the car where a change gains nothing
        trial = {**best, f.path: now[f.path]}
        if time_of(trial) <= time_of(best) + min_gain:
            best = trial
    promised, how = time_of(best), "solved" if b.lap is None else "priced"
    lap = None
    if confirm and b.lap is not None and key(best):
        for _ in range(4):
            say(f"{event}: solving the chosen setup")
            try:
                S = car(best)
                lap = MP.solve(b, S)
                if not clears(S, lap):
                    say(f"{event}: closer to the ground than {1e3 * min_clearance:.0f} mm")
                    lap = None
            except Exception as e:  # noqa: BLE001
                say(f"{event}: {type(e).__name__}: {e}")
                lap = None
            if lap is not None and lap.time < b.time:
                break
            lap = None
            back = {f.path: _half_way(f, now[f.path], best[f.path]) for f in feats}
            if key(back) in ((), key(best)):
                best = dict(now)
                break
            best = back
        how = "solved"
    t1 = float(lap.time) if lap is not None else time_of(best)
    t0, ref, notes = b.time, b.time, []
    if how == "priced" and key(best):
        notes.append("priced from the car's own lap: several settings together and the ground clearance are only checked by "
                     "confirm=True")
        if MP.price(b, car(best)).rough:
            notes.append("the gain is too large to trust as a price: solve it before using this setup")
    if event == "endurance":
        r0, r1 = MP.endurance(b, study, lap=b.lap), MP.endurance(b, car(best), lap_time=t1, lap=lap)
        t0, t1, ref = r0.time, r1.time, r0.time
        notes += [f"does not finish: {k} in lap {n}" for k, n in r1.flags.items()]
    cfg = car(best).configs()[0]
    table = pd.DataFrame([{"adjustment": f.name, "baseline": f.show(now[f.path]), "best": f.show(best[f.path]),
                           "unit": f.unit, "changed": best[f.path] != now[f.path]} for f in feats])
    return {"event": event, "baseline_time": t0, "best_time": t1, "how": how if key(best) else "as set",
            "promised_lap": promised, "baseline_points": MP.points_at_pace(cfg.events, event, t0, ref),
            "best_points": MP.points_at_pace(cfg.events, event, t1, ref), "settings": table, "best_cfg": cfg,
            "values": {p: q for p, q in best.items() if q != now[p]}, "lap": lap, "notes": notes, "evaluations": len(cache) - 1}


def _half_way(f, now, v):
    """The listed value about half way back to what is on the car."""
    if v == now or isinstance(v, str) or now is None:
        return now
    mid = 0.5 * (now + v)
    q = min(f.values, key=lambda x: abs(x - mid))
    return q if abs(q - now) < abs(v - now) else now


def optimize_all_events_mb(study, events=EVENTS, confirm=None, say=None):
    """``optimize_event_mb`` for every event, with the same result as ``optimize_all_events``. An event whose lap has not
    been solved yet is reported with the reason."""
    from . import mb_price as MP
    feats, skipped = build_space(study.vehicle().cfg)
    skipped = [s for s in skipped if s[0] != "dampers"] + [("dampers", "no recorded settings to choose from (they do move this lap)")]
    out, rows = {}, []
    for e in events:
        try:
            r = optimize_event_mb(study, e, feats, confirm=confirm, say=say)
        except MP.NoStoredLap as err:
            rows.append({"event": e, "status": str(err)})
            continue
        out[e] = r
        rows.append({"event": e, "baseline_s": r["baseline_time"], "adapted_s": r["best_time"],
                     "gain_s": r["baseline_time"] - r["best_time"], "baseline_pts": r["baseline_points"],
                     "adapted_pts": r["best_points"], "lap": r["how"],
                     "changes": "; ".join(f"{a}: {x} -> {c} {u}" for a, x, c, u, ch in
                                          r["settings"].itertuples(index=False) if ch) or "keep baseline"})
    settings = pd.concat({e: r["settings"].set_index("adjustment")["best"] for e, r in out.items()}, axis=1) \
        if out else pd.DataFrame()
    return {"summary": pd.DataFrame(rows).set_index("event"), "settings_by_event": settings, "per_event": out,
            "features": feats, "not_optimized": pd.DataFrame(skipped, columns=["feature", "reason"])}


def _apply(cfg, feats, idx):
    c = cfg.copy()
    for f, i in zip(feats, idx):
        c.set(f.path, f.values[i])
    return c


def _event_time(cfg, event, tracks, min_clearance):
    ev = evaluate(cfg, tracks, (event,))
    t = ev["times"].get(event, np.inf)
    pen = 0.0
    for k in ("clearance_front", "clearance_rear"):
        if np.isfinite(ev[k]) and ev[k] < min_clearance:
            pen += 1e3 * (min_clearance - ev[k])
    return t * (1 + pen), ev


def optimize_event(cfg: CarConfig, event: str, feats=None, tracks=None, max_exhaustive=600, restarts=4,
                   seed=0, min_clearance=0.005):
    """Best reachable setup for one event. Returns dict with baseline/best time,
    settings table and the EventResults of the best setup."""
    if feats is None:
        feats, _ = build_space(cfg)
    if not feats:
        raise MissingDataError("no adjustable features with recorded ranges")
    # baseline index: nearest available value to the current setting
    base_idx = []
    for f in feats:
        cur = cfg.get(f.path)
        if isinstance(f.values[0], str):
            base_idx.append(f.values.index(cur) if cur in f.values else 0)
        else:
            cur = cur if cur is not None else f.values[len(f.values) // 2]
            base_idx.append(int(np.argmin([abs(v - cur) for v in f.values])))
    cache = {}

    def J(idx):
        idx = tuple(idx)
        if idx not in cache:
            try:
                cache[idx] = _event_time(_apply(cfg, feats, idx), event, tracks, min_clearance)[0]
            except MissingDataError:
                raise
            except Exception:
                cache[idx] = np.inf
        return cache[idx]

    base_t = J(base_idx)
    sizes = [len(f.values) for f in feats]
    if np.prod(sizes) <= max_exhaustive:
        best = min(itertools.product(*[range(n) for n in sizes]), key=J)
    else:
        rng = np.random.default_rng(seed)
        starts = [list(base_idx)] + [[int(rng.integers(n)) for n in sizes] for _ in range(restarts)]
        best = list(base_idx)
        for s in starts:
            cur = list(s)
            improved = True
            while improved:
                improved = False
                for i, n in enumerate(sizes):
                    cand = min(range(n), key=lambda v: J(cur[:i] + [v] + cur[i + 1:]))
                    if J(cur[:i] + [cand] + cur[i + 1:]) < J(cur) - 1e-9:
                        cur[i] = cand
                        improved = True
            if J(cur) < J(best):
                best = cur
    best = list(best)
    # parsimony: keep baseline value where changing it gains < 1 ms
    for i in range(len(best)):
        trial = best[:i] + [base_idx[i]] + best[i + 1:]
        if J(trial) <= J(best) + 1e-3:
            best = trial
    best_cfg = _apply(cfg, feats, best)
    res = lapsim.run_events(best_cfg, tracks=tracks, events=(event,))
    base_res = lapsim.run_events(_apply(cfg, feats, base_idx), tracks=tracks, events=(event,))
    table = pd.DataFrame([{"adjustment": f.name, "baseline": f.show(f.values[b]), "best": f.show(f.values[k]),
                           "unit": f.unit, "changed": b != k}
                          for f, b, k in zip(feats, base_idx, best)])
    return {"event": event, "baseline_time": base_res.times[event], "best_time": res.times[event],
            "baseline_points": base_res.points.get(event), "best_points": res.points.get(event),
            "settings": table, "best_cfg": best_cfg, "result": res, "baseline_result": base_res,
            "evaluations": len(cache)}


def optimize_all_events(cfg: CarConfig, tracks=None, events=EVENTS, **kw):
    feats, skipped = build_space(cfg)
    out, rows = {}, []
    for e in events:
        if e in ("autocross", "endurance") and not ((tracks or {}).get(e) or getattr(cfg.events, f"{e}_track")):
            rows.append({"event": e, "status": "no track supplied"})
            continue
        r = optimize_event(cfg, e, feats, tracks, **kw)
        out[e] = r
        rows.append({"event": e, "baseline_s": r["baseline_time"], "adapted_s": r["best_time"],
                     "gain_s": r["baseline_time"] - r["best_time"],
                     "baseline_pts": r["baseline_points"], "adapted_pts": r["best_points"],
                     "changes": "; ".join(f"{a}: {b} -> {c} {u}" for a, b, c, u, ch in
                                          r["settings"].itertuples(index=False) if ch) or "keep baseline"})
    summary = pd.DataFrame(rows).set_index("event")
    settings = pd.concat({e: r["settings"].set_index("adjustment")["best"] for e, r in out.items()}, axis=1) \
        if out else pd.DataFrame()
    return {"summary": summary, "settings_by_event": settings, "per_event": out,
            "features": feats, "not_optimized": pd.DataFrame(skipped, columns=["feature", "reason"])}
