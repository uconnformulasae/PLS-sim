"""Several versions of the car through the lap simulation at once, side by side, ranked.

    import fsae_compare as FC
    study = FC.Study.baseline(ROOT, TS)                    # the calibrated car as built (engine, grip, tracks)
    cmp = study.compare([
        FC.Variant("lower inboard pickups 10 mm", {"susp.front.lower_arm_inboard.dz": -10}),
        FC.Variant("upper ball joint up 5 mm",    {"susp.front.move.UPRI_UppPnt.dz": 5}),
        FC.Variant("both",                        {"susp.front.lower_arm_inboard.dz": -10, "susp.front.move.UPRI_UppPnt.dz": 5}),
    ])
    cmp.summary()        # times, points and their change from the car as built, best first
    cmp.best()           # the winning variant
    cmp.plot_deltas(); cmp.plot_laps("autocross"); cmp.plot_gg()

A ``Variant`` is a name and a dict of changes {parameter key: value} (keys: ``fsae_compare.catalog``). Values: what
``cfg.set`` takes for ``vd.*`` / ``pt.*`` keys (SI numbers or strings with units, "300 lbf/in"); millimeters, degrees and
kg for ``susp.*`` keys. Every variant starts from the same car: grip (tires.lambda_mu) and the engine are calibrated once
on the car as built and held, so a difference between variants is the change's doing.

Each run is cached by its changes, so re-running a comparison after editing one variant only runs that one.

The laps are the full multibody car's (``fsae_compare.multibody``): the car as built is solved, every variant is priced from
that lap in seconds, and ``study.solve(cmp, name)`` gives a variant its own solved laps. ``Study.baseline(...,
model="quasi-steady")`` runs the archived quasi-steady simulation instead, for history and verification.
"""
from __future__ import annotations

import contextlib
import copy
import dataclasses as dc
import io
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from fsae_vd.units import G0, INCH

ROOT = Path(__file__).resolve().parents[1]
EVENTS = ("acceleration", "skidpad", "autocross", "endurance")
MODELS = ("multibody", "quasi-steady")
SAVED = ROOT / "designs" / "compare"

# what "best" means: column of the summary, and whether larger is better
OBJECTIVES = {
    "dynamic events total [pts]": True,
    "acceleration [s]": False, "skidpad [s]": False, "autocross [s]": False, "endurance [s]": False,
    "endurance lap [s]": False, "efficiency [pts]": True, "endurance fuel [L]": False,
}


# ------------------------------------------------------------------------------------------------ variants
@dc.dataclass
class Variant:
    name: str
    changes: dict = dc.field(default_factory=dict)
    note: str = ""

    def key(self, events=EVENTS):
        return json.dumps({"c": {k: _plain(v) for k, v in sorted(self.changes.items())}, "e": list(events)}, sort_keys=True)

    def to_dict(self):
        return {"name": self.name, "note": self.note, "changes": {k: _plain(v) for k, v in self.changes.items()}}

    @classmethod
    def from_dict(cls, d):
        return cls(d["name"], dict(d.get("changes") or {}), d.get("note", ""))


def _plain(v):
    if isinstance(v, (np.floating, np.integer)):
        return v.item()
    if isinstance(v, (list, tuple, np.ndarray)):
        return [_plain(x) for x in v]
    return v


def save_set(variants, name, folder=None):
    """Write a list of variants to designs/compare/<name>.json (re-load with load_set)."""
    folder = Path(folder or SAVED)
    folder.mkdir(parents=True, exist_ok=True)
    p = folder / f"{name}.json"
    p.write_text(json.dumps([v.to_dict() for v in variants], indent=1))
    return p


def load_set(name, folder=None):
    p = Path(name)
    if not p.exists():
        p = Path(folder or SAVED) / f"{name}.json"
    return [Variant.from_dict(d) for d in json.loads(p.read_text())]


def list_sets(folder=None):
    return sorted(p.stem for p in Path(folder or SAVED).glob("*.json"))


# ------------------------------------------------------------------------------------------------ applying changes
_SUSP_ORDER = ("move", "lower_arm_inboard", "upper_arm_inboard", "kpi", "caster", "half_track", "camber", "toe",
               "lower_arm_angle", "upper_arm_angle", "rod_type", "rod_angle", "rocker", "rod_arm", "damper_arm",
               "rocker_angle", "member", "upright_mass_change")


def _susp_sort(k):
    w = k.split(".")[2]
    return (_SUSP_ORDER.index(w) if w in _SUSP_ORDER else 99, k)


def apply_susp(D, changes: dict):
    """Apply the susp.* changes to a SuspensionDesign (in place)."""
    keys = sorted([k for k in changes if k.startswith("susp.")], key=_susp_sort)
    rocker = {}
    upright = {}
    for k in keys:
        v = changes[k]
        parts = k.split(".")
        axle, what = parts[1], parts[2]
        if what == "move":                                     # susp.front.move.UPRI_UppPnt.dz
            pt, d = parts[3], parts[4]
            D.move(axle, pt, **{d: float(v)})
        elif what in ("lower_arm_inboard", "upper_arm_inboard"):
            arm = "Low" if what.startswith("lower") else "Upp"
            D.move(axle, [f"CHAS_{arm}For", f"CHAS_{arm}Aft"], **{parts[3]: float(v)})
        elif what in ("kpi", "caster"):
            upright[f"{what}_deg"] = float(v)
            if not any(x.split(".")[2] in ("kpi", "caster") and x.split(".")[1] == axle and x > k for x in keys):
                D.set_upright(axle, **upright)
                upright = {}
        elif what == "half_track":
            D.set_wheel(axle, half_track=f"{float(v)} mm")
        elif what == "camber":
            D.set_wheel(axle, camber_deg=float(v))
        elif what == "toe":
            D.set_wheel(axle, toe_deg=float(v))
        elif what in ("lower_arm_angle", "upper_arm_angle"):
            D.set_arm_angle(axle, what.split("_")[0], float(v))
        elif what == "rod_type":
            D.set_rod(axle, rod_type=str(v))
        elif what == "rod_angle":
            D.set_rod_angle(axle, float(v))
        elif what == "rocker":                                 # susp.front.rocker.dz
            D.move_rocker(axle, **{parts[3]: f"{float(v)} mm"})
        elif what in ("rod_arm", "damper_arm", "rocker_angle"):
            rocker[{"rocker_angle": "angle_deg"}.get(what, what)] = float(v)
            rest = [x for x in keys if x.split(".")[1] == axle and x.split(".")[2] in ("rod_arm", "damper_arm", "rocker_angle") and x > k]
            if not rest:
                D.set_rocker(axle, **rocker)
                rocker = {}
        elif what == "member":                                 # susp.front.member.lower_arm.od
            m, prop = parts[3], parts[4]
            D.set_member(axle, m, **{prop: v if prop == "material" else float(v)})
        elif what == "upright_mass_change":
            D.set_upright_mass(axle, change=f"{float(v)} kg")
        else:
            raise KeyError(f"unknown suspension change '{k}'")
    return D


def _set_nested(cfg, path, value):
    """vd.aero.components.front_wing.ground_clearance / vd.aero.drs.enabled: dict entries of the config."""
    from fsae_vd.units import parse_quantity
    parts = path.split(".")
    obj = cfg
    i = 0
    while i < len(parts) - 1 and not isinstance(obj, dict):
        obj = getattr(obj, parts[i])
        i += 1
    for p in parts[i:-1]:
        obj = obj.setdefault(p, {})
    leaf = parts[-1]
    if isinstance(value, str):
        value = parse_quantity(value, angle_field=leaf.endswith("_deg"), accel_field=leaf.endswith("_ay"))
    obj[leaf] = value


def _added_mass(cfg, kg, x, z):
    """A part of kg at x behind the front axle, height z (SI): car mass, front weight and CG height move."""
    if not kg:
        return
    c = cfg
    L, m0 = c.geometry.wheelbase, c.mass.total
    x0 = (1 - c.mass.front_weight_fraction) * L
    m1 = m0 + kg
    if m1 <= 0:
        raise ValueError("the car would have no mass left")
    x = x0 if x is None else x
    z = c.mass.cg_height if z is None else z
    c.mass.mass_no_driver += kg
    c.mass.front_weight_fraction = 1 - (m0 * x0 + kg * x) / m1 / L
    c.mass.cg_height = (m0 * c.mass.cg_height + kg * z) / m1


def build(car, variant: Variant, design=None):
    """(cfg, ptc, design) of a variant: the suspension design with the susp.* changes, then every vd.* / pt.* change,
    then the special.* changes. ``car`` is an fsae_susp Car (cfg, ptc as built)."""
    import fsae_susp as SU
    from fsae_vd import aero_study as AS
    ch = variant.changes
    D0 = design or SU.SuspensionDesign.from_config(car.cfg)
    D = D0.copy(name=variant.name)
    susp = {k: v for k, v in ch.items() if k.startswith("susp.")}
    if susp:
        apply_susp(D, susp)
        cfg = D.to_config(car.cfg)
    else:
        cfg = car.cfg.copy()
    ptc = car.ptc.copy() if car.ptc is not None else None
    for k, v in ch.items():
        if k.startswith("vd."):
            path = k[3:]
            if path.startswith(("aero.components.", "aero.drs.", "aero.settings.", "tires.lambda_mu_model_ratio.")):
                _set_nested(cfg, path, v)
            else:
                cfg.set(path, v)
        elif k.startswith("pt."):
            if ptc is None:
                raise ValueError(f"{k}: this car has no powertrain config")
            if k == "pt.gearbox.shift_rpm" and v in (0, 0.0):
                v = None
            ptc.set(k[3:], v)
    sp = {k[8:]: v for k, v in ch.items() if k.startswith("special.")}
    if sp.get("tir_file"):
        p = Path(sp["tir_file"])
        cfg.tires.tir_file = str(p if p.is_absolute() else ROOT / p)
        cfg.tires.model = "mf61"
    if "frame_stiffness" in sp:
        from fsae_vd.units import parse_quantity
        k_ = parse_quantity(sp["frame_stiffness"])
        cfg.mass.chassis_torsional_stiffness = None if not k_ or not np.isfinite(k_) else float(k_)
    if sp.get("added_mass.kg"):
        from fsae_vd.units import parse_quantity as Q
        _added_mass(cfg, Q(sp["added_mass.kg"]), Q(sp.get("added_mass.x")), Q(sp.get("added_mass.z")))
    if sp.get("track_set"):
        from fsae_vd.track_sets import load_track_set
        kw = load_track_set(sp["track_set"], root=ROOT).build_car_kwargs()
        for e in ("autocross", "endurance"):
            t = kw.get(f"{e}_track")
            setattr(cfg.events, f"{e}_track", str(ROOT / t) if t else None)
    if sp.get("wings_off"):
        cfg = AS.wings_off(cfg)
    if sp.get("constant_aero"):
        cfg = AS.constant_aero(cfg)
    unknown = [k for k in ch if not k.startswith(("susp.", "vd.", "pt.", "special."))]
    known_sp = {"tir_file", "frame_stiffness", "added_mass.kg", "added_mass.x", "added_mass.z", "track_set", "wings_off", "constant_aero"}
    unknown += [f"special.{k}" for k in sp if k not in known_sp]
    if unknown:
        raise KeyError(f"unknown change(s): {', '.join(unknown)}")
    cfg.name = variant.name
    return cfg, ptc, D


# ------------------------------------------------------------------------------------------------ running
def _extra_metrics(res, ptc):
    """Powertrain / endurance numbers next to the fsae_susp metrics."""
    d = {}
    acc = res.laps.get("acceleration")
    summ = getattr(acc, "summary", None) or {}
    if "trap_speed_kph" in summ:
        d["acceleration trap speed [km/h]"] = summ["trap_speed_kph"]
    end = getattr(res, "endurance", None)
    if end is not None and len(end):
        d["endurance fuel [L]"] = float(end["fuel_L"].sum())
        d["endurance laps"] = int(len(end))
        d["endurance hottest coolant [degC]"] = float(end["coolant_end_C"].max())
        d["endurance largest derate [%]"] = float(end["derate_%"].max())
        if "fuel_left_L" in end:
            d["fuel left at the end [L]"] = float(end["fuel_left_L"].iloc[-1])
    tab = getattr(res, "tables", None)
    if tab is not None and hasattr(tab, "v_top"):
        d["top speed [km/h]"] = 3.6 * float(tab.v_top)
    veh = res.vehicle
    for nm, attr in (("ClA front [m^2]", "claf"), ("ClA rear [m^2]", "clar"), ("CdA [m^2]", "cda")):
        if hasattr(veh, attr):
            try:
                d[nm] = float(getattr(veh, attr))
            except Exception:
                pass
    return d


def run_variant(car, variant: Variant, events=EVENTS, design=None, quiet=True):
    """One variant through the events. Returns an fsae_susp Result (metrics, kinematics, link loads, checks)."""
    import fsae_susp as SU
    from fsae_susp import loads as SL
    from fsae_vd import aero_study as AS
    cfg, ptc, D = build(car, variant, design)
    out = io.StringIO()
    with contextlib.redirect_stdout(out) if quiet else contextlib.nullcontext():
        res = AS.run(cfg, ptc, events=events)
    veh = res.vehicle
    try:
        infl = {w: SL.Influence(D.axle(w).corner()) for w in ("front", "rear")}
        peaks = SL.peak_link_loads(veh, res.laps, infl, [e for e in events if e in res.laps])
    except Exception:
        peaks = None
    m = SU.metrics(res, D, peaks)
    for k, v in _extra_metrics(res, ptc).items():
        m[k] = v
    try:
        kin = SU.kinematics_table(veh)
    except Exception:
        kin = pd.DataFrame()
    checks = []
    if any(k.startswith("susp.") for k in variant.changes):
        try:
            checks = SU.check(D, veh, res)
        except Exception as e:
            checks = [f"check failed: {e}"]
    r = SU.Result(variant.name, D, cfg, res, veh, m, kin, peaks, checks)
    r.ptc = ptc
    r.variant = variant
    return r


@dc.dataclass
class Study:
    """The car every variant starts from, and a cache of runs."""
    car: object                                  # fsae_susp Car (cfg, ptc, info)
    events: tuple = EVENTS
    baseline_name: str = "as built"
    cache: dict = dc.field(default_factory=dict)
    design: object = None                        # suspension design the variants start from (None = as built)
    model: str = "quasi-steady"                  # "multibody" needs a track set: use ``baseline``
    track_set: object = None
    root: object = ROOT
    solve_missing: object = None                 # True: solve (and store) a course lap the car as built does not have yet
    settings: dict = dc.field(default_factory=dict)   # {event: mb_study.MBSettings}, default the predictive setup
    laps_folder: object = None                   # where the base laps are kept (default data/mb/laps)

    @classmethod
    def baseline(cls, root=ROOT, track_set=None, events=EVENTS, model="multibody", solve_missing=None, settings=None,
                 laps_folder=None, **kw):
        """The calibrated car as built. ``model``: "multibody" (the predictive laps) or "quasi-steady" (archived,
        verification). The multibody car is calibrated without the logs, so that it is the car of the stored, golden and
        website laps on every computer (the logs move its constants in the fourth digit)."""
        import fsae_susp as SU
        if model not in MODELS:
            raise ValueError(f"model is one of {MODELS}, not {model!r}")
        if model == "multibody":
            kw.setdefault("use_logs", False)
            if track_set is None:
                from fsae_vd.track_sets import load_track_set
                track_set = load_track_set("ic_2026", root=root)
        return cls(SU.baseline_car(root, track_set, **kw), tuple(events), model=model, track_set=track_set, root=root,
                   solve_missing=solve_missing, settings=dict(settings or {}), laps_folder=laps_folder)

    @property
    def multibody(self):
        """The runner that holds the base laps (built on first use)."""
        if getattr(self, "_mb", None) is None or self._mb.design is not self.design or self._mb.car is not self.car:
            from .multibody import Runner
            self._mb = Runner(self.car, self.track_set, self.root, self.design, self.settings, self.laps_folder, self.solve_missing)
        return self._mb

    def run(self, variant: Variant, events=None, how="auto"):
        """``how`` (multibody): "auto" prices what can be priced, "solve" gives the variant its own solved laps."""
        events = tuple(events or self.events)
        key = variant.key(events)
        if self.model != "multibody":
            if key not in self.cache:
                self.cache[key] = run_variant(self.car, variant, events, self.design)
        elif key not in self.cache or (how == "solve" and {"priced", "rough", "none"} & set(self.cache[key].res.source.values())):
            self.cache[key] = self.multibody.run(variant, events, how)
        r = self.cache[key]
        r.name = variant.name
        return r

    def solve(self, cmp, *names):
        """Give variants of a comparison (default: its best) their own solved laps and put them in it. A course takes many
        minutes from the base lap. Returns the comparison."""
        if self.model != "multibody":
            raise ValueError("only the multibody comparison prices laps")
        for n in names or [cmp.best()]:
            if n is None:
                raise ValueError("no variant has a total to be best by: name the one to solve")
            cmp.results[n] = self.run(cmp.variants[n], cmp.events, how="solve")
        return cmp

    def compare(self, variants, events=None, baseline=True, progress=None, reference=None):
        """Run every variant (plus the car as built, first) and return a Comparison. A variant that cannot be built
        or run is reported in Comparison.failed with the reason, the others still run."""
        events = tuple(events or self.events)
        variants = list(variants)
        names = [v.name for v in variants]
        dup = {n for n in names if names.count(n) > 1}
        if dup:
            raise ValueError(f"two variants share a name: {', '.join(dup)}")
        todo = ([Variant(self.baseline_name, {})] if baseline else []) + variants
        results, failed, times = {}, {}, {}
        for i, v in enumerate(todo):
            t0 = time.time()
            if progress:
                progress(i, len(todo), v.name)
            try:
                results[v.name] = self.run(v, events)
            except Exception as e:
                failed[v.name] = f"{type(e).__name__}: {e}"
            times[v.name] = time.time() - t0
        if progress:
            progress(len(todo), len(todo), "done")
        ref = reference or (self.baseline_name if baseline else (next(iter(results)) if results else None))
        return Comparison(results, failed, ref, events, {v.name: v for v in todo}, times)

    def sweep(self, key, values, base=None, label=None, events=None, fmt="{:g}"):
        """One parameter over a list of values (each value one variant). base: other changes held in every run."""
        base = dict(base or {})
        vs = [Variant(f"{label or key.split('.')[-1]} = {fmt.format(v) if isinstance(v, (int, float)) else v}", {**base, key: v})
              for v in values]
        cmp = self.compare(vs, events)
        cmp.sweep_key, cmp.sweep_values = key, list(values)
        return cmp

    def grid(self, key_a, values_a, key_b, values_b, base=None, events=None):
        """Two parameters, every combination."""
        base = dict(base or {})
        vs, idx = [], []
        for a in values_a:
            for b in values_b:
                vs.append(Variant(f"{key_a.split('.')[-1]}={a} | {key_b.split('.')[-1]}={b}", {**base, key_a: a, key_b: b}))
                idx.append((a, b))
        cmp = self.compare(vs, events)
        cmp.grid_keys, cmp.grid_index = (key_a, key_b), dict(zip([v.name for v in vs], idx))
        return cmp

    def combine(self, *variants, name=None):
        """One variant with the changes of several (later ones win on a shared key)."""
        ch = {}
        for v in variants:
            ch.update(v.changes)
        return Variant(name or " + ".join(v.name for v in variants), ch)

    def value(self, key):
        """The car-as-built value of a parameter key (SI / config units; susp moves are 0)."""
        return current_value(self.car, key, self.design)


def current_value(car, key, design=None):
    import fsae_susp as SU
    if key.startswith("vd."):
        path = key[3:]
        obj = car.cfg
        for p in path.split("."):
            obj = obj.get(p) if isinstance(obj, dict) else getattr(obj, p, None)
            if obj is None:
                return None
        return obj
    if key.startswith("pt."):
        try:
            return car.ptc.get(key[3:])
        except Exception:
            return None
    if key.startswith("special."):
        w = key[8:]
        return {"frame_stiffness": car.cfg.mass.chassis_torsional_stiffness or 0.0, "added_mass.kg": 0.0,
                "added_mass.x": (1 - car.cfg.mass.front_weight_fraction) * car.cfg.geometry.wheelbase,
                "added_mass.z": car.cfg.mass.cg_height, "wings_off": False, "constant_aero": False,
                "track_set": "ic_2026",
                "tir_file": _rel(car.cfg.tires.tir_file)}.get(w)
    if key.startswith("susp."):
        D = design or SU.SuspensionDesign.from_config(car.cfg)
        parts = key.split(".")
        a, what = parts[1], parts[2]
        if what in ("move", "rocker", "lower_arm_inboard", "upper_arm_inboard", "upright_mass_change"):
            return 0.0 if what != "upright_mass_change" else float(D.axle(a).upright_mass_change)
        ang = D.angles(a)
        rk = D.rocker(a)
        ax = D.axle(a)
        if what == "member":
            s = ax.members[parts[3]]
            return {"od": s["od"] * 1e3, "wall": s["wall"] * 1e3, "material": s["material"]}[parts[4]]
        return {"kpi": ang["kingpin inclination [deg]"], "caster": ang["caster [deg]"], "camber": ax.wheel["camber_deg"],
                "toe": ax.wheel["toe_deg"], "half_track": ax.wheel["half_track"] * 1e3, "rod_angle": D.rod_angle(a),
                "rod_type": ax.rod_type, "rod_arm": rk["rod arm [mm]"], "damper_arm": rk["damper arm [mm]"],
                "rocker_angle": rk["angle between the arms [deg]"],
                "lower_arm_angle": D.arm_angle(a, "lower"), "upper_arm_angle": D.arm_angle(a, "upper")}.get(what)
    return None


def _rel(p):
    if not p:
        return None
    try:
        return str(Path(p).resolve().relative_to(ROOT))
    except Exception:
        return str(p)


# ------------------------------------------------------------------------------------------------ results
SUMMARY_ROWS = ["acceleration [s]", "skidpad [s]", "autocross [s]", "endurance [s]", "endurance lap [s]",
                "acceleration [pts]", "skidpad [pts]", "autocross [pts]", "endurance [pts]", "efficiency [pts]",
                "dynamic events total [pts]", "endurance fuel [L]", "acceleration trap speed [km/h]",
                "skidpad lateral acceleration [g]", "cornering limit at 10 m/s [g]", "cornering limit at 20 m/s [g]",
                "limit balance at 10 m/s", "limit balance at 20 m/s", "understeer gradient 0.3-0.8 g [deg/g]",
                "roll gradient [deg/g]", "front share of lateral load transfer at 1 g [%]", "car mass with driver [kg]",
                "CG height [mm]", "front weight [%]",
                "acceleration lap", "skidpad lap", "autocross lap", "endurance lap"]


class Comparison:
    """The results of one comparison. ``results`` are fsae_susp Result objects (r.res = event results, r.veh, r.kin,
    r.peaks, r.metrics, r.checks)."""

    def __init__(self, results, failed, reference, events, variants, run_times=None):
        self.results, self.failed, self.reference, self.events = results, failed, reference, events
        self.variants, self.run_times = variants, run_times or {}
        self.sweep_key = self.sweep_values = self.grid_keys = self.grid_index = None

    # ---------------------------------------------------------------- tables
    def table(self) -> pd.DataFrame:
        """Every metric of every run, one column per run."""
        return pd.DataFrame({n: r.metrics for n, r in self.results.items()})

    def numeric(self) -> pd.DataFrame:
        t = self.table()
        return t.apply(pd.to_numeric, errors="coerce").dropna(how="all")

    def delta(self) -> pd.DataFrame:
        """Change of every numeric metric from the reference (negative time = faster)."""
        n = self.numeric()
        if self.reference not in n:
            return n * np.nan
        return n.sub(n[self.reference], axis=0).drop(columns=[self.reference])

    def summary(self, objective="dynamic events total [pts]", rows=None) -> pd.DataFrame:
        """One row per run: event times, points, their change from the reference, rank (1 = best by ``objective``)."""
        t = self.table()
        rows = [r for r in (rows or SUMMARY_ROWS) if r in t.index]
        s = t.loc[rows].T
        num = s.apply(pd.to_numeric, errors="coerce")
        for c in ("autocross [s]", "endurance [s]", "skidpad [s]", "acceleration [s]", "dynamic events total [pts]"):
            if c in num and self.reference in num.index:
                s[f"Δ {c}"] = num[c] - num.loc[self.reference, c]
        if objective in num:
            hi = OBJECTIVES.get(objective, True)
            s["rank"] = num[objective].rank(ascending=not hi, method="min").astype("Int64")
            s = s.sort_values("rank")
        if self.failed:
            for n, why in self.failed.items():
                s.loc[n, "failed"] = why
        lead = [c for c in s.columns if c.startswith("Δ") or c == "rank"]
        return s[["rank"] * ("rank" in s) + [c for c in lead if c != "rank"] + [c for c in s.columns if c not in lead]]

    def best(self, objective="dynamic events total [pts]", include_reference=False):
        """Name of the best run by ``objective`` (the reference is left out unless asked)."""
        num = self.numeric()
        if objective not in num.index:
            raise KeyError(f"no metric '{objective}'")
        row = num.loc[objective]
        if not include_reference:
            row = row.drop(self.reference, errors="ignore")
        row = row.dropna()
        if row.empty:
            return None
        return row.idxmax() if OBJECTIVES.get(objective, True) else row.idxmin()

    def best_per_event(self) -> pd.DataFrame:
        """Which run wins each event / score, and by how much over the reference."""
        num = self.numeric()
        rows = []
        for obj, hi in OBJECTIVES.items():
            if obj not in num.index:
                continue
            r = num.loc[obj].dropna()
            if r.empty:
                continue
            w = r.idxmax() if hi else r.idxmin()
            ref = r.get(self.reference, np.nan)
            rows.append({"objective": obj, "best": w, "value": r[w], self.reference: ref, "gain over reference": (r[w] - ref) * (1 if hi else -1)})
        return pd.DataFrame(rows).set_index("objective")

    def changes(self) -> pd.DataFrame:
        """What each variant changed (parameter keys x variants)."""
        keys = sorted({k for v in self.variants.values() for k in v.changes})
        return pd.DataFrame({n: {k: v.changes.get(k, "") for k in keys} for n, v in self.variants.items() if v.changes},
                            index=keys)

    def kinematics(self) -> pd.DataFrame:
        """Suspension geometry numbers of every run: columns (axle, run)."""
        import fsae_susp as SU
        ok = {n: r for n, r in self.results.items() if r.kin is not None and len(r.kin)}
        return SU.compare_kinematics(ok) if ok else pd.DataFrame()

    def checks(self) -> pd.DataFrame:
        rows = [{"run": n, "check": c} for n, r in self.results.items() for c in (r.checks or [])]
        rows += [{"run": n, "check": f"FAILED: {w}"} for n, w in self.failed.items()]
        return pd.DataFrame(rows, columns=["run", "check"])

    def endurance(self) -> pd.DataFrame:
        """Lap-by-lap endurance of every run (lap time, coolant, fuel...), columns (quantity, run)."""
        d = {n: r.res.endurance for n, r in self.results.items() if getattr(r.res, "endurance", None) is not None}
        return pd.concat(d, axis=1).swaplevel(axis=1).sort_index(axis=1, level=0, sort_remaining=False) if d else pd.DataFrame()

    def lap_summaries(self, event="autocross") -> pd.DataFrame:
        """fsae_pt lap summary (fuel, gears, shifts, time limited by grip / power...) of one event, per run."""
        from fsae_pt.lapsim_pt import lap_summary
        out = {}
        for n, r in self.results.items():
            lap = r.res.laps.get(event)
            if lap is None or not hasattr(lap, "pt") or not lap.pt:
                continue
            try:
                out[n] = lap.summary if lap.summary else lap_summary(lap, r.veh)
            except Exception:
                pass
        return pd.DataFrame(out)

    def sweep_table(self) -> pd.DataFrame:
        if self.sweep_key is None:
            raise ValueError("not a sweep")
        num = self.numeric()
        names = [n for n in self.variants if n != self.reference]
        df = num[[n for n in names if n in num]].T
        df.insert(0, self.sweep_key, [self.variants[n].changes[self.sweep_key] for n in df.index])
        return df.set_index(self.sweep_key)

    def grid_table(self, metric="dynamic events total [pts]") -> pd.DataFrame:
        if self.grid_keys is None:
            raise ValueError("not a grid")
        num = self.numeric()
        rows = [{self.grid_keys[0]: a, self.grid_keys[1]: b, metric: num.loc[metric, n] if n in num else np.nan}
                for n, (a, b) in self.grid_index.items()]
        return pd.DataFrame(rows).pivot(index=self.grid_keys[0], columns=self.grid_keys[1], values=metric)

    # ---------------------------------------------------------------- plots (fsae_compare.plots)
    def plot_deltas(self, **kw):
        from . import plots
        return plots.deltas(self, **kw)

    def plot_points(self, **kw):
        from . import plots
        return plots.points(self, **kw)

    def plot_laps(self, event="autocross", **kw):
        from . import plots
        return plots.laps(self, event, **kw)

    def plot_gg(self, event="autocross", **kw):
        from . import plots
        return plots.gg(self, event, **kw)

    def plot_metric(self, metric, **kw):
        from . import plots
        return plots.metric_bars(self, metric, **kw)

    def plot_sweep(self, **kw):
        from . import plots
        return plots.sweep(self, **kw)

    def plot_grid(self, metric="dynamic events total [pts]", **kw):
        from . import plots
        return plots.grid(self, metric, **kw)

    def plot_endurance(self, **kw):
        from . import plots
        return plots.endurance(self, **kw)

    # ---------------------------------------------------------------- saving
    def save(self, run, sub=None, figures=True):
        """Tables (and the main figures) into a notebook run folder (fsae_vd.notebook_utils.Run)."""
        import matplotlib.pyplot as plt
        run.table(self.summary(), "summary", sub)
        run.table(self.table(), "all_metrics", sub)
        run.table(self.delta(), "change_from_reference", sub)
        run.table(self.best_per_event(), "best_per_event", sub)
        ch = self.changes()
        if len(ch):
            run.table(ch, "variants", sub)
        k = self.kinematics()
        if len(k):
            run.table(k, "kinematics", sub)
        if figures:
            for name, f in (("deltas", self.plot_deltas), ("points", self.plot_points), ("autocross_laps", lambda: self.plot_laps("autocross"))):
                try:
                    fig = f()
                    run.fig(fig, name, sub)
                    plt.close(fig)
                except Exception:
                    pass
        p = run.file("variants.json", sub)
        p.write_text(json.dumps([v.to_dict() for v in self.variants.values()], indent=1))
        return run.dir if sub is None else run.dir / sub

    def __repr__(self):
        return f"Comparison({len(self.results)} runs, reference '{self.reference}', {len(self.failed)} failed)"
