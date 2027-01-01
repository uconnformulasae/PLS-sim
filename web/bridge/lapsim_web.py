"""lapsim_web - JSON bridge between the lap-simulation packages and the web UI.

The website (its own repository, uconnformulasae/PLS) runs this file two ways:

* ``python .github/build.py --lapsim <main checkout>`` (in the website checkout) runs it natively to write the
  baseline results the page shows on load, and copies this file to the site's assets/py/;
* in the browser it runs inside Pyodide (Python compiled to WebAssembly) so a visitor can change
  any input and re-run the real simulation - the same ``fsae_vd`` / ``fsae_pt`` / ``fsae_ev`` code
  as the notebooks, not a copy of it.

Everything returned is plain JSON: numbers, strings, lists, dicts (NaN -> null).

    import lapsim_web as w
    w.schema("ic")                                   # every input, grouped by subsystem
    w.run("ev", {"ev:drivetrain.rear_sprocket": 40}) # events, laps, subsystem data
    w.sweep("ic", "vehicle:mass.cg_height", [0.25, 0.28, 0.31])
"""
from __future__ import annotations

import dataclasses as dc
import importlib.abc
import importlib.machinery
import math
import os
import sys
import time
import types
import warnings
from pathlib import Path

# The folder holding IC/ and EV/: the PLS main checkout (this file is web/bridge/), or the
# bundle root when run from the website's lapsim.zip (this file is bridge/, LAPSIM_HOME is set by the page / build).
HOME = Path(os.environ.get("LAPSIM_HOME") or Path(__file__).resolve().parents[2])
IC, EV = HOME / "IC", HOME / "EV"
for _p in (IC, EV, EV / "fsae_ev_bms"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
if os.environ.get("LAPSIM_HOME") and IC.is_dir():
    os.chdir(IC)                 # the configs' relative paths are written from IC/ (as in the notebooks)

MAX_POINTS = 900          # points per lap trace sent to the page
EVENTS = ("acceleration", "skidpad", "autocross", "endurance")


# --------------------------------------------------------------------------- matplotlib stand-in
class _Anything:
    """Accepts any attribute, call, index or iteration: stands in for matplotlib objects."""

    def __getattr__(self, name):
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        return _Anything()

    def __call__(self, *a, **k):
        return _Anything()

    def __getitem__(self, k):
        return _Anything()

    def __setitem__(self, k, v):
        pass

    def __iter__(self):
        return iter(())

    def __mro_entries__(self, bases):
        return (object,)


class _StubModule(types.ModuleType):
    __path__: list = []

    def __getattr__(self, name):
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        return _Anything()


class _StubFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    ROOTS = ("matplotlib", "mpl_toolkits")

    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in self.ROOTS:
            return importlib.machinery.ModuleSpec(name, self, is_package=True)
        return None

    def create_module(self, spec):
        return _StubModule(spec.name)

    def exec_module(self, module):
        pass


def stub_matplotlib(force=False):
    """The plot modules import matplotlib at the top; the page draws its own charts, so in the
    browser matplotlib is replaced by an empty stand-in instead of being downloaded (about 8 MB)."""
    if not force:
        try:
            import matplotlib  # noqa: F401
            return False
        except ImportError:
            pass
    sys.meta_path.insert(0, _StubFinder())
    return True


if os.environ.get("LAPSIM_STUB_MPL") or sys.platform == "emscripten":
    stub_matplotlib(force=True)
warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


# --------------------------------------------------------------------------- JSON helpers
def _num(x, sig=5):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(x):
        return None
    if x == 0:
        return 0.0
    return round(x, sig - 1 - int(math.floor(math.log10(abs(x)))))


def _j(o, sig=5):
    """Anything -> JSON-able."""
    if o is None or isinstance(o, (str, bool)):
        return o
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (int, np.integer)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return _num(o, sig)
    if isinstance(o, np.ndarray):
        if o.dtype.kind in "fc":
            return [_num(v, sig) for v in o.ravel()] if o.ndim <= 1 else [_j(r, sig) for r in o]
        return [_j(v, sig) for v in o.tolist()]
    if isinstance(o, pd.DataFrame):
        return _table(o)
    if isinstance(o, pd.Series):
        return {str(k): _j(v, sig) for k, v in o.items()}
    if isinstance(o, dict):
        return {str(k): _j(v, sig) for k, v in o.items()}
    if isinstance(o, (list, tuple, set)):
        return [_j(v, sig) for v in o]
    if isinstance(o, Path):
        return o.name
    return str(o)


def _table(df, index=True):
    """DataFrame -> {columns: [...], rows: [[...], ...]} (the index becomes the first column)."""
    if df is None:
        return None
    df = df.reset_index() if index else df
    return {"columns": [str(c) for c in df.columns], "rows": [[_j(v) for v in r] for r in df.itertuples(index=False)]}


def _val(x):
    return x() if callable(x) else x


def _pick(n, n_max=MAX_POINTS):
    if n <= n_max:
        return np.arange(n)
    return np.unique(np.round(np.linspace(0, n - 1, n_max)).astype(int))


def _safe(out, key, fn):
    """Each block of subsystem data is independent: one that fails reports its error and the rest still show."""
    try:
        out[key] = fn()
    except Exception as e:  # noqa: BLE001
        out[key] = {"error": f"{type(e).__name__}: {e}"}


# --------------------------------------------------------------------------- inputs
# top-level config section -> subsystem page
GROUPS = {
    "vehicle": {"mass": "chassis", "geometry": "chassis", "tires": "tires", "tire_dynamics": "tires",
                "front": "suspension", "rear": "suspension", "anti": "suspension", "steering": "suspension",
                "adjust": "suspension", "adjustability": "suspension", "aero": "aero", "brakes": "brakes",
                "powertrain": "powertrain", "events": "events", "sim": "events"},
    "pt": {"scoring": "events", "cooling": "cooling", "ambient": "cooling", "fuel": "powertrain"},
    "ev": {"accumulator": "accumulator", "strategy": "accumulator", "endurance": "accumulator", "scoring": "events"},
    "pack": {},
}
GROUP_DEFAULT = {"vehicle": "chassis", "pt": "powertrain", "ev": "powertrain", "pack": "accumulator"}
SKIP = {"source", "listed", "confirmed", "name", "hardpoints"}
SKIP_SUFFIX = ("_file", "_track", "_dir", "_folder")
# the EV page does not edit the IC car's simple powertrain block (the EV model replaces it)
HIDE = {"ev": {"vehicle": {"powertrain"}}, "ic": {"vehicle": {"powertrain"}}}


def _scalar(v):
    return v is None or isinstance(v, (bool, int, float, str, np.integer, np.floating))


def _walk(obj, prefix, rows, meta=None):
    if dc.is_dataclass(obj):
        items = [(f.name, getattr(obj, f.name), dict(f.metadata)) for f in dc.fields(obj)]
    else:
        items = [(k, v, {}) for k, v in obj.items()]
    for name, v, md in items:
        if name in SKIP or name.startswith("_") or name.endswith(SKIP_SUFFIX):
            continue
        key = f"{prefix}{name}"
        if dc.is_dataclass(v) or isinstance(v, dict):
            _walk(v, key + ".", rows)
        elif _scalar(v):
            kind = "bool" if isinstance(v, (bool, np.bool_)) else "text" if isinstance(v, str) else "number"
            rows.append({"key": key, "value": _j(v, 7), "kind": kind, "unit": md.get("unit", ""),
                         "note": md.get("note", ""), "source": md.get("source", "")})
        elif isinstance(v, (list, tuple, np.ndarray)) and len(v):
            rows.append({"key": key, "value": _j(np.asarray(v, float) if not isinstance(v[0], str) else list(v), 7), "kind": "list",
                         "unit": md.get("unit", ""), "note": md.get("note", ""), "source": md.get("source", "")})


def _load(car, overrides=None):
    """The car's config objects, with the overrides applied: {'vehicle': cfg, 'pt' | 'ev': ..., 'pack': ...}."""
    car = car.lower()
    if car == "ic":
        import fsae_pt as pt
        import fsae_vd as vd
        from fsae_vd.track_sets import load_track_set
        cfg = vd.load_config(str(IC / "configs" / "ct17_baseline.yaml"))
        ptc = pt.load_pt_config(str(IC / "configs" / "ct17_powertrain.yaml"))
        load_track_set("ic_2026", root=IC).apply(cfg)
        objs = {"vehicle": cfg, "pt": ptc}
    elif car == "ev":
        import fsae_ev as ev
        cfg, evc, bcfg, status = ev.load_car()
        objs = {"vehicle": cfg, "ev": evc, "pack": bcfg, "_status": status}
    else:
        raise ValueError(f"car must be 'ic' or 'ev', not {car!r}")
    ov = dict(overrides or {})
    skipped = []
    for k, v in ov.items():
        if not k.startswith("geom:"):
            try:
                _set(objs, k, v)
            except (AttributeError, KeyError):          # an input this version no longer has (an older saved design)
                skipped.append(k)
    objs["_skipped"] = skipped
    if ov.get("geom:tracks"):
        _apply_tracks(cfg, ov["geom:tracks"])
    if ov.get("geom:hardpoints"):
        _apply_hardpoints(cfg, ov["geom:hardpoints"])
    if ov.get("geom:frame"):
        objs["vehicle"] = _apply_frame(cfg, ov["geom:frame"], car)
    return objs


def _vehicle(car, objs):
    """The vehicle model of a car's config objects (fsae_pt.PTVehicle / fsae_ev.EVVehicle)."""
    if car == "ic":
        import fsae_pt as pt
        return pt.PTVehicle(objs["vehicle"], objs["pt"])
    import fsae_ev as ev
    return ev.EVVehicle(objs["vehicle"], objs["ev"], objs["pack"])


def _run_events(car, objs, events):
    """The four events (or some) with the car's full powertrain solver."""
    if car == "ic":
        import fsae_pt as pt
        return pt.run_events_pt(objs["vehicle"], objs["pt"], events=tuple(events))
    import fsae_ev as ev
    return ev.run_events_ev(objs["vehicle"], objs["ev"], objs["pack"], events=tuple(events))


def _set(objs, key, value):
    """key = '<object>:<dotted.path>', value = a number in SI or a string with units ('350 lbf/in')."""
    from fsae_vd.units import parse_quantity
    which, _, path = key.partition(":")
    obj = objs[which]
    *parents, leaf = path.split(".")
    in_dict = False
    for p in parents:
        if isinstance(obj, dict):
            obj, in_dict = obj[p], True
        else:
            obj = getattr(obj, p)
            in_dict = isinstance(obj, dict)
    if isinstance(value, str):
        s = value.strip()
        if s.lower() in ("", "null", "none"):
            value = None
        elif s.lower() in ("true", "false"):
            value = s.lower() == "true"
        else:
            try:
                value = float(s)
            except ValueError:
                value = s
    if isinstance(value, list) and not isinstance(obj, dict):
        setattr(obj, leaf, value)
        return
    if isinstance(obj, dict):
        obj[leaf] = parse_quantity(value, angle_field=leaf.endswith("_deg")) if isinstance(value, str) else value
    elif not parents or in_dict or not hasattr(objs[which], "set"):
        setattr(obj, leaf, value)
    else:
        objs[which].set(path, value)


def schema(car):
    """Every editable input of the car: [{key, value, kind, unit, note, source, group, section}]."""
    objs = _load(car)
    rows = []
    for which, obj in objs.items():
        if which.startswith("_"):
            continue
        part = []
        _walk(obj, "", part)
        hide = HIDE.get(car, {}).get(which, set())
        for r in part:
            sec = r["key"].split(".")[0]
            if sec in hide:
                continue
            r["section"] = sec if "." in r["key"] else "general"
            r["group"] = GROUPS[which].get(sec, GROUP_DEFAULT[which])
            r["key"] = f"{which}:{r['key']}"
            rows.append(r)
    out = {"car": car, "inputs": rows}
    if "_status" in objs:
        st = objs["_status"]
        out["status"] = _table(st, index=False)
    return out


# --------------------------------------------------------------------------- laps
def _lap(lr, track=None):
    df = lr.frame()
    idx = _pick(len(df))
    ch = {}
    for c in df.columns:
        col = df[c].to_numpy()[idx]
        ch[str(c)] = [str(v) for v in col] if col.dtype.kind in "OUS" else _j(np.asarray(col, float), 4)
    tr = track or getattr(lr, "track", None)
    out = {"n": int(len(idx)), "time": _num(lr.time), "channels": ch, "summary": _j(getattr(lr, "summary", None) or {})}
    if tr is not None and tr.x is not None and len(tr.x) == len(df):
        out["x"], out["y"] = _j(np.asarray(tr.x)[idx], 5), _j(np.asarray(tr.y)[idx], 5)
    return out


def _endurance_trace(laps, cols):
    """A few channels over the whole endurance (all laps joined), against elapsed time."""
    parts, t0 = [], 0.0
    for i, lr in enumerate(laps):
        df = lr.frame()
        keep = [c for c in cols if c in df.columns]
        d = df[keep].copy()
        d["t_elapsed"] = t0 + df["t"].to_numpy()
        d["lap"] = i + 1
        t0 += float(lr.time)
        parts.append(d)
    df = pd.concat(parts, ignore_index=True)
    idx = _pick(len(df), 1500)
    return {str(c): _j(df[c].to_numpy(float)[idx], 4) for c in df.columns}


def _ggv(g, n=6):
    """g-g diagrams at a few speeds from the tire / traction envelope."""
    out = []
    for i in np.unique(np.round(np.linspace(0, len(g.v) - 1, n)).astype(int)):
        ay = g.frac * g.ay_max[i] / 9.81
        out.append({"v": _num(g.v[i]), "ay": _j(ay), "ax_acc": _j(g.ax_acc[i] / 9.81), "ax_brk": _j(g.ax_brk[i] / 9.81)})
    return {"speeds": out, "v": _j(g.v), "ay_max_g": _j(g.ay_max / 9.81)}


# --------------------------------------------------------------------------- subsystems
# --------------------------------------------------------------------------- blocks that depend only on the vehicle
_KEPT_BLOCKS: dict = {}
_KEEP_BLOCKS = 60


def _of_vehicle(fn):
    """Keep a block that is computed from the vehicle alone, and hand it back for any vehicle holding exactly the
    same numbers (fsae_vd.fingerprint reads the vehicle as it is when asked; the hard-point files it names count
    by size and time of last change). Same rule and same switch as the kept grip envelopes in fsae_vd.vehicle."""
    import copy
    import functools

    @functools.wraps(fn)
    def kept(veh):
        from fsae_vd.vehicle import _ggv_key
        key = _ggv_key(veh, ("block", fn.__name__))
        if key is None:
            return fn(veh)
        if key not in _KEPT_BLOCKS:
            out = fn(veh)
            while len(_KEPT_BLOCKS) >= _KEEP_BLOCKS:
                _KEPT_BLOCKS.pop(next(iter(_KEPT_BLOCKS)))
            _KEPT_BLOCKS[key] = out
        return copy.deepcopy(_KEPT_BLOCKS[key])
    return kept


@_of_vehicle
def _aero(veh):
    v = np.linspace(0, 35, 36)
    lf, lr, d = veh.aero(v)
    tot = lf + lr
    return {"v": _j(v), "downforce_front_N": _j(lf), "downforce_rear_N": _j(lr), "drag_N": _j(d),
            "front_share_%": _j(100 * lf / np.where(tot == 0, np.nan, tot)),
            "drag_power_kW": _j(d * v / 1e3),
            "components": _table(veh.aero_model.table().round(4)) if hasattr(veh, "aero_model") else None}


@_of_vehicle
def _suspension(veh):
    from fsae_vd import hardpoints, reports
    veh.pt.unlimited = True          # tire-limited, as traction_ggv does: same numbers, without the engine look-ups
    try:
        axle, car = reports.design_report(veh)
    finally:
        veh.pt.unlimited = False
    out = {"axles": _table(axle.rename_axis("quantity")), "car": _j(car)}
    kin = {}
    for which in ("front", "rear"):
        f = getattr(veh.cfg, which).hardpoint_file
        if not f:
            continue
        try:
            c = hardpoints.Corner(hardpoints.load_optimumk_csv(f), front=which == "front")
            k = hardpoints.analyze_corner(c)
            kin[which] = {"travel_mm": _j(np.asarray(k.travel) * 1e3), "camber_deg": _j(k.camber), "toe_deg": _j(k.toe),
                          "rc_height_mm": _j(np.asarray(k.rc_height) * 1e3),
                          "damper_len_mm": _j(np.asarray(k.damper_len) * 1e3), "static": _j(k.static)}
        except Exception as e:  # noqa: BLE001
            kin[which] = {"error": str(e)}
    out["kinematics"] = kin
    return out


@_of_vehicle
def _brakes(veh):
    from fsae_vd import brakes
    g = np.round(np.arange(0.2, 2.01, 0.2), 2)
    return {"balance": _table(pd.DataFrame(brakes.balance_table(veh, decel_g=tuple(g))), index=False),
            "hardware": _j(brakes.hardware_summary(veh.cfg))}


def _ic_powertrain(veh, T):
    rpm = np.arange(3000, veh.ptc.engine.rev_limit + 1, 250.0) if hasattr(veh.ptc.engine, "rev_limit") else np.arange(3000, 13001, 250.0)
    w = veh.engine.wot(rpm)
    idx = _pick(len(T.v), 300)
    return {"engine": {k: _j(np.asarray(w[k], float)) for k in ("rpm", "torque", "power", "map", "bsfc_g_kwh", "ve") if k in w},
            "engine_summary": _j(veh.engine.summary()),
            "gears": _j(veh.dt.summary(veh.m)),
            "traction": {"v": _j(T.v[idx]), "force_by_gear": [_j(f[idx]) for f in T.F], "resistance": _j(T.R[idx]),
                         "best_gear": _j(T.best[idx]), "v_shift": _j(T.v_shift), "shift_rpm": _j(T.shift_rpm),
                         "v_top": _num(T.v_top)}}


def _ev_powertrain(veh, T):
    import fsae_ev as ev
    ep = T.ep
    idx = _pick(len(T.v), 300)
    code = np.asarray(T.code)[idx]
    names = [ev.CODES[int(c)] if np.issubdtype(code.dtype, np.integer) and 0 <= int(c) < len(ev.CODES) else str(c) for c in code]
    m = ep.motor
    rg = np.linspace(100, ep.mc.max_rpm, 40)
    tg = np.linspace(1, float(np.nanmax(T.T)), 30)
    return {"envelope": {"v": _j(T.v[idx]), "rpm": _j(T.rpm[idx]), "torque": _j(T.T[idx]), "force": _j(T.F[idx]),
                         "P_acc_kW": _j(np.asarray(T.P_acc)[idx] / 1e3), "regen_torque": _j(T.T_regen[idx]),
                         "regen_force": _j(T.F_regen[idx]), "P_regen_kW": _j(np.asarray(T.P_regen)[idx] / 1e3),
                         "resistance": _j(T.R[idx]), "limit": names, "v_top": _num(T.v_top)},
            "efficiency_map": {"rpm": _j(rg), "torque": _j(tg), "eta": _j(100 * m.efficiency_map(rg, tg), 4)},
            "layout": ep.layout, "motors": ep.n, "overall_ratio": _num(ep.G), "power_limit_kW": _num(_val(ep.power_limit) / 1e3),
            "pack_energy_kWh": _num(_val(ep.pack.nominal_energy) / 3.6e6)}


# --------------------------------------------------------------------------- run
# How finely a run resolves the grip envelope (most of a run's time). "full" is the car's own settings and the
# reference: what Run simulation, the sweeps and every stored result use. "preview" is for lap times that follow the
# inputs while they are being changed; its settings are the fastest that pass the accuracy gate
# (web/tests/test_fidelity.py, measured by web/engine/fidelity_gate.py: every event time of every car in the gate's
# sample within FIDELITY_GATE of the full run). A result always says which one made it (out["fidelity"]).
# Measured 2026-12-29 (web/engine/fidelity_gate.py --candidates), acceleration + skidpad + autocross, envelopes built
# cold; time is of the full run; worst difference of any event of any car, on the 16 cars the choice was made on and
# on 15 hold-out cars:
#                                time     chosen cars           hold-out cars
#   limit_tol 0.001              0.51 x   0.003 %, 0.02 points  0.004 %, 0.01 points
#   limit_tol 0.01               0.42 x   0.023 %, 0.08         0.022 %, 0.08          <- preview
#   30 x 15, limit_tol 0.01      0.37 x   0.087 %, 0.22         0.076 %, 0.28          (inside the gate, with no margin)
#   20 x 25, limit_tol 0.01      0.30 x   0.070 %, 0.25         0.224 %, 0.74          (fails: found by the hold-out cars)
#   20 x 15, limit_tol 0.01      0.24 x   0.122 %, 0.43         0.224 %, 0.74
#   12 x 9,  limit_tol 0.02      0.18 x   0.278 %, 1.01         0.268 %, 0.98
# So the preview keeps the car's own grid and only stops the limit search early (14 halvings in place of 40): a
# coarser speed grid is what breaks on cars it was not tuned on, and it buys little more.
FIDELITY = {"full": {}, "preview": {"limit_tol": 0.01}}
FIDELITY_GATE = {"time_rel": 1.0e-3, "points": 0.3}       # |t_preview / t_full - 1|, |points_preview - points_full| per event


def _fidelity(cfg, fidelity):
    """Apply a fidelity ("full", "preview", or for the gate's measurements a dict of sim settings) to a car's config.
    -> what the result reports."""
    name = fidelity if isinstance(fidelity, str) else ("custom" if fidelity else "full")
    if isinstance(fidelity, str) and fidelity not in FIDELITY:
        raise ValueError(f"fidelity must be one of {', '.join(FIDELITY)}, not {fidelity!r}")
    for k, v in (FIDELITY[fidelity] if isinstance(fidelity, str) else dict(fidelity or {})).items():
        if k not in ("n_v", "n_ay", "limit_tol", "ds"):
            raise ValueError(f"a fidelity sets n_v, n_ay, limit_tol or ds, not {k!r}")
        setattr(cfg.sim, k, type(getattr(cfg.sim, k))(v))
    s = cfg.sim
    out = {"name": name, "n_v": int(s.n_v), "n_ay": int(s.n_ay), "limit_tol": float(s.limit_tol), "ds": float(s.ds)}
    if name == "preview":
        out["gate"] = dict(FIDELITY_GATE)
    return out


def run(car, overrides=None, events=None, detail=True, traces=True, fidelity="full"):
    """Run the events of one car. ``overrides`` = {'<object>:<path>': value}. ``detail=False`` leaves out the
    subsystem blocks; ``traces=False`` also leaves out the lap traces and the multibody estimate, for a caller that
    only reads the times and points (the sweeps: one run per value). ``fidelity``: see FIDELITY."""
    t_start = time.time()
    car = car.lower()
    events = tuple(events or EVENTS)
    objs = _load(car, overrides)
    cfg = objs["vehicle"]
    fid = _fidelity(cfg, fidelity or "full")
    if car == "ic":
        import fsae_pt as pt
        res = pt.run_events_pt(cfg, objs["pt"], events=events)
        limits, colors = list(pt.LIMITS), dict(pt.LIMIT_COLORS)
    else:
        import fsae_ev as ev
        res = ev.run_events_ev(cfg, objs["ev"], objs["pack"], events=events)
        limits, colors = list(ev.LIMITS), dict(ev.LIMIT_COLORS)
    veh = res.vehicle
    out = {"car": car, "name": str(getattr(cfg, "name", car)),
           "events": {e: {"time_s": _num(res.times.get(e), 6), "points": _num(res.points.get(e), 5)}
                      for e in (*EVENTS, "efficiency") if e in res.times or e in res.points},
           "notes": [str(n) for n in res.notes] + [f"input {k} is not in this version of the model - ignored"
                                                    for k in objs.get("_skipped", [])],
           "limits": limits, "limit_colors": colors,
           "mass_kg": _num(veh.m), "overrides": _j(overrides or {}), "fidelity": fid}
    laps = {}
    for e in EVENTS:
        if e in res.laps:
            _safe(laps, e, (lambda e=e: _lap(res.laps[e])) if traces else (lambda e=e: {"time": _num(res.laps[e].time)}))
    out["laps"] = laps
    if res.endurance is not None:
        out["endurance"] = _table(res.endurance)
        out["endurance_flags"] = _j(dict(res.endurance.attrs))
        cols = (["v", "coolant_C", "oil_C", "rpm", "fuel_power_kW", "P_engine_kW", "fan"] if car == "ic" else
                ["v", "soc", "V_pack", "I_pack", "cell_temp_C", "motor_temp_C", "P_acc_kW", "E_acc_kWh", "V_cell"])
        if traces:
            _safe(out, "endurance_trace", lambda: _endurance_trace(res.laps["endurance_all"], cols))
    if detail:
        sub = {}
        _safe(sub, "ggv", lambda: _ggv(res.tggv))
        _safe(sub, "aero", lambda: _aero(veh))
        _safe(sub, "suspension", lambda: _suspension(veh))
        _safe(sub, "brakes", lambda: _brakes(veh))
        _safe(sub, "frame", lambda: frame_eval((overrides or {}).get("geom:frame"), cfg, car))
        for e in ("autocross", "endurance"):
            if e in res.laps:
                n = len(res.endurance) if (e == "endurance" and res.endurance is not None) else 1
                _safe(sub, f"brake_temps_{e}", lambda e=e, n=n: _brake_temps(veh, res.laps[e], n))
        _safe(sub, "powertrain", lambda: _ic_powertrain(veh, res.tables) if car == "ic" else _ev_powertrain(veh, res.tables))
        if car == "ev":
            import fsae_ev as ev
            for e in ("autocross", "endurance"):
                if e in res.laps:
                    _safe(sub, f"energy_{e}", lambda e=e: _j(ev.energy_breakdown(res.laps[e])))
            st = objs["_status"]
            sub["status"] = _table(st[~st["status"].str.startswith("ASSUMED")], index=False)
            sub["status_counts"] = _j(ev.status_counts(st))
            sub["limit_help"] = _j(ev.LIMIT_HELP)
        out["subsystems"] = sub
    if traces and _mb_library(car) is not None:           # the same inputs on the full multibody model (stored laps + their slopes)
        _safe(out, "multibody", lambda: mb_predict(car, overrides))
    out["solve_s"] = _num(time.time() - t_start, 3)
    return out


def sweep(car, key, values, events=("acceleration", "skidpad", "autocross"), overrides=None):
    """One input over a list of values: event times and points for each."""
    rows = []
    for v in values:
        ov = dict(overrides or {})
        ov[key] = v
        try:
            r = run(car, ov, events=events, detail=False, traces=False)
            row = {"value": _j(v)}
            for e, d in r["events"].items():
                row[f"{e}_s"] = d["time_s"]
                row[f"{e}_pts"] = d["points"]
            rows.append(row)
        except Exception as ex:  # noqa: BLE001
            rows.append({"value": _j(v), "error": f"{type(ex).__name__}: {ex}"})
    return {"car": car, "key": key, "rows": rows}


def _mb_library(car):
    """The multibody laps' setup slopes (web/export_mb.py --sensitivity), or None when they have not been exported."""
    import json
    p = IC / "data" / "mb" / f"{car.lower()}_sensitivity.json"
    return json.loads(p.read_text()) if p.exists() else None


def mb_predict(car, overrides=None):
    """Event times on the full multibody model for changed inputs, without solving: the exported optimal laps plus their
    setup slopes (fsae_vd.mb_sensitivity). {event: {"time_s", "change_s", "outside", "unknown"}}: ``outside`` are inputs
    moved further than their slope is good for, ``unknown`` inputs the library has no slope for (they are NOT counted)."""
    from fsae_vd import mb_sensitivity as MS
    lib = _mb_library(car)
    if lib is None:
        return {"error": "no multibody library exported for this car"}
    base, objs = _load(car), _load(car, overrides)
    names = {"vehicle": "", "pt": "pt:", "ev": "pt:"}
    values, other = {}, []
    for k in overrides or {}:
        which, _, path = k.partition(":")
        v, v0 = (_get(o, k) if which in names else None for o in (objs, base))
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            if v != v0:
                values[names[which] + path] = float(v)
        else:
            other.append(k)
    out = {}
    for e in lib["events"]:
        r = MS.predict(lib["events"], e, values)
        out[e] = {"time_s": _num(r["time"], 6), "change_s": _num(r["change"], 4), "outside": r["outside"],
                  "unknown": r["unknown"] + other, "model": lib["events"][e]["model"]}
    return {"car": car, "built": lib.get("built"), "events": out}


def mb_sweep(car, key, values, overrides=None):
    """``sweep`` on the full multibody model: one input over a list of values, from the exported laps and their slopes."""
    rows = []
    for v in values:
        r = mb_predict(car, {**(overrides or {}), key: v})
        if "error" in r:
            return {"car": car, "key": key, "rows": [], "error": r["error"]}
        row = {"value": _j(v)}
        for e, d in r["events"].items():
            row[f"{e}_s"], row[f"{e}_in_range"] = d["time_s"], not (d["outside"] or d["unknown"])
        rows.append(row)
    return {"car": car, "key": key, "rows": rows, "model": "mbd"}


def ev_studies(overrides=None, power_limits=(80, 70, 60, 50, 40, 30)):
    """The two EV studies: endurance against the accumulator power limit, and events against the reduction ratio."""
    import fsae_ev as ev
    objs = _load("ev", overrides)
    cfg, evc, bcfg = objs["vehicle"], objs["ev"], objs["pack"]
    veh = ev.EVVehicle(cfg, evc, bcfg)
    tggv = veh.traction_ggv()
    tracks = ev.make_tracks(cfg, cfg.sim.ds)
    out = {}
    if "endurance" in tracks:
        _safe(out, "energy_sweep", lambda: _table(ev.energy_sweep(veh, tggv, tracks["endurance"], power_limits,
                                                                    cfg.events.endurance_distance, cfg.events.tmin_endurance)))
    _safe(out, "gearing_sweep", lambda: _table(ev.gearing_sweep(cfg, evc, bcfg, tggv, tracks)))
    return out


def tracks(car="ic"):
    """Center lines of the event tracks (for the track page)."""
    from fsae_vd.track import load_track
    cfg = _load(car)["vehicle"]
    out = {}
    for e in ("autocross", "endurance"):
        f = getattr(cfg.events, f"{e}_track")
        if f:
            t = load_track(f, 1.0)
            idx = _pick(len(t.s), 1200)
            out[e] = {"file": Path(f).name, "length_m": _num(t.length), "s": _j(t.s[idx]), "x": _j(t.x[idx]),
                      "y": _j(t.y[idx]), "kappa": _j(t.kappa[idx])}
    return out


# --------------------------------------------------------------------------- tracks
TRACK_DIRS = ("data/tracks/ic_tracks2026", "data/tracks")


def track_files():
    """Track center lines in the bundle: {file name: path}."""
    out = {}
    for d in TRACK_DIRS:
        for f in sorted((IC / d).glob("*.csv")):
            out.setdefault(f.name, f)
    return out


def _apply_tracks(cfg, choice):
    """choice = {'autocross': 'file.csv', 'endurance': 'file.csv'}"""
    files = track_files()
    for e in ("autocross", "endurance"):
        f = (choice or {}).get(e)
        if f:
            if f not in files:
                raise ValueError(f"track file {f!r} is not in the bundle")
            setattr(cfg.events, f"{e}_track", str(files[f]))


# --------------------------------------------------------------------------- suspension hard points
# how the points are joined, for drawing (names as in the OptimumK export, left corner)
HP_LINKS = [("CHAS_LowFor", "UPRI_LowPnt", "arm"), ("CHAS_LowAft", "UPRI_LowPnt", "arm"),
            ("CHAS_UppFor", "UPRI_UppPnt", "arm"), ("CHAS_UppAft", "UPRI_UppPnt", "arm"),
            ("UPRI_LowPnt", "UPRI_UppPnt", "upright"), ("UPRI_UppPnt", "UPRI_TiePnt", "upright"), ("UPRI_LowPnt", "UPRI_TiePnt", "upright"),
            ("CHAS_TiePnt", "UPRI_TiePnt", "tie"), ("NSMA_PPAttPnt", "ROCK_RodPnt", "rod"),
            ("ROCK_RodPnt", "CHAS_RocPiv", "rocker"), ("CHAS_RocPiv", "ROCK_CoiPnt", "rocker"), ("ROCK_RodPnt", "ROCK_CoiPnt", "rocker"),
            ("ROCK_CoiPnt", "CHAS_AttPnt", "damper"), ("NSMA_UBarAttPnt", "UBAR_AttPnt", "arb"), ("UBAR_AttPnt", "CHAS_PivPnt", "arb")]
HP_NAMES = {"CHAS_LowFor": "lower arm, front chassis pivot", "CHAS_LowAft": "lower arm, rear chassis pivot",
            "CHAS_UppFor": "upper arm, front chassis pivot", "CHAS_UppAft": "upper arm, rear chassis pivot",
            "UPRI_LowPnt": "lower ball joint", "UPRI_UppPnt": "upper ball joint", "CHAS_TiePnt": "tie rod, chassis end",
            "UPRI_TiePnt": "tie rod, upright end", "NSMA_PPAttPnt": "pull rod, outboard end", "CHAS_AttPnt": "damper, chassis end",
            "CHAS_RocAxi": "rocker axis point", "CHAS_RocPiv": "rocker pivot", "ROCK_RodPnt": "rocker, rod end",
            "ROCK_CoiPnt": "rocker, damper end", "NSMA_UBarAttPnt": "ARB drop link, rocker end", "UBAR_AttPnt": "ARB blade tip",
            "CHAS_PivPnt": "ARB pivot"}
_BASE_HP = {}


def _hp_file(which):
    """The baseline hard-point file of an axle (never an edited copy)."""
    if which not in _BASE_HP:
        import fsae_vd as vd
        cfg = vd.load_config(str(IC / "configs" / "ct17_baseline.yaml"))
        _BASE_HP[which] = getattr(cfg, which).hardpoint_file
    return _BASE_HP[which]


def hardpoints():
    """Baseline hard points of both axles (left corner; export axes: x forward, y left, z up; meters)."""
    from fsae_vd import hardpoints as hp
    out = {"links": [list(l) for l in HP_LINKS], "names": HP_NAMES}
    for which in ("front", "rear"):
        f = _hp_file(which)
        if not f:
            continue
        d = hp.load_optimumk_csv(f)
        out[which] = {"points": {k: _j(v, 7) for k, v in d["points"].items()}, "wheel": _j(d["wheel"], 6), "title": d["name"]}
    return out


def _apply_hardpoints(cfg, edits):
    """edits = {'front': {point name: [x, y, z] in meters}, 'rear': {...}, 'front_right': {...}, 'rear_right': {...}}.
    'front' / 'rear' are the left corner (mirrored to the right unless the right is given). '<axle>_right' holds the
    right corner's points that differ from that mirror, with y as on the left (positive outboard). The edited export
    is written next to the temp files and the car config pointed at it, so every model that reads the hard points sees
    the change. The vehicle-dynamics models read the left columns (one corner per axle); the right columns carry the
    asymmetry into the exports."""
    import hashlib
    import tempfile
    for which in ("front", "rear"):
        ed = {k: v for k, v in ((edits or {}).get(which) or {}).items() if v is not None}
        er = {k: v for k, v in ((edits or {}).get(which + "_right") or {}).items() if v is not None}
        if not ed and not er:
            continue
        src = Path(_hp_file(which))
        out = []
        for ln in src.read_text(encoding="utf-8-sig", errors="replace").splitlines():
            c = ln.split(",")
            name = c[1].strip() if len(c) > 8 else ""
            key = name[:-2] if name.endswith("_L") else name
            if key in ed or key in er:
                if key in ed:
                    x, y, z = (1e3 * float(v) for v in ed[key])
                    c[2:5] = [f"{x:.4f}", f"{y:.4f}", f"{z:.4f}"]
                    c[6:9] = [f"{x:.4f}", f"{-y:.4f}", f"{z:.4f}"]
                if key in er:
                    x, y, z = (1e3 * float(v) for v in er[key])
                    c[6:9] = [f"{x:.4f}", f"{-y:.4f}", f"{z:.4f}"]
                ln = ",".join(c)
            out.append(ln)
        text = "\n".join(out) + "\n"
        d = Path(tempfile.gettempdir()) / "lapsim_hardpoints"
        d.mkdir(parents=True, exist_ok=True)
        f = d / f"{which}_{hashlib.sha1(text.encode()).hexdigest()[:16]}.csv"
        if not f.exists():
            f.write_text(text)
        getattr(cfg, which).hardpoint_file = str(f)


# --------------------------------------------------------------------------- frame
MATERIALS = {
    "4130 steel": {"E": 205e9, "G": 80e9, "density": 7850.0},
    "1020 mild steel": {"E": 200e9, "G": 77e9, "density": 7870.0},
    "6061-T6 aluminum": {"E": 68.9e9, "G": 26e9, "density": 2700.0},
    "Ti-3Al-2.5V titanium": {"E": 100e9, "G": 40e9, "density": 4480.0},
    # carbon fiber / epoxy tubes: axial E and torsional G follow the layup. Typical values (55-60 % fiber): put in
    # your supplier's. FSAE rules let the primary structure be other than steel only with an equivalency (SES) case.
    "CF tube, 2x2 twill roll-wrapped (0/90)": {"E": 55e9, "G": 5e9, "density": 1550.0},
    "CF tube, twill + UD T700 (0/±45)": {"E": 85e9, "G": 18e9, "density": 1560.0},
    "CF tube, filament wound ±45": {"E": 16e9, "G": 32e9, "density": 1550.0},
    "CF tube, pultruded UD T700": {"E": 125e9, "G": 4.5e9, "density": 1580.0},
    "CF tube, high-modulus UD M40J roll-wrapped": {"E": 170e9, "G": 6e9, "density": 1620.0},
}
FRAME_TOL = 0.022          # ends this close are one welded node (as in fsae_frame.FrameModel)
FRAME_FILES = {"ic": "ct17_spaceframe_tubes.csv",        # each car's own baseline frame: an edited or imported
               "ev": "ct17ev_spaceframe_tubes.csv"}      # frame is swapped against it (IC/data/frame)
_FRAME = {}                # per car: {"tubes", "geometry", "base"}


def _frame_tubes(car="ic"):
    c = _FRAME.setdefault(car, {})
    if "tubes" not in c:
        from fsae_frame import model, tubes
        c["tubes"] = model.to_car(tubes.load_tubes(IC / "data" / "frame" / FRAME_FILES[car]))
    return c["tubes"]


def frame_geometry(car="ic"):
    """The car's baseline frame as an editable structure (see _geometry_from)."""
    c = _FRAME.setdefault(car, {})
    if "geometry" not in c:
        c["geometry"] = _geometry_from(_frame_tubes(car))
    return c["geometry"]


def _geometry_from(tb):
    """The frame as an editable structure (car axes: x rearward from the front axle, y right, z up; meters).

    nodes   welded joints: tube ends closer than FRAME_TOL are one node
    tubes   [node0, node1, size index] + the small offset of each end from its node, so the baseline is exact.
            An end coped onto the side of another tube has node -1 and a 'host' [tube, fraction along it]: it
            follows that tube when its nodes move.
    sizes   [{shape, od, wall, material}] (meters)
    """
    n = len(tb)
    ends = np.array([p for t in tb for p in (t.p0, t.p1)])
    host = {}
    for i, t in enumerate(tb):
        for k, e in enumerate((t.p0, t.p1)):
            best = None
            for j, u in enumerate(tb):
                if j == i:
                    continue
                d = u.p1 - u.p0
                sp = float(np.clip(((e - u.p0) @ d) / (d @ d), 0.0, 1.0))
                dist = float(np.linalg.norm(u.p0 + sp * d - e))
                if dist < FRAME_TOL and FRAME_TOL < sp * u.length < u.length - FRAME_TOL and (best is None or dist < best[0]):
                    best = (dist, j, sp)
            if best:
                host[2 * i + k] = best[1:]
    parent = list(range(2 * n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    free = [a for a in range(2 * n) if a not in host]
    for a in free:
        d = np.linalg.norm(ends - ends[a], axis=1)
        for b in np.flatnonzero(d < FRAME_TOL):
            if b > a and b not in host and b // 2 != a // 2:
                parent[find(int(b))] = find(a)
    roots = sorted({find(a) for a in free})
    idx = {r: k for k, r in enumerate(roots)}
    members = {k: [] for k in range(len(roots))}
    for a in free:
        members[idx[find(a)]].append(a)
    nodes = np.array([ends[m].mean(0) for m in members.values()])
    sizes, size_of = [], {}
    tubes = []
    for i, t in enumerate(tb):
        key = (t.shape, round(t.od / 0.0254, 3), round(t.wall / 0.0254, 3))      # stock sizes, as tubes.summary groups them
        if key not in size_of:
            size_of[key] = len(sizes)
            sizes.append({"shape": t.shape, "od": _num(key[1] * 0.0254, 6), "wall": _num(key[2] * 0.0254, 6), "material": "4130 steel"})
        row = {"n": [-1, -1], "off": [[0, 0, 0], [0, 0, 0]], "host": [None, None], "size": size_of[key], "bend": bool(t.bend)}
        for k in (0, 1):
            a = 2 * i + k
            if a in host:
                j, sp = host[a]
                u = tb[j]
                row["host"][k] = [int(j), _num(sp, 7)]
                row["off"][k] = _j(ends[a] - (u.p0 + sp * (u.p1 - u.p0)), 6)
            else:
                nd = idx[find(a)]
                row["n"][k] = int(nd)
                row["off"][k] = _j(ends[a] - nodes[nd], 6)
        tubes.append(row)
    return {"nodes": _j(nodes, 7), "tubes": tubes, "sizes": sizes, "materials": MATERIALS, "use_stiffness": False}


def _frame_build(state):
    """Tube list + per-tube material from an editable frame state (frame_geometry() format)."""
    from fsae_frame.tubes import Tube
    nodes = np.array(state["nodes"], float)
    rows = state["tubes"]
    P = [[None, None] for _ in rows]
    for _ in range(8):                                    # coped ends follow their host tube: resolve in passes
        todo = False
        for i, r in enumerate(rows):
            for k in (0, 1):
                if P[i][k] is not None:
                    continue
                off = np.array(r["off"][k], float)
                if r["n"][k] is not None and r["n"][k] >= 0:
                    P[i][k] = nodes[r["n"][k]] + off
                else:
                    j, sp = r["host"][k]
                    if j < len(rows) and P[j][0] is not None and P[j][1] is not None:
                        P[i][k] = P[j][0] + sp * (P[j][1] - P[j][0]) + off
                    else:
                        todo = True
        if not todo:
            break
    tubes, mats = [], []
    for i, r in enumerate(rows):
        if P[i][0] is None or P[i][1] is None:
            raise ValueError(f"tube {i + 1}: an end is joined to a tube that no longer exists")
        z = state["sizes"][r["size"]]
        if not (z["od"] > 0 and 0 < z["wall"] <= z["od"] / 2):
            raise ValueError(f"tube size {r['size'] + 1}: wall must be between 0 and half the outer size")
        if np.linalg.norm(P[i][1] - P[i][0]) < 1e-4:
            raise ValueError(f"tube {i + 1} has zero length")
        tubes.append(Tube(P[i][0], P[i][1], float(z["od"]), float(z["wall"]), z.get("shape", "round"), bool(r.get("bend")), -1))
        mats.append(z.get("material", "4130 steel"))
    return tubes, mats


def _frame_props(state, pickups):
    """Mass, CG, torsional stiffness and per-tube strain-energy share of a frame state."""
    from fsae_frame import model
    tubes, mats = _frame_build(state)
    lib = dict(MATERIALS)
    lib.update(state.get("materials") or {})
    ref = model.STEEL_4130
    L = np.array([t.length for t in tubes])
    m = np.array([lib[k]["density"] * t.area * t.length for t, k in zip(tubes, mats)])
    mid = np.array([0.5 * (t.p0 + t.p1) for t in tubes])
    out = {"count": len(tubes), "length": float(L.sum()), "mass": float(m.sum()), "cg": (m[:, None] * mid).sum(0) / m.sum(),
           "tube_length": L, "tube_mass": m}
    by = {}
    for r, l, mm in zip(state["tubes"], L, m):
        b = by.setdefault(r["size"], [0, 0.0, 0.0])
        b[0] += 1
        b[1] += l
        b[2] += mm
    out["sizes"] = [{"count": by.get(i, [0, 0, 0])[0], "length": by.get(i, [0, 0, 0])[1], "mass": by.get(i, [0, 0, 0])[2]}
                    for i in range(len(state["sizes"]))]
    try:
        fm = model.FrameModel(tubes, pickups, ref, FRAME_TOL)
        for e in fm.elements:                              # each tube's own material: scale EA, EI, GJ
            if e.tube >= 0:
                mt = lib[mats[e.tube]]
                e.A *= mt["E"] / ref["E"]
                e.I *= mt["E"] / ref["E"]
                e.J *= mt["G"] / ref["G"]
        pieces, loose = fm.connectivity()
        out["pieces"], out["free_ends"] = int(pieces), int(len(loose))
        tt = fm.torsion_test()
        out["k_per_deg"], out["k_per_rad"] = float(tt["stiffness_per_deg"]), float(tt["stiffness"])
        out["energy"] = [float(tt["energy_by_tube"].get(i, 0.0)) for i in range(len(tubes))]
    except Exception as e:  # noqa: BLE001
        out["stiffness_error"] = f"{type(e).__name__}: {e}"
    return out


def _pickups(cfg):
    from fsae_frame import model
    return model.load_pickups(cfg.front.hardpoint_file, cfg.rear.hardpoint_file)


def _frame_base(cfg=None, car="ic"):
    c = _FRAME.setdefault(car, {})
    if "base" not in c:
        c["base"] = _frame_props(frame_geometry(car), _pickups(_load(car)["vehicle"]))
    return c["base"]


def _apply_frame(cfg, state, car="ic"):
    """The car with the edited frame in place of its baseline one: mass, CG and (when asked) torsional stiffness."""
    from fsae_frame import lapsim as FL
    base, new = _frame_base(car=car), _frame_props(state, _pickups(cfg))
    c = FL.swap_frame(cfg, base, new)
    if state.get("use_stiffness") and "k_per_rad" in new:
        c.mass.chassis_torsional_stiffness = new["k_per_rad"]
    return c


def frame_eval(state=None, cfg=None, car="ic"):
    """Numbers and drawing data for a frame state on a car (None = the car's baseline frame)."""
    cfg = cfg or _load(car)["vehicle"]
    base = _frame_base(car=car)
    st = state or frame_geometry(car)
    new = _frame_props(st, _pickups(cfg)) if state else base
    tubes, _ = _frame_build(st)
    out = {k: _j(new.get(k)) for k in ("count", "length", "mass", "cg", "pieces", "free_ends", "k_per_deg", "stiffness_error", "sizes")}
    out["energy"] = _j(np.array(new["energy"]), 4) if "energy" in new else None
    out["tube_length"] = _j(new["tube_length"], 5)
    out["tube_mass"] = _j(new["tube_mass"], 4)
    out["tubes"] = [[_num(v, 5) for v in (*t.p0, *t.p1)] + [_num(t.od * 1e3, 4), _num(t.wall * 1e3, 3)] for t in tubes]
    out["base"] = {"mass": _num(base["mass"]), "cg": _j(base["cg"]), "k_per_deg": _num(base.get("k_per_deg"))}
    out["edited"] = bool(state)
    out["use_stiffness"] = bool(state and state.get("use_stiffness"))
    out["car"] = {"mass_kg": _num(cfg.mass.total), "cg_height_mm": _num(cfg.mass.cg_height * 1e3),
                  "front_weight_%": _num(100 * cfg.mass.front_weight_fraction),
                  "frame_twist_in_sim": cfg.mass.chassis_torsional_stiffness is not None}
    return out


# --------------------------------------------------------------------------- geometry + live preview
def geometry(car="ic"):
    """Everything the interactive figures start from: hard points, the frame, the track files, the car's layout."""
    out = {}
    _safe(out, "hardpoints", hardpoints)
    _safe(out, "frame", lambda: frame_geometry(car))
    _safe(out, "tracks", lambda: sorted(track_files()))
    cfg = _load(car)["vehicle"]
    out["track_choice"] = {e: Path(getattr(cfg.events, f"{e}_track")).name for e in ("autocross", "endurance")
                           if getattr(cfg.events, f"{e}_track")}
    rho = float(cfg.aero.density())

    def _elements():
        rows = wing_elements()
        for r in rows:                                     # each element alone, at its own angle, 15 m/s
            r["result"] = airfoil(r["section"], r["chord"], r["angle_deg"], 15.0, rho, points=r.get("unit"))
        return rows
    _safe(out, "wing_elements", _elements)
    _safe(out, "tunnel", tunnel_shapes)

    def _stacks():
        if not wing_sections():
            return None
        zones = wing_zones()
        for z in zones:
            z["result"] = wing_stack(z["elements"], 15.0, rho)
        return {"zones": zones, "endplates": (wing_sections() or {}).get("endplate_boxes", {})}
    _safe(out, "wing_stacks", _stacks)
    out["air_density"] = _num(rho, 4)
    return out


PREVIEW_BLOCKS = ("aero", "suspension", "brakes", "frame", "powertrain", "ggv")


def preview(car, overrides=None, blocks=PREVIEW_BLOCKS):
    """The subsystem data for edited inputs WITHOUT running the events: fast enough to follow a slider or a drag."""
    t0 = time.time()
    car = car.lower()
    objs = _load(car, overrides)
    cfg = objs["vehicle"]
    if car == "ic":
        import fsae_pt as pt
        veh = pt.PTVehicle(cfg, objs["pt"])
    else:
        import fsae_ev as ev
        veh = ev.EVVehicle(cfg, objs["ev"], objs["pack"])
    out = {}
    for b in blocks:
        if b == "aero":
            _safe(out, b, lambda: _aero(veh))
        elif b == "suspension":
            _safe(out, b, lambda: _suspension(veh))
        elif b == "brakes":
            _safe(out, b, lambda: _brakes(veh))
        elif b == "frame":
            _safe(out, b, lambda: frame_eval((overrides or {}).get("geom:frame"), cfg, car))
        elif b == "ggv":
            _safe(out, b, lambda: _ggv(veh.traction_ggv()))
        elif b == "powertrain":
            if car == "ic":
                import fsae_pt as pt
                _safe(out, b, lambda: _ic_powertrain(veh, pt.PTTables(veh)))
            else:
                _safe(out, b, lambda: _ev_powertrain(veh, veh.tables0))
    return {"car": car, "blocks": out, "mass_kg": _num(veh.m), "notes": [str(n) for n in veh.warnings], "solve_s": _num(time.time() - t0, 3)}


# --------------------------------------------------------------------------- brakes: rotor temperature
def _brake_powers(veh, v, ax, braking):
    """Friction power at ONE front and ONE rear brake along a lap [W]: the line pressure that gives each
    braking point's deceleration (drag helps), times wheel speed."""
    from fsae_vd import brakes
    v = np.asarray(v, float)
    g = np.where(braking, np.clip(-np.asarray(ax, float) / 9.80665, 0.0, None), 0.0)
    gg, vg = np.linspace(0.0, max(2.5, float(g.max()) + 0.1), 14), np.linspace(0.0, max(40.0, float(v.max())), 7)
    tab = np.array([[brakes.line_pressure_for(veh, float(a), float(u))[0] for u in vg] for a in gg])
    from scipy.interpolate import RegularGridInterpolator
    p_f = RegularGridInterpolator((gg, vg), tab)(np.column_stack([g, np.clip(v, 0, vg[-1])]))
    p_f = np.where(g > 1e-3, p_f, 0.0)
    return brakes.wheel_brake_power(veh.cfg, v, p_f)


def _brake_temps(veh, lr, laps=1, T_air=25.0):
    """Rotor temperatures over ``laps`` repeats of one simulated lap (lumped rotor model, fsae_vd.brakes)."""
    from fsae_vd import brakes
    front, rear = brakes.rotors(veh.cfg)
    lim = np.asarray(lr.limit)
    braking = (lim == "braking") if lim.dtype.kind in "OUS" else (np.asarray(lr.ax) < -0.5)
    ch = getattr(lr, "pt", None) or {}
    if "P_brake_front_kW" in ch and "P_brake_rear_kW" in ch:          # EV: the friction brakes' share after regen, per axle
        Pf, Pr = 500.0 * np.asarray(ch["P_brake_front_kW"], float), 500.0 * np.asarray(ch["P_brake_rear_kW"], float)
    else:
        Pf, Pr = _brake_powers(veh, lr.v, lr.ax, braking)
    t1, n = np.asarray(lr.t, float), int(max(1, laps))
    t = np.concatenate([t1 + k * float(t1[-1]) for k in range(n)])
    v = np.tile(np.asarray(lr.v, float), n)
    Tf = brakes.rotor_temperature(t, np.tile(Pf, n), v, front, T_air, T_air)
    Tr = brakes.rotor_temperature(t, np.tile(Pr, n), v, rear, T_air, T_air)
    idx = _pick(len(t), 1400)
    dt = np.diff(t1, append=t1[-1])
    return {"t": _j(t[idx]), "T_front_C": _j(Tf[idx], 4), "T_rear_C": _j(Tr[idx], 4), "laps": n,
            "peak_front_C": _num(Tf.max(), 4), "peak_rear_C": _num(Tr.max(), 4), "end_front_C": _num(Tf[-1], 4), "end_rear_C": _num(Tr[-1], 4),
            "energy_front_kJ_per_lap": _num(float((Pf * dt).sum()) / 1e3, 4), "energy_rear_kJ_per_lap": _num(float((Pr * dt).sum()) / 1e3, 4),
            "peak_power_front_kW": _num(Pf.max() / 1e3, 4), "peak_power_rear_kW": _num(Pr.max() / 1e3, 4),
            "rear_rotor_assumed_equal_to_front": bool(getattr(rear, "rear_assumed", False)), "T_air_C": T_air}


def brake_stops(car, overrides=None, v_hi_kph=100.0, v_lo_kph=30.0, n=15, decel_g=1.4, accel_g=0.6):
    """Rotor temperatures over repeated identical stops (fade / sizing check)."""
    from fsae_vd import brakes
    objs = _load(car, overrides)
    if car == "ic":
        import fsae_pt as pt
        veh = pt.PTVehicle(objs["vehicle"], objs["pt"])
    else:
        import fsae_ev as ev
        veh = ev.EVVehicle(objs["vehicle"], objs["ev"], objs["pack"])
    df, peaks = brakes.repeated_stops(veh, v_hi_kph / 3.6, v_lo_kph / 3.6, int(n), float(decel_g), float(accel_g))
    idx = _pick(len(df), 1400)
    ef, er = brakes.stop_energy(veh, v_hi_kph / 3.6, v_lo_kph / 3.6)
    return {"t": _j(df["t"].to_numpy()[idx]), "T_front_C": _j(df["T_front_C"].to_numpy()[idx], 4), "T_rear_C": _j(df["T_rear_C"].to_numpy()[idx], 4),
            "v_kph": _j(3.6 * df["v"].to_numpy()[idx], 4), "peaks_front_C": _j(peaks["T_front_C"].to_numpy(), 4), "peaks_rear_C": _j(peaks["T_rear_C"].to_numpy(), 4),
            "energy_per_stop_front_kJ": _num(ef / 1e3, 4), "energy_per_stop_rear_kJ": _num(er / 1e3, 4), "p_front_peak_bar": _num(df["p_front_bar"].max(), 4)}


# --------------------------------------------------------------------------- one airfoil on its own
def _naca4(code, n=90):
    """Unit-chord NACA 4-digit section, upper trailing edge -> leading edge -> lower trailing edge."""
    code = str(code).lower().replace("naca", "").strip().zfill(4)
    if not (code.isdigit() and len(code) == 4):
        raise ValueError(f"'{code}' is not a NACA 4-digit code (for example 6412)")
    m, p, t = int(code[0]) / 100.0, int(code[1]) / 10.0, int(code[2:]) / 100.0
    x = 0.5 * (1 - np.cos(np.linspace(0, np.pi, n)))
    yt = 5 * t * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x ** 2 + 0.2843 * x ** 3 - 0.1036 * x ** 4)
    if m > 0 and p > 0:
        yc = np.where(x < p, m / p ** 2 * (2 * p * x - x ** 2), m / (1 - p) ** 2 * ((1 - 2 * p) + 2 * p * x - x ** 2))
        dyc = np.where(x < p, 2 * m / p ** 2 * (p - x), 2 * m / (1 - p) ** 2 * (p - x))
    else:
        yc, dyc = np.zeros_like(x), np.zeros_like(x)
    th = np.arctan(dyc)
    up = np.stack([(x - yt * np.sin(th))[::-1], (yc + yt * np.cos(th))[::-1]], axis=1)
    lo = np.stack([(x + yt * np.sin(th))[1:], (yc - yt * np.cos(th))[1:]], axis=1)
    return np.vstack([up, lo])


def _section_from_text(text, n=90):
    """Coordinates pasted from a Selig .dat file (x y per line, trailing edge -> upper -> leading edge -> lower),
    scaled to unit chord and re-spaced."""
    pts = []
    for ln in str(text).splitlines():
        c = ln.replace(",", " ").split()
        try:
            pts.append([float(c[0]), float(c[1])])
        except (ValueError, IndexError):
            continue
    a = np.array(pts)
    if len(a) < 12:
        raise ValueError("need at least 12 coordinate rows (x y per line, Selig order)")
    if a[0, 0] > 1.5:                         # Lednicer: counts line, then upper LE->TE and lower LE->TE
        nu = int(a[0, 0])
        a = np.vstack([a[1:1 + nu][::-1], a[1 + nu + 1:]])
    a = a - a[np.argmin(a[:, 0])]
    a = a / (a[:, 0].max() or 1.0)
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(a, axis=0).T))]
    le = int(np.argmin(a[:, 0]))
    beta = np.linspace(0, np.pi, n)
    s_up = d[le] * 0.5 * (1 - np.cos(beta))                      # cosine spacing: dense at both ends of each surface
    s_lo = d[le] + (d[-1] - d[le]) * 0.5 * (1 - np.cos(beta))[1:]
    ss = np.r_[s_up, s_lo]
    return np.stack([np.interp(ss, d, a[:, 0]), np.interp(ss, d, a[:, 1])], axis=1)


def _panel(poly, alpha_deg):
    """Hess-Smith panel method (sources + one vortex strength, Kutta condition) for one closed section in
    uniform flow. Inviscid, incompressible: no stall and no profile drag. Returns (cl, cm about c/4, xm, cp)."""
    P = np.asarray(poly, float)[::-1]                 # lower TE -> LE -> upper TE (clockwise)
    if np.hypot(*(P[0] - P[-1])) > 1e-9:
        P = np.vstack([P, P[0]])
    x, y = P[:, 0], P[:, 1]
    N = len(x) - 1
    xm, ym = 0.5 * (x[:-1] + x[1:]), 0.5 * (y[:-1] + y[1:])
    dx, dy = np.diff(x), np.diff(y)
    S, th = np.hypot(dx, dy), np.arctan2(dy, dx)
    al = np.radians(alpha_deg)
    X1, Y1 = xm[:, None] - x[None, :-1], ym[:, None] - y[None, :-1]
    X2, Y2 = xm[:, None] - x[None, 1:], ym[:, None] - y[None, 1:]
    F = np.log(np.hypot(X2, Y2) / np.hypot(X1, Y1))
    B = np.arctan2(Y2 * X1 - X2 * Y1, X2 * X1 + Y2 * Y1)
    np.fill_diagonal(F, 0.0)
    np.fill_diagonal(B, np.pi)
    D = th[:, None] - th[None, :]
    sn, cs = np.sin(D), np.cos(D)
    A = np.zeros((N + 1, N + 1))
    A[:N, :N] = (sn * F + cs * B) / (2 * np.pi)
    A[:N, N] = ((cs * F - sn * B) / (2 * np.pi)).sum(1)
    b = np.zeros(N + 1)
    b[:N] = np.sin(th - al)
    Tq = (sn * B - cs * F) / (2 * np.pi)              # tangential velocity from each source panel
    Tg = (sn * F + cs * B) / (2 * np.pi)              # ... and from the vortex on each panel
    for i in (0, N - 1):
        A[N, :N] += Tq[i]
        A[N, N] += Tg[i].sum()
    b[N] = -np.cos(th[0] - al) - np.cos(th[N - 1] - al)
    sol = np.linalg.solve(A, b)
    q, gam = sol[:N], sol[N]
    vt = np.cos(th - al) + Tq @ q + gam * Tg.sum(1)
    cp = 1 - vt ** 2
    c = x.max() - x.min()
    fx, fy = (cp * dy).sum() / c, -(cp * dx).sum() / c                 # pressure force / (q c), body axes
    cl = fy * np.cos(al) - fx * np.sin(al)
    cm = ((cp * dx) * (xm - x.min() - 0.25 * c) + (cp * dy) * ym).sum() / c ** 2
    return float(cl), float(cm), xm, ym, cp


def airfoil(section="naca4412", chord=0.35, angle_deg=5.0, speed=15.0, rho=1.12, coordinates=None, points=None):
    """One section alone in free air: shape, pressure distribution, lift and moment at ``angle_deg``, and the lift
    curve. Loads are per meter of span. For a wing element the angle is its chord angle to the airflow."""
    if points is not None:                              # a section already as unit-chord points (the CAD cut)
        poly = np.asarray(points, float)
    else:
        poly = _section_from_text(coordinates) if coordinates else _naca4(section)
    cl, cm, xm, ym, cp = _panel(poly, angle_deg)
    al = np.arange(-6.0, 20.1, 2.0)
    curve = [_panel(poly, a)[0] for a in al]
    qd = 0.5 * rho * speed ** 2
    le = int(np.argmin(poly[:, 0]))
    thick = float(np.max(np.interp(np.linspace(0, 1, 60), poly[:le + 1][::-1, 0], poly[:le + 1][::-1, 1])
                         - np.interp(np.linspace(0, 1, 60), poly[le:, 0], poly[le:, 1])))
    return {"x": _j(poly[:, 0]), "y": _j(poly[:, 1]), "cp_x": _j(xm), "cp_y": _j(ym), "cp": _j(cp, 4),
            "cl": _num(cl, 4), "cm_quarter_chord": _num(cm, 4), "alpha": _j(al), "cl_curve": _j(np.array(curve), 4),
            "cl_per_deg": _num((curve[4] - curve[3]) / 2.0, 4), "alpha_zero_lift_deg": _num(float(np.interp(0.0, curve, al)), 3),
            "lift_N_per_m": _num(qd * chord * cl, 4), "moment_Nm_per_m": _num(qd * chord ** 2 * cm, 4), "thickness_%": _num(100 * thick, 3),
            "reynolds": _num(rho * speed * chord / 1.81e-5, 3), "q_Pa": _num(qd, 4), "min_cp": _num(float(cp.min()), 4)}


_WINGS = {}
# The wings on the car (team, 2026-11-15): front F1 + F2 + F3 inboard of the middle endplate and F1 + F2 outboard of
# it; rear R1 to R4. The CAD assembly's fourth front flap (611-11-17IC F4) is not on the car and is never used here.
DESCRIBED = ("F1", "F2", "F3", "R1", "R2", "R3", "R4")


def wing_sections():
    """The wing sections cut from the CAD (web/export_wings.py -> bridge/wing_sections.json), or None."""
    if "cad" not in _WINGS:
        f = Path(__file__).resolve().parent / "wing_sections.json"
        _WINGS["cad"] = __import__("json").loads(f.read_text()) if f.exists() else None
    return _WINGS["cad"]


def wing_elements():
    """Every wing element: [{name, wing, source, section, chord, angle_deg, thickness_pct, camber_pct, y, span, unit}].
    From the CAD cut when it is in the bundle (the real sections), else the NACA stand-ins in configs/ct17_cfd.yaml."""
    cad = wing_sections()
    if cad:
        return [{"name": e["name"], "wing": e["wing"], "source": "cad", "section": "section cut from the CAD", "chord": e["chord"], "angle_deg": e["angle_deg"],
                 "thickness_pct": e["thickness_pct"], "camber_pct": e["camber_pct"], "y": e["y"], "span": e["span"], "unit": e["unit"],
                 "inverted": e.get("inverted", True), "le": _j(np.array(e["poly"])[np.argmax(np.linalg.norm(np.array(e["poly"]) - np.array(e["poly"][0]), axis=1))], 6),
                 "described": True} for e in cad["elements"] if e["name"] in DESCRIBED]
    import yaml
    f = IC / "configs" / "ct17_cfd.yaml"
    y = yaml.safe_load(f.read_text()) or {}
    out = []
    for wing in ("front_wing", "rear_wing"):
        for k, e in enumerate((y.get(wing) or {}).get("elements") or []):
            name = f"{'F' if wing == 'front_wing' else 'R'}{k + 1}"
            out.append({"name": name, "wing": wing, "source": "naca", "section": str(e.get("section", "")), "chord": _num(e.get("chord")),
                        "angle_deg": _num(e.get("angle_deg")), "span": _num((y.get(wing) or {}).get("span")), "described": name in DESCRIBED})
    return out


# --------------------------------------------------------------------------- several elements together
def _clockwise_from_te(poly):
    """A section as the panel method wants it: closed, clockwise, starting and ending at the trailing edge."""
    P = np.asarray(poly, float)
    if np.hypot(*(P[0] - P[-1])) < 1e-9:
        P = P[:-1]
    if 0.5 * (np.dot(P[:, 0], np.roll(P[:, 1], -1)) - np.dot(P[:, 1], np.roll(P[:, 0], -1))) > 0:      # counter-clockwise
        P = np.vstack([P[:1], P[1:][::-1]])
    return np.vstack([P, P[:1]])


def _influence(xm, ym, th, x, y, th_j, self_term):
    """Normal and tangential velocity at panel mid-points (xm, ym, angle th) from unit-strength source and vortex
    panels with nodes (x, y) and angles th_j: (An, At, Vn, Vt). Hess-Smith."""
    X1, Y1 = xm[:, None] - x[None, :-1], ym[:, None] - y[None, :-1]
    X2, Y2 = xm[:, None] - x[None, 1:], ym[:, None] - y[None, 1:]
    F = np.log(np.hypot(X2, Y2) / np.hypot(X1, Y1))
    B = np.arctan2(Y2 * X1 - X2 * Y1, X2 * X1 + Y2 * Y1)
    if self_term:
        np.fill_diagonal(F, 0.0)
        np.fill_diagonal(B, np.pi)
    D = th[:, None] - th_j[None, :]
    sn, cs = np.sin(D), np.cos(D)
    k = 1 / (2 * np.pi)
    return k * (sn * F + cs * B), k * (sn * B - cs * F), k * (cs * F - sn * B), k * (sn * F + cs * B)


def _panel_multi(bodies, ground=None, field=None):
    """Hess-Smith panel method for several closed sections in a uniform flow along +x (speed 1): sources on every
    panel, one vortex strength per section, a Kutta condition at every trailing edge. ``ground`` = height of a flat
    ground (the flow's mirror image below it makes the ground a streamline, as a road moving with the air does).
    Inviscid: no stall, no profile drag. Returns per section (fx, fz) per unit dynamic pressure per meter of span,
    and (x_mid, cp) along its surface."""
    P = [_clockwise_from_te(b) for b in bodies]
    xs, ys, own, first, last, n0 = [], [], [], [], [], 0
    for b, p in enumerate(P):
        n = len(p) - 1
        xs.append(p[:, 0]); ys.append(p[:, 1]); own += [b] * n
        first.append(n0); last.append(n0 + n - 1); n0 += n
    N, M, own = n0, len(P), np.array(own)
    xm = np.concatenate([0.5 * (x[:-1] + x[1:]) for x in xs]); ym = np.concatenate([0.5 * (y[:-1] + y[1:]) for y in ys])
    dx = np.concatenate([np.diff(x) for x in xs]); dy = np.concatenate([np.diff(y) for y in ys])
    th = np.arctan2(dy, dx)
    An, At, Vn, Vt = (np.zeros((N, N)) for _ in range(4))
    c0 = 0
    for b, (x, y) in enumerate(zip(xs, ys)):                              # each section's panels acting on every panel
        n = len(x) - 1
        sl = slice(c0, c0 + n)
        an, at, vn, vt = _influence(xm, ym, th, x, y, th[sl], False)
        # the section's own panels: the singular self term
        a2, t2, v2, w2 = _influence(xm[sl], ym[sl], th[sl], x, y, th[sl], True)
        an[sl], at[sl], vn[sl], vt[sl] = a2, t2, v2, w2
        An[:, sl], At[:, sl], Vn[:, sl], Vt[:, sl] = an, at, vn, vt
        if ground is not None:                                           # mirror image below the ground: same sources, opposite vortices
            yi = 2 * ground - y
            thi = np.arctan2(np.diff(yi), np.diff(x))
            an, at, vn, vt = _influence(xm, ym, th, x, yi, thi, False)
            An[:, sl] += an; At[:, sl] += at; Vn[:, sl] -= vn; Vt[:, sl] -= vt
        c0 += n
    A = np.zeros((N + M, N + M)); rhs = np.zeros(N + M)
    A[:N, :N] = An
    for b in range(M):
        A[:N, N + b] = Vn[:, own == b].sum(1)
    rhs[:N] = np.sin(th)                                                 # flow along +x: no flow through any panel
    for b in range(M):                                                    # Kutta: equal and opposite speeds either side of each trailing edge
        for i in (first[b], last[b]):
            A[N + b, :N] += At[i]
            for c in range(M):
                A[N + b, N + c] += Vt[i, own == c].sum()
        rhs[N + b] = -np.cos(th[first[b]]) - np.cos(th[last[b]])
    sol = np.linalg.solve(A, rhs)
    q, gam = sol[:N], sol[N:]
    vt = np.cos(th) + At @ q + sum(gam[b] * Vt[:, own == b].sum(1) for b in range(M))
    cp = 1 - vt ** 2
    out = []
    for b in range(M):
        k = own == b
        out.append({"fx": float((cp[k] * dy[k]).sum()), "fz": float(-(cp[k] * dx[k]).sum()), "x": xm[k], "z": ym[k], "cp": cp[k]})
    if field is not None:                                                # velocity (u, w) at field points, freestream 1 along +x
        fx, fz = (np.asarray(a, float).ravel() for a in field)
        z0 = np.zeros_like(fx)
        u, w = np.ones_like(fx), np.zeros_like(fx)
        for b, (x, y) in enumerate(zip(xs, ys)):
            k = own == b
            imgs = [(y, 1.0)] + ([(2 * ground - y, -1.0)] if ground is not None else [])
            for yy, sv in imgs:
                thj = np.arctan2(np.diff(yy), np.diff(x))
                an, at, vn, vt = _influence(fx, fz, z0, x, yy, thj, False)
                u += at @ q[k] + sv * gam[b] * vt.sum(1)
                w += an @ q[k] + sv * gam[b] * vn.sum(1)
        return out, (u, w)
    return out


def _stack_polys(names, d_angle=None, dz=0.0):
    """The named elements as they sit on the car (CAD cut), each turned by its d_angle [deg] about its own leading
    edge (trailing edge up = more wing) and the whole stack raised by dz [m]."""
    cad = wing_sections()
    if not cad:
        raise ValueError("the CAD sections are not in this build: run  python web/export_wings.py  then  python web/build.py")
    by = {e["name"]: e for e in cad["elements"]}
    out = []
    for n in names:
        if n not in by:
            raise ValueError(f"no wing element named {n}")
        p = np.array(by[n]["poly"], float)
        le = p[np.argmax(np.linalg.norm(p - p[0], axis=1))]
        a = np.radians(float((d_angle or {}).get(n, 0.0)))
        r = p - le
        p = np.stack([le[0] + r[:, 0] * np.cos(a) - r[:, 1] * np.sin(a), le[1] + r[:, 0] * np.sin(a) + r[:, 1] * np.cos(a) + dz], axis=1)
        out.append(p)
    return out


def wing_stack(names, speed=15.0, rho=1.12, d_angle=None, dz=0.0, ground=True, polys=None, chords=None):
    """Several wing elements solved together as they sit on the car, in ground effect: each element's pressure
    distribution and load per meter of span, and the stack's totals. 2-D and inviscid (see _panel_multi)."""
    by = {e["name"]: dict(e) for e in (wing_sections() or {"elements": []})["elements"]}
    if polys is not None:                              # sections as the wing designer drew them (car axes, meters)
        polys = [np.asarray(q, float) for q in polys]
        for k, n in enumerate(names):
            c = float(chords[k]) if chords else float(np.max(np.linalg.norm(polys[k] - polys[k][0], axis=1)))
            te, le = polys[k][0], polys[k][np.argmax(np.linalg.norm(polys[k] - polys[k][0], axis=1))]
            by[n] = {"chord": c, "angle_deg": float(np.degrees(np.arctan2(te[1] - le[1], te[0] - le[0])))}
        d_angle = None
    else:
        polys = _stack_polys(names, d_angle, dz)
    if ground and min(float(p[:, 1].min()) for p in polys) <= 0.004:
        raise ValueError("the wing is on the ground: raise it")
    res = _panel_multi(polys, 0.0 if ground else None)
    qd = 0.5 * rho * speed ** 2
    rows, tot_down, tot_x = [], 0.0, 0.0
    for n, p, r in zip(names, polys, res):
        c = by[n]["chord"]
        rows.append({"name": n, "chord_mm": _num(1e3 * c), "angle_deg": _num(by[n]["angle_deg"] + float((d_angle or {}).get(n, 0.0)), 4),
                     "cl": _num(-r["fz"] / c, 4), "downforce_N_per_m": _num(-r["fz"] * qd, 4), "fx_N_per_m": _num(r["fx"] * qd, 4),
                     "min_cp": _num(float(r["cp"].min()), 4), "x": _j(p[:, 0], 5), "z": _j(p[:, 1], 5), "cp_x": _j(r["x"], 5), "cp": _j(r["cp"], 4)})
        tot_down += -r["fz"] * qd
        tot_x += r["fx"] * qd
    ref = sum(by[n]["chord"] for n in names)
    return {"names": list(names), "elements": rows, "downforce_N_per_m": _num(tot_down, 4), "fx_N_per_m": _num(tot_x, 4),
            "cl_on_total_chord": _num(tot_down / qd / ref, 4), "total_chord_mm": _num(1e3 * ref), "speed": speed, "rho": rho,
            "ground": bool(ground), "lowest_point_mm": _num(1e3 * min(float(p[:, 1].min()) for p in polys))}


def wing_zones():
    """The span zones of both wings: [{wing, y, width (both sides), elements}]."""
    cad = wing_sections()
    out = []
    for wing in ("front_wing", "rear_wing"):
        for z in (cad or {}).get("zones", {}).get(wing, []):
            names = [n for n in z["elements"] if n in DESCRIBED]
            if names:
                out.append({"wing": wing, "y": z["y"], "width": _num(2 * (z["y"][1] - z["y"][0])), "elements": names})
    return out


# --------------------------------------------------------------------------- side-view outlines (the wing studio's whole-car view, the workspace)
def _place(section, chord, angle_deg, le):
    """A unit section as it sits on the car (x rearward, z up): inverted (suction side down), scaled, pitched
    trailing-edge-up by ``angle_deg`` and moved to its leading edge ``le``. As fsae_cfd.geometry.airfoils.place_element."""
    p = _naca4(section, 48).copy()
    p[:, 1] *= -1.0
    p *= chord
    a = np.radians(angle_deg)
    return np.stack([p[:, 0] * np.cos(a) - p[:, 1] * np.sin(a) + le[0], p[:, 0] * np.sin(a) + p[:, 1] * np.cos(a) + le[1]], axis=1)


def tunnel_shapes():
    """Side-view outlines from configs/ct17_cfd.yaml, in meters (x rearward from the front axle, z up from the ground):
    each wing's elements, the body's center-line silhouette, the driver's helmet and the wheels."""
    import yaml
    y = yaml.safe_load((IC / "configs" / "ct17_cfd.yaml").read_text()) or {}
    out = {"elements": {}, "le": {}, "names": {}}
    cad = wing_sections()
    for wing in ("front_wing", "rear_wing"):
        if cad:                                                # the real sections, where the CAD puts them
            els = [e for e in cad["elements"] if e["wing"] == wing and e["name"] in DESCRIBED]
            polys = [np.array(e["poly"], float) for e in els]
            out["elements"][wing] = [_j(q, 5) for q in polys]
            out["le"][wing] = [_j(q[np.argmax(np.linalg.norm(q - q[0], axis=1))], 5) for q in polys]
            out["names"][wing] = [e["name"] for e in els]
            continue
        w, polys, les, prev = y.get(wing) or {}, [], [], None
        for k, e in enumerate(w.get("elements") or []):
            if prev is None:
                le = np.array(w["main_le"], float) if "main_le" in w else np.array([float(w.get("main_le_x", 0.0)), 0.0])
            else:
                le = prev[0] + np.array([-float(e.get("overlap", 0.01)), float(e.get("gap", 0.012))])
            prev = _place(e["section"], float(e["chord"]), float(e["angle_deg"]), le)
            polys.append(prev)
            les.append(le)
        if polys and "ground_clearance" in w:                 # the main plane's lowest point sits at the measured clearance
            dz = float(w["ground_clearance"]) - float(polys[0][:, 1].min())
            polys = [q + np.array([0.0, dz]) for q in polys]
            les = [q + np.array([0.0, dz]) for q in les]
        out["elements"][wing] = [_j(q, 5) for q in polys]
        out["le"][wing] = [_j(q, 5) for q in les]
        out["names"][wing] = [f"{'F' if wing == 'front_wing' else 'R'}{k + 1}" for k in range(len(polys))]
    st = np.array((y.get("body") or {}).get("stations") or [], float)
    if len(st):
        out["body"] = _j(np.vstack([st[:, [0, 3]], st[::-1][:, [0, 2]]]), 5)        # over the top, back along the floor
        out["body_half_width"] = _j(st[:, [0, 1]], 5)
    d = y.get("driver") or {}
    if "helmet_center" in d:
        out["helmet"] = [_num(d["helmet_center"][0]), _num(d["helmet_center"][2]), _num(d.get("helmet_radius", 0.135))]
    wh = y.get("wheels") or {}
    cfg = _load("ic")["vehicle"]
    out["wheels"] = {"radius": _num(wh.get("radius", cfg.tires.tire_radius)), "wheelbase": _num(cfg.geometry.wheelbase),
                     "inner_face_y": _num(cfg.geometry.track_front / 2 - float(wh.get("width", 0.19)) / 2)}
    fw = y.get("front_wing") or {}
    out["front_sections"] = fw.get("sections")
    out["rear_half_span"] = _num(float((y.get("rear_wing") or {}).get("span", 0.86)) / 2)
    return out


# --------------------------------------------------------------------------- export: CAD and config files
def _car_and_runner(car, overrides):
    """(objs, vehicle, run(cfg, events) -> event results) for a car with the overrides applied."""
    objs = _load(car, overrides)
    cfg = objs["vehicle"]
    if car == "ic":
        import fsae_pt as pt
        return objs, pt.PTVehicle(cfg, objs["pt"]), (lambda c, events: pt.run_events_pt(c, objs["pt"], events=tuple(events)))
    import fsae_ev as ev
    return objs, ev.EVVehicle(cfg, objs["ev"], objs["pack"]), (lambda c, events: ev.run_events_ev(c, objs["ev"], objs["pack"], events=tuple(events)))


def _right_columns(path):
    """The right-side columns of an OptimumK export: {point name: (x, y, z) mm}, y as in the file (negative)."""
    out = {}
    for ln in Path(path).read_text(encoding="utf-8-sig", errors="replace").splitlines():
        c = [v.strip() for v in ln.split(",")] + [""] * 9
        name = c[1][:-2] if c[1].endswith("_L") else c[1]
        try:
            out[name] = (float(c[6]), float(c[7]), float(c[8]))
            float(c[2])
        except ValueError:
            out.pop(name, None)
    return out


def export_files(car, overrides=None):
    """Text files for the changed car: {file name: text}.

    hardpoints_<axle>_optimumk.csv   the OptimumK export with the edited points (the format the model reads)
    hardpoints_xyz.csv               every suspension point, both sides, in mm (name, side, x, y, z)
    solidworks_equations.txt         the same points as SolidWorks global variables ("FL_UPRI_UppPnt_X"= 12.3mm)
    frame_tubes.csv                  the frame's tubes in the frame CAD's axes (the tube-list format the model reads)
    frame_joints.csv                 the frame's joints in car axes, mm
    inputs_changed.yaml              the changed inputs, grouped by config file, ready to paste into the YAML files
    """
    from fsae_vd import hardpoints as hp
    ov = dict(overrides or {})
    objs = _load(car, ov)
    cfg = objs["vehicle"]
    out = {}
    rows, eqs = ["point,description,side,x_mm,y_mm,z_mm"], ['\' Suspension hard points from the lap-simulation website. Export axes: x forward from the front axle, y to the left, z up.',
                                                             '\' In SolidWorks: Tools > Equations > Import, or link this file. Left side shown positive in y.']
    for which in ("front", "rear"):
        f = getattr(cfg, which).hardpoint_file
        if not f:
            continue
        out[f"hardpoints_{which}_optimumk.csv"] = Path(f).read_text(encoding="utf-8-sig", errors="replace")
        d = hp.load_optimumk_csv(f)
        right = _right_columns(f)
        tag = "F" if which == "front" else "R"
        for name, p in d["points"].items():
            x, y, z = (1e3 * float(v) for v in p)
            for side, q in (("L", (x, y, z)), ("R", right.get(name, (x, -y, z)))):
                rows.append(f"{which}_{name},{HP_NAMES.get(name, name)},{side},{q[0]:.3f},{q[1]:.3f},{q[2]:.3f}")
                for ax, v in zip("XYZ", q):
                    eqs.append(f'"{tag}{side}_{name}_{ax}"= {v:.3f}mm')
    out["hardpoints_xyz.csv"] = "\n".join(rows) + "\n"
    out["solidworks_equations.txt"] = "\n".join(eqs) + "\n"
    try:
        from fsae_frame import model
        st = ov.get("geom:frame") or frame_geometry(car)
        tubes, _ = _frame_build(st)
        R = model.CAD_AXES                                   # car <- frame CAD; its transpose goes back
        lines = ["# frame from the lap-simulation website, part axes (x across, y up, z forward; origin front axle center on the ground), meters",
                 "x0,y0,z0,x1,y1,z1,od,wall,shape,bend,member"]
        for t in tubes:
            a, b = R.T @ t.p0, R.T @ t.p1
            lines.append(",".join(f"{v:.6f}" for v in (*a, *b, t.od, t.wall)) + f",{t.shape},{int(t.bend)},{t.member}")
        out["frame_tubes.csv"] = "\n".join(lines) + "\n"
        out["frame_joints.csv"] = "joint,x_mm,y_mm,z_mm\n" + "".join(f"{i + 1},{1e3 * p[0]:.2f},{1e3 * p[1]:.2f},{1e3 * p[2]:.2f}\n" for i, p in enumerate(st["nodes"]))
    except Exception as e:  # noqa: BLE001
        out["frame_tubes.csv"] = f"# frame export failed: {e}\n"
    files = {"vehicle": "ct17_baseline.yaml" if car == "ic" else "ct17ev_vehicle.yaml", "pt": "ct17_powertrain.yaml",
             "ev": "ct17ev_powertrain.yaml", "pack": "ev_accumulator.yaml"}
    by = {}
    for k, v in ov.items():
        which, _, path = k.partition(":")
        if which in files:
            by.setdefault(files[which], []).append((path, v))
    y = ["# Inputs changed on the lap-simulation website (values in SI unless a unit is written).",
         "# Paste each value at its dotted path in the named config file."]
    for f, items in by.items():
        y.append(f"\n{f}:")
        for path, v in sorted(items):
            y.append(f"  {path}: {__import__('json').dumps(v)}")
    for g in ("geom:hardpoints", "geom:frame", "geom:tracks", "geom:wings"):
        if g in ov:
            y.append(f"\n# {g.split(':')[1]}: edited on the site (see the exported geometry files)")
    out["inputs_changed.yaml"] = "\n".join(y) + "\n"
    return out


# --------------------------------------------------------------------------- import: CAD
def import_hardpoints(text):
    """Suspension points from an OptimumK export, or from this site's hardpoints_xyz.csv -> {axle: {point: [x, y, z] m}}.
    An OptimumK file holds one axle: it is reported under 'axle' = None and the page asks which one it is."""
    import tempfile
    from fsae_vd import hardpoints as hp
    lines = [ln for ln in str(text).splitlines() if ln.strip()]
    if lines and lines[0].lower().replace(" ", "").startswith("point,description,side"):
        out = {"front": {}, "rear": {}}
        for ln in lines[1:]:
            c = ln.split(",")
            if len(c) >= 6 and c[2].strip().upper() == "L":
                which, _, name = c[0].partition("_")
                if which in out:
                    out[which][name] = [float(c[3]) / 1e3, float(c[4]) / 1e3, float(c[5]) / 1e3]
        return {"format": "xyz", "points": {k: v for k, v in out.items() if v}}
    f = Path(tempfile.gettempdir()) / "lapsim_import_hp.csv"
    f.write_text(str(text))
    d = hp.load_optimumk_csv(f)
    if not d["points"]:
        raise ValueError("no suspension points found: expected an OptimumK export (.csv) or this site's hardpoints_xyz.csv")
    hp.Corner(d, True)                                   # raises if a point the solver needs is missing
    xs = [p[0] for p in d["points"].values()]
    return {"format": "optimumk", "title": d["name"], "axle_guess": "rear" if float(np.mean(xs)) < -0.6 else "front",
            "points": {None: {k: _j(v, 7) for k, v in d["points"].items()}}}


def import_frame(text):
    """A frame tube list (x0,y0,z0,x1,y1,z1,od,wall,shape,bend,member in the frame CAD's axes, meters) -> an
    editable frame state for the frame editor."""
    import tempfile
    from fsae_frame import model, tubes
    f = Path(tempfile.gettempdir()) / "lapsim_import_frame.csv"
    f.write_text(str(text))
    tb = model.to_car(tubes.load_tubes(f))
    if len(tb) < 3:
        raise ValueError("fewer than three tubes found: expected the columns x0,y0,z0,x1,y1,z1,od,wall,shape,bend,member")
    return _geometry_from(tb)


# --------------------------------------------------------------------------- import: logged runs, and the comparison
def _processed(log):
    """process_log, then laps from an automatic GPS gate when the log has no beacon laps (the CT-17 logs have none:
    AiM records only an out and an in segment)."""
    import fsae_vd as vd
    from fsae_vd import processing as prc
    pl = vd.process_log(log)
    if not pl.laps:
        good, bad = prc.reject_outlier_laps(prc.auto_gate_laps(pl.df))
        pl.laps, pl.rejected_laps = good, bad
        pl.qc["laps"] = {"found": len(good) + len(bad), "kept": len(good), "rejected": len(bad), "source": "GPS gate (automatic)"}
    return pl


def log_import(car, text, overrides=None):
    """A logged run (RaceStudio / AiM .csv export, or a plain .csv with a time column) cleaned with the model's
    own pipeline and set against the prediction: the car simulated on the course the log was driven on."""
    import tempfile
    import fsae_vd as vd
    from fsae_vd import identification as idn
    from fsae_vd import track as trk
    f = Path(tempfile.gettempdir()) / "lapsim_import_log.csv"
    f.write_text(str(text))
    log = vd.load_log(str(f))
    pl = _processed(log)
    d = pl.df
    out = {"meta": {k: str(v) for k, v in (log.meta or {}).items() if k.lower() in ("session", "vehicle", "racer", "track", "date", "comment", "duration")},
           "channels": sorted(log.channels), "duration_s": _num(float(d["t"].iloc[-1] - d["t"].iloc[0])),
           "laps": [{"lap": i + 1, "start_s": _num(a), "time_s": _num(b - a, 6)} for i, (a, b) in enumerate(pl.laps or [])],
           "rejected_laps": len(pl.rejected_laps or [])}
    if "v" not in d:
        raise ValueError("no speed channel could be built from this log (it needs GPS speed or wheel speeds)")
    laps = pl.laps or [(float(d["t"].iloc[0]), float(d["t"].iloc[-1]))]
    best = min(range(len(laps)), key=lambda i: laps[i][1] - laps[i][0])
    a, b = laps[best]
    L = d[(d["t"] >= a) & (d["t"] < b)]
    idx = _pick(len(L), 1200)
    s0 = float(L["s"].iloc[0]) if "s" in L else 0.0
    meas = {"lap": best + 1, "time_s": _num(b - a, 6), "s": _j((L["s"].to_numpy() - s0)[idx]) if "s" in L else None,
            "t": _j((L["t"].to_numpy() - a)[idx])}
    for c in ("v", "ax", "ay", "x", "y", "throttle", "brake_f", "steer"):
        if c in L:
            meas[c] = _j(L[c].to_numpy(float)[idx], 4)
    out["measured"] = meas
    g = idn.gg_points(pl)
    gi = _pick(len(g), 1500)
    out["gg"] = {"ax": _j(g["ax"].to_numpy()[gi] / 9.80665, 3), "ay": _j(g["ay"].to_numpy()[gi] / 9.80665, 3)}
    objs, veh, _ = _car_and_runner(car, overrides)
    cfg = objs["vehicle"]
    pred = {}
    try:                                                   # the car on the logged course
        tr = trk.from_processed_log(pl)
        flying = float(L["v"].iloc[0]) > 3.0
        tg = veh.traction_ggv()
        if car == "ic":
            import fsae_pt as pt
            r = pt.solve_pt(tr, veh, tg, pt.PTTables(veh), v0=None if flying else 0.0, flying=flying)
        else:
            import fsae_ev as ev
            r = ev.solve_ev(tr, veh, tg, veh.tables0, v0=None if flying else 0.0, flying=flying)
        pi = _pick(len(r.s), 1200)
        pred = {"time_s": _num(r.time, 6), "s": _j(np.asarray(r.s)[pi]), "v": _j(np.asarray(r.v)[pi], 4), "ax": _j(np.asarray(r.ax)[pi], 4),
                "ay": _j(np.asarray(r.ay)[pi], 4), "x": _j(np.asarray(tr.x)[pi]) if tr.x is not None else None,
                "y": _j(np.asarray(tr.y)[pi]) if tr.y is not None else None, "track_length_m": _num(tr.length), "start": "flying" if flying else "standing",
                "limit": [str(v) for v in np.asarray(r.limit)[pi]]}
        if "speed_gps_raw" in L:                            # the course is only as good as the GPS it is rebuilt from
            cov = float(np.isfinite(L["speed_gps_raw"].to_numpy(float)).mean())
            if cov < 0.5:
                pred["warning"] = (f"GPS covers only {100 * cov:.0f} % of this lap, so the rebuilt course cuts corners with "
                                   "straight chords and the lap sim's time on it is too fast; compare with a competition "
                                   "event instead, or use a log with a steady GPS fix")
        pred["delta_s"] = _num(r.time - (b - a), 4)
        pred["delta_pct"] = _num(100 * (r.time - (b - a)) / (b - a), 3)
    except Exception as e:  # noqa: BLE001
        pred = {"error": f"the course could not be rebuilt from this log ({type(e).__name__}: {e}); it needs GPS position and at least one lap"}
    out["predicted"] = pred
    cal = {}
    try:                                                   # grip: scale the tires so the model's lateral limit matches the log's
        env = idn.lateral_envelope(pl)
        if len(env) >= 2 and float(np.median(env["ay_env"])) < 0.6 * 9.80665:
            cal["grip"] = {"skipped": "this run has no hard cornering (lateral acceleration stays under 0.6 g), so it says nothing about grip"}
        elif len(env) >= 2:
            veh.pt.unlimited = True
            try:
                model = np.asarray(veh.ay_max(env["v"].to_numpy()), float)
            finally:
                veh.pt.unlimited = False
            w = np.sqrt(env["n"].to_numpy())
            ratio = float(np.sum(w * env["ay_env"].to_numpy() / model) / np.sum(w))
            cal["grip"] = {"v": _j(env["v"].to_numpy()), "measured_g": _j(env["ay_env"].to_numpy() / 9.80665, 4), "model_g": _j(model / 9.80665, 4),
                           "ratio": _num(ratio, 4), "lambda_mu_now": _num(cfg.tires.lambda_mu), "lambda_mu_suggested": _num(cfg.tires.lambda_mu * ratio, 4),
                           "samples": int(env["n"].sum())}
    except Exception as e:  # noqa: BLE001
        cal["grip"] = {"error": f"{type(e).__name__}: {e}"}
    try:                                                   # drag and rolling resistance from coasting
        mask = idn.coastdown_mask(pl)
        if int(mask.sum()) >= 150:
            c = cfg.copy()
            if c.aero.rho is None:
                c.aero.rho = float(c.aero.density())
            fit = idn.fit_coastdown(pl, c, mask)
            cal["coastdown"] = {k: _num(v, 4) for k, v in fit.items()}
    except Exception as e:  # noqa: BLE001
        cal["coastdown"] = {"error": f"{type(e).__name__}: {e}"}
    out["calibration"] = cal
    qc = vd.qc_table(pl)
    out["qc"] = _table(qc.head(40), index=True) if qc is not None and len(qc) else None
    return out


# --------------------------------------------------------------------------- the real car: optimize against a logged run
LOG_COURSE = "logged course"


def _read_log(text):
    import tempfile
    import fsae_vd as vd
    f = Path(tempfile.gettempdir()) / "lapsim_import_log.csv"
    f.write_text(str(text))
    log = vd.load_log(str(f))
    return log, _processed(log)


def _log_calibration(car, pl, overrides):
    """What the logged run says the car's grip, drag and rolling resistance are, as input overrides
    (the same fits as log_import: lateral envelope against the model's, and a coast-down fit)."""
    from fsae_vd import identification as idn
    objs, veh, _ = _car_and_runner(car, overrides)
    cfg = objs["vehicle"]
    ov, why = {}, {}
    try:
        env = idn.lateral_envelope(pl)
        if len(env) >= 2 and float(np.median(env["ay_env"])) >= 0.6 * 9.80665:
            veh.pt.unlimited = True
            try:
                model = np.asarray(veh.ay_max(env["v"].to_numpy()), float)
            finally:
                veh.pt.unlimited = False
            w = np.sqrt(env["n"].to_numpy())
            ratio = float(np.sum(w * env["ay_env"].to_numpy() / model) / np.sum(w))
            ov["vehicle:tires.lambda_mu"] = float(cfg.tires.lambda_mu * ratio)
            why["vehicle:tires.lambda_mu"] = f"cornering limit {100 * ratio:.1f} % of the model's ({int(env['n'].sum())} samples)"
        else:
            why["grip"] = "no hard cornering in this run (under 0.6 g): grip left as it is"
    except Exception as e:  # noqa: BLE001
        why["grip"] = f"grip fit failed ({type(e).__name__}: {e})"
    try:
        mask = idn.coastdown_mask(pl)
        if int(mask.sum()) >= 150:
            c = cfg.copy()
            if c.aero.rho is None:
                c.aero.rho = float(c.aero.density())
            fit = idn.fit_coastdown(pl, c, mask)
            if fit.get("CdA") is not None and np.isfinite(fit["CdA"]) and fit["CdA"] > 0:
                ov["vehicle:aero.calib_CdA"] = float(fit["CdA"])
                why["vehicle:aero.calib_CdA"] = f"coast-down fit from {fit.get('n')} samples"
            if fit.get("Crr") is not None and np.isfinite(fit["Crr"]) and fit["Crr"] > 0:
                ov["vehicle:tires.rolling_resistance"] = float(fit["Crr"])
                why["vehicle:tires.rolling_resistance"] = "coast-down fit"
        else:
            why["drag"] = "not enough coasting in this run for a drag fit"
    except Exception as e:  # noqa: BLE001
        why["drag"] = f"drag fit failed ({type(e).__name__}: {e})"
    return ov, why


def _course_runner(car, objs, pl):
    """run(cfg, events) on the course the log was driven on (a flying lap if the log's best lap starts rolling)."""
    from fsae_vd import track as trk
    tr = trk.from_processed_log(pl)
    d = pl.df
    laps = pl.laps or [(float(d["t"].iloc[0]), float(d["t"].iloc[-1]))]
    best = min(range(len(laps)), key=lambda i: laps[i][1] - laps[i][0])
    a, b = laps[best]
    v0 = float(d[(d["t"] >= a) & (d["t"] < b)]["v"].iloc[0])
    flying = v0 > 3.0

    class Res:
        def __init__(self, t, veh, r):
            self.times, self.points, self.laps, self.vehicle, self.lap = {LOG_COURSE: t}, {}, {}, veh, r

    def run(cfg, events=None):
        if car == "ic":
            import fsae_pt as pt
            veh = pt.PTVehicle(cfg, objs["pt"])
            r = pt.solve_pt(tr, veh, veh.traction_ggv(), pt.PTTables(veh), v0=None if flying else 0.0, flying=flying)
        else:
            import fsae_ev as ev
            veh = ev.EVVehicle(cfg, objs["ev"], objs["pack"])
            r = ev.solve_ev(tr, veh, veh.traction_ggv(), veh.tables0, v0=None if flying else 0.0, flying=flying)
        return Res(float(r.time), veh, r)
    return run, tr, {"lap": best + 1, "time_s": b - a, "flying": flying, "length_m": float(tr.length)}


def log_optimize(car, text, keys, overrides=None, calibrate=True, objective="course", events=("acceleration", "skidpad", "autocross"),
                 span=0.15, maxiter=4, popsize=4, robust=False):
    """Optimize the real car: calibrate the model to a logged run (grip, drag, rolling resistance), then search the
    chosen inputs (differential evolution, fsae_vd.optimize) for the fastest lap on the course the log was driven on
    (objective "course") or for the most points at the competition (objective "events").
    Returns the calibration, the course, and the optimizer's table, recommendation and history."""
    from fsae_vd import optimize
    car = car.lower()
    _progress("Reading the logged run…")
    log, pl = _read_log(text)
    if "v" not in pl.df:
        raise ValueError("no speed channel could be built from this log (it needs GPS speed or wheel speeds)")
    ov = dict(overrides or {})
    cal_ov, why = (_log_calibration(car, pl, ov) if calibrate else ({}, {}))
    ov_cal = dict(ov, **cal_ov)
    objs, veh, runner = _car_and_runner(car, ov_cal)
    cfg = objs["vehicle"]
    P = _params(cfg, keys, float(span))
    out = {"calibration": {"overrides": {k: _num(v, 6) for k, v in cal_ov.items()}, "why": why}, "objective": objective}
    if objective == "course":
        _progress("Rebuilding the course from the log…")
        run, tr, course = _course_runner(car, objs, pl)
        out["course"] = {k: (_num(v, 6) if isinstance(v, float) else v) for k, v in course.items()}
        optimize.EVENT_MAX[LOG_COURSE] = 100.0
        try:
            with _full_car_events(run, "Optimizing on the logged course") as fc:
                opt = optimize.optimize(cfg, P, events=(LOG_COURSE,), maxiter=int(maxiter), popsize=int(popsize))
                rob = optimize.robustness(cfg, opt["best_cfg"], events=(LOG_COURSE,)) if robust else None
                table, ev, verdict = optimize.recommend(opt, P, rob)
            t0 = run(cfg).times[LOG_COURSE]
            t1 = run(opt["best_cfg"]).times[LOG_COURSE]
        finally:
            optimize.EVENT_MAX.pop(LOG_COURSE, None)
        out["course"].update({"model_time_s": _num(t0, 6), "best_time_s": _num(t1, 6), "gain_s": _num(t0 - t1, 4),
                              "measured_time_s": _num(course["time_s"], 6)})
    else:
        with _full_car_events(runner, "Optimizing the calibrated car") as fc:
            opt = optimize.optimize(cfg, P, events=tuple(events), maxiter=int(maxiter), popsize=int(popsize))
            rob = optimize.robustness(cfg, opt["best_cfg"], events=tuple(events)) if robust else None
            table, ev, verdict = optimize.recommend(opt, P, rob)
    hist = [h[1] - h[2] for h in opt["history"]]
    out.update({"parameters": _table(table, index=False), "events": _table(ev.rename_axis("event")), "verdict": [str(v) for v in verdict],
                "robustness": _table(rob, index=False) if rob is not None else None,
                "best": {f"vehicle:{p.path}": _num(float(x), 6) for p, x in zip(P, opt["x"])},
                "score": {"base": _num(opt["base"]["score"]), "best": _num(opt["best"]["score"]), "kind": opt["base"]["score_kind"]},
                "history": _j(np.array(list(np.maximum.accumulate(hist)) if hist else []), 5), "simulations": fc.n})
    return out


def log_sensitivity(car, text, keys, overrides=None, calibrate=True):
    """What a +/-5 % step in each input does to the lap on the logged course, for the car calibrated to the log."""
    from fsae_vd import optimize
    car = car.lower()
    log, pl = _read_log(text)
    ov = dict(overrides or {})
    cal_ov, why = (_log_calibration(car, pl, ov) if calibrate else ({}, {}))
    objs, veh, _ = _car_and_runner(car, dict(ov, **cal_ov))
    cfg = objs["vehicle"]
    run, tr, course = _course_runner(car, objs, pl)
    optimize.EVENT_MAX[LOG_COURSE] = 100.0
    try:
        with _full_car_events(run, "Sensitivity on the logged course") as fc:
            base, tab = optimize.sensitivity(cfg, _params(cfg, keys), events=(LOG_COURSE,))
    finally:
        optimize.EVENT_MAX.pop(LOG_COURSE, None)
    return {"calibration": {"overrides": {k: _num(v, 6) for k, v in cal_ov.items()}, "why": why},
            "course": {k: (_num(v, 6) if isinstance(v, float) else v) for k, v in course.items()},
            "base": {"score": _num(base["score"]), "score_kind": base["score_kind"], "times": _j(base["times"])},
            "table": _table(tab, index=False), "simulations": fc.n}


# --------------------------------------------------------------------------- optimization (fsae_vd.optimize / adjust)
PROGRESS = None          # a host other than the browser sets this to a function(text) (the local engine does)


def _progress(text):
    """Tell the page what a long job is doing: through the browser's worker, or the host's PROGRESS function."""
    if PROGRESS is not None:
        try:
            PROGRESS(str(text))
        except Exception:  # noqa: BLE001
            pass
        return
    try:
        import json as _json
        import js
        js.postMessage(js.JSON.parse(_json.dumps({"status": text})))
    except Exception:  # noqa: BLE001
        pass


class _full_car_events:
    """Make fsae_vd.optimize / adjust score cars with the full powertrain model (fsae_pt or fsae_ev) instead of the
    vehicle-dynamics-only runner they import, so their sensitivity, optimizer and trackside tools work on this car."""

    def __init__(self, runner, label=None):
        self.runner, self.label, self.n = runner, label, 0

    def __enter__(self):
        from fsae_vd import adjust, optimize
        self.mods, self.old = (optimize, adjust), (optimize.lapsim, adjust.lapsim)     # both call lapsim.run_events

        def run_events(cfg, tracks=None, ggv=None, events=EVENTS, **kw):
            self.n += 1
            if self.label and self.n % 4 == 0:
                _progress(f"{self.label}: {self.n} simulations so far…")
            return self.runner(cfg, events)

        class _Lapsim:                       # the lap module as those two see it: this runner, everything else as it is
            def __init__(self, real):
                self._real = real

            def __getattr__(self, name):
                return getattr(self._real, name)
        _Lapsim.run_events = staticmethod(run_events)
        for m, old in zip(self.mods, self.old):
            m.lapsim = _Lapsim(old)
        return self

    def __exit__(self, *a):
        for m, old in zip(self.mods, self.old):
            m.lapsim = old


def _params(cfg, keys, span=0.2):
    from fsae_vd.optimize import Param
    out = []
    for k in keys:
        path = k.split(":", 1)[1] if ":" in k else k
        v = cfg.get(path)
        if not isinstance(v, (int, float)) or isinstance(v, bool):
            raise ValueError(f"{path} is not a number in the car config, so it cannot be varied")
        lo, hi = sorted((v * (1 - span), v * (1 + span))) if v else (-span, span)
        out.append(Param(path, bounds=(lo, hi), label=path))
    return out


def sensitivity(car, keys, overrides=None, events=("acceleration", "skidpad", "autocross")):
    """fsae_vd.optimize.sensitivity on the full car: what a +/-5 % step in each input does to every event and to the
    score. Vehicle inputs only ('vehicle:<path>')."""
    from fsae_vd import optimize
    objs, veh, runner = _car_and_runner(car, overrides)
    cfg = objs["vehicle"]
    P = _params(cfg, keys)
    with _full_car_events(runner, "Sensitivity") as fc:
        base, tab = optimize.sensitivity(cfg, P, events=tuple(events))
    return {"base": {"score": _num(base["score"]), "score_kind": base["score_kind"], "times": _j(base["times"])},
            "table": _table(tab, index=False), "simulations": fc.n, "events": list(events)}


def optimize(car, keys, overrides=None, events=("acceleration", "skidpad", "autocross"), span=0.15, maxiter=4, popsize=4, robust=True):
    """fsae_vd.optimize.optimize (differential evolution) + robustness + recommend on the full car."""
    from fsae_vd import optimize
    objs, veh, runner = _car_and_runner(car, overrides)
    cfg = objs["vehicle"]
    P = _params(cfg, keys, float(span))
    with _full_car_events(runner, "Optimizing") as fc:
        opt = optimize.optimize(cfg, P, events=tuple(events), maxiter=int(maxiter), popsize=int(popsize))
        rob = optimize.robustness(cfg, opt["best_cfg"], events=tuple(events)) if robust else None
        table, ev, verdict = optimize.recommend(opt, P, rob)
    hist = [h[1] - h[2] for h in opt["history"]]
    best_so_far = list(np.maximum.accumulate(hist)) if hist else []
    return {"parameters": _table(table, index=False), "events": _table(ev.rename_axis("event")), "verdict": [str(v) for v in verdict],
            "robustness": _table(rob, index=False) if rob is not None else None,
            "best": {f"vehicle:{p.path}": _num(float(x), 6) for p, x in zip(P, opt["x"])},
            "score": {"base": _num(opt["base"]["score"]), "best": _num(opt["best"]["score"]), "kind": opt["base"]["score_kind"]},
            "history": _j(np.array(best_so_far), 5), "simulations": fc.n, "reverted": list(opt.get("reverted_no_effect", []))}


def trackside(car, overrides=None, events=("acceleration", "skidpad", "autocross")):
    """fsae_vd.adjust.optimize_all_events on the full car: the best reachable setting of the adjustments the car
    has (springs, anti-roll bar blades, camber shims ...) for each event."""
    from fsae_vd import adjust
    objs, veh, runner = _car_and_runner(car, overrides)
    cfg = objs["vehicle"]
    with _full_car_events(runner, "Trackside adjustment") as fc:
        r = adjust.optimize_all_events(cfg, events=tuple(events), max_exhaustive=80, restarts=1)
    return {"summary": _table(r["summary"]), "settings": _table(r["settings_by_event"]) if len(r["settings_by_event"]) else None,
            "not_optimized": _table(r["not_optimized"], index=False), "features": [f.name for f in r["features"]], "simulations": fc.n}


# --------------------------------------------------------------------------- multibody: transient check
TRANSIENT_EVENTS = ("acceleration", "skidpad", "autocross")
TRANSIENT_CH = ("t", "s", "x", "y", "v", "ax", "ay", "roll_deg", "pitch_deg", "heave_mm", "beta_deg", "yaw_rate", "delta_deg",
                "steer_wheel_deg", "Fz_fl", "Fz_fr", "Fz_rl", "Fz_rr", "util_max", "e_lat", "aero_F", "aero_balance", "drag",
                "zf_mm", "zr_mm", "fw_clear_mm", "grip_scale", "Fx_rl", "Fx_rr", "diff_dT", "diff_lock", "diff_Mz",
                "aero_balance_shift", "aero_cop_y_mm")


def transient(car, overrides=None, events=TRANSIENT_EVENTS, driver_level=0.98):
    """fsae_vd.multibody.Chassis: the car driven in the time domain (pitch, roll, heave, yaw, tire lag; explicit RK4 at
    2 ms) along each event's quasi-steady speed profile. Plain numpy, so it runs in the browser; the minimum-lap-time
    multibody solve (CasADi + IPOPT) does not, and comes pre-computed from web/export_mb.py."""
    from fsae_vd.multibody import Chassis
    t_start = time.time()
    car = car.lower()
    events = tuple(e for e in (events or TRANSIENT_EVENTS) if e in EVENTS)
    objs = _load(car, overrides)
    cfg = objs["vehicle"]
    if car == "ic":
        import fsae_pt as pt
        res = pt.run_events_pt(cfg, objs["pt"], events=events)
    else:
        import fsae_ev as ev
        res = ev.run_events_ev(cfg, objs["ev"], objs["pack"], events=events)
    out = {"car": car, "driver_level": _num(driver_level), "events": {}, "notes": []}
    for e in events:
        lr = res.laps.get(e)
        if lr is None or not hasattr(lr, "state") or getattr(lr, "track", None) is None:
            out["events"][e] = {"error": f"no quasi-steady {e} lap with a state to follow"}
            continue
        try:
            ch = Chassis(res.vehicle, dt=0.002, driver_level=float(driver_level))
            r = ch.run(lr.track, lr, v0=1.0 if e in ("acceleration", "autocross") else None, name=e)
        except Exception as err:  # noqa: BLE001
            out["events"][e] = {"error": f"{type(err).__name__}: {err}"}
            continue
        df, idx = r.df, _pick(len(r.df), 700)
        d = {"summary": _j({k: v for k, v in r.summary.items() if not isinstance(v, tuple)}),
             "channels": {c: _j(df[c].to_numpy(float)[idx] * (180 / math.pi if c == "yaw_rate" else 1), 4) for c in TRANSIENT_CH if c in df},
             "notes": [str(n) for n in r.notes if "ESTIMATED" not in n]}
        if r.qss is not None:
            q = r.qss
            d["qss"] = {c: _j(q[c].to_numpy(float)[idx] * (180 / math.pi if c == "yaw_rate" else 1), 4)
                        for c in ("v", "roll_deg", "pitch_deg", "beta_deg", "aero_F", "ax", "ay", "yaw_rate") if c in q}
        tr = lr.track
        if tr.x is not None:
            j = _pick(len(tr.x), 500)
            d["center"] = {"x": _j(np.asarray(tr.x)[j], 5), "y": _j(np.asarray(tr.y)[j], 5)}
        out["events"][e] = d
        out["notes"] += [str(n) for n in r.notes if "ESTIMATED" in n and str(n) not in out["notes"]]
    out["solve_s"] = _num(time.time() - t_start, 3)
    return out


# --------------------------------------------------------------------------- topology optimization
TOPOLOGY_EVENTS = ("acceleration", "skidpad", "autocross")


def topology(car, overrides=None, part="rocker", axle="front", volfrac=0.3, thickness_mm=6.35, material="al7075-t6",
             resolution=60, baseline_mass=None, bump_factor=2.5, margin=1.0, lap_effect=True):
    """fsae_vd.topology: the lightest stiff 2-D shape of a rocker or an upright for the loads the lap puts on its
    corner (SIMP, plane stress), and what the new part's mass does to the lap. Plain numpy / scipy: runs in the browser."""
    from fsae_vd import topology as T
    t_start = time.time()
    car = car.lower()
    objs = _load(car, overrides)
    _progress("Topology: running the events for the corner loads…")
    res = _run_events(car, objs, TOPOLOGY_EVENTS)
    loads = T.corner_loads(res, axle)
    cases = T.load_cases(loads, bump_factor=float(bump_factor), margin=float(margin))
    p = T.make_part(objs["vehicle"], cases, part, axle)

    def prog(it, c, change):
        if it % 5 == 0:
            _progress(f"Topology: iteration {it}, density change {change:.3f}…")
    d = T.optimize(p, volfrac=float(volfrac), thickness=float(thickness_mm) / 1e3, material=material,
                   resolution=int(resolution), progress=prog)
    k = int(np.argmax([s["p99"] for s in d.stress]))
    vm = d.stress[k]["field"].reshape(d.x.shape) / 1e6
    out = {"car": car, "part": part, "axle": axle, "name": p.name, "axes": list(p.axes),
           "summary": _j(d.summary()), "notes": list(p.notes),
           "x_mm": _j(d.xc * 1e3, 5), "y_mm": _j(d.yc * 1e3, 5), "h_mm": _num(d.h * 1e3),
           "density": [[_num(v, 3) for v in row] for row in d.x],
           "stress_case": p.cases[k]["name"],
           "stress_MPa": [[(_num(v, 3) if d.x[j, i] > 0.5 else None) for i, v in enumerate(row)] for j, row in enumerate(vm)],
           "pickups": [{"name": q.name, "x_mm": _num(q.xy[0] * 1e3), "y_mm": _num(q.xy[1] * 1e3), "hole_mm": _num(q.hole * 1e3),
                        "boss_mm": _num(q.boss * 1e3), "fixed": bool(q.fixed)} for q in p.pickups],
           "cases": [{**{kk: _j(v) for kk, v in c.items()},
                      "part_forces": {n: _j(np.asarray(f)) for n, f in pc["forces"].items()},
                      "part_moments": {n: _num(m) for n, m in pc.get("moments", {}).items()},
                      "info": _j(pc.get("info", {})), "compliance_J": _num(d.compliance[i]),
                      "max_von_mises_MPa": _num(d.stress[i]["p99"] / 1e6)}
                     for i, (c, pc) in enumerate(zip(cases, p.cases))],
           "history": _table(pd.DataFrame(d.history), index=False), "lap": None}
    if lap_effect:
        _progress("Topology: re-running the events with the new part…")
        bm = float(baseline_mass) if baseline_mass not in (None, "", 0) else None
        old = bm if bm is not None else d.mass + 1.0 / p.count
        objs2 = dict(objs)
        objs2["vehicle"] = T.swap_part(objs["vehicle"], p, d.mass, old)
        r2 = _run_events(car, objs2, TOPOLOGY_EVENTS)
        out["lap"] = {"baseline_mass_kg": bm, "new_mass_kg": _num(d.mass), "count": p.count, "per_kg": bm is None,
                      "mass_change_kg": _num((d.mass - old) * p.count),
                      "events": {e: {"baseline_s": _num(res.times.get(e), 6), "time_s": _num(r2.times.get(e), 6),
                                     "delta_ms": _num(1e3 * (r2.times[e] - res.times[e]), 4) if e in r2.times and e in res.times else None,
                                     "baseline_points": _num(res.points.get(e)), "points": _num(r2.points.get(e))}
                                 for e in TOPOLOGY_EVENTS}}
    out["solve_s"] = _num(time.time() - t_start, 3)
    return out


def topology_loads(car, overrides=None, axles=("front", "rear"), bump_factor=2.5, margin=1.0):
    """fsae_vd.topology.parts3d for both axles: every part's pickups (3-D, car axes, mm), local frame and per load case
    the 3-D forces [N] and moments [N m] on its pickups, from the lap with the inputs as they stand. The website's
    3-D topology optimizer (a voxel design space from a CAD body or a box around the pickups) designs against these."""
    from fsae_vd import topology as T
    car = car.lower()
    objs = _load(car, overrides)
    _progress("Topology: running the events for the corner loads…")
    res = _run_events(car, objs, TOPOLOGY_EVENTS)
    cfg = objs["vehicle"]
    mm = lambda v: [_num(float(x) * 1e3, 6) for x in v]
    vec = lambda v: [_num(float(x), 6) for x in v]
    out = {"car": car, "events": list(TOPOLOGY_EVENTS), "bump_factor": _num(bump_factor), "margin": _num(margin),
           "materials": {k: {"name": m["name"], "E_GPa": _num(m["E"] / 1e9), "nu": m["nu"], "rho": m["rho"], "yield_MPa": _num(m["yield"] / 1e6)}
                         for k, m in T.MATERIALS.items()}, "axles": {}}
    for axle in axles:
        try:
            cases = T.load_cases(T.corner_loads(res, axle), bump_factor=float(bump_factor), margin=float(margin))
            parts = T.parts3d(cfg, cases, axle, res=res, bump_factor=float(bump_factor))
        except Exception as e:  # noqa: BLE001
            out["axles"][axle] = {"error": f"{type(e).__name__}: {e}"}
            continue
        out["axles"][axle] = {
            "cases": [{"name": c["name"], "Fx": _num(c["Fx"]), "Fy": _num(c["Fy"]), "Fz": _num(c["Fz"]), "event": c["event"],
                       "s": _num(c["s"]), "why": c["why"]} for c in cases],
            "parts": {k: {"name": p["name"], "count": p["count"], "sprung": p["sprung"], "notes": list(p["notes"]), "group": p.get("group", "suspension"), "design": p.get("design", {}),
                          "frame": {"origin_mm": mm(p["frame"]["origin"]), "axes": [vec(a) for a in p["frame"]["axes"]]},
                          "pickups": [{"name": q["name"], "p_mm": mm(q["p"]), "hole_mm": _num(q["hole"] * 1e3), "boss_mm": _num(q["boss"] * 1e3), "role": q["role"]}
                                      for q in p["pickups"]],
                          "cases": [{"name": pc["name"], **({"why": pc["why"]} if pc.get("why") else {}), "info": {kk: _num(v) for kk, v in pc.get("info", {}).items()},
                                     "loads": {n: {"F": vec(l["F"]), "M": vec(l["M"])} for n, l in pc["loads"].items()}} for pc in p["cases"]]}
                      for k, p in parts.items()}}
    return out


# --------------------------------------------------------------------------- tires: deformation, slip, temperature
TIRE_LAP_CH = ("Fz", "Fx", "Fy", "util", "kappa", "alpha_deg", "dz_mm", "R_loaded_mm", "patch_len_mm", "contact_kPa",
               "carcass_x_mm", "carcass_y_mm", "tread_mm", "slide_pct", "T_surf", "T_carc", "p_kPa", "grip_T")
TIRE_BRAKE_CH = ("Fz", "Fx", "kappa", "T_brake", "wheel_v", "dz_mm", "patch_len_mm", "carcass_x_mm", "tread_mm", "slide_pct",
                 "T_surf", "grip_T")
WHEELS4 = ("fo", "fi", "ro", "ri")


def tire_dynamics(car, overrides=None, event="autocross", brake_kph=100.0, ideal_abs=False):
    """fsae_vd.tire_dynamic: what the tires do while they make the lap's forces (deflection, patch, carcass and
    tread deformation, sliding, surface / carcass temperature, hot pressure) along one event, and a straight-line
    stop from ``brake_kph`` with wheel spin and lock-up. Parameters come from cfg.tire_dynamics (many ASSUMED)."""
    from fsae_vd import tire_dynamic as TD
    t_start = time.time()
    car = car.lower()
    objs = _load(car, overrides)
    res = _run_events(car, objs, (event,))
    veh = res.vehicle
    df = TD.lap_tire_channels(veh, res.laps[event])
    idx = _pick(len(df), 400)
    lap = {"s": _j(df["s"].to_numpy()[idx]), "t": _j(df["t"].to_numpy()[idx]), "v": _j(df["v"].to_numpy()[idx])}
    for c in TIRE_LAP_CH:
        lap[c] = {k: _j(df[f"{c}_{k}"].to_numpy()[idx]) for k in WHEELS4 if f"{c}_{k}" in df}
    peaks = {c: {k: _num(float(np.nanmax(np.abs(df[f"{c}_{k}"])))) for k in WHEELS4 if f"{c}_{k}" in df}
             for c in TIRE_LAP_CH}
    _progress("Tires: braking from %.0f km/h…" % brake_kph)
    br = TD.simulate_braking(veh, brake_kph / 3.6, ideal_abs=bool(ideal_abs), dt=1e-3, record_every=4)
    b = br.df
    bi = _pick(len(b), 500)
    stop = {"t": _j(b["t"].to_numpy()[bi]), "v": _j(b["v"].to_numpy()[bi] * 3.6), "ax_g": _j(b["ax_g"].to_numpy()[bi]),
            "p_f_bar": _j(b["p_f_bar"].to_numpy()[bi])}
    for c in TIRE_BRAKE_CH:
        stop[c] = {k: _j(b[f"{c}_{k}"].to_numpy()[bi] * (3.6 if c == "wheel_v" else 1)) for k in WHEELS4 if f"{c}_{k}" in b}
    td = getattr(veh.cfg, "tire_dynamics", None)
    params = {}
    if td is not None:
        for f in dc.fields(td) if dc.is_dataclass(td) else []:
            v = getattr(td, f.name)
            if isinstance(v, (int, float, str, bool)):
                params[f.name] = _j(v)
    return {"car": car, "event": event, "time_s": _num(res.times.get(event), 6), "lap": lap, "peaks": peaks,
            "notes": [str(n) for n in df.attrs.get("notes", [])] + [str(n) for n in br.notes],
            "braking": {"trace": stop, "summary": _j(br.summary)}, "params": params,
            "solve_s": _num(time.time() - t_start, 3)}


# --------------------------------------------------------------------------- suspension: link loads and tube checks
def suspension_loads(car, overrides=None, events=("acceleration", "skidpad", "autocross"), load_factor=1.5):
    """fsae_susp: forces in the six links of each corner (statics: four A-arm legs, tie rod, pull/push rod) along the
    simulated events, and each tube's yield and Euler-buckling safety factor under the peak x ``load_factor``.
    Quasi-static lap loads only (no curbs or bumps); A-arm / tie-rod tube sizes are ASSUMED until measured."""
    import fsae_susp as FS
    from fsae_susp import loads as SL
    t_start = time.time()
    car = car.lower()
    objs = _load(car, overrides)
    res = _run_events(car, objs, tuple(events))
    veh = res.vehicle
    design = FS.SuspensionDesign.from_config(objs["vehicle"])
    infl = {x: SL.Influence(design.axle(x).corner()) for x in ("front", "rear")}
    peaks = SL.peak_link_loads(veh, res.laps, infl, tuple(events))
    chk = SL.member_check(design, peaks, load_factor=float(load_factor))
    trace = {}
    if "autocross" in res.laps:
        ll = SL.lap_link_loads(veh, res.laps["autocross"], infl)
        s = np.asarray(res.laps["autocross"].s, float)
        idx = _pick(len(s), 600)
        trace = {"s": _j(s[idx]), "links": SL.LINK_NAMES + ["damper"],
                 "wheels": {k: [_j(T[idx, j]) for j in range(T.shape[1])] for k, T in ll.items()}}
    return {"car": car, "load_factor": float(load_factor), "events": list(events),
            "peaks": _table(peaks.reset_index(), index=False), "check": _table(chk.reset_index(), index=False),
            "autocross": trace, "solve_s": _num(time.time() - t_start, 3)}


# --------------------------------------------------------------------------- which inputs move lap time
def lap_effect():
    """fsae_compare/lap_effect.csv: every input of the subsystem-compare catalog, whether changing it moves the
    lap (checked by web/export_input_effects.py / the compare notebooks) and the largest change it caused."""
    f = IC / "fsae_compare" / "lap_effect.csv"
    df = pd.read_csv(f)
    df["site_key"] = df["key"].str.replace(r"^vd\.", "vehicle:", regex=True).str.replace(r"^pt\.", "pt:", regex=True)
    return {"rows": _table(df, index=False)}


# --------------------------------------------------------------------------- EV endurance strategy
def endurance_strategy(overrides=None, limits_kW=(80, 75, 70, 65, 60, 55, 50, 45, 40, 35, 30, 25, 20)):
    """fsae_ev.energy_sweep with the efficiency score added: endurance at each accumulator power limit, and the limit
    that scores the most endurance + efficiency points while finishing above the SOC reserve. That limit goes in
    ev:strategy.endurance_power_limit [W]."""
    import fsae_ev as ev
    from fsae_ev.lapsim_ev import efficiency
    t_start = time.time()
    objs = _load("ev", overrides)
    cfg, evc, bcfg = objs["vehicle"], objs["ev"], objs["pack"]
    veh = ev.EVVehicle(cfg, evc, bcfg)
    tggv = veh.traction_ggv()
    tracks = ev.make_tracks(cfg, cfg.sim.ds)
    if "endurance" not in tracks:
        raise ValueError("no endurance track (events.endurance_track)")
    _progress("Endurance strategy: driving the endurance at %d power limits…" % len(limits_kW))
    df = ev.energy_sweep(veh, tggv, tracks["endurance"], tuple(limits_kW), cfg.events.endurance_distance, cfg.events.tmin_endurance)
    n = max(1, int(round(cfg.events.endurance_distance / tracks["endurance"].length)))
    eff = []
    for p, r in df.iterrows():
        if not r["finishes"]:
            eff.append(np.nan)
            continue
        t_min_lap = evc.scoring.t_min_lap or (cfg.events.tmin_endurance / n if cfg.events.tmin_endurance else None)
        _, pts = efficiency(evc, 3.6e6 * r["energy_kWh"] / n, r["time_s"] / n, t_min_lap)
        eff.append(np.nan if pts is None else pts)
    df["efficiency_points"] = eff
    df["endurance_plus_efficiency"] = df["points"].fillna(0) + df["efficiency_points"].fillna(0)
    ok = df[df["above_reserve"]]
    best = None
    if len(ok):
        k = ok["endurance_plus_efficiency"].idxmax()
        best = {"power_limit_kW": _num(k), "time_s": _num(ok.loc[k, "time_s"], 6), "points": _num(ok.loc[k, "points"]),
                "efficiency_points": _num(ok.loc[k, "efficiency_points"]), "energy_kWh": _num(ok.loc[k, "energy_kWh"]),
                "key": "ev:strategy.endurance_power_limit", "value_W": float(k) * 1e3}
    return {"laps": n, "table": _table(df), "best": best, "current_W": _num(veh.ep.power_limit(endurance=True)),
            "solve_s": _num(time.time() - t_start, 3)}


# --------------------------------------------------------------------------- whole-car optimization (design space)
PSI, INCH_M, LBF_IN = 6894.757, 0.0254, 175.1268
# What the team can actually choose, by subsystem. Measured properties (tire grip, engine VE, drag coefficients, mass)
# are left out: an optimizer only learns "more is better" from them. Bounds are absolute (SI) or a share of the
# current value ("rel"); "options" are the settings the car has; "int" rounds to whole teeth.
DESIGN_SPACE = [
    # set-up: what changes at the track
    ("Set-up", "vehicle:front.spring_rate", "Front spring rate", {"options_from": "adjustability.spring_rates"}),
    ("Set-up", "vehicle:rear.spring_rate", "Rear spring rate", {"options_from": "adjustability.spring_rates"}),
    ("Set-up", "vehicle:adjust.camber_shim_front", "Front camber shims (stack change)", {"options_fn": "shim_changes"}),
    ("Set-up", "vehicle:adjust.camber_shim_rear", "Rear camber shims (stack change)", {"options_fn": "shim_changes"}),
    ("Set-up", "vehicle:front.arb_blade_length", "Front anti-roll bar blade", {"rel": 0.3}),
    ("Set-up", "vehicle:rear.arb_blade_length", "Rear anti-roll bar blade", {"rel": 0.3}),
    # static camber is set at the track by the shim stack above (static_camber_deg is the camber with the fitted pack)
    ("Set-up", "vehicle:tires.pressure_front", "Front tire pressure", {"lo": 8 * PSI, "hi": 14 * PSI}),
    ("Set-up", "vehicle:tires.pressure_rear", "Rear tire pressure", {"lo": 8 * PSI, "hi": 14 * PSI}),
    ("Set-up", "vehicle:brakes.front_bias", "Brake bias (front share)", {"lo": 0.50, "hi": 0.75}),
    ("Set-up", "vehicle:steering.ackermann_fraction", "Ackermann", {"lo": 0.0, "hi": 1.0}),
    # layout: the next car's package
    ("Layout", "vehicle:geometry.wheelbase", "Wheelbase", {"lo": 1.525, "hi": 1.70}),          # FSAE minimum 1525 mm
    ("Layout", "vehicle:geometry.track_front", "Front track", {"rel": 0.08}),
    ("Layout", "vehicle:geometry.track_rear", "Rear track", {"rel": 0.08}),
    ("Layout", "vehicle:mass.front_weight_fraction", "Front weight share", {"lo": 0.42, "hi": 0.58}),
    # anti-roll bar cross sections: J ~ OD^4 sets the stiffness, area ~ OD x wall the mass (a bar that would yield at
    # the design roll angle is penalized in _objective)
    ("Layout", "vehicle:front.arb_od", "Front ARB tube OD", {"lo": 0.375 * INCH_M, "hi": 1.0 * INCH_M}),
    ("Layout", "vehicle:front.arb_wall", "Front ARB tube wall", {"lo": 0.028 * INCH_M, "hi": 0.120 * INCH_M}),
    ("Layout", "vehicle:rear.arb_od", "Rear ARB tube OD", {"lo": 0.375 * INCH_M, "hi": 1.0 * INCH_M}),
    ("Layout", "vehicle:rear.arb_wall", "Rear ARB tube wall", {"lo": 0.028 * INCH_M, "hi": 0.120 * INCH_M}),
    # aero package placement
    ("Aero", "vehicle:aero.components.front_wing.x_from_front_axle", "Front wing fore-aft", {"rel": 0.25}),
    ("Aero", "vehicle:aero.components.front_wing.ground_clearance", "Front wing ground clearance", {"rel": 0.25}),
    ("Aero", "vehicle:aero.components.rear_wing.x_from_front_axle", "Rear wing fore-aft", {"rel": 0.15}),
    ("Aero", "vehicle:aero.components.rear_wing.z", "Rear wing height", {"rel": 0.25}),
    # IC powertrain
    ("Powertrain", "pt:final_drive.front_sprocket", "Front sprocket", {"lo": 10, "hi": 14, "int": True}),
    ("Powertrain", "pt:final_drive.rear_sprocket", "Rear sprocket", {"lo": 28, "hi": 44, "int": True}),
    ("Powertrain", "pt:engine.launch_rpm", "Launch rpm", {"lo": 8000, "hi": 13000}),
    ("Powertrain", "pt:engine.intake_runner_length", "Intake runner length", {"rel": 0.3}),
    ("Powertrain", "pt:engine.exhaust_primary_length", "Exhaust primary length", {"rel": 0.3}),
    ("Powertrain", "pt:differential.preload", "Differential preload", {"options_from": "pt:differential.preload_options"}),
    ("Powertrain", "pt:differential.drive_ramp_deg", "Differential drive ramp", {"lo": 30, "hi": 85}),
    ("Powertrain", "pt:differential.coast_ramp_deg", "Differential coast ramp", {"lo": 30, "hi": 85}),
    # EV powertrain
    ("Powertrain", "ev:drivetrain.front_sprocket", "Front sprocket", {"lo": 10, "hi": 14, "int": True}),
    ("Powertrain", "ev:drivetrain.rear_sprocket", "Rear sprocket", {"lo": 30, "hi": 50, "int": True}),
    ("Powertrain", "ev:strategy.endurance_power_limit", "Endurance power limit", {"lo": 20e3, "hi": 80e3}),
    ("Powertrain", "ev:regen.max_torque", "Regen torque", {"rel": 0.5}),
    ("Powertrain", "ev:regen.max_power", "Regen power", {"lo": 5e3, "hi": 60e3}),
    ("Powertrain", "ev:regen.rear_brake_share", "Regen share of rear braking", {"lo": 0.0, "hi": 1.0}),
    ("Powertrain", "ev:differential.preload", "Differential preload", {"lo": 5, "hi": 60}),
    ("Powertrain", "ev:differential.drive_ramp_deg", "Differential drive ramp", {"lo": 30, "hi": 85}),
]


def _get(objs, key):
    obj, path = key.split(":", 1)
    o = objs["ev" if obj == "ev" else obj]
    for part in path.split("."):
        o = o.get(part) if isinstance(o, dict) else getattr(o, part)
    return o


def design_space(car, overrides=None):
    """The design choices of this car (DESIGN_SPACE entries that exist and have a number), with current value and
    bounds: [{group, key, label, value, lo, hi, int, options}]."""
    car = car.lower()
    objs = _load(car, overrides)
    out = []
    for group, key, label, b in DESIGN_SPACE:
        if key.split(":")[0] not in objs:
            continue
        try:
            v = _get(objs, key)
        except (AttributeError, KeyError, TypeError):
            continue
        if not isinstance(v, (int, float)) or isinstance(v, bool):
            continue
        item = {"group": group, "key": key, "label": label, "value": _num(float(v), 6), "int": bool(b.get("int")), "options": None}
        if b.get("options_fn") == "shim_changes":
            from fsae_vd.adjust import shim_changes
            opts = shim_changes(objs["vehicle"].adjustability)
            if len(opts) < 2:
                continue
            item["options"] = sorted(set(_num(x, 7) for x in opts + [float(v)]))
            item["lo"], item["hi"] = min(item["options"]), max(item["options"])
        if "options_from" in b:
            src = b["options_from"]
            try:
                opts = _get(objs, src) if ":" in src else _get(objs, "vehicle:" + src)
            except (AttributeError, KeyError, TypeError):
                opts = None
            opts = [float(x) for x in (opts or []) if isinstance(x, (int, float))]
            if len(opts) >= 2:
                item["options"] = sorted(set(opts + [float(v)]))
                item["lo"], item["hi"] = min(item["options"]), max(item["options"])
            else:
                b = {"rel": 0.3}
        if item["options"] is None:
            if "rel" in b:
                lo, hi = sorted((v * (1 - b["rel"]), v * (1 + b["rel"]))) if v else (-b["rel"], b["rel"])
            else:
                lo, hi = b["lo"], b["hi"]
            item["lo"], item["hi"] = _num(min(lo, v), 6), _num(max(hi, v), 6)
        out.append(item)
    return {"car": car, "inputs": out}


def _objective(car, base_ov, cand, events, objective):
    """(value to maximize, result summary) for the car with base_ov + cand."""
    ov = dict(base_ov or {})
    ov.update(cand)
    objs = _load(car, ov)
    res = _run_events(car, objs, tuple(events))
    pts = {e: float(res.points[e]) for e in res.points if res.points.get(e) is not None and np.isfinite(res.points[e])}
    times = {e: float(res.times[e]) for e in res.times}
    if objective == "points":
        val = sum(pts.values())
    else:                                      # "time": the sum of the chosen events' times, lower is better
        val = -sum(times.get(e, 1e6) for e in events)
    if any(not np.isfinite(t) for t in times.values()):
        val = -1e9
    arb_sf = None
    veh = getattr(res, "vehicle", None)
    if veh is not None and hasattr(veh, "Af"):            # ARB cross sections: impossible or yielding bars are penalized
        from fsae_vd.optimize import arb_penalty
        val -= arb_penalty(veh, 1.5, 50.0)
        sfs = [A.arb_report().get("sf_min") for A in (veh.Af, veh.Ar) if A.ax.arb_od is not None]
        sfs = [x for x in sfs if x is not None]
        arb_sf = min(sfs) if sfs else None
    sm = [float(np.nanmin(l.state["stability_margin"])) for l in res.laps.values()
          if hasattr(l, "state") and "stability_margin" in l.state]
    sim = objs["vehicle"].sim
    return val, {"times": times, "points": pts, "stability_margin_min": min(sm) if sm else None, "arb_sf_min": arb_sf,
                 "max_stability_loss": getattr(sim, "max_stability_loss", None), "min_stability_margin": getattr(sim, "min_stability_margin", None)}


def _stability_limit(bsum):
    """The least stability margin a candidate may have (fsae_vd.optimize.stability_limit, from the base run's summary)."""
    lims = []
    if bsum.get("max_stability_loss") is not None and bsum.get("stability_margin_min") is not None:
        lims.append(bsum["stability_margin_min"] - bsum["max_stability_loss"])
    if bsum.get("min_stability_margin") is not None:
        lims.append(bsum["min_stability_margin"])
    return max(lims) if lims else None


def _stable(val, summ, lim):
    """The objective with the hard stability limit: below it the candidate is rejected (graded, so the search finds its
    way back)."""
    sm = summ.get("stability_margin_min")
    if lim is None or sm is None or sm >= lim:
        return val
    return val - 1000.0 - 100.0 * (lim - sm) / 0.01


def _snap(item, x):
    if item.get("options"):
        o = np.asarray(item["options"], float)
        return float(o[np.argmin(np.abs(o - x))])
    return float(round(x)) if item.get("int") else float(x)


def optimize_screen(car, items, overrides=None, events=("acceleration", "skidpad", "autocross"), objective="points"):
    """One input at a time at the bottom and top of its range (everything else as the car is): how much each can
    move the objective. items = design_space entries. Returns the base and a row per input."""
    t_start = time.time()
    car = car.lower()
    base, bsum = _objective(car, overrides, {}, events, objective)
    rows = []
    for n, it in enumerate(items):
        _progress(f"Optimization: screening {it['label']} ({n + 1} of {len(items)})…")
        r = {"key": it["key"], "label": it["label"], "group": it.get("group"), "value": it["value"]}
        for side in ("lo", "hi"):
            x = _snap(it, it[side])
            try:
                v, _ = _objective(car, overrides, {it["key"]: x}, events, objective)
            except Exception as e:  # noqa: BLE001
                v = np.nan
                r["error"] = str(e)
            r[side], r["d_" + side] = x, _num(v - base, 5)
        ds = [d for d in (r["d_lo"], r["d_hi"]) if d is not None]
        r["best_gain"] = _num(max(ds), 5) if ds else None
        r["swing"] = _num(max(ds) - min(ds), 5) if ds else None
        rows.append(r)
    return {"base": _num(base, 6), "base_result": _j(bsum), "rows": rows, "objective": objective, "events": list(events),
            "simulations": 1 + 2 * len(items), "solve_s": _num(time.time() - t_start, 3)}


def optimize_search(car, items, overrides=None, events=("acceleration", "skidpad", "autocross"), objective="points",
                    maxiter=4, popsize=3, seed=1):
    """Differential evolution over the chosen inputs inside their ranges (whole teeth and the car's settings kept),
    then the best set re-run. Returns the best values, the before / after and the search history."""
    from scipy.optimize import differential_evolution
    t_start = time.time()
    car = car.lower()
    cache, hist, n = {}, [], [0]
    base, bsum = _objective(car, overrides, {}, events, objective)
    lim = _stability_limit(bsum)                  # hard limit: no less stable than the car as built allows
    rejected = [0]

    def cand(x):
        return {it["key"]: _snap(it, xi) for it, xi in zip(items, x)}

    def f(x):
        c = cand(x)
        k = tuple(sorted(c.items()))
        if k not in cache:
            n[0] += 1
            if n[0] % 3 == 0:
                _progress(f"Optimization: {n[0]} simulations, best so far {max([base] + hist):.2f}…")
            try:
                v, summ = _objective(car, overrides, c, events, objective)
                cache[k] = _stable(v, summ, lim)
                rejected[0] += cache[k] != v
            except Exception:  # noqa: BLE001
                cache[k] = -1e9
            hist.append(cache[k])
        return -cache[k]

    bounds = [(float(it["lo"]), float(it["hi"])) for it in items]
    x0 = [min(max(float(it["value"]), lo), hi) for it, (lo, hi) in zip(items, bounds)]
    r = differential_evolution(f, bounds, maxiter=int(maxiter), popsize=int(popsize), seed=int(seed), x0=x0,
                               polish=False, tol=1e-4, init="sobol" if len(items) > 1 else "latinhypercube")
    best_c = cand(r.x)
    best, best_sum = _objective(car, overrides, best_c, events, objective)
    if _stable(best, best_sum, lim) != best:      # the best found breaks the stability limit: keep the car as it is
        best = base - 1.0
    if best <= base:                               # nothing better found: keep the car as it is
        best_c, best, best_sum = {}, base, bsum
    changes = [{"key": it["key"], "label": it["label"], "group": it.get("group"), "from": it["value"],
                "to": _num(best_c.get(it["key"], it["value"]), 9), "lo": it["lo"], "hi": it["hi"],
                "at_bound": bool(it["key"] in best_c and (abs(best_c[it["key"]] - it["lo"]) < 1e-9 or abs(best_c[it["key"]] - it["hi"]) < 1e-9))}
               for it in items]
    return {"objective": objective, "events": list(events), "base": _num(base, 6), "best": _num(best, 6),
            "base_result": _j(bsum), "best_result": _j(best_sum), "best_overrides": _j(best_c, 9), "changes": changes,
            "history": _j(np.maximum.accumulate(np.array(hist)) if hist else []), "simulations": n[0] + 2,
            "stability": {"base_min": _num(bsum.get("stability_margin_min"), 4), "limit": _num(lim, 4),
                          "best_min": _num(best_sum.get("stability_margin_min"), 4), "rejected": rejected[0]},
            "solve_s": _num(time.time() - t_start, 3)}


def wing_flow(names=("R1", "R2", "R3", "R4"), speed=15.0, rho=1.12, ground=True, nx=120, nz=70, pad=0.6, polys=None):
    """The air around a wing stack for the wing story on the site: the stack solved by the panel method (as
    wing_stack), then the velocity on a grid around it. Speeds are a ratio to the car's speed. Points inside an
    element are flagged. Also each element's outline and pressure, and the stack's load per meter of span."""
    st = wing_stack(list(names), speed=speed, rho=rho, ground=ground, polys=polys)
    P = [np.asarray(q, float) for q in polys] if polys is not None else _stack_polys(list(names))
    P = [p[np.r_[True, np.hypot(*np.diff(p, axis=0).T) > 1e-9]] for p in P]      # no zero-length panels
    allp = np.concatenate(P)
    c = max(float(np.ptp(allp[:, 0])), float(np.ptp(allp[:, 1])))
    x0, x1 = float(allp[:, 0].min()) - pad * c, float(allp[:, 0].max()) + pad * c
    z0 = max(0.0, float(allp[:, 1].min()) - 0.5 * pad * c) if ground else float(allp[:, 1].min()) - 0.5 * pad * c
    z1 = float(allp[:, 1].max()) + 0.5 * pad * c
    gx, gz = np.meshgrid(np.linspace(x0, x1, int(nx)), np.linspace(z0, z1, int(nz)))
    px, pz = gx.ravel(), gz.ravel()
    inside = np.zeros(px.size, bool)
    for p in P:                                                          # even-odd ray casting
        a, b = p, np.roll(p, -1, axis=0)
        cross = ((a[:, 1][None, :] > pz[:, None]) != (b[:, 1][None, :] > pz[:, None])) & \
                (px[:, None] < (b[:, 0] - a[:, 0])[None, :] * (pz[:, None] - a[:, 1][None, :]) / np.where(b[:, 1] == a[:, 1], 1e-12, (b[:, 1] - a[:, 1]))[None, :] + a[:, 0][None, :])
        inside ^= (cross.sum(1) % 2).astype(bool)
    _, (u, w) = _panel_multi(P, 0.0 if ground else None, field=(gx, gz))
    u[inside], w[inside] = 0.0, 0.0
    sp = np.hypot(u, w)
    cp = 1 - sp ** 2
    return {"x0": x0, "x1": x1, "z0": z0, "z1": z1, "nx": int(nx), "nz": int(nz),
            "u": _j(u, 4), "w": _j(w, 4), "cp": _j(np.where(inside, 0.0, cp), 4), "inside": [int(v) for v in inside],
            "elements": [dict({"name": e["name"], "x": e["x"], "z": e["z"], "cl": e["cl"], "downforce_N_per_m": e["downforce_N_per_m"], "min_cp": e["min_cp"],
                               "cp_x": e["cp_x"], "cp": e["cp"], "panels": int(len(p) - 1)}, **_profile_drag(p, speed, rho)) for e, p in zip(st["elements"], P)],
            "downforce_N_per_m": st["downforce_N_per_m"], "drag_N_per_m": st["fx_N_per_m"], "speed": speed, "rho": rho, "ground": bool(ground)}


def _profile_drag(poly, speed, rho, nu=1.5e-5):
    """Skin-friction drag of one section per meter of span, which the inviscid panel method leaves out: turbulent
    flat-plate friction (0.074 Re^-0.2) on the wetted perimeter, times a thickness form factor 1 + 2 t/c + 60 (t/c)^4
    (Hoerner / Raymer). An estimate for comparing designs, not a measurement."""
    p = np.asarray(poly, float)
    te = p[0]
    le = p[np.argmax(np.linalg.norm(p - te, axis=1))]
    c = float(np.linalg.norm(le - te))
    ex = (te - le) / (c or 1.0)
    ez = np.array([-ex[1], ex[0]])
    r = p - le
    xs, zs = r @ ex, r @ ez
    t = 0.0
    for x in np.linspace(0.02, 0.98, 49) * c:                            # thickness: widest cut across the chord line
        k = np.where(np.diff(np.sign(xs - x)) != 0)[0]
        if len(k) >= 2:
            zc = [zs[i] + (zs[i + 1] - zs[i]) * (x - xs[i]) / ((xs[i + 1] - xs[i]) or 1e-12) for i in k]
            t = max(t, max(zc) - min(zc))
    per = float(np.sum(np.hypot(*np.diff(np.vstack([p, p[:1]]), axis=0).T)))
    re = speed * c / nu
    cf = 0.074 * re ** -0.2
    tc = t / (c or 1.0)
    ff = 1 + 2 * tc + 60 * tc ** 4
    return {"chord_mm": _num(1e3 * c), "thickness_pct": _num(100 * tc, 4), "perimeter_mm": _num(1e3 * per), "reynolds": _num(re, 4),
            "profile_drag_N_per_m": _num(0.5 * rho * speed ** 2 * cf * ff * per, 4)}



# --------------------------------------------------------------------------- engine studio: the R6, crank angle by crank angle
# Settings the page can change. Those the powertrain config already has go in as overrides (so the lap sees them when
# the page writes them into the car); spark, burn and compression ratio belong to the crank-angle model (fsae_pt.cycle).
_ENGINE_KEYS = {"restrictor_mm": ("pt:intake.restrictor_diameter", 1e-3), "fuel": ("pt:fuel.type", None),
                "lambda": ("pt:engine.lambda_wot", 1.0), "runner_in": ("pt:engine.intake_runner_length", 0.0254),
                "primary_m": ("pt:engine.exhaust_primary_length", 1.0), "rev_limit": ("pt:engine.rev_limit", 1.0)}
_CYCLE_KEYS = {"spark_btdc": "spark_btdc", "burn_deg": "burn_deg", "cr": "compression_ratio"}


def _engine_ptc(settings=None, overrides=None):
    """The powertrain config with the car's overrides, then the studio's settings, applied."""
    import fsae_pt as pt
    objs = {"pt": pt.load_pt_config(str(IC / "configs" / "ct17_powertrain.yaml"))}
    ov = {k: v for k, v in dict(overrides or {}).items() if k.startswith("pt:")}
    for k, (key, scale) in _ENGINE_KEYS.items():
        v = (settings or {}).get(k)
        if v is not None and v != "":
            ov[key] = v if scale is None else float(v) * scale
    for k, v in ov.items():
        try:
            _set(objs, k, v)
        except (AttributeError, KeyError):
            pass
    return objs["pt"], ov


def _engine_cycle_model(settings=None, overrides=None):
    import fsae_pt as pt
    from fsae_pt.cycle import Cycle, CycleSettings
    ptc, ov = _engine_ptc(settings, overrides)
    cs = CycleSettings()
    for k, attr in _CYCLE_KEYS.items():
        v = (settings or {}).get(k)
        if v is not None and v != "":
            setattr(cs, attr, float(v))
    return Cycle(pt.Engine(ptc), cs), ptc, ov


def engine_cycle(settings=None, rpm=9000, throttle=1.0, overrides=None):
    """The engine studio: one cycle of all four cylinders at (rpm, throttle), the full-throttle curves with the settings
    and for the car as it stands, a spark sweep, and the motor dyno points. Settings: restrictor_mm, fuel, lambda,
    runner_in, primary_m, rev_limit (powertrain config) and spark_btdc, burn_deg, cr (crank-angle model)."""
    import fsae_pt as pt
    from fsae_pt.cycle import Cycle
    from fsae_pt.identify import load_dyno, dyno_engine
    cy, ptc, ov = _engine_cycle_model(settings, overrides)
    lam = (settings or {}).get("lambda")
    lam = float(lam) if lam not in (None, "") else None
    rpm = float(rpm)
    op = cy.run(np.array([rpm]), float(throttle), lam if (lam is not None and throttle >= 0.85) else None, full=True)
    grid = np.arange(3000.0, float(ptc.engine.rev_limit) + 1, 250.0)
    wot = cy.run(grid, 1.0, lam, full=False)
    base_ptc, _ = _engine_ptc(None, overrides)
    base = Cycle(pt.Engine(base_ptc)).run(grid, 1.0, None, full=False)
    sw = cy.spark_sweep(rpm, float(throttle), lam if throttle >= 0.85 else None)
    out = {"point": {k: (_j(v[0], 5) if isinstance(v, np.ndarray) and v.ndim == 1 and v.size == 1 else _j(v, 5)) for k, v in op.items()},
           "wot": {k: _j(wot[k], 5) for k in ("rpm", "torque", "power_hp", "map", "bsfc_g_kwh", "p_max_bar", "knock", "egt_K", "imep_gross_bar", "bmep_bar")},
           "base": {k: _j(base[k], 5) for k in ("rpm", "torque", "power_hp", "map", "knock")},
           "spark": _j(sw, 5), "overrides": _j(ov),
           "config": {"bore_mm": _num(ptc.engine.bore * 1e3), "stroke_mm": _num(ptc.engine.stroke * 1e3), "displacement_cc": _num(ptc.engine.displacement * 1e6),
                      "cylinders": int(ptc.engine.cylinders), "rev_limit": _num(ptc.engine.rev_limit), "idle_rpm": _num(ptc.engine.idle_rpm),
                      "restrictor_mm": _num(ptc.intake.restrictor_diameter * 1e3), "fuel": ptc.fuel.type, "lambda_wot": _num(ptc.engine.lambda_wot),
                      "runner_in": _num(ptc.engine.intake_runner_length / 0.0254), "primary_m": _num(ptc.engine.exhaust_primary_length),
                      "compression_ratio": _num(ptc.engine.compression_ratio), "exhaust_tuned_rpm": _num(pt.Engine(ptc).exhaust_tuned_rpm()),
                      "choked_flow_g_s": _num(pt.Engine(ptc).choked_flow() * 1e3), "gear_ratios": _j(ptc.gearbox.gear_ratios),
                      "primary_ratio": _num(ptc.gearbox.primary_ratio), "sprockets": [int(ptc.final_drive.front_sprocket), int(ptc.final_drive.rear_sprocket)],
                      "upshift_time": _num(ptc.gearbox.upshift_time), "shifter": str(ptc.gearbox.shifter),
                      "crank_inertia": _num(ptc.engine.crank_inertia), "clutch_inertia": _num(ptc.clutch.inertia), "ambient_kPa": _num(ptc.ambient.pressure / 1e3)}}
    hi = grid >= 6000                                       # spark, burn and compression ratio as the car's torque scale
    mv = pt.Engine(ptc).wot(grid[hi])["torque"]
    out["torque_scale"] = _num(float(np.mean(np.asarray(wot["torque"])[hi] / np.maximum(mv, 1e-6))), 6)
    out["torque_scale_now"] = _num(ptc.engine.torque_scale, 6)
    try:                                                    # the motor dyno (PT17/PT61) and the model at the dyno's air
        if ptc.engine.dyno_file:
            d = load_dyno(ptc.engine.dyno_file)
            de = dyno_engine(base_ptc).wot(grid)
            out["dyno"] = {"rpm": _j(d["rpm"].to_numpy()), "torque": _j(d["T_crank"].to_numpy()),
                           "power_hp": _j(d["T_crank"].to_numpy() * d["rpm"].to_numpy() * np.pi / 30 / 745.7),
                           "model_rpm": _j(grid), "model_torque": _j(de["torque"]), "model_power_hp": _j(de["power"] / 745.7)}
    except Exception as e:  # noqa: BLE001
        out["dyno"] = {"error": f"{type(e).__name__}: {e}"}
    return out


def engine_launch(settings=None, overrides=None, length=150.0):
    """A standing start in a straight line with the studio's engine: rpm, gear and speed against time through the
    pneumatic paddle shifts, 0-60 mph and 0-100 km/h. Spark, burn and compression ratio reach the car as a torque scale
    (their full-throttle torque over the base model's, averaged from 6000 rpm to the rev limit)."""
    import fsae_pt as pt
    from fsae_pt.lapsim_pt import accel_run
    cy, ptc, ov = _engine_cycle_model(settings, overrides)
    grid = np.arange(6000.0, float(ptc.engine.rev_limit) + 1, 500.0)
    lam = (settings or {}).get("lambda")
    r = cy.run(grid, 1.0, float(lam) if lam not in (None, "") else None, full=False)
    mean = pt.Engine(ptc).wot(grid)["torque"]
    scale = float(np.mean(r["torque"] / np.maximum(mean, 1e-6)))
    ov2 = dict(overrides or {}); ov2.update(ov)
    ov2["pt:engine.torque_scale"] = float(ptc.engine.torque_scale) * scale
    objs = _load("ic", ov2)
    veh = pt.PTVehicle(objs["vehicle"], objs["pt"])
    run = accel_run(veh, veh.traction_ggv(), pt.PTTables(veh), float(length))
    t, v = np.asarray(run.t), np.asarray(run.v)
    i = _pick(len(t), 700)
    at = lambda vt: _num(np.interp(vt, v, t), 4) if v.max() >= vt else None
    return {"t": _j(t[i], 5), "v": _j(v[i], 4), "s": _j(np.asarray(run.s)[i], 5), "rpm": _j(np.asarray(run.pt["rpm"])[i], 5),
            "gear": _j(np.asarray(run.pt["gear"])[i]), "shifting": _j(np.asarray(run.pt["shifting"], bool)[i]),
            "throttle": _j(np.asarray(run.pt["throttle"])[i], 3), "limit": [str(x) for x in np.asarray(run.limit)[i]],
            "t_0_60mph": at(26.8224), "t_0_100kph": at(100 / 3.6), "t_75m": _num(run.summary.get("time_0_75m_s"), 4),
            "fsae_accel_s": _num(run.summary.get("fsae_time_s"), 4), "torque_scale": _num(scale, 5), "mass_kg": _num(veh.m, 5),
            "v_top_gear_kph": _j(3.6 * veh.dt.v_at(float(ptc.engine.rev_limit), np.arange(1, len(ptc.gearbox.gear_ratios) + 1)), 4),
            "upshift_time": _num(ptc.gearbox.upshift_time)}


# --------------------------------------------------------------------------- differential studio: the Drexler FSAE LSD
G = 9.80665
_DIFF_KEYS = {"type": "pt:differential.type", "preload": "pt:differential.preload", "drive_ramp_deg": "pt:differential.drive_ramp_deg",
              "coast_ramp_deg": "pt:differential.coast_ramp_deg"}


def _diff_overrides(settings=None, overrides=None):
    ov = dict(overrides or {})
    for k, key in _DIFF_KEYS.items():
        v = (settings or {}).get(k)
        if v is not None and v != "":
            ov[key] = v
    return ov


def _diff_vehicle(settings=None, overrides=None):
    import fsae_pt as pt
    objs = _load("ic", _diff_overrides(settings, overrides))
    return pt.PTVehicle(objs["vehicle"], objs["pt"]), objs


def diff_curves(settings=None, overrides=None, radius=9.125, speed=None, n=41):
    """The Drexler (or open / spool) studio: locking torque and bias ratio against the axle torque on the drive and
    coast ramps, and one corner (radius [m], speed [m/s], default: the skidpad's quasi-steady speed) swept from full
    lift to full throttle: inside and outside rear drive force, the torque the plate pack moves, whether it slips,
    each wheel's speed and grip, and the yaw moment the diff puts on the car. The same for an open diff and a spool."""
    import fsae_pt as pt
    from fsae_pt.lapsim_pt import skidpad_time
    veh, objs = _diff_vehicle(settings, overrides)
    d, c = veh.diff, objs["pt"].differential
    T = np.linspace(-400.0, 1500.0, 96)
    out = {"settings": {"type": d.type, "preload": _num(c.preload), "drive_ramp_deg": _num(c.drive_ramp_deg), "coast_ramp_deg": _num(c.coast_ramp_deg),
                        "lockup_at_45deg": _num(c.lockup_at_45deg), "friction_faces": int(c.friction_faces), "model": str(c.model),
                        "preload_options": _j(c.preload_options), "ramp_options": _j(c.ramp_options)},
           "L_drive": _num(d.locking_coef(False) if np.isfinite(d.locking_coef(False)) else 1.0),
           "L_coast": _num(d.locking_coef(True) if np.isfinite(d.locking_coef(True)) else 1.0),
           "tbr_drive": _num(d.tbr(False)), "tbr_coast": _num(d.tbr(True)),
           "lock": {"T": _j(T), "drive": _j(np.where(T >= 0, d.lock_torque(T), np.nan)), "coast": _j(np.where(T < 0, d.lock_torque(-T, coast=True), np.nan))},
           "r_tire": _num(veh.dt.r), "track": _num(veh.tr), "mass_kg": _num(veh.m)}
    if speed in (None, "", 0):
        try:
            _, vs = skidpad_time(veh, veh.traction_ggv(), float(radius))
            speed = float(vs)
        except Exception:  # noqa: BLE001
            speed = 12.0
    v, R = float(speed), float(radius)
    ay = min(v * v / R, 25.0)
    ax_max = float(np.max(veh.pt.force(np.array([v])))) / veh.m
    ax = np.concatenate([np.linspace(-1.2 * G, 0.0, 12, endpoint=False), np.linspace(0.0, max(ax_max, 0.5), n - 12)])

    def corner(vh):
        st = vh.diff_state(np.full(ax.size, v), ax, np.full(ax.size, ay))
        ci, co = vh._rear_caps(st["state"])
        Fi, Fo = np.asarray(st["F_ri"], float), np.asarray(st["F_ro"], float)
        drive = np.asarray(st["drive"], float)
        lock = np.where(drive > 0, vh.diff.lock_torque(drive * vh.dt.r), vh.diff.lock_torque(np.zeros_like(drive), coast=True))
        dT = (Fi - Fo) * vh.dt.r                       # inside minus outside (the lap's diff_dT, signed)
        ok = np.asarray(getattr(vh, "_diff_ok", np.ones(ax.size, bool)), bool)
        return {"ax_g": _j(ax / G, 4), "F_inside": _j(Fi), "F_outside": _j(Fo), "cap_inside": _j(ci), "cap_outside": _j(co),
                "Fz_inside": _j(st["state"]["Fz"]["ri"]), "Fz_outside": _j(st["state"]["Fz"]["ro"]),
                "Mz": _j(st["Mz"]), "dT": _j(dT), "lock": _j(np.minimum(lock, 5e3)),
                "slipping": _j(np.isfinite(lock) & (np.abs(dT) >= np.minimum(lock, 1e9) * 0.995) & (drive > 0)), "drive": _j(drive),
                "feasible": _j(ok)}
    out["corner"] = {"radius": _num(R), "speed": _num(v), "ay_g": _num(ay / G),
                     "w_inside": _num(v * (1 - veh.tr / (2 * R)) / veh.dt.r), "w_outside": _num(v * (1 + veh.tr / (2 * R)) / veh.dt.r),
                     "now": corner(veh)}
    for typ in ("open", "spool"):
        try:
            vh, _ = _diff_vehicle(dict(settings or {}, type=typ), overrides)
            out["corner"][typ] = corner(vh)
        except Exception as e:  # noqa: BLE001
            out["corner"][typ] = {"error": f"{type(e).__name__}: {e}"}
    return out


DIFF_LAP_CH = ("diff_Mz", "diff_dT", "diff_lock_cap", "diff_bias", "diff_plate_slip_W", "slip_inner", "slip_outer",
               "F_rear_inner", "F_rear_outer", "throttle", "gear")


def diff_lap(settings=None, overrides=None, event="autocross", multibody=True):
    """The differential around a lap: the quasi-steady lap's diff channels, and the same lap driven by the multibody
    car (fsae_vd.multibody.Chassis), whose rear drive now goes through the same Drexler model."""
    import fsae_pt as pt
    from fsae_vd.multibody import Chassis
    ov = _diff_overrides(settings, overrides)
    objs = _load("ic", ov)
    _progress(f"Differential: the {event} lap…")
    res = pt.run_events_pt(objs["vehicle"], objs["pt"], events=(event,))
    L = res.laps[event]
    i = _pick(len(L.s), 900)
    q = {"s": _j(np.asarray(L.s)[i]), "v": _j(np.asarray(L.v)[i], 4), "ay": _j(np.asarray(L.ay)[i] / G, 4), "ax": _j(np.asarray(L.ax)[i] / G, 4)}
    for c in DIFF_LAP_CH:
        if c in L.pt:
            q[c] = _j(np.asarray(L.pt[c], float)[i], 4)
    out = {"event": event, "time_s": _num(res.times.get(event), 6), "points": _num(res.points.get(event)), "qss": q}
    if L.track is not None and L.track.x is not None:
        out["xy"] = {"x": _j(np.asarray(L.track.x)[i], 5), "y": _j(np.asarray(L.track.y)[i], 5)}
    if multibody:
        _progress(f"Differential: the multibody car on the {event} lap…")
        try:
            r = Chassis(res.vehicle, dt=0.002).run(L.track, L, v0=1.0 if event in ("acceleration", "autocross") else None, name=event)
            df, j = r.df, _pick(len(r.df), 900)
            out["multibody"] = {"time_s": _num(r.summary.get("time_s"), 6), "completed": bool(r.summary.get("completed")),
                                **{c: _j(df[c].to_numpy(float)[j], 4) for c in ("s", "t", "v", "yaw_rate", "beta_deg", "Fx_rl", "Fx_rr", "diff_dT", "diff_lock", "diff_Mz") if c in df}}
        except Exception as e:  # noqa: BLE001
            out["multibody"] = {"error": f"{type(e).__name__}: {e}"}
    return out


def diff_sweep(settings=None, overrides=None, key="preload", values=None, events=("acceleration", "skidpad", "autocross")):
    """Event times and points with one differential setting stepped through ``values`` (default: the Drexler's
    preload or ramp options), everything else as set."""
    import fsae_pt as pt
    objs0 = _load("ic", _diff_overrides(settings, overrides))
    c = objs0["pt"].differential
    if values is None:
        values = list(c.preload_options if key == "preload" else c.ramp_options)
    rows = []
    for k, val in enumerate(values):
        _progress(f"Differential: {key} = {val} ({k + 1} of {len(values)})…")
        objs = _load("ic", _diff_overrides(dict(settings or {}, **{key: val}), overrides))
        r = pt.run_events_pt(objs["vehicle"], objs["pt"], events=tuple(events))
        rows.append({"value": _num(val), **{e: _num(r.times.get(e), 6) for e in events},
                     "points": _num(sum(float(r.points.get(e) or 0.0) for e in events), 6)})
    return {"key": key, "events": list(events), "rows": rows}


# --------------------------------------------------------------------------- suspension studio
SUSP_KEYS = {"spring_f": "vehicle:front.spring_rate", "spring_r": "vehicle:rear.spring_rate",
             "blade_f": "vehicle:front.arb_blade_length", "blade_r": "vehicle:rear.arb_blade_length",
             "shim_f": "vehicle:adjust.camber_shim_front", "shim_r": "vehicle:adjust.camber_shim_rear",
             "tie_f": "vehicle:adjust.tie_rod_front", "tie_r": "vehicle:adjust.tie_rod_rear",
             "rod_f": "vehicle:adjust.pull_rod_front", "rod_r": "vehicle:adjust.pull_rod_rear",
             "camber_f": "vehicle:front.static_camber_deg", "camber_r": "vehicle:rear.static_camber_deg",
             "zb_f": "vehicle:front.damping_ratio_bump", "zr_f": "vehicle:front.damping_ratio_rebound",
             "zb_r": "vehicle:rear.damping_ratio_bump", "zr_r": "vehicle:rear.damping_ratio_rebound"}
SUSP_POSE_PTS = ("LBJ", "UBJ", "wc", "cp", "tie_upr", "pp_upr", "rod_pnt")
SUSP_CHAS_PTS = ("CHAS_LowFor", "CHAS_LowAft", "CHAS_UppFor", "CHAS_UppAft", "CHAS_TiePnt", "CHAS_RocPiv", "CHAS_RocAxi",
                 "CHAS_AttPnt", "ROCK_RodPnt", "ROCK_CoiPnt", "NSMA_UBarAttPnt", "UBAR_AttPnt", "CHAS_PivPnt")


def _susp_overrides(settings=None, overrides=None):
    ov = dict(overrides or {})
    for k, key in SUSP_KEYS.items():
        v = (settings or {}).get(k)
        if v is not None and v != "":
            ov[key] = v
    return ov


def _susp_vehicle(car, settings=None, overrides=None):
    objs = _load(car, _susp_overrides(settings, overrides))
    if car == "ic":
        import fsae_pt as pt
        veh = pt.PTVehicle(objs["vehicle"], objs["pt"])
    else:
        import fsae_vd as vd
        veh = vd.Vehicle(objs["vehicle"])
    veh.pt.unlimited = True
    return veh, objs


def _quarter_car(ms, mu, ks, kt, cb, cr, v=12.0, h=0.025, length=1.2, T=1.2, dt=5e-4):
    """Quarter car (sprung corner mass on spring + damper, wheel mass on the tire) over a cosine bump of height h and
    length ``length`` at speed v. Damping in N s/m at the wheel, bump (compression) and rebound. Explicit RK4."""
    t = np.arange(0.0, T, dt)
    def road(tt):
        x = v * (tt - 0.1)
        return np.where((x > 0) & (x < length), 0.5 * h * (1 - np.cos(2 * np.pi * x / length)), 0.0)
    def f(tt, y):
        zs, vs, zu, vu = y
        dv = vu - vs                                   # + = the damper compresses
        c = cb if dv > 0 else cr
        Fs = ks * (zu - zs) + c * dv
        Ft = max(kt * (road(tt) - zu), -static)            # the tire cannot pull: it leaves the road
        return np.array([vs, Fs / ms, vu, (Ft - Fs) / mu])
    static = (ms + mu) * G
    y = np.zeros(4); out = np.zeros((len(t), 4)); Ftire = np.zeros(len(t))
    for i, tt in enumerate(t):
        out[i] = y
        Ftire[i] = max(kt * (road(tt) - y[2]), -static)
        k1 = f(tt, y); k2 = f(tt + dt / 2, y + dt / 2 * k1); k3 = f(tt + dt / 2, y + dt / 2 * k2); k4 = f(tt + dt, y + dt * k3)
        y = y + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    fr = np.logspace(np.log10(0.5), np.log10(30), 80)
    w = 2 * np.pi * fr
    c = 0.5 * (cb + cr)
    # linear transmissibility road -> body and road -> wheel (average damping)
    s = 1j * w
    Z = (ms * s ** 2 + c * s + ks) * (mu * s ** 2 + c * s + ks + kt) - (c * s + ks) ** 2
    Hs = kt * (c * s + ks) / Z
    Hu = kt * (ms * s ** 2 + c * s + ks) / Z
    j = _pick(len(t), 600)
    return {"t": _j(t[j], 4), "road_mm": _j(road(t[j]) * 1e3, 4), "body_mm": _j(out[j, 0] * 1e3, 4), "wheel_mm": _j(out[j, 2] * 1e3, 4),
            "tire_load_ratio": _j((static + Ftire[j]) / static, 4), "speed": _num(v), "bump_mm": _num(h * 1e3), "bump_len": _num(length),
            "freq": _j(fr, 4), "T_body": _j(np.abs(Hs), 4), "T_wheel": _j(np.abs(Hu), 4),
            "f_body": _num(np.sqrt(series_k(ks, kt) / ms) / (2 * np.pi), 4), "f_wheel": _num(np.sqrt((ks + kt) / mu) / (2 * np.pi), 4) if mu > 0 else None,
            "min_tire_load_ratio": _num(float(np.min((static + Ftire) / static)), 4)}


def series_k(a, b):
    return a * b / (a + b)


def susp_studio(car="ic", settings=None, overrides=None, ay_max_g=1.8):
    """The suspension studio: each axle's linkage solved from the hardpoints through wheel travel (poses to animate,
    camber / toe / roll center / track / motion-ratio curves, instant centers, steering axis, anti geometry), the
    springs, anti-roll bar, tires and dampers as rates, frequencies and roll stiffness, a quarter car over a bump, the
    body in roll and pitch, and the car in a steady corner: wheel loads, camber and grip at each corner, the load
    transfer split (geometric, elastic, unsprung) and the limit balance."""
    from fsae_vd import kinematics as kin
    from fsae_vd import hardpoints as hp
    from fsae_vd import adjust as vd_adjust
    car = car.lower()
    veh, objs = _susp_vehicle(car, settings, overrides)
    cfg = veh.cfg
    adj = cfg.adjustability
    out = {"car": car, "settings": {k: _num(_get(objs, key)) if not isinstance(_get(objs, key), str) else _get(objs, key)
                                    for k, key in SUSP_KEYS.items()},
           "options": {"spring_rates": _j(adj.spring_rates), "arb_blades": _j(adj.arb_blades), "shims": _j(adj.shim_thicknesses),
                       "shims_installed": [int(n) for n in (adj.shims_installed or [])], "shims_max": adj.shims_max,
                       "shim_changes": _j(vd_adjust.shim_changes(adj), 7)},
           "notes": [str(n) for n in getattr(veh, "warnings", [])][:12]}
    axles = {}
    for which, A, R, t in (("front", veh.Af, veh.Rf, veh.tf), ("rear", veh.Ar, veh.Rr, veh.tr)):
        ax = cfg.front if which == "front" else cfg.rear
        d = {"track": _num(t), "static": _j(A.summary()), "notes": [str(n) for n in A.notes]}
        mrd = veh.mrf if which == "front" else veh.mrr
        mu = (cfg.mass.unsprung_mass_front if which == "front" else cfg.mass.unsprung_mass_rear) or 0.0
        d["rates"] = {"spring_rate": _num(ax.spring_rate), "motion_ratio_damper_per_wheel": _num(mrd), "wheel_rate": _num(R.wheel_rate),
                      "tire_rate": _num(R.tire_rate), "ride_rate": _num(R.ride_rate), "ride_frequency": _num(R.ride_frequency),
                      "roll_springs": _num(R.roll_stiffness_springs / 57.29578), "roll_arb": _num(R.roll_stiffness_arb / 57.29578),
                      "roll_total": _num(R.roll_stiffness / 57.29578), "sprung_corner_mass": _num(R.sprung_corner_mass), "unsprung_mass": _num(mu),
                      "damping_bump": _num(R.damping_bump), "damping_rebound": _num(R.damping_rebound),
                      "zeta_bump": _num(ax.damping_ratio_bump), "zeta_rebound": _num(ax.damping_ratio_rebound),
                      "arb_blade": _num(ax.arb_blade_length), "damper_stroke": _num(ax.damper_stroke_available)}
        try:
            ar = A.arb_report()
            d["arb"] = {k: (_num(v, 9) if isinstance(v, (int, float, np.floating)) and not isinstance(v, bool) else v)
                        for k, v in ar.items()}
        except Exception as e:  # noqa: BLE001
            d["arb"] = {"error": str(e)}
        # damper force-velocity at the damper, and the quarter car with the damping at the wheel
        cb_w = (R.damping_bump or 0.0) * mrd ** 2
        cr_w = (R.damping_rebound or 0.0) * mrd ** 2
        vv = np.linspace(-0.3, 0.3, 41)
        d["damper_fv"] = {"v": _j(vv, 4), "F": _j(np.where(vv > 0, (R.damping_bump or 0) * vv, (R.damping_rebound or 0) * vv), 4)}
        try:
            d["quarter"] = _quarter_car(R.sprung_corner_mass, max(mu, 1.0), R.wheel_rate, R.tire_rate, max(cb_w, 1.0), max(cr_w, 1.0))
        except Exception as e:  # noqa: BLE001
            d["quarter"] = {"error": f"{type(e).__name__}: {e}"}
        c = A.corner
        if c is not None:
            d_rod = round(cfg.adjust.pull_rod_front if which == "front" else cfg.adjust.pull_rod_rear, 7)
            d_tie = round(cfg.adjust.tie_rod_front if which == "front" else cfg.adjust.tie_rod_rear, 7)
            shim_cam = float(hp.camber_per_shim(c, A.shim)) if A.shim else 0.0
            cam_static = float(ax.static_camber_deg or 0.0) + shim_cam
            pack = vd_adjust.shim_counts_for(adj, float(A.shim or 0.0))
            d["shims"] = {"change": _num(float(A.shim or 0.0), 7), "camber_change_deg": _num(shim_cam, 5),
                          "camber_fitted_deg": _num(float(ax.static_camber_deg or 0.0), 5),
                          "deg_per_in": _num(float(hp.camber_per_shim(c, 0.0254)), 5),
                          "counts": list(pack) if pack is not None else None}
            z0 = float(A.z_static)
            poses, guess = {}, None
            grid = np.round(np.arange(-30, 30.1, 5.0), 1)
            for sgn in (1, -1):
                guess = None
                for zt in sorted([g for g in grid if (g >= 0 if sgn > 0 else g < 0)], key=abs):
                    p = c.solve(z0 + zt * 1e-3, d_tie, d_rod, guess)
                    guess = p._x
                    poses[zt] = p
            plist = []
            P0 = poses[0.0]
            a0 = c.angles(P0)
            for zt in grid:
                p = poses[zt]
                an = c.angles(p)
                rc, ic = c.roll_center_height(p)
                coil = hp._rot_about_point(c.P["ROCK_CoiPnt"], c.rock_c, c.rock_ax, p.rocker)
                q = {"travel_mm": _num(zt), "camber_deg": _num(cam_static + an["camber_deg"] - a0["camber_deg"], 5),
                     "toe_deg": _num(an["toe_deg"], 5), "rc_mm": _num(rc * 1e3), "track_half_mm": _num(an["track_half"] * 1e3),
                     "ic": _j(np.asarray(ic) * 1e3, 6), "damper_mm": _num(p.damper_len * 1e3), "coil": _j(coil * 1e3, 6),
                     "rocker_deg": _num(np.degrees(p.rocker), 5), "up": _j(p.up, 6), "spin": _j(p.spin, 6)}
                for k in SUSP_POSE_PTS:
                    v_ = getattr(p, {"tie_upr": "tie_upr", "pp_upr": "pp_upr", "rod_pnt": "rod_pnt"}.get(k, k), None)
                    if v_ is not None:
                        q[k] = _j(np.asarray(v_) * 1e3, 6)
                plist.append(q)
            dl = np.array([q["damper_mm"] for q in plist])
            mr = -np.gradient(dl, grid)
            for q, m in zip(plist, mr):
                q["mr_damper_per_wheel"] = _num(m, 4)
            d["poses"] = plist
            d["chassis"] = {k: _j(np.asarray(c.P[k]) * 1e3, 6) for k in SUSP_CHAS_PTS if k in c.P}
            d["wheel"] = {"radius_mm": _num(c.R * 1e3), "width_mm": _num((cfg.tires.tire_width or 0.18) * 1e3 if hasattr(cfg.tires, "tire_width") else 180.0)}
            k_st = hp.analyze_corner(c, np.array([z0]), cfg.mass.cg_height, cfg.geometry.wheelbase, cfg.brakes.front_bias, d_rod=d_rod, d_tie=d_tie)
            st = k_st.static
            P = c.solve(z0, d_tie, d_rod)
            svic = c.side_view_ic(P)
            kk = P.UBJ - P.LBJ
            tg = -P.LBJ[2] / kk[2]
            ground = P.LBJ + tg * kk
            d["geometry"] = {**_j({k: st[k] for k in ("kpi_deg", "caster_deg", "scrub_radius", "mech_trail", "fvsa", "rc_height",
                                                        "camber_gain_deg_per_mm", "bump_steer_deg_per_mm", "track_change_mm_per_mm",
                                                        "motion_ratio_wheel_per_damper", "pull_rod_angle_from_vertical_deg",
                                                        "anti_dive", "anti_lift", "anti_squat") if k in st}),
                             "sv_ic": _j(np.asarray(svic) * 1e3, 6), "steer_ground": _j(ground * 1e3, 6),
                             "ride_height_per_rod": _num(hp.ride_height_per_rod_length(c)) if which else None,
                             "toe_per_tie_deg_per_mm": _num(hp.toe_per_tie_length(c)),
                             "camber_per_shim_deg_per_mm": _num(float(hp.camber_per_shim(c, 1e-3))),
                             "body_rise_mm": _num(A.body_rise * 1e3), "static_camber_deg": _num(A.static_camber()),
                             "shim_camber_deg": _num(shim_cam), "z_static_mm": _num(z0 * 1e3)}
        axles[which] = d
    out["axles"] = axles
    # whole car: mass, CG, roll axis
    G0_ = G
    out["car_data"] = {"mass": _num(veh.m), "sprung_mass": _num(veh.ms), "cg_height": _num(veh.h), "sprung_cg_height": _num(veh.hs),
                       "unsprung_cg_height": _num(veh.hu), "a": _num(veh.a), "b": _num(veh.b), "wheelbase": _num(veh.L),
                       "front_fraction": _num(veh.ff), "track_front": _num(veh.tf), "track_rear": _num(veh.tr),
                       "K_front": _num(veh.Kf / 57.29578), "K_rear": _num(veh.Kr / 57.29578),
                       "anti": _j(veh.anti), "tire_radius": _num(cfg.tires.tire_radius)}
    # steady corner at 15 m/s, swept in lateral acceleration
    v0 = 15.0
    ay = np.linspace(0.0, ay_max_g, 19) * G0_
    st = veh.state(np.full(ay.size, v0), np.zeros(ay.size), ay)
    rcf, rcr = np.asarray(st["rc_front"], float), np.asarray(st["rc_rear"], float)
    geo_f = veh.ms * ay * veh.ff * rcf / veh.tf
    geo_r = veh.ms * ay * (1 - veh.ff) * rcr / veh.tr
    uns_f = 2 * veh.mu_f * ay * veh.hu / veh.tf
    uns_r = 2 * veh.mu_r * ay * veh.hu / veh.tr
    lt_f, lt_r = np.asarray(st["lt_front"], float), np.asarray(st["lt_rear"], float)
    cn = {"ay_g": _j(ay / G0_, 4), "roll_deg": _j(st["roll_deg"], 4), "lt_front": _j(lt_f), "lt_rear": _j(lt_r),
          "geo_front": _j(geo_f), "geo_rear": _j(geo_r), "uns_front": _j(uns_f), "uns_rear": _j(uns_r),
          "el_front": _j(lt_f - geo_f - uns_f), "el_rear": _j(lt_r - geo_r - uns_r),
          "lltd_front": _j(100 * lt_f * veh.tf / np.maximum(lt_f * veh.tf + lt_r * veh.tr, 1e-9), 4),
          "rc_front_mm": _j(rcf * 1e3), "rc_rear_mm": _j(rcr * 1e3), "speed": _num(v0), "wheel_lift": _j(st["wheel_lift"])}
    for k in ("fo", "fi", "ro", "ri"):
        cn["Fz_" + k] = _j(st["Fz"][k])
        cn["camber_" + k] = _j(st["camber"][k], 4)
        cn["mu_" + k] = _j(st["mu"][k], 4)
        cn["travel_" + k] = _j(np.asarray(st["travel"][k]) * 1e3, 4)
        cn["grip_" + k] = _j(np.asarray(st["mu"][k]) * np.asarray(st["Fz"][k]))
    out["corner"] = cn
    # straight-line pitch: braking to accelerating
    axg = np.linspace(-1.6, 1.2, 15) * G0_
    sp = veh.state(np.full(axg.size, v0), axg, np.zeros(axg.size), _need_tire=False)
    out["pitch"] = {"ax_g": _j(axg / G0_, 4), "pitch_deg": _j(np.degrees((np.asarray(sp["heave_front"]) - np.asarray(sp["heave_rear"])) / veh.L), 4),
                    "heave_front_mm": _j(np.asarray(sp["heave_front"]) * 1e3, 4), "heave_rear_mm": _j(np.asarray(sp["heave_rear"]) * 1e3, 4),
                    "Fz_front": _j(np.asarray(sp["Fz"]["fo"]) * 2), "Fz_rear": _j(np.asarray(sp["Fz"]["ro"]) * 2)}
    # limit: the lateral limit and which axle reaches it first, at three speeds
    lim = []
    for v in (10.0, 15.0, 20.0, 25.0):
        try:
            aym, mf, mr = veh.limit_balance(np.array([v]))
            lim.append({"v": v, "ay_g": _num(aym[0] / G0_, 4), "front_margin": _num(mf[0], 4), "rear_margin": _num(mr[0], 4)})
        except Exception as e:  # noqa: BLE001
            lim.append({"v": v, "error": str(e)})
    out["limit"] = lim
    # steering: Ackermann and the camber steering puts on the front wheels
    R_ = np.linspace(3.5, 40.0, 30)
    ackf = cfg.steering.ackermann_fraction if cfg.steering.ackermann_fraction is not None else 1.0
    di, do = kin.ackermann_angles(R_, veh.L, veh.tf, ackf)
    dl = np.radians(np.linspace(0, 30, 16))
    so, si = kin.steer_camber_deg(dl, veh.Af.caster_deg, veh.Af.kpi_deg)
    out["steering"] = {"R": _j(R_), "inner_deg": _j(np.degrees(di), 4), "outer_deg": _j(np.degrees(do), 4), "ackermann": _num(ackf),
                       "steer_deg": _j(np.degrees(dl), 4), "camber_outer_deg": _j(so, 4), "camber_inner_deg": _j(si, 4),
                       "steer_ratio": _num(cfg.steering.steer_ratio)}
    return out


def susp_sweep(car="ic", settings=None, overrides=None, key="spring_f", values=None, events=("acceleration", "skidpad", "autocross")):
    """Event times and points with one suspension setting stepped through ``values`` (SI), everything else as set."""
    rows = []
    for k, val in enumerate(values or []):
        _progress(f"Suspension: {key} = {val} ({k + 1} of {len(values)})…")
        r = run(car, _susp_overrides(dict(settings or {}, **{key: val}), overrides), events=tuple(events), detail=False, traces=False)
        ev_ = r.get("events", {})
        rows.append({"value": _num(val), **{e: (ev_.get(e) or {}).get("time_s") for e in events},
                     "points": _num(sum(float((ev_.get(e) or {}).get("points") or 0.0) for e in events), 6)})
    return {"key": key, "events": list(events), "rows": rows}


# --------------------------------------------------------------------------- the subsystem studios (studios_web.py)
import studios_web as _studios  # noqa: E402  (looked up at call time: either module may be imported first)


def _studio(name):
    def fn(*a, **k):
        return getattr(_studios, name)(*a, **k)
    fn.__name__ = name
    fn.__doc__ = f"studios_web.{name}"
    return fn


for _n in ("tire_studio", "brake_studio", "chassis_studio", "gear_studio", "cool_studio", "edrive_studio", "pack_studio", "aero_studio", "studio_sweep", "studio_values"):
    globals()[_n] = _studio(_n)
