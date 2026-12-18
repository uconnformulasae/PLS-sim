#!/usr/bin/env python
"""Which website inputs actually change the simulation -> PLS/assets/data/input_effects.json

Every config field is editable on the website, but the lap model does not read all of them. This tool changes each
input of each car, one at a time, runs the car through the website's own bridge (bridge/lapsim_web.py, the same code
the browser runs) and records what moved. The site grays out or hides inputs by what it finds.

    python export_input_effects.py                    # both cars, writes ../../PLS/assets/data/input_effects.json
    python export_input_effects.py --car ic --jobs 4  # one car, four processes
    python export_input_effects.py --keys vehicle:tires.mu0 vehicle:front.static_toe_deg   # spot check, prints only

Effects written (an input missing from the file changes lap times, or could not be tested):
    unused      no change to event times, results, the page's subsystem data or the transient check
    display     no change to event times; changes other results or the page's plots (brake temps, tables, mass, points)
    transient   changes only the Multibody page's transient check
    estimator   a BMS state-estimator setting (pack: filter, sensors, ...): used on logged data, never in a lap

Method: +10 % first (lap times + subsystem preview). If the times do not move, x0.6 and x1.5 against the full result
(all four events), then x0.6 against the transient check on skidpad. Booleans are flipped; a zero becomes 0.05 / +-0.5
(lengths in m: 2 mm / +-5 mm).
Blank (None) and text inputs are skipped. Expect about an hour per car on one core; use --jobs.
Set LAPSIM_SITE if the website checkout is not ../../PLS.
"""
import argparse
import datetime as dt
import hashlib
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
SITE = Path(os.environ.get("LAPSIM_SITE") or HERE.parents[1] / "PLS")
OUT = SITE / "assets" / "data" / "input_effects.json"

ESTIMATOR = ("pack:filter.", "pack:sensors.", "pack:clean.", "pack:channels.", "pack:sop.", "pack:balance.", "pack:report.")
QUICK_EVENTS = ("acceleration", "skidpad", "autocross")
SEARCH_ONLY = ("vehicle:adjustability.",)

# why an input is not used, by key prefix (first match wins); shown on the site as the tooltip
WHY = [
    (("vehicle:tires.mu0", "vehicle:tires.mu_fz", "vehicle:tires.fz0", "vehicle:tires.mux_over_muy",
      "vehicle:tires.gamma_opt_deg", "vehicle:tires.k_gamma", "vehicle:tires.width", "vehicle:tires.lambda_mu_model_ratio"),
     "The car runs the MF 6.1 tire file (tires.model = mf61), which ignores this simple-model value."),
    (("vehicle:front.motion_ratio", "vehicle:rear.motion_ratio", "vehicle:front.roll_center_height",
      "vehicle:rear.roll_center_height", "vehicle:anti.", "vehicle:front.fvsa", "vehicle:rear.fvsa", "vehicle:front.svsa",
      "vehicle:rear.svsa", "vehicle:front.caster", "vehicle:rear.caster", "vehicle:front.kpi", "vehicle:rear.kpi",
      "vehicle:front.scrub", "vehicle:rear.scrub", "vehicle:front.mechanical_trail", "vehicle:rear.mechanical_trail",
      "vehicle:front.rocker", "vehicle:rear.rocker", "vehicle:front.rod_", "vehicle:rear.rod_",
      "vehicle:front.use_hardpoint", "vehicle:rear.use_hardpoint"),
     "Suspension geometry comes from the hard points; edit them on the Suspension page instead."),
    (("vehicle:steering.",), "The lap model has no steering system; only Ackermann is used."),
    (("vehicle:tire_dynamics.",), "Tire temperature and carcass dynamics are not in the lap model."),
    (("vehicle:aero.ambient_temperature_C", "vehicle:aero.ambient_pressure"), "The aero model uses the air density (aero.rho) directly."),
]


def why(key, effect):
    if effect == "estimator":
        return "Battery state-estimator setting, used on logged data in fsae_ev_bms; it does not change a lap."
    if effect == "transient":
        return "Changes only the transient check on the Multibody page, not the lap times."
    if effect == "display" and key.startswith(SEARCH_ONLY):
        return "Used only by the trackside-adjustment search on the Optimization page, not by a single lap."
    if effect == "display":
        return "Does not change event times; changes other results or this page's plots."
    for prefixes, text in WHY:
        if key.startswith(prefixes):
            return text
    return "The lap model does not read this value."


_W = None


def bridge():
    global _W
    if _W is None:
        sys.path.insert(0, str(HERE / "bridge"))
        os.environ.setdefault("LAPSIM_HOME", str(HERE.parent))
        import lapsim_web as w
        w.stub_matplotlib(force=True)
        _W = w
    return _W


def _h(o):
    return hashlib.md5(json.dumps(o, sort_keys=True, default=str).encode()).hexdigest()


def _times(r):
    return {k: (v or {}).get("time_s") for k, v in r["events"].items()}


def _full(car, ov):
    r = bridge().run(car, overrides=ov)
    r.pop("solve_s", None), r.pop("overrides", None)
    return _times(r), _h(r)


def _quick(car, ov):
    w = bridge()
    r = w.run(car, overrides=ov, events=list(QUICK_EVENTS), detail=False)
    p = w.preview(car, overrides=ov)
    return _times(r), _h(p["blocks"]) + _h(p.get("mass_kg"))


def _transient(car, ov):
    t = bridge().transient(car, ov, ["skidpad"], 0.98)
    t.pop("solve_s", None)
    return _h(t)


def _moved(a, b):
    return any(x is not None and y is not None and abs(x - y) > 1e-6 for x, y in zip(a.values(), b.values()))


_BASE = {}


def _base(car):
    if car not in _BASE:
        _BASE[car] = {"quick": _quick(car, {}), "full": _full(car, {}), "transient": _transient(car, {})}
    return _BASE[car]


# a zero input has no size to scale: test it with a change of this size instead (small, quick check; full check)
ZERO_STEP = {"m": (0.002, [0.005, -0.005])}           # lengths: 2 mm and 5 mm, not 50 and 500 mm
ZERO_STEP_DEFAULT = (0.05, [0.5, -0.5])


def _changes(v, unit=""):
    if isinstance(v, bool):
        return [not v]
    if isinstance(v, list):
        return [[x * 0.6 for x in v], [x * 1.5 for x in v]]
    if isinstance(v, int):                      # counts (grid sizes, cells in series): keep them whole
        return [max(1, round(v * 0.6)), round(v * 1.5)] if v else [1, 2]
    return [v * 0.6, v * 1.5] if v else list(ZERO_STEP.get(unit, ZERO_STEP_DEFAULT)[1])


def classify(job):
    car, inp = job
    key, v, kind = inp["key"], inp["value"], inp["kind"]
    unit = inp.get("unit") or ""
    if key.startswith(ESTIMATOR):
        return key, "estimator"
    if v is None or kind == "text" or (kind == "list" and not all(isinstance(x, (int, float)) for x in v)):
        return key, None
    b = _base(car)
    try:
        small = ((not v) if isinstance(v, bool) else [x * 1.1 for x in v] if isinstance(v, list)
                 else max(v + 1, round(v * 1.1)) if isinstance(v, int) else (v * 1.1 if v else ZERO_STEP.get(unit, ZERO_STEP_DEFAULT)[0]))
        q = _quick(car, {key: small})
        if _moved(q[0], b["quick"][0]):
            return key, None
        other = q[1] != b["quick"][1]
        for nv in _changes(v, unit):
            f = _full(car, {key: nv})
            if _moved(f[0], b["full"][0]):
                return key, None
            other = other or f[1] != b["full"][1]
        if other:
            return key, "display"
        if _transient(car, {key: _changes(v, unit)[0]}) != b["transient"]:
            return key, "transient"
        if key.startswith(SEARCH_ONLY):         # read by the trackside-adjustment search, not by a single lap
            return key, "display"
        return key, "unused"
    except Exception as e:                      # a value the model rejects: leave it untagged, report it
        print(f"  {car} {key}: {type(e).__name__}: {e}", file=sys.stderr)
        return key, None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--car", choices=("ic", "ev"), action="append")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--keys", nargs="*", help="only these inputs; prints the result, writes nothing")
    a = ap.parse_args()
    cars = a.car or ["ic", "ev"]
    out = json.loads(OUT.read_text()) if OUT.exists() and not a.keys else {"cars": {}}
    for car in cars:
        inputs = bridge().schema(car)["inputs"]
        if a.keys:
            inputs = [i for i in inputs if i["key"] in a.keys]
        jobs = [(car, i) for i in inputs]
        if a.jobs > 1:
            with ProcessPoolExecutor(a.jobs) as ex:
                res = list(ex.map(classify, jobs, chunksize=4))
        else:
            res = [classify(j) for j in jobs]
        tagged = {k: {"effect": e, "why": why(k, e)} for k, e in res if e}
        print(f"{car}: {len(inputs)} inputs, " + ", ".join(f"{n} {e}" for e, n in sorted(
            {e: sum(1 for t in tagged.values() if t["effect"] == e) for e in {t["effect"] for t in tagged.values()}}.items())))
        if a.keys:
            print(json.dumps(tagged, indent=1))
            continue
        out["cars"][car] = tagged
    if not a.keys:
        out["built"] = dt.date.today().isoformat()
        out["method"] = "export_input_effects.py: each input changed alone (+10 %, then x0.6 and x1.5), lap times, results, page data and transient compared"
        OUT.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
        print("wrote", OUT)


if __name__ == "__main__":
    main()
