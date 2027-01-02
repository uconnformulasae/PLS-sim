"""What only the local engine can run: the parts of the lap sim a browser cannot load.

    mb_live    a minimum-lap-time solve of the multibody car (CasADi / IPOPT) for one event, with the page's inputs
    mb_rungs   the multibody ladder of an event: its models from quickest to most complete, with what each costs
    mb_screen  one input over a list of values on one rung (the engine solves the values on several cores)
    cfd_live   one fsae_cfd run of the car (Numba) and its 3-D flow, as the Aero page replays it

Both give the page the same JSON it reads from its pre-computed files (assets/data/mb/<car>.json, one event;
assets/data/cfd/<state>.json), made by the same code as those files (web/export_mb.py, web/export_cfd.py), so
a live result drops into the cards that show the pre-computed one. They run in an engine worker like any bridge
call: as a job the page follows and can stop.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

WEB = Path(__file__).resolve().parents[1]
ROOT = WEB.parent
for _p in (WEB, WEB / "bridge", ROOT / "IC"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

MB_MODELS = ("axle", "corner", "mbd")
MB_EVENTS = ("acceleration", "skidpad", "autocross", "endurance")
CFD_RESOLUTIONS = ("quick", "medium")


def _say(text):
    import lapsim_web
    lapsim_web._progress(text)


RUNGS = (("axle", "lumped axles", "15 states: each axle's two tires as one. A first answer, and what a screen of many setups runs on"),
         ("corner", "four corners", "31 states: each wheel its own body, hardpoint kinematics, wheel spin, combined-slip tires"),
         ("mbd", "full multibody", "31 states and 14 algebraic, split rear axle: the lap the event times and points are taken from"))


def mb_rungs(car="ic", event="skidpad"):
    """The ladder of one event: the same lap on each multibody model, quickest first, with the time each needs here.
    No rung uses the quasi-steady sim: a rung is checked against the rung below it."""
    import export_mb as X
    if event not in MB_EVENTS:
        raise ValueError(f"event must be one of {', '.join(MB_EVENTS)}, not {event!r}")
    objs, S, _ = X.study(str(car).lower(), None)
    out = []
    for model, name, what in RUNGS:
        st = X.settings_for(event, model, mesh_check=False, logs=False, car=car)
        out.append({"model": model, "name": name, "what": what, "ds": st.ds, "estimate_s": round(float(S.estimate_seconds(event, st)))})
    return {"car": car, "event": event, "rungs": out}


def mb_screen(car="ic", key="", values=(), event="skidpad", overrides=None, model="axle"):
    """One input over a list of values on one rung of the ladder (the lumped-axle model unless told otherwise): the lap
    time, grade and points of each. The engine gives each value to a worker, so a screen of eight setups on four
    cores takes about as long as two solves. No quasi-steady comparison, no logged-run comparison."""
    import export_mb as X
    rows = []
    for v in values:
        ov = dict(overrides or {})
        ov[key] = v
        try:
            r = mb_live(car, ov, event, model, qss=False)
            e = X.headline(r["event"])
            rows.append({"value": v, "time": e["time"], "points": e.get("points"), "grade": e.get("grade"),
                         "replay_time": e.get("replay_time"), "seconds": r["seconds"]})
        except Exception as ex:  # noqa: BLE001
            rows.append({"value": v, "error": f"{type(ex).__name__}: {ex}"})
    return {"car": car, "key": key, "event": event, "model": model, "rows": rows}


def mb_live(car="ic", overrides=None, event="skidpad", model="axle", qss=True):
    """Solve one event on the multibody car with the inputs as the page has them. ``qss=False``: leave the archived
    quasi-steady lap out of it (the ladder: a rung is compared with the rung below).

    model: "axle" (lumped axles on a racing line: seconds to minutes), "corner", or "mbd" (the full multibody car as
    the exported laps: acceleration and skidpad minutes, autocross hours). The logged-run comparison is left out
    (it reads raw logs). The IC acceleration event also carries its standing start as driven (event["launch"]), which
    is the time and points it is known by (export_mb.headline). -> {"event": <as in assets/data/mb/<car>.json>, "model", "seconds", "estimate_s", ...}"""
    import export_mb as X
    car = str(car).lower()
    if model not in MB_MODELS:
        raise ValueError(f"model must be one of {', '.join(MB_MODELS)}, not {model!r}")
    if event not in MB_EVENTS:
        raise ValueError(f"event must be one of {', '.join(MB_EVENTS)}, not {event!r}")
    t0 = time.time()
    _say("Multibody: building the car…")
    objs, S, power = X.study(car, overrides)
    st = X.settings_for(event, model, mesh_check=False, logs=False, car=car)
    st.qss_check = bool(qss)
    est = float(S.estimate_seconds(event, st))
    _say(f"Multibody: {event}, {model} model, {st.ds:g} m mesh, about {est:.0f} s on a quiet machine…")
    ev, r = X.solve_event(S, objs, event, st, say=lambda t: _say(f"Multibody {event}: {t}"))
    ev["model"] = model
    ev["live"] = True
    return {"car": car, "event_name": event, "model": model, "event": ev, "powertrain": power,
            "name": str(getattr(objs["vehicle"], "name", car)), "inputs_changed": len(overrides or {}),
            "seconds": round(time.time() - t0, 1), "estimate_s": round(est), "built": time.strftime("%Y-%m-%d %H:%M")}


def cfd_states():
    """The CFD states a page can ask for, and whether each is already solved for the geometry as it is now."""
    from fsae_vd import aero_cfd as AC
    out = []
    kw = {"car_lengths": 10.0, "average_from": 4.0}
    for res in CFD_RESOLUTIONS:
        for s in AC.fit_states():
            folder = Path(AC.CACHE) / f"{s.name}_{res}_{AC._key(AC.CFD_CONFIG, s.motion, res, kw)}"
            out.append({"state": s.name, "resolution": res, "solved": (folder / "meta.json").exists(), "what": s.motion.describe()})
    return {"states": out}


def cfd_live(state="base", resolution="quick"):
    """Run (or load, when it is already solved for this geometry) one CFD state and return it as the Aero page's 3-D
    replay reads it, triangles included. Saved runs are shared with tools/cfd/cfd_lapsim.py (IC/results/cfd/runs).
    quick: 0.68 M cells, 20 to 40 minutes on a laptop; about 10 s when the run is saved."""
    import export_cfd as XC
    from fsae_vd import aero_cfd as AC
    if resolution not in CFD_RESOLUTIONS:
        raise ValueError(f"resolution must be one of {', '.join(CFD_RESOLUTIONS)}, not {resolution!r}")
    states = {s.name: s for s in AC.fit_states()}
    if state not in states:
        raise ValueError(f"state must be one of {', '.join(states)}, not {state!r}")
    t0 = time.time()
    s = states[state]
    kw = {"car_lengths": 10.0, "average_from": 4.0}
    folder = Path(AC.CACHE) / f"{s.name}_{resolution}_{AC._key(AC.CFD_CONFIG, s.motion, resolution, kw)}"
    was = (folder / "meta.json").exists()
    _say(f"CFD {state}: " + ("already solved for this geometry, reading it…" if was else f"building the car on the {resolution} grid…"))
    old = os.getcwd()
    os.chdir(ROOT / "IC")                       # the CFD config's paths are written from IC/
    try:
        AC.run_states([s], resolution=resolution, log=lambda m: _say(f"CFD {state}: {str(m).strip()}"),
                      case_log=lambda m: _say(f"CFD {state}: {str(m).strip().splitlines()[-1][:160]}"), **kw)
        _say(f"CFD {state}: pressure on the surface and streamlines…")
        F, out = XC.case_json(folder, always_faces=True)
    finally:
        os.chdir(old)
    if out is None:
        raise RuntimeError("the saved run no longer matches the car in configs/ct17_cfd.yaml")
    out["live"] = True
    out["from_saved_run"] = was
    out["seconds"] = round(time.time() - t0, 1)
    return out


FUNCTIONS = {"mb_live": mb_live, "mb_rungs": mb_rungs, "mb_screen": mb_screen, "cfd_live": cfd_live, "cfd_states": cfd_states}
