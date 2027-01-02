"""Golden laps (roadmap F05): reference lap times that every commit is checked against.

A golden lap is a lap time the models gave on a fixed car and track, kept in ``tests/golden/golden_laps.json``.
``tests/test_golden_laps.py`` re-runs them; a change that moves one fails until the new value is accepted on
purpose:

    python tools/checks/golden_laps.py              # compare (same as the test), print the table
    python tools/checks/golden_laps.py --update     # accept the current values (say why in the commit message)
    python tools/checks/golden_laps.py --slow       # also the slow ones (corner-model autocross optimizer)

The car is the calibrated CT-17 built without logs (``fsae_pt.calibrate.build_car(use_logs=False)``: the AiM logs
are not in git, so CI cannot use them): engine from the dyno curve, grip fitted to the 5.092 s skidpad, the IC 2026
track set. Laps:

    qss_<event>         quasi-steady lap (fsae_pt powertrain) on acceleration, skidpad, autocross, endurance
    ocp_corner_skidpad  corner-model skidpad: steady grip limit on the driven circle (~1 min)
    ocp_corner_autocross  corner-model minimum-time autocross + its trust grade (slow, ~30 min)
    ocp_mbd_autocross   full multibody (fsae_mbd, split halfshafts through the Drexler) minimum-time autocross on
                        the center line + its trust grade (slow, hours): the lap the QSS-free sim is built on
"""
from __future__ import annotations

import contextlib
import io
import json
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GOLDEN_FILE = ROOT / "tests" / "golden" / "golden_laps.json"

QSS_EVENTS = ("acceleration", "skidpad", "autocross", "endurance")
TOL = {"qss": 0.002, "ocp": 0.005}            # relative: QSS is deterministic; IPOPT converges to ~1e-4 of the lap
FAST = tuple(f"qss_{e}" for e in QSS_EVENTS) + ("ocp_corner_skidpad",)
SLOW = ("ocp_corner_autocross", "ocp_mbd_autocross")
# optimizer settings of each ocp_ lap (mb_study.MBSettings fields); the model comes from the name otherwise
OCP_SETTINGS = {"ocp_mbd_autocross": {"model": "mbd", "driveline": "halfshafts", "center_line": True}}


def golden_study():
    """The golden car as an ``mb_study.Study`` (log-free calibration, IC 2026 track set)."""
    import fsae_pt as fp
    from .mb_study import Study
    from .track_sets import load_track_set
    ts = load_track_set("ic_2026")
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cfg, ptc, _logs, _info = fp.calibrate.build_car(ROOT, verbose=False, use_logs=False, **ts.build_car_kwargs())
    return Study(cfg, ptc, ts, root=ROOT, logs={})


def compute(study, name) -> dict:
    """One golden lap: {"time": s, "kind": "qss" | "ocp", ...}."""
    if name.startswith("qss_"):
        return {"time": float(study.qss(name[4:]).time), "kind": "qss"}
    if name.startswith("ocp_"):
        from .mb_study import MBSettings
        _, model, event = name.split("_", 2)
        st = MBSettings(**{"model": model, **OCP_SETTINGS.get(name, {})}, replay=False, compare_logs=False)
        with contextlib.redirect_stdout(io.StringIO()):
            r = study.run(event, st)
        if not r.ocp.success:
            raise RuntimeError(f"{name}: optimizer failed ({r.ocp.status})")
        return {"time": float(r.time), "kind": "ocp", "grade": r.grade}
    raise KeyError(name)


def load() -> dict:
    return json.loads(GOLDEN_FILE.read_text()) if GOLDEN_FILE.exists() else {}


def check(name, value: dict, golden: dict) -> str | None:
    """None if ``value`` matches the golden lap, else what moved."""
    g = golden.get(name)
    if g is None:
        return f"{name}: no golden value (run tools/checks/golden_laps.py --update)"
    tol = TOL[g["kind"]]
    msgs = []
    if abs(value["time"] / g["time"] - 1) > tol:
        msgs.append(f"time {value['time']:.3f} s vs golden {g['time']:.3f} s "
                    f"({100 * (value['time'] / g['time'] - 1):+.2f} %, tolerance {100 * tol:.1f} %)")
    if "grade" in g and value.get("grade") != g["grade"]:
        msgs.append(f"grade {value.get('grade')} vs golden {g['grade']}")
    if msgs:
        return f"{name}: " + "; ".join(msgs) + " - if intended, run tools/checks/golden_laps.py --update"
    return None


def save(values: dict):
    out = load()
    out.update(values)
    GOLDEN_FILE.parent.mkdir(parents=True, exist_ok=True)
    GOLDEN_FILE.write_text(json.dumps(dict(sorted(out.items())), indent=2) + "\n")
