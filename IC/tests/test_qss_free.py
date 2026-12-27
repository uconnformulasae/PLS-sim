"""The predictive path runs on the multibody model alone: the archived quasi-steady solver (legacy/qss) is never loaded."""
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("casadi")
ROOT = Path(__file__).resolve().parents[1]


def test_predictive_run_never_loads_the_quasi_steady_solver():
    """A fresh interpreter: build the car, solve, replay and score a skidpad, then look at what was imported."""
    code = ("import sys\n"
            "from fsae_vd.golden import golden_study\n"
            "from fsae_vd.mb_events import run_events_mb\n"
            "from fsae_vd.mb_study import MBSettings\n"
            "res = run_events_mb(golden_study(), events=('skidpad',), settings=MBSettings(model='axle', ds=1.0))\n"
            "assert res.grades == {'skidpad': 'A'}, (res.notes, res.laps and res.laps['skidpad'].checks)\n"
            "assert res.points['skidpad'] > 3.5 and res.laps['skidpad'].qss is None\n"
            "bad = [m for m in sys.modules if m.startswith('legacy')]\n"
            "assert not bad, bad\n")
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-1500:]


def test_old_names_still_reach_the_archived_solver():
    import fsae_pt
    import fsae_vd
    from fsae_vd.lapsim import LapResult
    from legacy.qss import lapsim, lapsim_pt
    assert LapResult is lapsim.LapResult and fsae_vd.run_events is lapsim.run_events
    assert fsae_pt.solve_pt is lapsim_pt.solve_pt and fsae_pt.lapsim_pt.accel_run is lapsim_pt.accel_run
    with pytest.raises(AttributeError):
        fsae_vd.lapsim.no_such_name


def test_scoring_of_solved_laps():
    from fsae_vd import scoring
    from fsae_vd.mb_events import score
    ev = types.SimpleNamespace(tmin_accel=None, tmin_skidpad=4.878, tmin_autocross=39.031, tmin_endurance=1420.0,
                               endurance_distance=22000.0)
    lap = lambda t, g, L=100.0: types.SimpleNamespace(time=t, grade=g, track=types.SimpleNamespace(length=L))
    r = score(ev, {"acceleration": lap(4.2, "A"), "skidpad": lap(5.0, "A"), "autocross": lap(39.2, "F"),
                   "endurance": lap(70.0, "B", 1000.0)})
    assert r.points["skidpad"] == pytest.approx(scoring.points("skidpad", 5.0, 4.878))
    assert "acceleration" in r.times and "acceleration" not in r.points      # no best time to score against
    assert "autocross" not in r.times and "autocross" not in r.points        # grade F: no lap time
    assert r.times["endurance"] == pytest.approx(22 * 70.0)
