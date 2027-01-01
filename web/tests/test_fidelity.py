"""The preview fidelity is held to its accuracy gate, and the full fidelity is the run as it always was.

The whole gate (31 cars) is web/engine/fidelity_gate.py; here a part of it runs on every test run: the baseline cars and
the cars that came out worst when the preview was chosen.
"""
import os
import sys
from pathlib import Path

import pytest

WEB = Path(__file__).resolve().parents[1]
os.environ.setdefault("LAPSIM_HOME", str(WEB.parent))
for p in (WEB / "bridge", WEB / "engine"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import fidelity_gate as G  # noqa: E402
import lapsim_web  # noqa: E402

SAMPLE = [("ic", {}), ("ev", {}),
          ("ic", {"vehicle:tires.lambda_mu": 1.12}),                 # what broke the coarse speed grids
          ("ic", {"pt:final_drive.rear_sprocket": 0.875}),
          ("ev", {"vehicle:mass.mass_no_driver": 1.12}),             # the preview's own worst car
          ("ev", {"ev:motor.peak_power": 0.7})]


@pytest.fixture(scope="module")
def runs():
    old = os.environ.get("LAPSIM_GGV_CACHE")
    os.environ["LAPSIM_GGV_CACHE"] = "0"                             # both runs build their envelope: the times compare
    try:
        yield [(car, f, G.one((car, f, "full")), G.one((car, f, "preview"))) for car, f in SAMPLE]
    finally:
        if old is None:
            os.environ.pop("LAPSIM_GGV_CACHE", None)
        else:
            os.environ["LAPSIM_GGV_CACHE"] = old


def test_preview_is_inside_the_gate(runs):
    gate = lapsim_web.FIDELITY_GATE
    for car, f, (full, _), (fast, _) in runs:
        dt, dp = G.differences(fast, full)
        assert dt <= gate["time_rel"], f"{car} {f}: an event time is {100 * dt:.3f} % from the full run"
        assert dp <= gate["points"], f"{car} {f}: an event score is {dp:.3f} points from the full run"


def test_preview_is_faster(runs):
    full = sum(t for _, _, (_, t), _ in runs)
    fast = sum(t for _, _, _, (_, t) in runs)
    assert fast < 0.75 * full, f"preview {fast:.1f} s against {full:.1f} s: it no longer earns its difference"


def test_full_is_the_run_as_it_was_and_says_so():
    ev = ["acceleration", "skidpad"]
    a = lapsim_web.run("ic", {}, ev, False, False)
    b = lapsim_web.run("ic", {}, ev, False, False, "full")
    assert a["events"] == b["events"]
    assert a["fidelity"]["name"] == "full" and a["fidelity"]["limit_tol"] == 0.0 and (a["fidelity"]["n_v"], a["fidelity"]["n_ay"]) == (30, 25)
    p = lapsim_web.run("ic", {}, ev, False, False, "preview")
    assert p["fidelity"]["name"] == "preview" and p["fidelity"]["gate"] == lapsim_web.FIDELITY_GATE
    assert p["fidelity"]["limit_tol"] == lapsim_web.FIDELITY["preview"]["limit_tol"]


def test_only_known_fidelities():
    with pytest.raises(ValueError, match="fidelity must be one of"):
        lapsim_web.run("ic", {}, ["skidpad"], False, False, "fast")
    with pytest.raises(ValueError, match="a fidelity sets"):
        lapsim_web.run("ic", {}, ["skidpad"], False, False, {"mass": 1})


def test_sweeps_and_stored_results_stay_full():
    """A sweep compares neighboring values: the preview's 0.02 % would show as noise in its slopes."""
    import inspect
    for fn in (lapsim_web.sweep, lapsim_web.susp_sweep):
        assert "preview" not in inspect.getsource(fn)
