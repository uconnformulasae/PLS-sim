"""The Optimize page's sensitivity, optimizer and trackside tools score the full car.

The bridge puts the full-car runner where fsae_vd.optimize and fsae_vd.adjust look for their lap runner
(lapsim_web._full_car_events). A rename on the sim's side once left that hook pointing at nothing and the three tools
failed in the browser with no test saying so; these tests fail when it happens again.
"""
import os
import sys
from pathlib import Path

import pytest

WEB = Path(__file__).resolve().parents[1]
os.environ.setdefault("LAPSIM_HOME", str(WEB.parent))
if str(WEB / "bridge") not in sys.path:
    sys.path.insert(0, str(WEB / "bridge"))

import lapsim_web  # noqa: E402

EVENTS = ("skidpad",)                                                # the quickest event: the hook is the same for all


@pytest.mark.parametrize("car", ["ic", "ev"])
def test_sensitivity_runs_on_the_full_car(car):
    s = lapsim_web.sensitivity(car, ["vehicle:mass.cg_height"], events=EVENTS)
    assert s["simulations"] == 3, "base, +step and -step did not all go through the full-car runner"
    full = lapsim_web.run(car, {}, list(EVENTS), False, False)["events"]["skidpad"]["time_s"]
    assert s["base"]["times"]["skidpad"] == pytest.approx(full, abs=1e-3), "the base car is not the full car's"
    row = dict(zip(s["table"]["columns"], s["table"]["rows"][0]))
    assert row["param"] == "mass.cg_height" and row["dt_skidpad_per_step"] != 0


def test_both_modules_reach_the_runner_and_are_put_back():
    """fsae_vd.optimize (sensitivity, optimizer) and fsae_vd.adjust (trackside) each call the runner the bridge gives."""
    from fsae_vd import adjust, optimize
    objs, _, runner = lapsim_web._car_and_runner("ic", None)
    cfg = objs["vehicle"]
    before = (optimize.lapsim, adjust.lapsim)
    with lapsim_web._full_car_events(runner) as fc:
        ev = optimize.evaluate(cfg, None, EVENTS)
        assert fc.n == 1, "fsae_vd.optimize.evaluate did not use the full-car runner"
        t, _ = adjust._event_time(cfg, "skidpad", None, 0.005)
        assert fc.n == 2, "fsae_vd.adjust did not use the full-car runner"
        feats, _ = adjust.build_space(cfg)
        res = adjust.lapsim.run_events(adjust._apply(cfg, feats, [0] * len(feats)), tracks=None, events=EVENTS)
        assert fc.n == 3 and res.times["skidpad"] > 0, "the runner fsae_vd.adjust reports its result with is not the full car's"
    assert ev["times"]["skidpad"] == pytest.approx(runner(cfg, EVENTS).times["skidpad"], abs=1e-9)
    assert (optimize.lapsim, adjust.lapsim) == before, "the sim's own lap module was not put back"
    with pytest.raises(RuntimeError), lapsim_web._full_car_events(runner):
        raise RuntimeError("a failed study")
    assert (optimize.lapsim, adjust.lapsim) == before, "a failed study left the full-car runner in place"
