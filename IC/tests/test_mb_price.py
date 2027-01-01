"""mb_price, the multibody comparison and the multibody trackside search: priced laps against solved ones."""
import copy
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("casadi")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import fsae_compare as FC                         # noqa: E402
from fsae_vd import adjust, mb_price as MP        # noqa: E402
from fsae_vd.golden import golden_study           # noqa: E402


@pytest.fixture(scope="module")
def car():
    return golden_study()


@pytest.fixture(scope="module")
def accel(car):
    return MP.base(car, "acceleration")


def with_(study, **changes):
    S = copy.copy(study)
    S.overrides = {**study.overrides, **{k.replace("__", "."): v for k, v in changes.items()}}
    S._veh, S._models, S._ocps, S._last, S._qss, S.history = {}, {}, {}, {}, {}, []
    return S


# ------------------------------------------------------------------ stored laps
@pytest.mark.parametrize("event", ["autocross", "endurance"])
def test_stored_lap_is_this_cars_best_lap(car, event):
    b = MP.base(car, event)
    assert MP.optimality(b.ocp, b.lap)[0] < 2e-6
    assert MP.price(b, car).change == pytest.approx(0.0, abs=1e-9)


def test_a_stored_lap_of_another_car_is_refused(car):
    """More torque keeps the old lap feasible: only the optimality check can tell that it is not the best lap any more."""
    more = with_(car)
    more.overrides["pt:engine.torque_scale"] = 1.02 * car.value("pt:engine.torque_scale")
    with pytest.raises(MP.NoStoredLap, match="not this car's best lap"):
        MP.base(more, "autocross")


def test_lap_file_round_trip(accel, tmp_path):
    lap, extra = MP.load_lap(MP.save_lap(tmp_path / "a.npz", accel.lap, standing=1.25))
    assert extra == {"standing": 1.25} and lap.time == accel.time and list(lap.df.columns) == list(accel.lap.df.columns)
    assert np.array_equal(lap._lam_g, accel.lap._lam_g) and MP.optimality(accel.ocp, lap)[0] <= MP.MAX_VIOLATION


# ------------------------------------------------------------------ pricing against solving
def test_priced_change_matches_the_solved_one(car, accel):
    heavier = with_(car, mass__mass_no_driver=car.value("mass.mass_no_driver") + 5.0)
    p, r = MP.price(accel, heavier), MP.solve(accel, heavier)
    assert p.reliable and p.change > 0.02
    assert p.change == pytest.approx(r.time - accel.time, rel=0.05)


def test_gearing_is_not_priced(car, accel):
    """The clutch locks at another axle speed: the price has the wrong sign there, so it must not be offered."""
    S = with_(car)
    S.overrides["pt:final_drive.rear_sprocket"] = car.value("pt:final_drive.rear_sprocket") - 1
    p = MP.price(accel, S)
    assert not p.reliable and "inertia" in p.why


# ------------------------------------------------------------------ the comparison
@pytest.fixture(scope="module")
def cmp():
    s = FC.Study.baseline(events=("skidpad", "autocross"))
    lam = s.value("vd.tires.lambda_mu")
    return s.compare([FC.Variant("no change", {"susp.front.lower_arm_inboard.dz": 0.0}),
                      FC.Variant("less grip", {"vd.tires.lambda_mu": 0.98 * lam}),
                      FC.Variant("1 kg", {"special.added_mass.kg": 1.0}),
                      FC.Variant("sprocket", {"pt.final_drive.rear_sprocket": 31}),
                      FC.Variant("shift time", {"pt.gearbox.upshift_time": 0.2}),
                      FC.Variant("bad", {"vd.nope": 1})])


def test_comparison_says_what_was_solved(cmp):
    t = cmp.table()
    assert t.loc["skidpad lap", "less grip"] == "solved" and t.loc["autocross lap", "1 kg"] == "priced"
    assert t.loc["autocross lap", "less grip"] == "rough"                   # 2 % grip: too large to trust as a price
    ck = cmp.checks()
    assert ck[ck.run == "less grip"].check.str.contains("rough").any()
    d = cmp.delta()
    assert abs(d.loc["autocross [s]", "no change"]) < 1e-6 and abs(d.loc["skidpad [s]", "no change"]) < 1e-6
    assert d.loc["autocross [s]", "less grip"] > 0 and d.loc["skidpad [s]", "less grip"] > 0
    assert d.loc["dynamic events total [pts]", "less grip"] < 0


def test_a_variant_without_a_lap_cannot_win(cmp):
    assert np.isnan(cmp.numeric().loc["dynamic events total [pts]", "sprocket"]) and cmp.best() != "sprocket"
    ck = cmp.checks()
    assert ck[ck.run == "sprocket"].check.str.contains("solve it").any()
    assert ck[ck.run == "shift time"].check.str.contains("no effect").any()
    assert "bad" in cmp.failed


def test_solve_runs_every_lap_that_was_not_solved(monkeypatch):
    import types
    for source, again in (("none", True), ("priced", True), ("rough", True), ("solved", False)):
        s, calls = FC.Study.baseline(events=("autocross",)), []
        v = FC.Variant("x", {"pt.final_drive.rear_sprocket": 31})
        s.cache[v.key(("autocross",))] = types.SimpleNamespace(res=types.SimpleNamespace(source={"autocross": source}), name="x")
        fake = types.SimpleNamespace(run=lambda *a: calls.append(a) or types.SimpleNamespace(name="x"))
        monkeypatch.setattr(FC.Study, "multibody", property(lambda self: fake), raising=False)
        s.run(v, how="solve")
        assert bool(calls) == again, source


def test_points_are_at_the_driven_pace(cmp):
    """The solved autocross beats the event's best time: scored as it is, every variant would tie at the maximum."""
    m = cmp.results["as built"].metrics
    assert m["autocross [s]"] < cmp.results["as built"].cfg.events.tmin_autocross and m["autocross [pts]"] < 124


# ------------------------------------------------------------------ trackside adjustment
def test_adjust_finds_and_confirms_a_quicker_setup(car):
    feats = [f for f in adjust.build_space(car.vehicle().cfg)[0] if f.path == "front.spring_rate"]
    r = adjust.optimize_event_mb(car, "skidpad", feats)
    assert r["how"] == "solved" and r["best_time"] < r["baseline_time"] - 0.05 and r["best_points"] > r["baseline_points"]
    again = MP.base(with_(car, **{k.replace(".", "__"): v for k, v in r["values"].items()}), "skidpad")
    assert again.time == pytest.approx(r["best_time"], abs=1e-6)
    assert not car.overrides                                     # the study's own setup is left as it was


def test_a_setup_that_bottoms_out_is_refused(car):
    b = MP.base(car, "autocross")
    front, rear = MP.clearance(car, b.lap)
    assert 0.03 < front < car.value("front.ride_height") and 0.06 < rear < car.value("rear.ride_height")
    feats = [f for f in adjust.build_space(car.vehicle().cfg)[0] if f.path == "front.spring_rate"]
    r = adjust.optimize_event_mb(car, "skidpad", feats, min_clearance=1.0)        # nothing clears a meter
    assert not r["values"] and r["how"] == "as set" and r["best_time"] == r["baseline_time"]


def test_compare_and_adjust_never_load_the_quasi_steady_solver():
    code = ("import sys\n"
            "import fsae_compare as FC\n"
            "from fsae_vd import adjust\n"
            "s = FC.Study.baseline(events=('skidpad', 'autocross'))\n"
            "c = s.compare([FC.Variant('a', {'vd.front.spring_rate': '300 lbf/in'})])\n"
            "assert not c.failed and len(c.summary()) == 2, c.failed\n"
            "st = s.multibody.study\n"
            "f = [x for x in adjust.build_space(st.vehicle().cfg)[0] if x.path == 'rear.spring_rate']\n"
            "adjust.optimize_event_mb(st, 'autocross', f)\n"
            "bad = [m for m in sys.modules if m.startswith('legacy.qss.')]\n"
            "assert not bad, bad\n")
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-1500:]
