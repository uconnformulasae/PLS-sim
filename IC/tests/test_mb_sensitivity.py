"""Setup slopes on the multibody models."""
import numpy as np
import pytest

pytest.importorskip("casadi")
from fsae_vd import mb_sensitivity as MS
from fsae_vd.mb_study import MBSettings


def test_predict_counts_ranges_and_unknowns():
    lib = {"autocross": {"time": 40.0, "model": "mbd", "reach": 2.0, "slopes": {"mass.mass_no_driver": {"setting": "m", "value": 200.0, "step": 1.0, "slope": 0.05}}}}
    p = MS.predict(lib, "autocross", {"mass.mass_no_driver": 201.0, "front.spring_rate": 1.0})
    assert p["time"] == pytest.approx(40.05) and p["unknown"] == ["front.spring_rate"] and not p["outside"]
    assert MS.predict(lib, "autocross", {"mass.mass_no_driver": 205.0})["outside"] == ["mass.mass_no_driver"]


def test_skidpad_slopes_have_the_right_sign():
    from fsae_vd.golden import golden_study
    S = golden_study()
    st = MBSettings(model="axle", ds=1.0, replay=False, compare_logs=False)
    lap = S.run("skidpad", st)
    t = MS.table(S, st, lap, "skidpad", paths=("tires.lambda_mu", "mass.cg_height"))
    assert t.error.eq("").all()
    assert t.slope["tires.lambda_mu"] < 0 < t.slope["mass.cg_height"]
    lam = S.value("tires.lambda_mu")                            # time ~ 1 / sqrt(grip) on a circle
    assert t.slope["tires.lambda_mu"] == pytest.approx(-0.5 * lap.time / lam, rel=0.15)


def test_lagrangian_slope_matches_solving_again():
    """The slope at a solved lap against two more solves: 30 m from rest on the axle model."""
    from fsae_vd.golden import golden_study
    from fsae_vd.ocp import LapOCP, OCPOptions, lap_sensitivity
    from fsae_vd.driver_guess import plan_profile
    from fsae_vd.track import straight
    tr, st = straight(30.0, 0.5), MBSettings(model="axle")

    def make(d, solver=False):
        S = golden_study()
        S.set("mass.mass_no_driver", S.value("mass.mass_no_driver") + d)
        return LapOCP(S.model(st), tr, OCPOptions(ds=2.0, half_width=0.05, v0=3.0, build_solver=solver))
    o = make(0.0, True)
    r = o.solve(profile=plan_profile(o.model, tr, v0=3.0))
    assert r.success
    g = lap_sensitivity(r, make, 4.0)
    a, b = make(4.0, True).solve(guess=r), make(-4.0, True).solve(guess=r)
    assert a.success and b.success and g > 0
    assert g == pytest.approx((a.time - b.time) / 8.0, rel=0.10)


def test_improve_keeps_only_moves_the_lap_confirms():
    """A CG height and a cornering-aero range on the steady circle: both ends are known (lowest CG, most downforce)."""
    from fsae_vd.golden import golden_study
    S = golden_study()
    st = MBSettings(model="axle", ds=1.0, replay=False, compare_logs=False)
    h = S.value("mass.cg_height")
    r = MS.improve(S, st, "skidpad", space={"mass.cg_height": (h - 0.012, h + 0.012)}, rounds=4)
    assert r["values"]["mass.cg_height"] == pytest.approx(h - 0.012)
    assert r["time"] < r["start_time"] and r["history"].kept.any()
    assert S.value("mass.cg_height") == h                       # the study keeps its own setup
    assert r["history"].gained[0] == pytest.approx(r["history"].promised[0], rel=0.2)


def test_improve_walks_the_parts_the_car_has():
    from fsae_vd.golden import golden_study
    space = MS.adjustable(golden_study())
    assert {"front.spring_rate", "rear.spring_rate"} <= set(space)
    v = sorted(space["front.spring_rate"])
    assert MS._move(v[1], v, v[1] + 1.0) == v[2] and MS._move(v[-1], v, v[-1] + 1.0) == v[-1]


def test_site_run_carries_the_multibody_prediction():
    """web/bridge: a live run returns the stored multibody laps moved by their slopes, and says when an input is out of range."""
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parents[2]
    lib = root / "IC" / "data" / "mb" / "ic_sensitivity.json"
    if not lib.exists():
        pytest.skip("no multibody library exported")
    import json
    e = json.loads(lib.read_text())["events"]["skidpad"]
    s = e["slopes"]["mass.mass_no_driver"]
    sys.path.insert(0, str(root / "web" / "bridge"))
    import lapsim_web as w
    r = w.run("ic", {"vehicle:mass.mass_no_driver": s["value"] + s["step"]}, events=("skidpad",), detail=False)["multibody"]
    assert r["events"]["skidpad"]["time_s"] == pytest.approx(e["time"] + s["slope"] * s["step"], abs=1e-4)
    assert not r["events"]["skidpad"]["outside"] and not r["events"]["skidpad"]["unknown"]
    far = w.mb_predict("ic", {"vehicle:mass.mass_no_driver": s["value"] + 10 * s["step"]})
    assert far["events"]["skidpad"]["outside"] == ["mass.mass_no_driver"]
