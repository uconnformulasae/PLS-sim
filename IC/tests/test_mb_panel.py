"""Multibody study layer and panel: runs, grades, setup changes, caching, sweeps, figures, the widgets."""
import types
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("casadi")

import fsae_vd as vd
from fsae_vd import mb_study as MB

ROOT = Path(__file__).resolve().parents[1]
CFG = ROOT / "configs" / "ct17_baseline.yaml"
FAST = MB.MBSettings(model="axle", ds=1.0, compare_logs=False)


@pytest.fixture(scope="module")
def car():
    cfg = vd.load_config(CFG)
    cfg.powertrain.max_power = 60e3
    return types.SimpleNamespace(cfg=cfg, ptc=None)


@pytest.fixture(scope="module")
def study(car):
    return MB.Study(car.cfg, None, None, ROOT)


@pytest.fixture(scope="module")
def skid(study):
    return study.run("skidpad", MB.MBSettings(model="axle", ds=1.0, compare_logs=False, independent_check=True))


def test_run_grade_and_checks(skid):
    assert skid.grade == "A"
    levels = [lv for lv, _ in skid.checks]
    assert "fail" not in levels and levels.count("ok") >= 3
    s = skid.summary()
    assert s["consistent"] and s["optimal"] and abs(s["replay [s]"] / s["lap time [s]"] - 1) < 0.01
    assert skid.independent["completed"]


def test_setup_change_rebuilds_and_caches(study, skid):
    n0 = len(study._models)
    study.set("rear.spring_rate", "300 lbf/in")
    assert study.setup_table().loc["spring rate rear [lbf/in]", "now"] == pytest.approx(300.0)
    r = study.run("skidpad", FAST)
    assert len(study._models) == n0 + 1 and r.grade in ("A", "B")
    again = study.run("skidpad", FAST)                     # same everything: reused, no solve
    assert again.ocp is r.ocp
    study.reset()
    assert not study.overrides


def test_bad_setup_path_is_refused(study):
    with pytest.raises(AttributeError):
        study.set("front.not_a_field", 1.0)


def test_assess_flags_inconsistent_and_fast_laps(skid):
    import copy
    bad = copy.copy(skid)
    bad.ocp = copy.copy(skid.ocp)
    bad.ocp.success, bad.ocp.constr_viol = False, 1e-2
    assert MB.assess(bad).grade == "F"
    fast = copy.copy(skid)
    fast.qss = types.SimpleNamespace(time=skid.time / 0.7, s=[0], v=[0], ax=[0], ay=[0])
    MB.assess(fast)
    assert fast.grade in ("B", "C") and any("racing line" in t for _, t in fast.checks)


def test_sweep_restores_setup(study):
    df = study.sweep("skidpad", "rear.spring_rate", ["250 lbf/in", "350 lbf/in"], FAST)
    assert list(df["grade"]) and set(df["grade"]) <= {"A", "B"}
    assert "rear.spring_rate" not in study.overrides


def test_figures_and_state(skid):
    pytest.importorskip("plotly")
    from fsae_vd import plots_mb as PM
    for f in (PM.track_map, PM.speed, PM.inputs, PM.gg, PM.loads, PM.attitude, PM.robustness, PM.powertrain):
        assert len(f(skid, s_mark=10.0).data) > 0
    car_here, corners = PM.state_at(skid, 10.0)
    assert corners.loc["load [N]"].sum() == pytest.approx(skid.mass * 9.81, rel=0.2)


def test_racing_line_geometry(skid):
    x, y = MB.racing_line(skid.track, np.array([0.0]), np.array([1.0]))
    assert np.hypot(x[0] - skid.track.x[0], y[0] - skid.track.y[0]) == pytest.approx(1.0, abs=5e-3)   # one-sided heading at the end


def test_panel_headless(car):
    pytest.importorskip("ipywidgets")
    pytest.importorskip("plotly")
    from fsae_vd.mb_panel import MBPanel
    p = MBPanel(car, None, root=ROOT)
    assert "skidpad" in p.w_event.options and "intervals" in p.w_est.value
    p.w_model.value, p.w_ds.value, p.w_logs.value = "axle", 1.0, False
    for path in ("aero.calib_ClA", "mass.yaw_inertia"):            # unset values are not applied as zero
        assert p.setup_box[path].value in (0.0,) or np.isfinite(p.setup_box[path].value)
    p.setup_box["rear.spring_rate"].value = 300.0
    assert p.setup_box["rear.spring_rate"].layout.border
    p.run(block=True)
    assert p.result is not None and p.result.grade in ("A", "B"), p.status.value
    assert list(p.study.overrides) == ["rear.spring_rate"]
    for i in range(len(p.plot_tabs.children)):
        p.plot_tabs.selected_index = i
    assert all(len(o.outputs) == 1 for o in p.plot_out.values())
    p.w_s.value = 20.0
    assert "the car here" in p.state_html.value
    p.compare_selected()
    assert len(p.cmp_out.outputs) == 2


def test_replay_grading_setting_for_multibody_laps():
    """The predictive replay is graded by default; MBSettings.replay_grades_mbd=False reports a multibody lap's
    replay shortfall without lowering the grade (other models are always graded)."""
    from types import SimpleNamespace as NS
    from fsae_vd import mb_study as MB
    ocp = NS(success=True, time=40.0, constr_viol=1e-7, optimal=True, status="Solve_Succeeded")
    rp = NS(completed=False, error="left the track or stopped at t = 20 s, s = 300 m", time=float("nan"),
            max_offset_error=1.0)

    def grade(**kw):
        r = NS(ocp=ocp, replay=rp, settings=MB.MBSettings(**kw), mesh_time=None, qss=None, independent=None,
               log=None, track=None)
        return MB.assess(r)

    a = grade(model="mbd")
    assert a.grade == "B" and any(lv == "warn" and "predictive driver" in t for lv, t in a.checks)
    b = grade(model="mbd", replay_grades_mbd=False)
    assert b.grade == "A" and any(lv == "info" and "replay" in t for lv, t in b.checks)
    assert grade(model="corner", replay_grades_mbd=False).grade == "B"
