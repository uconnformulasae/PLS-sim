"""fsae_compare: parameter catalog, applying variants, comparisons and the panel."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import fsae_compare as FC                         # noqa: E402
from fsae_compare import catalog as CAT           # noqa: E402
from fsae_vd.units import INCH, LBF               # noqa: E402


@pytest.fixture(scope="module")
def study():
    from fsae_vd import notebook_utils as nu
    return FC.Study.baseline(ROOT, nu.load_track_set("ic_2026"), events=("skidpad", "autocross"), model="quasi-steady")


# ------------------------------------------------------------------ catalog
def test_every_subsystem_builds_and_keys_are_unique():
    for name in FC.SUBSYSTEMS:
        ps = FC.subsystem(name)
        keys = [p.key for p in ps]
        assert ps and len(keys) == len(set(keys)), name


def test_display_units_round_trip():
    p = next(p for p in FC.subsystem("springs_dampers_arb") if p.key == "vd.front.spring_rate")
    assert p.unit == "lbf/in"
    assert p.from_display(350) == pytest.approx(350 * LBF / INCH)
    assert p.to_display(350 * LBF / INCH) == pytest.approx(350)
    s = next(p for p in FC.subsystem("suspension_geometry") if p.key == "susp.front.lower_arm_inboard.dz")
    assert s.from_display(-10) == -10          # suspension values stay in mm


def test_all_params_covers_both_configs():
    keys = {p.key for p in FC.all_params()}
    assert {"vd.front.spring_rate", "pt.final_drive.rear_sprocket", "vd.sim.ds", "pt.cooling.ua_ref"} <= keys
    assert FC.find("sprocket")


def test_lap_effect_marks_dampers():
    p = next(p for p in FC.subsystem("springs_dampers_arb") if p.key == "vd.front.damping_ratio_bump")
    assert "NO LAP EFFECT" in p.note


# ------------------------------------------------------------------ applying changes
def test_build_applies_every_kind_of_change(study):
    v = FC.Variant("mix", {"vd.front.spring_rate": "300 lbf/in", "pt.final_drive.rear_sprocket": 31,
                           "vd.aero.components.front_wing.ground_clearance": "3.5 in",
                           "special.added_mass.kg": 2.0, "special.frame_stiffness": 1e5,
                           "susp.front.lower_arm_inboard.dz": -10})
    cfg, ptc, D = FC.build(study.car, v)
    assert cfg.front.spring_rate == pytest.approx(300 * LBF / INCH)
    assert ptc.final_drive.rear_sprocket == 31
    assert cfg.aero.components["front_wing"]["ground_clearance"] == pytest.approx(3.5 * INCH)
    assert cfg.mass.total == pytest.approx(study.car.cfg.mass.total + 2.0, abs=0.01)   # + the shorter links
    assert cfg.mass.chassis_torsional_stiffness == pytest.approx(1e5)
    D0 = FC.build(study.car, FC.Variant("base", {}))[2]
    assert D.point("front", "CHAS_LowFor")[2] == pytest.approx(D0.point("front", "CHAS_LowFor")[2] - 10)
    assert study.car.cfg.front.spring_rate != cfg.front.spring_rate           # the car as built is untouched


def test_unknown_key_fails_that_variant_only(study):
    cmp = study.compare([FC.Variant("bad", {"vd.nope": 1}), FC.Variant("ok", {"vd.front.spring_rate": "300 lbf/in"})])
    assert "bad" in cmp.failed and "ok" in cmp.results and "as built" in cmp.results


# ------------------------------------------------------------------ comparing
def test_compare_ranks_and_caches(study):
    vs = [FC.Variant("LCA down", {"susp.front.lower_arm_inboard.dz": -10}),
          FC.Variant("grip -5 %", {"vd.tires.lambda_mu": 0.95 * study.value("vd.tires.lambda_mu")})]
    cmp = study.compare(vs)
    s = cmp.summary("skidpad [s]")
    assert s.index[0] != "grip -5 %"                                       # less grip is never best
    assert cmp.best("skidpad [s]", include_reference=True) == s.index[0]
    d = cmp.delta()
    assert d.loc["skidpad [s]", "grip -5 %"] > 0
    n = len(study.cache)
    study.compare(vs)
    assert len(study.cache) == n                                           # nothing re-run


def test_sweep_and_panel(study):
    sw = study.sweep("vd.front.spring_rate", ["250 lbf/in", "350 lbf/in"])
    assert len(sw.sweep_table()) == 2
    pytest.importorskip("ipywidgets")
    pn = FC.ComparePanel(study, "springs_dampers_arb", n_variants=2)
    pn.vals[0]["vd.front.spring_rate"] = 300.0
    pn.names[0] = "300"
    vs = pn.variants()
    assert vs[0].changes == {"vd.front.spring_rate": pytest.approx(300 * LBF / INCH)} and vs[1].changes == {}
    pn.set_variants([FC.Variant("a", {"pt.final_drive.rear_sprocket": 30})])   # a key from another subsystem becomes a row
    assert any(p.key == "pt.final_drive.rear_sprocket" for p in pn.params)
    assert pn.variants()[0].changes == {"pt.final_drive.rear_sprocket": 30}
