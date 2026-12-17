"""Penalties: cone / off-course seconds, DNF and points deductions, applied before scoring."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fsae_vd import penalties as P               # noqa: E402
from fsae_vd.scoring import points               # noqa: E402

TMIN = {"acceleration": 4.126, "skidpad": 4.878, "autocross": 39.031, "endurance": 1420.853}
RAW = {"acceleration": 4.458, "skidpad": 5.091, "autocross": 40.508, "endurance": 1420.853}


def test_no_penalties_matches_scoring():
    r = P.apply(RAW, [], TMIN, {"efficiency": 35.8})
    for e, t in RAW.items():
        assert r["points"][e] == pytest.approx(points(e, t, TMIN[e]))
    assert r["total"] == pytest.approx(sum(r["points"].values()))


def test_default_seconds_by_event():
    assert P.seconds({"event": "autocross", "kind": "cone", "count": 2}) == 4.0
    assert P.seconds({"event": "skidpad", "kind": "cone", "count": 2}) == 0.5
    assert P.seconds({"event": "endurance", "kind": "off_course"}) == 20.0
    assert P.seconds({"event": "endurance", "kind": "cone", "count": 3, "seconds": 1.5}) == 4.5   # team's own magnitude
    with pytest.raises(ValueError):
        P.seconds({"event": "acceleration", "kind": "off_course"})      # no default: OC in accel is a DNF run


def test_time_penalties_lower_points():
    pen = [{"event": "autocross", "kind": "cone", "count": 1}, {"event": "endurance", "kind": "off_course", "count": 1}]
    r = P.apply(RAW, pen, TMIN)
    assert r["times"]["autocross"] == pytest.approx(42.508)
    assert r["times"]["endurance"] == pytest.approx(1440.853)
    assert r["points"]["autocross"] == pytest.approx(points("autocross", 42.508, TMIN["autocross"]))
    assert r["points"]["autocross"] < points("autocross", RAW["autocross"], TMIN["autocross"])


def test_dnf_and_deductions():
    pen = [{"event": "endurance", "kind": "dnf"}, {"event": "overall", "kind": "points", "points": 10},
           {"event": "skidpad", "kind": "points", "points": 5}]
    r = P.apply(RAW, pen, TMIN, {"efficiency": 35.8, "design": 120})
    assert r["times"]["endurance"] is None and r["points"]["endurance"] == 0 and r["points"]["efficiency"] == 0
    assert r["points"]["skidpad"] == pytest.approx(points("skidpad", RAW["skidpad"], TMIN["skidpad"]) - 5)
    assert r["total"] == pytest.approx(sum(r["points"].values()) - 10)


def test_unknown_kind():
    with pytest.raises(ValueError):
        P.seconds({"event": "autocross", "kind": "speeding"})


def test_dnf_keeps_officials_points_and_dna_scores_zero():
    pen = [{"event": "endurance", "kind": "dnf", "laps_done": 6, "laps_total": 10, "time_s": 799.949, "points": 15},
           {"event": "acceleration", "kind": "dna"}]
    r = P.apply(RAW, pen, TMIN, {"efficiency": 34.1})
    assert r["points"]["endurance"] == 15 and r["points"]["efficiency"] == 34.1
    assert r["points"]["acceleration"] == 0 and r["times"]["acceleration"] is None and r["times"]["endurance"] is None
