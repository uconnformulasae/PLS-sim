"""The 2026 endurance course is what tools/tracks/course_from_map.py makes of the organizers' map (IC/data/tracks/trackpdfs)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.spatial import cKDTree

pytest.importorskip("PIL")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "tracks"))
import course_from_map as M  # noqa: E402

needs_map = pytest.mark.skipif(not M.MAP.exists(), reason="the organizers' map is not in git")


@needs_map
def test_map_course_is_the_drawn_line():
    P, scale = M.trace()
    assert scale == pytest.approx((0.768, 0.767), abs=0.002)              # 100 ft grid in both directions
    df, info = M.course(moves=None)
    assert info["drawn"] == pytest.approx(2176, abs=3)
    d = cKDTree(M.respace(df[["x_m", "y_m"]].to_numpy()[:-1], 0.1)).query(P)[0]
    assert np.median(d) < 0.3 and np.percentile(d, 95) < 0.8              # within a pixel of the drawing


@needs_map
def test_course_file_is_the_map_with_the_gyro_correction():
    old, moves = pd.read_csv(M.OUT), pd.read_csv(M.MOVES)
    df, info = M.course()
    assert info["length"] == pytest.approx(old["s_m"].iloc[-1], abs=0.5)  # building it again changes nothing
    xy = lambda f: f[["x_m", "y_m"]].to_numpy()[:-1]
    assert cKDTree(M.respace(xy(old), 0.1)).query(xy(df))[0].max() < 0.1
    off = cKDTree(M.respace(xy(M.course(moves=None)[0]), 0.1)).query(xy(df))[0]
    assert off.max() == pytest.approx(moves["move_left_m"].abs().max(), abs=0.3) and off.max() < 2.5
    assert np.median(off) < 0.3                                           # most of the course stays as drawn
    assert np.abs(old["curvature_1pm"]).max() <= 1 / M.MIN_RADIUS + 1e-6
    assert np.hypot(old["x_m"].iloc[-1] - old["x_m"].iloc[0], old["y_m"].iloc[-1] - old["y_m"].iloc[0]) < 1e-6


def test_gyro_correction_finds_the_curvature_of_moved_cones():
    """A made-up course whose cones stand 1.5 m off its map: the fit finds their curvature. It is held to the map, so it moves the
    line only part of the way, and a pass placed 4 m wrong costs some of the gain, not all of it."""
    import course_from_gyro as C
    a = np.arange(0, 2 * np.pi, 0.01)
    X = M.respace(60 * np.c_[np.cos(a), 0.8 * np.sin(a)], 0.5)
    s = np.arange(len(X) + 1) * float(np.hypot(*(np.roll(X, -1, 0) - X).T).mean())
    ln = C.Line(pd.DataFrame({"s_m": s, "x_m": np.r_[X[:, 0], X[0, 0]], "y_m": np.r_[X[:, 1], X[0, 1]]}))
    true = 1.5 * np.exp(-((ln.s - 150) / 8) ** 2)
    g, there = np.arange(100.0, 200.0), (ln.s > 110) & (ln.s < 190)
    at = np.linspace(100, 200, 20)
    fixes = np.c_[np.zeros(20), at, np.interp(at, ln.s, true)]
    err = lambda d: np.sqrt(np.mean((ln.seen(d) - ln.seen(true))[there] ** 2))
    for wrong, left in ((0.0, 0.15), (-4.0, 0.6)):
        d = C.fit(ln, [(g, ln.at(ln.seen(true), g)), (g + wrong, ln.at(ln.seen(true), g))], fixes)
        assert err(d) < left * err(0 * d)
        assert 0.75 < d.max() < 1.5
        assert np.abs(d[(ln.s < 80) | (ln.s > 220)]).max() < 0.1          # no gyro there: the map stays


def test_straighten_keeps_a_circle_and_its_lane():
    a = np.arange(0, 2 * np.pi, 0.02)
    C = 25 * np.c_[np.cos(a), np.sin(a)]
    wavy = (25 + 0.2 * np.sin(12 * a))[:, None] * np.c_[np.cos(a), np.sin(a)]
    bend = lambda X: float(np.sum(M.curvature(X)[2] ** 2 * M.curvature(X)[0]))
    X = M.straighten(wavy, 0.25)
    assert np.abs(np.hypot(*X.T) - 25).max() < 0.46
    assert bend(X) < 1.02 * bend(M.respace(C, 2.0)) < bend(M.respace(wavy, 2.0))
