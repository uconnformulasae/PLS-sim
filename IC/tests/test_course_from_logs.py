"""tools/tracks/course_from_logs.py: a closed course from logged GPS laps, named by the test date."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "tracks"))


def _oval_log(path, laps=3, hz=10.0, v=15.0, noise=0.5, gap=None, seed=0):
    """A RaceStudio-style CSV of `laps` laps round a 2 x 120 m straights + R30 ends course with a slalom on one
    straight (length known), GPS noise `noise` m, optional GPS gap (lap phase a..b) on every lap."""
    rng = np.random.default_rng(seed)
    s = np.arange(0, 2 * 120 + 2 * np.pi * 30, 0.05)
    L = s[-1]
    x, y = np.empty_like(s), np.empty_like(s)
    for i, si in enumerate(s):
        if si < 120:
            x[i], y[i] = si, 2.0 * np.sin(2 * np.pi * si / 30.0)          # slalom, 2 m amplitude, 30 m period
        elif si < 120 + np.pi * 30:
            a = (si - 120) / 30
            x[i], y[i] = 120 + 30 * np.sin(a), 30 - 30 * np.cos(a)
        elif si < 240 + np.pi * 30:
            x[i], y[i] = 120 - (si - 120 - np.pi * 30), 60
        else:
            a = (si - 240 - np.pi * 30) / 30
            x[i], y[i] = -30 * np.sin(a), 30 + 30 * np.cos(a)
    seg = np.hypot(np.diff(x), np.diff(y))
    sp = np.r_[0, np.cumsum(seg)]
    true_len = sp[-1] + np.hypot(x[0] - x[-1], y[0] - y[-1])
    t = np.arange(0, laps * true_len / v, 1 / hz)
    d = (v * t) % true_len
    X, Y = np.interp(d, sp, x), np.interp(d, sp, y)
    X += rng.normal(0, noise, X.size); Y += rng.normal(0, noise, Y.size)
    lat0, lon0, R = 42.0, -84.0, 6378137.0
    lat = lat0 + np.degrees(Y / R)
    lon = lon0 + np.degrees(X / (R * np.cos(np.radians(lat0))))
    ok = np.ones(t.size, bool)
    if gap:
        ph = d / true_len
        ok = ~((ph > gap[0]) & (ph < gap[1]))
    rows = ['"Format","AiM CSV File"', '"Date","05/16/2026"', "",
            '"Time","GPS Latitude","GPS Longitude","GPS Speed","InlineAcc"', '"s","deg","deg","m/s","g"']
    for i in range(t.size):
        la, lo = (f"{lat[i]:.9f}", f"{lon[i]:.9f}") if ok[i] else ("", "")
        rows.append(f"{t[i]:.2f},{la},{lo},{v:.3f},0")
    Path(path).write_text("\n".join(rows) + "\n")
    return true_len


@pytest.mark.parametrize("gap", [None, (0.60, 0.72)])   # 0.12 of a 428 m lap: a 51 m hole
def test_course_length_and_fit(tmp_path, gap):
    import course_from_logs as C
    true_len = _oval_log(tmp_path / "run.csv", gap=gap)
    tr, logs, info = C.build([tmp_path / "run.csv"])
    assert len(logs[0]["laps"]) >= 2
    assert tr.length == pytest.approx(true_len, rel=0.03)
    assert info["rms_offset_m"] < 1.0
    assert bool(info["holes"]) == (gap is not None)        # a gap every lap leaves a hole it reports


def test_dated_name(tmp_path):
    import course_from_logs as C
    _oval_log(tmp_path / "run.csv")
    out = C.main([str(tmp_path / "run.csv"), "--out", str(tmp_path / "x.csv")])
    assert out.exists()
    import fsae_vd as vd
    assert C.log_date(vd.load_log(tmp_path / "run.csv"), tmp_path / "run.csv") == "2026-05-16"
