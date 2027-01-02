"""Track format: boundaries, elevation / banking / grip, builders, files, and the optimizer's use of
per-station limits."""
from pathlib import Path

import numpy as np
import pytest

from fsae_vd.track import (Track, boundaries_from_lines, circle, from_boundaries, from_csv, from_xy,
                           lateral_offset, straight)


def _ring(r, n=400, ccw=True):
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    if not ccw:
        th = -th
    return np.c_[r * np.cos(th), r * np.sin(th)]


def test_plain_track_unchanged():
    tr = circle(9.125)
    assert not tr.has_boundaries and tr.is_flat and tr.grade is None
    lo, hi = tr.n_limits(tr.s, clearance=0.7, half_width=1.5)
    assert np.allclose(hi, 0.8) and np.allclose(lo, -0.8)
    with pytest.raises(ValueError):
        tr.n_limits(tr.s)


def test_width_surface_and_validation():
    tr = straight(50.0).with_width(2.0, 1.0).with_surface(z=np.linspace(0, 1, 101), bank=0.02, grip=0.9)
    assert tr.has_boundaries and not tr.is_flat
    assert np.allclose(tr.grade, 0.02)
    lo, hi = tr.n_limits([0.0, 25.0], clearance=0.5)
    assert np.allclose(hi, 1.5) and np.allclose(lo, -0.5)
    lo, hi = tr.n_limits([10.0], clearance=1.8)              # narrower than the car: both on the middle
    assert lo[0] == pytest.approx(hi[0]) == pytest.approx(0.5)
    xl, yl, xr, yr = tr.edges()
    assert np.allclose(yl, 2.0) and np.allclose(yr, -1.0)
    with pytest.raises(ValueError):
        straight(10.0).with_width(np.ones(3))
    with pytest.raises(ValueError):
        Track("t", tr.s, tr.kappa, w_left=np.ones(tr.s.size))
    with pytest.raises(ValueError):
        straight(10.0).with_surface(grip=0.0)


def test_from_boundaries_ring():
    # counter-clockwise: the inner edge is on the left. pos_sigma: how closely the smoothed middle follows the points
    tr = from_boundaries(_ring(8.0), _ring(11.0), ds=0.5, pos_sigma=0.01, name="ring")
    assert tr.closed
    assert tr.length == pytest.approx(2 * np.pi * 9.5, rel=0.01)
    assert np.allclose(tr.kappa, 1 / 9.5, rtol=0.03)                         # also at the ends (wrapped smoothing)
    assert np.allclose(tr.w_left, 1.5, atol=0.03) and np.allclose(tr.w_right, 1.5, atol=0.03)
    with pytest.raises(ValueError):
        from_boundaries(_ring(11.0), _ring(8.0))                            # edges swapped


def test_from_boundaries_cones_varying_width():
    x = np.arange(0.0, 60.1, 5.0)                                           # cones every 5 m
    left = np.c_[x, 1.5 + 1.5 * (x > 29)]                                   # 3 m wide, then 4.5 m
    right = np.c_[x, np.full_like(x, -1.5)]
    tr = from_boundaries(left, right, name="gate")
    assert not tr.closed
    w = tr.w_left + tr.w_right
    assert w[tr.s < 20].mean() == pytest.approx(3.0, abs=0.05)
    assert w[tr.s > 45].mean() == pytest.approx(4.5, abs=0.05)
    xl, yl, xr, yr = tr.edges()                                             # edges stay inside the cone lines
    assert yl.max() <= 3.0 + 0.05 and yr.min() >= -1.5 - 0.05


def test_lateral_offset_and_envelope():
    tr = circle(10.0, 0.25)
    th = np.linspace(0, 2 * np.pi, 300)
    lines = [((10 - d) * np.sin(th), 10 - (10 - d) * np.cos(th)) for d in (-0.8, 0.0, 0.5)]   # d + = left (inside)
    s, n = lateral_offset(tr, *lines[2])
    assert np.allclose(n, 0.5, atol=0.01)
    b = boundaries_from_lines(tr, lines, car_half_width=0.7)
    assert np.allclose(b.w_left, 1.2, atol=0.02) and np.allclose(b.w_right, 1.5, atol=0.02)


def test_csv_round_trip_and_columns(tmp_path):
    tr = from_boundaries(_ring(8.0), _ring(11.0), name="ring").with_surface(z=0.0, bank=0.03, grip=0.95)
    back = from_csv(tr.to_csv(tmp_path / "ring.csv"))
    assert back.closed and back.has_boundaries
    for f in ("kappa", "w_left", "w_right", "bank", "grip"):
        assert np.allclose(getattr(back, f), getattr(tr, f)[: back.s.size], atol=1e-4)
    # x, y points with a total width, banking in degrees and a grade (racetrack-database style header)
    x = np.linspace(0, 100, 201)
    p = tmp_path / "hill.csv"
    p.write_text("# x_m,y_m,w_tr_right_m,w_tr_left_m,bank_deg,grade_pct\n"
                 + "\n".join(f"{v},0,1.5,2.5,2.0,5.0" for v in x))
    h = from_csv(p)
    assert np.allclose(h.w_left, 2.5) and np.allclose(h.w_right, 1.5)
    assert np.allclose(h.bank, np.radians(2.0)) and np.allclose(h.grade, 0.05, atol=1e-3)
    assert not h.is_flat and not h.closed


def test_existing_track_files_still_load():
    d = Path(__file__).resolve().parents[1] / "data" / "tracks" / "ic_tracks2026"
    tr = from_csv(d / "autocross_2026.csv")
    assert tr.length > 600 and tr.x is not None
    # the cone corridor (tools/tracks/track_from_logs.py): at least the car + margin everywhere, a few meters typically
    # (narrow on the inside of the corners: the apex cone is at the drivers' line)
    w = np.asarray(tr.w_left) + np.asarray(tr.w_right)
    assert tr.has_boundaries and w.min() >= 2.0 and 2.3 < np.median(w) < 6.0
    for name in ("endurance_2026_full_site.csv", "endurance_2026_backstretch.csv"):   # FSAE rules: 4.5 m minimum
        e = from_csv(d / name)
        assert e.closed and np.allclose(np.asarray(e.w_left) + np.asarray(e.w_right), 4.5)


# ------------------------------------------------------------------ optimizer
def test_ocp_follows_track_boundaries():
    ca = pytest.importorskip("casadi")
    import fsae_vd as vd
    from fsae_vd.chassis_sym import ChassisModel
    from fsae_vd.ocp import LapOCP, OCPOptions, drive_limit_for
    from fsae_vd.powertrain_sym import PowertrainSym
    cfg = vd.load_config(Path(__file__).resolve().parents[1] / "configs" / "ct17_baseline.yaml")
    cfg.powertrain.max_power = 60e3
    veh = vd.Vehicle(cfg)
    model = drive_limit_for(ChassisModel(veh), PowertrainSym.from_vehicle(veh))
    base = circle(cfg.events.skidpad_radius, 0.25)
    qss = vd.solve(base, veh, veh.ggv(n_v=20, n_ay=10), flying=True)
    clear = 0.5 * max(veh.tf, veh.tr) + 0.10
    # room on the inside (left) over the first half of the lap only, none on the outside
    wl = np.where(base.s < 0.5 * base.length, clear + 0.6, clear + 0.1)
    tr = base.with_width(wl, clear + 0.05)
    o = LapOCP(model, tr, OCPOptions(ds=1.0, half_width=3.0))
    assert o.track_bounds
    r = o.solve(qss)
    assert r.success
    df = r.df
    assert (df["n"] <= df["n_max"] + 1e-6).all() and (df["n"] >= df["n_min"] - 1e-6).all()
    first, second = df[df["s"] < 0.4 * tr.length], df[df["s"] > 0.6 * tr.length]
    assert first["n"].max() > 0.4 and second["n"].max() <= 0.1 + 1e-6
    assert first["n_max"].iloc[0] == pytest.approx(0.6) and second["n_max"].iloc[-1] == pytest.approx(0.1, abs=0.02)
    # the constant half width is used when the track's own limits are switched off
    o2 = LapOCP(model, tr, OCPOptions(ds=2.0, half_width=1.5, use_track_bounds=False))
    assert not o2.track_bounds and o2.n_max == pytest.approx(1.5 - clear)
    # banking / grip in the track reach the model (tests/test_road.py), and the result says so
    o3 = LapOCP(model, tr.with_surface(bank=0.05, grip=0.9), OCPOptions(ds=5.0))
    assert o3.use_road and any("road from the track" in n for n in o3.notes)
    assert not o.use_road
