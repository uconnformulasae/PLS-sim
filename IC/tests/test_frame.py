"""Spaceframe: tube extraction, beam model, torsional stiffness, effect on the load-transfer split."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "cad"))

import fsae_frame as FF                      # noqa: E402
from fsae_frame import lapsim as FL          # noqa: E402
from fsae_frame.tubes import INCH, Tube      # noqa: E402

CAD = ROOT / "data" / "cad" / "A13-17IC Spaceframe.SLDPRT"
TUBES = ROOT / "data" / "frame" / "ct17_spaceframe_tubes.csv"
HP = (ROOT / "data" / "hardpoints" / "CT17_front.csv", ROOT / "data" / "hardpoints" / "CT17_rear.csv")


def _tube(p0, p1, od=1.0 * INCH, wall=0.065 * INCH, shape="round"):
    return Tube(np.array(p0, float), np.array(p1, float), od, wall, shape)


def test_section_properties():
    t = _tube((0, 0, 0), (1, 0, 0), 0.0254, 0.00165)
    di = 0.0254 - 2 * 0.00165
    assert t.area == pytest.approx(math.pi / 4 * (0.0254 ** 2 - di ** 2))
    I, J = t.inertia
    assert I == pytest.approx(math.pi / 64 * (0.0254 ** 4 - di ** 4)) and J == pytest.approx(2 * I)
    sq = _tube((0, 0, 0), (1, 0, 0), 0.0254, 0.00124, "square")
    assert sq.area == pytest.approx(0.0254 ** 2 - (0.0254 - 0.00248) ** 2)
    assert sq.inertia[0] > t.inertia[0] * 0.8 and sq.inertia[1] > 0     # a square tube of the same size is stiffer in bending


def test_cantilever_matches_beam_theory():
    """One tube, built in at one end: tip deflection F L^3 / 3EI, twist T L / GJ, stretch F L / EA."""
    t = _tube((0, 0, 0), (0.8, 0, 0))
    fm = FF.FrameModel([_tube((0, 0, 0), (0.4, 0, 0)), _tube((0.4, 0, 0), (0.8, 0, 0))])
    assert len(fm.nodes) == 3 and len(fm.elements) == 2                 # the two pieces weld into one line
    tip = int(np.argmax(fm.nodes[:, 0]))
    root = int(np.argmin(fm.nodes[:, 0]))
    E, G = FF.STEEL_4130["E"], FF.STEEL_4130["G"]
    I, J = t.inertia
    u = fm.solve({root: range(6)}, {tip: [0, 0, 100.0, 0, 0, 0]})
    assert u[tip, 2] == pytest.approx(100.0 * 0.8 ** 3 / (3 * E * I), rel=1e-6)
    u = fm.solve({root: range(6)}, {tip: [0, 50.0, 0, 0, 0, 0]})
    assert u[tip, 1] == pytest.approx(50.0 * 0.8 ** 3 / (3 * E * I), rel=1e-6)
    u = fm.solve({root: range(6)}, {tip: [1000.0, 0, 0, 20.0, 0, 0]})
    assert u[tip, 0] == pytest.approx(1000.0 * 0.8 / (E * t.area), rel=1e-6)
    assert u[tip, 3] == pytest.approx(20.0 * 0.8 / (G * J), rel=1e-6)
    assert fm.element_energy(u).sum() == pytest.approx(0.5 * (1000.0 * u[tip, 0] + 20.0 * u[tip, 3]), rel=1e-6)


def _box_frame(diagonals=True, wall=0.065 * INCH):
    """A 1.6 x 0.5 x 0.4 m box of tubes with pickups at its eight corners."""
    X, Y, Z = (0.0, 1.6), (-0.25, 0.25), (0.1, 0.5)
    c = lambda i, j, k: (X[i], Y[j], Z[k])
    tb = []
    for i in (0, 1):
        tb += [_tube(c(i, 0, 0), c(i, 1, 0), wall=wall), _tube(c(i, 0, 1), c(i, 1, 1), wall=wall),
               _tube(c(i, 0, 0), c(i, 0, 1), wall=wall), _tube(c(i, 1, 0), c(i, 1, 1), wall=wall)]
    for j in (0, 1):
        for k in (0, 1):
            tb.append(_tube(c(0, j, k), c(1, j, k), wall=wall))
    if diagonals:
        tb += [_tube(c(0, 0, 0), c(1, 0, 1), wall=wall), _tube(c(0, 1, 1), c(1, 1, 0), wall=wall),   # sides
               _tube(c(0, 0, 0), c(1, 1, 0), wall=wall), _tube(c(0, 1, 1), c(1, 0, 1), wall=wall),   # floor, roof
               _tube(c(0, 0, 0), c(0, 1, 1), wall=wall), _tube(c(1, 0, 1), c(1, 1, 0), wall=wall)]   # bulkheads
    pk = {}
    for axle, i in (("front", 0), ("rear", 1)):
        for nm, k in (("LowFor", 0), ("UppFor", 1)):
            pk[f"{axle}_{nm}_L"] = np.array(c(i, 0, k))
            pk[f"{axle}_{nm}_R"] = np.array(c(i, 1, k))
    return FF.FrameModel(tb, pk)


def test_triangulation_and_wall_thickness_stiffen_the_frame():
    open_box, braced = _box_frame(False), _box_frame(True)
    assert open_box.connectivity() == (1, []) and braced.connectivity() == (1, [])
    k0 = open_box.torsion_test()["stiffness"]
    r = braced.torsion_test()
    assert r["work_check"] == pytest.approx(1.0, abs=1e-6)              # external work = strain energy
    assert r["stiffness"] > 8 * k0                                      # diagonals turn bending into tension
    assert sum(r["energy_by_tube"].values()) == pytest.approx(1.0)
    thick = _box_frame(True, wall=0.095 * INCH).torsion_test()["stiffness"]
    assert 1.25 < thick / r["stiffness"] < 0.095 / 0.065 * 1.02          # close to the area ratio, never above
    assert braced.torsion_test(moment=500.0)["stiffness"] == pytest.approx(r["stiffness"], rel=1e-9)   # linear


def test_mass_properties_of_a_known_frame():
    fm = _box_frame(False)
    mp = fm.mass_properties()
    L = 4 * 0.5 + 4 * 0.4 + 4 * 1.6
    assert mp["mass"] == pytest.approx(7850 * fm.tubes[0].area * L, rel=1e-9)
    assert mp["cg"] == pytest.approx([0.8, 0.0, 0.3], abs=1e-9)
    assert mp["Iyy_pitch"] > mp["Ixx_roll"] > 0 and mp["Izz_yaw"] > mp["Ixx_roll"]   # long and narrow


def test_soft_frame_pulls_the_split_towards_the_weight_distribution():
    Kf, Kr, ff = 21000.0, 18000.0, 0.47
    rigid = Kf / (Kf + Kr)
    assert FL.elastic_share_front(Kf, Kr, np.inf, ff) == pytest.approx(rigid)
    assert FL.elastic_share_front(Kf, Kr, 1e12, ff) == pytest.approx(rigid, abs=1e-6)
    assert FL.elastic_share_front(Kf, Kr, 1e-9, ff) == pytest.approx(ff, abs=1e-6)      # no frame: each end on its own
    s = [FL.elastic_share_front(Kf, Kr, k, ff) for k in (2e4, 1e5, 5e5)]
    assert ff < s[0] < s[1] < s[2] < rigid
    assert FL.roll_authority(Kf, Kr, 1e5, ff) == pytest.approx((s[1] - ff) / (rigid - ff))
    # the two ends' spring moments still add up to the whole roll moment
    Kc, Mf, Mr = 1e5, ff, 1 - ff
    D = Kf * Kr + Kc * (Kf + Kr)
    phi_f, phi_r = (Mf * (Kr + Kc) + Mr * Kc) / D, (Mr * (Kf + Kc) + Mf * Kc) / D
    assert Kf * phi_f + Kr * phi_r == pytest.approx(1.0)
    assert Kf * phi_f == pytest.approx(s[1])


def test_vehicle_uses_the_frame_stiffness():
    from fsae_vd import Vehicle, load_config
    cfg = load_config(ROOT / "configs" / "ct17_baseline.yaml")
    v = Vehicle(cfg)
    assert v.elastic_share_front() == pytest.approx(v.Kf / (v.Kf + v.Kr))            # default: rigid, as before
    soft = Vehicle(FL.with_stiffness(cfg, 500.0))
    assert soft.cfg.mass.chassis_torsional_stiffness == pytest.approx(500.0 * 180 / math.pi)
    assert abs(soft.elastic_share_front() - soft.ff) < abs(v.elastic_share_front() - v.ff)
    assert Vehicle(FL.with_stiffness(cfg, np.inf)).elastic_share_front() == pytest.approx(v.elastic_share_front())
    # swapping in a heavier, higher frame raises the car's mass and CG and keeps the rest
    old = {"mass": 28.0, "cg": np.array([0.52, 0.0, 0.36])}
    c2 = FL.swap_frame(cfg, old, {"mass": 33.0, "cg": np.array([0.52, 0.0, 0.50])})
    assert c2.mass.total == pytest.approx(cfg.mass.total + 5.0)
    assert c2.mass.cg_height > cfg.mass.cg_height
    same = FL.swap_frame(cfg, old, old)
    assert same.mass.cg_height == pytest.approx(cfg.mass.cg_height)
    assert same.mass.front_weight_fraction == pytest.approx(cfg.mass.front_weight_fraction)


def test_tube_csv_round_trip(tmp_path):
    tb = [_tube((0, 0, 0), (1, 0.2, 0.1)), _tube((1, 0.2, 0.1), (1, 0.5, 0.4), wall=0.049 * INCH, shape="square")]
    tb[1].bend, tb[1].member = True, 3
    FF.save_tubes(tb, tmp_path / "t.csv", note="test")
    back = FF.load_tubes(tmp_path / "t.csv")
    assert len(back) == 2 and back[1].shape == "square" and back[1].bend and back[1].member == 3
    assert back[0].p1 == pytest.approx(tb[0].p1) and back[1].wall == pytest.approx(tb[1].wall, abs=1e-6)
    car = FF.to_car(back)
    assert car[0].p1 == pytest.approx([-0.1, -1.0, 0.2])                 # CAD (x across, y up, z forward) -> car axes


@pytest.mark.skipif(not CAD.exists(), reason="spaceframe CAD not present")
def test_tubes_from_the_ct17_cad_match_the_saved_list():
    from sw_read import SwFile, tri_area
    mesh = next(iter(SwFile(CAD).meshes().values()))
    tb = FF.extract_tubes(mesh)
    s = FF.summary(tb)
    assert 7850 * mesh.volume() < s["mass"] < 1.08 * 7850 * mesh.volume()   # pieces overlap a little at the joints
    walls = {round(t.wall / INCH, 3) for t in tb}
    assert walls <= {0.035, 0.048, 0.049, 0.065, 0.095}                  # real tube gauges only
    assert {t.shape for t in tb} == {"round", "square"} and any(t.bend for t in tb)
    # every bit of the CAD surface lies on one of the tubes
    c, a = mesh.tris.mean(1), tri_area(mesh.tris)
    dmin = np.full(len(c), 9.0)
    for t in tb:
        d = t.p1 - t.p0
        u = d / np.linalg.norm(d)
        sp = np.clip((c - t.p0) @ u, 0, t.length)
        dmin = np.minimum(dmin, np.linalg.norm(c - t.p0 - np.outer(sp, u), axis=1) - t.od * (0.71 if t.shape == "square" else 0.5))
    assert a[dmin < 0.003].sum() / a.sum() > 0.995
    saved = FF.load_tubes(TUBES)
    assert len(saved) == len(tb) and FF.summary(saved)["mass"] == pytest.approx(s["mass"], rel=1e-4)


@pytest.mark.skipif(not TUBES.exists(), reason="tube list not present")
def test_ct17_frame_model():
    tb = FF.to_car(FF.load_tubes(TUBES))
    pk = FF.load_pickups(*HP)
    assert len(pk) == 36
    reg = FF.register(tb, pk)
    assert abs(reg["shift_x"]) < 0.015 and abs(reg["shift_z"]) < 0.015   # CAD and hard points share one datum
    assert max(reg["distance"].values()) < 0.06                          # every pickup within a tab's length of a tube
    fm = FF.FrameModel(tb, pk)
    pieces, free = fm.connectivity()
    assert pieces == 1 and len(free) <= 10
    mp = fm.mass_properties()
    assert 25 < mp["mass"] < 31 and abs(mp["cg"][1]) < 0.005 and 0.3 < mp["cg"][2] < 0.42
    tt = fm.torsion_test()
    assert tt["work_check"] == pytest.approx(1.0, abs=1e-6)
    assert 800 < tt["stiffness_per_deg"] < 4000
    u = tt["u"]                                                           # held rear pickups do not move
    rear = [n for k, n in fm.pickup_node.items() if k.startswith("rear_") and ("Low" in k or "Upp" in k)]
    assert np.abs(u[rear, :3]).max() < 1e-12
    thicker = fm.with_tubes(lambda t, i: Tube(t.p0, t.p1, t.od, t.wall * 1.3, t.shape, t.bend, t.member))
    assert thicker.torsion_test()["stiffness"] > 1.15 * tt["stiffness"]


def test_cfd_car_has_the_frame(config_path):
    from fsae_cfd.geometry.car import build_car
    if not TUBES.exists():
        pytest.skip("tube list not present")
    car = build_car(config_path)
    fr = [p for p in car.parts if p.group == "frame"]
    assert len(fr) > 100 and all(p.mesh.is_watertight() and p.mesh.volume() > 0 for p in fr)
    assert not [p for p in car.parts if p.group == "roll_hoop"]          # the CAD hoops replace the parametric one
    hi = np.max([p.mesh.bounds()[1] for p in fr], axis=0)
    lo = np.min([p.mesh.bounds()[0] for p in fr], axis=0)
    assert hi[2] == pytest.approx(1.106, abs=0.005) and lo[0] == pytest.approx(-0.596, abs=0.005)
    if not car.cad:                                                      # the CAD nose is in data/cad (local only)
        return
    nose = next(p.mesh for p in car.parts if p.name.startswith("nose"))
    assert nose.bounds()[0][0] == pytest.approx(-0.997, abs=0.003)        # nose and frame share the CAD datum
    assert nose.bounds()[0][2] == pytest.approx(0.099, abs=0.003)
