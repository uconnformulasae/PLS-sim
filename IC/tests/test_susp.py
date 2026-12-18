"""Suspension design editor, link statics and the design -> lap-simulation path (fsae_susp)."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import fsae_vd as vd                              # noqa: E402
import fsae_susp as SU                            # noqa: E402
from fsae_vd import hardpoints as hp              # noqa: E402
from fsae_vd.axlemodel import AxleModel           # noqa: E402


@pytest.fixture(scope="module")
def cfg():
    return vd.load_config(ROOT / "configs" / "ct17_baseline.yaml")


@pytest.fixture()
def D(cfg):
    return SU.SuspensionDesign.from_config(cfg)


def _mr(axle):
    """damper shortening per wheel bump, by differencing the linkage."""
    c, h = axle.corner(), 1e-4
    return -(c.solve(h).damper_len - c.solve(-h).damper_len) / (2 * h)


def test_written_file_reads_back_the_same(D, cfg, tmp_path):
    for which in ("front", "rear"):
        f = SU.write_optimumk(D.axle(which), tmp_path / f"{which}.csv")
        a, b = hp.load_optimumk_csv(getattr(cfg, which).hardpoint_file), hp.load_optimumk_csv(f)
        assert set(a["points"]) == set(b["points"])
        assert max(np.abs(a["points"][k] - b["points"][k]).max() for k in a["points"]) < 1e-9
        assert a["wheel"] == b["wheel"] and a["attach"] == b["attach"]


def test_unchanged_design_is_the_same_car(D, cfg, tmp_path):
    c2 = D.to_config(cfg, workdir=tmp_path)
    assert c2.geometry.wheelbase == pytest.approx(cfg.geometry.wheelbase, abs=1e-9)
    assert c2.geometry.track_front == pytest.approx(cfg.geometry.track_front, abs=1e-9)
    assert c2.mass.total == pytest.approx(cfg.mass.total) and c2.mass.cg_height == pytest.approx(cfg.mass.cg_height)
    for which in ("front", "rear"):
        a, b = AxleModel(cfg, which).summary(), AxleModel(c2, which).summary()
        for k in ("rc_static_in", "fvsa_in", "kpi_deg", "motion_ratio_wheel_per_damper", "static_camber_deg"):
            assert b[k] == pytest.approx(a[k], rel=1e-9, abs=1e-9)


def test_links_hold_the_wheel_in_equilibrium(D):
    """Sum of the link forces on the upright = minus the applied force, and no net moment."""
    for which in ("front", "rear"):
        c = D.axle(which).corner()
        p = c.solve(0.012)
        Fp, Fc = np.array([-900.0, -1500.0, 2200.0]), np.array([400.0, 0.0, 0.0])
        T = SU.link_forces(c, p, Fp, Fc)
        from fsae_susp.loads import _link_geometry, LINK_NAMES
        F = sum(T[n] * d for n, (_, d) in zip(LINK_NAMES, _link_geometry(c, p)))
        M = sum(T[n] * np.cross(q, d) for n, (q, d) in zip(LINK_NAMES, _link_geometry(c, p)))
        assert F + Fp + Fc == pytest.approx(np.zeros(3), abs=1e-6)
        assert M + np.cross(p.cp, Fp) + np.cross(p.wc, Fc) == pytest.approx(np.zeros(3), abs=1e-6)


def test_damper_force_matches_the_motion_ratio(D):
    """Virtual work: damper force = wheel load x (wheel travel / damper travel). The statics and
    the kinematics are solved separately, so this checks one against the other."""
    for which in ("front", "rear"):
        ax = D.axle(which)
        c = ax.corner()
        T = SU.link_forces(c, c.solve(0.0), (0.0, 0.0, 1000.0))
        assert T["pull/push rod"] > 0                                  # CT17: pull rods, in tension
        assert T["damper"] == pytest.approx(1000.0 / _mr(ax), rel=0.01)


def test_rod_on_the_lower_arm_is_a_push_rod_and_statics_still_agree(D):
    P = D.front.points
    out = P["UPRI_LowPnt"] + 0.2 * (0.5 * (P["CHAS_LowFor"] + P["CHAS_LowAft"]) - P["UPRI_LowPnt"])
    D.set_rod("front", rod_type="push", attach="lower", outboard=out * 1e3)
    D.set_point("front", "ROCK_RodPnt", P["ROCK_RodPnt"] * 1e3 + np.array([0.0, 0.0, 120.0]))
    D.move("front", ["CHAS_RocPiv", "CHAS_RocAxi"], dz=120)
    D.move("front", ["ROCK_CoiPnt", "CHAS_AttPnt"], dz=120)
    c = D.front.corner()
    assert c.rod_on == "lower"
    T = SU.link_forces(c, c.solve(0.0), (0.0, 0.0, 1000.0))
    assert T["pull/push rod"] < 0                                      # compression
    assert abs(T["damper"]) == pytest.approx(1000.0 / abs(_mr(D.front)), rel=0.01)


def test_point_edits_and_units(D):
    z0 = D.point("front", "UPRI_UppPnt")[2]
    D.move("front", "UPRI_UppPnt", dz="0.5 in")
    assert D.point("front", "UPRI_UppPnt")[2] == pytest.approx(z0 + 12.7)
    D.set_point("rear", "CHAS_LowFor", [-1451.7, 233.6, "5.5 in"])
    assert D.point("rear", "CHAS_LowFor") == pytest.approx([-1451.7, 233.6, 139.7])
    with pytest.raises(KeyError):
        D.move("front", "NOT_A_POINT", dz=1)
    ch = D.changes(SU.SuspensionDesign.from_config(vd.load_config(ROOT / "configs" / "ct17_baseline.yaml")))
    assert set(ch["item"]) == {"UPRI_UppPnt", "CHAS_LowFor"}


def test_upright_kpi_and_caster(D, cfg, tmp_path):
    D.set_upright("front", kpi_deg=12.0, caster_deg=6.0)
    s = AxleModel(D.to_config(cfg, workdir=tmp_path), "front").summary()
    assert s["kpi_deg"] == pytest.approx(12.0, abs=1e-3) and s["caster_deg"] == pytest.approx(6.0, abs=1e-3)   # files hold 0.001 mm


def test_arm_angle_changes_loads_not_motion(D, cfg, tmp_path):
    base = AxleModel(D.to_config(cfg, workdir=tmp_path), "front")
    T0 = SU.load_case(D, "front", fx_brake=-2000.0, fz=1500.0)
    D.set_arm_angle("front", "lower", 55.0)
    assert D.arm_angle("front", "lower") == pytest.approx(55.0, abs=1e-6)
    new = AxleModel(D.to_config(cfg, workdir=tmp_path), "front")
    assert new.k.camber == pytest.approx(base.k.camber, abs=1e-4)       # same pivot axis -> same wheel motion
    assert float(new.rc(0.0)) == pytest.approx(float(base.rc(0.0)), abs=1e-6)
    T1 = SU.load_case(D, "front", fx_brake=-2000.0, fz=1500.0)
    assert abs(T1["lower arm, front leg"]) < abs(T0["lower arm, front leg"])   # a wider base carries braking with less force


def test_rocker_edits(D):
    r0 = D.rocker("front")
    mr0 = _mr(D.front)
    D.set_rocker("front", damper_arm=r0["damper arm [mm]"] * 1.2)
    r1 = D.rocker("front")
    assert r1["damper arm [mm]"] == pytest.approx(1.2 * r0["damper arm [mm]"])
    assert r1["rod arm [mm]"] == pytest.approx(r0["rod arm [mm]"])
    assert _mr(D.front) > mr0 * 1.1                                    # longer damper arm -> more damper travel
    D.set_rocker("front", angle_deg=90.0)
    assert D.rocker("front")["angle between the arms [deg]"] == pytest.approx(90.0, abs=1e-6)
    piv = D.point("front", "CHAS_RocPiv")
    rod = D.point("front", "ROCK_RodPnt")
    D.move_rocker("front", dz=10)
    assert D.point("front", "CHAS_RocPiv") == pytest.approx(piv + [0, 0, 10])
    assert D.point("front", "ROCK_RodPnt") == pytest.approx(rod + [0, 0, 10])


def test_rod_angle(D):
    L0 = D.front.link_lengths()["pull/push rod"]
    shape = D.rocker("front")["rod arm [mm]"]
    D.set_rod_angle("front", 60.0)
    assert D.rod_angle("front") == pytest.approx(60.0, abs=1e-6)
    assert D.front.link_lengths()["pull/push rod"] == pytest.approx(L0)
    assert D.rocker("front")["rod arm [mm]"] == pytest.approx(shape)


def test_members_move_the_masses(D, cfg, tmp_path):
    assert D.to_config(cfg, workdir=tmp_path).mass.total == pytest.approx(cfg.mass.total)
    m0 = sum(D.front.link_masses().values())
    D.set_member("front", "lower_arm", wall="0.065 in")
    D.set_upright_mass("front", change="-0.2 kg")
    mc = D.mass_change()["front"]
    d_links = sum(D.front.link_masses().values()) - m0
    assert d_links > 0 and mc["d_links_kg"] == pytest.approx(d_links)
    assert mc["d_unsprung_kg"] == pytest.approx(0.5 * d_links - 0.2)
    c2 = D.to_config(cfg, workdir=tmp_path)
    assert c2.mass.total == pytest.approx(cfg.mass.total + 2 * (d_links - 0.2))
    assert c2.mass.unsprung_mass_front == pytest.approx(cfg.mass.unsprung_mass_front + 0.5 * d_links - 0.2)
    assert c2.mass.unsprung_mass_rear == pytest.approx(cfg.mass.unsprung_mass_rear)
    with pytest.raises(ValueError):
        D.set_member("front", "tie_rod", material="unobtainium")
    with pytest.raises(ValueError):
        D.set_member("front", "tie_rod", wall="0.3 in")


def test_overrides_and_wheel(D, cfg, tmp_path):
    D.set("front.spring_rate", "300 lbf/in").set_wheel("rear", half_track="23.5 in", camber_deg=-1.5)
    c2 = D.to_config(cfg, workdir=tmp_path)
    assert c2.front.spring_rate == pytest.approx(300 * 4.4482216152605 / 0.0254)
    assert c2.geometry.track_rear == pytest.approx(47 * 0.0254) and c2.rear.static_camber_deg == -1.5
    assert AxleModel(c2, "rear").static_camber() == pytest.approx(-1.5)


def test_save_and_load(D, tmp_path):
    D.move("front", "UPRI_UppPnt", dz=4).set_member("rear", "rod", od="0.625 in", wall="0.035 in", material="6061-T6 aluminum")
    D.set("rear.spring_rate", "275 lbf/in").set_rod("rear", rod_type="pull")
    D.save("try one", root=tmp_path)
    assert SU.list_designs(tmp_path) == ["try_one"]
    E = SU.SuspensionDesign.load("try_one", root=tmp_path)
    assert len(E.changes(D)) == 0 and E.overrides == D.overrides
    assert E.mass_change()["rear"]["d_links_kg"] == pytest.approx(D.mass_change()["rear"]["d_links_kg"])
    with pytest.raises(FileNotFoundError):
        SU.SuspensionDesign.load("nothing here", root=tmp_path)


def test_influence_matches_direct_solution(D):
    c = D.rear.corner()
    inf = SU.Influence(c, np.linspace(-0.03, 0.03, 13))
    z = 0.0125
    T = inf.forces(z, -500.0, -1800.0, 2500.0, 300.0)[0]
    ref = SU.link_forces(c, c.solve(z), (-500.0, -1800.0, 2500.0), (300.0, 0.0, 0.0))
    assert T == pytest.approx([ref[k] for k in list(SU.LINKS) + ["damper"]], rel=2e-3, abs=2.0)


def test_frame_check_finds_a_floating_pickup(D):
    import fsae_frame as FF
    tubes = FF.to_car(FF.load_tubes(ROOT / "data" / "frame" / "ct17_spaceframe_tubes.csv"))
    ok = SU.frame_check(D, tubes)
    assert ok.loc[("front", "CHAS_LowFor"), "distance_mm"] < 60
    D.move("front", "CHAS_LowFor", dy=200)                              # out in the air beside the frame
    assert not SU.frame_check(D, tubes).loc[("front", "CHAS_LowFor"), "ok"]


def test_panel_boxes_drive_the_design(cfg, tmp_path, monkeypatch):
    """The widget panel without a browser: set boxes, press the buttons' handlers."""
    pytest.importorskip("ipywidgets")
    import matplotlib
    matplotlib.use("Agg")
    car = SU.Car(cfg, None, {})
    p = SU.Panel(car)
    assert p.apply().empty                                             # untouched boxes change nothing
    assert p.box["front"]["kpi"].value == pytest.approx(15.9955, abs=1e-3)
    p.box["front"]["kpi"].value = 12.0
    p.box["rear"]["spring"].value = 275.0
    p.box["front"]["damper_arm"].value = 110.0
    p.box["rear"]["upright"].value = -0.3
    z0 = p.pt_xyz[2].value
    p.pt_xyz[2].value = z0 + 6.0                                       # front CHAS_LowFor up 6 mm ...
    p.pt_name.value = "UPRI_TiePnt"                                    # ... kept when another point is picked
    assert p.design.point("front", "CHAS_LowFor")[2] == pytest.approx(z0 + 6.0)
    assert p.pt_xyz[0].value == pytest.approx(p.design.point("front", "UPRI_TiePnt")[0], abs=1e-3)
    p.tb_member.value = "rod"
    p.tb_wall.value = 0.889
    p.b_apply.click()
    D = p.design
    assert D.angles("front")["kingpin inclination [deg]"] == pytest.approx(12.0)
    assert D.rocker("front")["damper arm [mm]"] == pytest.approx(110.0)
    assert D.overrides == {"rear.spring_rate": "275 lbf/in"}
    assert D.rear.upright_mass_change == pytest.approx(-0.3) and D.front.members["rod"]["wall"] == pytest.approx(0.889e-3)
    assert set(D.changes(p.as_built)["item"]) >= {"CHAS_LowFor", "UPRI_UppPnt", "ROCK_CoiPnt", "rod", "rear.spring_rate", "upright_mass_change"}
    n = len(D.changes(p.as_built))
    p.b_apply.click()                                                  # pressing again changes nothing more
    assert len(p.design.changes(p.as_built)) == n
    monkeypatch.setattr(SU.design, "DESIGNS", tmp_path)
    p.b_save.click()
    assert "ValueError" in p.status.value                              # no name typed: said, not raised
    p.save_name.value = "from panel"
    p.b_save.click()
    assert (tmp_path / "from_panel" / "design.yaml").exists()
    p.b_reset.click()
    assert p.design.changes(p.as_built).empty and p.box["front"]["kpi"].value == pytest.approx(15.9955, abs=1e-3)
    p.tb_wall.value = 50.0                                             # a wall that does not fit the tube
    p.b_apply.click()
    assert "does not fit" in p.status.value
