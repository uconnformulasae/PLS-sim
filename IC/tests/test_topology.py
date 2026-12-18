"""Topology optimization (fsae_vd.topology, ported from PLS main): element, optimizer, loads from the lap, into the car."""
import numpy as np
import pytest

import fsae_vd as vd
from fsae_vd import topology as T


def test_element_patch():
    """The element stiffness has the rigid-body modes in its null space and the right uniform-strain energy."""
    nu = 0.3
    K = T._ke(nu)
    assert np.allclose(K, K.T)
    for mode in ([1, 0] * 4, [0, 1] * 4, [1, -1, 1, 1, -1, 1, -1, -1]):      # x, y translation, rotation
        assert np.abs(K @ np.array(mode, float)).max() < 1e-12
    ex = np.array([-1, 0, 1, 0, 1, 0, -1, 0], float)                        # strain 2 over a unit square
    assert ex @ K @ ex == pytest.approx(4 / (1 - nu ** 2))


def _bracket(F=1000.0):
    """Two held holes on the left, a downward load on a hole to the right: a cantilever bracket."""
    picks = [T.Pickup("a", np.array([0.0, 0.0]), 0.004, 0.008, fixed=True),
             T.Pickup("b", np.array([0.0, 0.06]), 0.004, 0.008, fixed=True),
             T.Pickup("load", np.array([0.10, 0.03]), 0.004, 0.008)]
    cases = [{"name": "down", "forces": {"load": np.array([0.0, -F])}, "moments": {}}]
    return T.Part("bracket", picks, cases, ("u", "v"), np.zeros(3), np.eye(3)[:2])


def test_optimizer_bracket():
    d = T.optimize(_bracket(), volfrac=0.3, resolution=50, maxiter=60)
    h = [x["compliance"] for x in d.history]
    assert d.x.mean() == pytest.approx(0.3, abs=0.01)                          # volume constraint
    assert h[-1] < 0.6 * h[0]                                                  # it got much stiffer
    assert d.compliance[0] == pytest.approx(h[-1], rel=0.05)
    assert 0 < d.mass < d.x.size * d.h ** 2 * d.thickness * d.material["rho"]
    # load path: the column between the load and the supports is solid, the far corners are not
    j = np.argmin(np.abs(d.yc - 0.03))
    assert d.x[j, np.argmin(np.abs(d.xc - 0.05))] > 0.5 or d.x[:, np.argmin(np.abs(d.xc - 0.05))].max() > 0.9
    assert d.stress[0]["max"] > 0 and d.safety_factor > 1


def test_compliance_scales_with_load():
    """Linear elasticity: same design, double the load -> four times the compliance."""
    d1 = T.optimize(_bracket(1000.0), volfrac=0.3, resolution=30, maxiter=15)
    d2 = T.optimize(_bracket(2000.0), volfrac=0.3, resolution=30, maxiter=15)
    assert d2.compliance[0] == pytest.approx(4 * d1.compliance[0], rel=1e-6)
    assert np.allclose(d1.x, d2.x)


@pytest.fixture(scope="module")
def ic():
    cfg = vd.load_config("configs/ct17_baseline.yaml")
    cfg.powertrain.max_power, cfg.powertrain.max_drive_force = 60e3, 2500.0   # the notebook fills the powertrain
    return cfg, T.default_runner(cfg, ("skidpad",))


def test_loads_and_cases(ic):
    car, res = ic
    L = T.corner_loads(res, "front")
    veh = res.vehicle
    o, i = L["outer"], L["inner"]
    # lateral force of the front axle = m ay b / L, split by load
    lr = res.laps["skidpad"]
    k = int(np.argmax(np.abs(lr.ay)))
    assert o["Fy"][k] + i["Fy"][k] == pytest.approx(veh.m * abs(lr.ay[k]) * veh.b / veh.L, rel=1e-9)
    cases = T.load_cases(L, bump_factor=2.0)
    names = [c["name"] for c in cases]
    assert "peak wheel load" in names and names[-1] == "bump"
    assert cases[-1]["Fz"] == pytest.approx(2.0 * L["static_Fz"])
    assert all(c["Fy"] <= 0 for c in cases if c["wheel"] == "outer")        # outer left wheel: Fy inboard (-y)


def test_rocker_moment_balance(ic):
    car, res = ic
    cases = T.load_cases(T.corner_loads(res, "front"))
    p = T.rocker(car, cases, "front")
    piv = next(q for q in p.pickups if q.name == "pivot").xy
    for lc in p.cases:
        m = sum(float((p_.xy - piv)[0] * lc["forces"][p_.name][1] - (p_.xy - piv)[1] * lc["forces"][p_.name][0]) for p_ in p.pickups if p_.name in lc["forces"])
        f = max(np.linalg.norm(v) for v in lc["forces"].values())
        assert abs(m) < 1e-6 * f                                               # the pivot takes no moment
        assert lc["info"]["coil_N"] > 0


def test_parts3d_brackets_mounts_pedal(ic):
    car, res = ic
    cases = T.load_cases(T.corner_loads(res, "rear"))
    parts = T.parts3d(car, cases, "rear", res=res)
    assert {"rear_wing_mount", "tab_chas_rocpiv", "tab_chas_attpnt"} <= set(parts)
    assert ("caliper_bracket" in parts) == any(c["Fx"] < 0 for c in cases)    # braking cases only
    # each plate of the rocker pivot's double-shear tab carries half what the rod and the coil-over put on the rocker
    rk, tab = parts["rocker"], parts["tab_chas_rocpiv"]
    for a, b in zip(rk["cases"], tab["cases"]):
        assert np.allclose(b["loads"]["bolt"]["F"], 0.5 * (a["loads"]["rod"]["F"] + a["loads"]["coil-over"]["F"]))
    # each swan neck takes half the wing's downforce plus weight at top speed
    neck = parts["rear_wing_mount"]
    top = neck["cases"][0]
    Fz = sum(l["F"][2] for l in top["loads"].values())
    m = next(c for c in res.vehicle.aero_model.comps if c.name == "rear_wing").mass
    assert Fz == pytest.approx(-(top["info"]["downforce_N"] + m * 9.80665) / 2, rel=1e-6)
    # every part's pickups lie in one plane (a plate) except the upright's
    for k, p in parts.items():
        if k == "upright":
            continue
        w = np.asarray(p["frame"]["axes"])[2]
        d = [float((q["p"] - p["frame"]["origin"]) @ w) for q in p["pickups"]]
        assert max(d) - min(d) < 1e-6 or k in ("lower_wishbone", "upper_wishbone", "rocker"), k
    front = T.parts3d(car, T.load_cases(T.corner_loads(res, "front")), "front", res=res)
    assert np.linalg.norm(front["brake_pedal"]["cases"][0]["loads"]["pedal pad"]["F"]) == pytest.approx(2000.0)


def test_composite_materials():
    for k, m in T.MATERIALS.items():
        if k.startswith("cf-"):
            assert 1400 < m["rho"] < 1700 and 30e9 < m["E"] < 120e9 and m["yield"] > 0


def test_swap_part(ic):
    car, _ = ic
    cfg = car
    cases = [{"name": "bump", "Fx": 0, "Fy": 0, "Fz": 2000.0}]
    up = T.upright(cfg, cases, "front", "side")
    c = T.swap_part(cfg, up, 0.3, 0.5)
    assert c.mass.mass_no_driver == pytest.approx(cfg.mass.mass_no_driver - 0.4)
    assert c.mass.unsprung_mass_front == pytest.approx(cfg.mass.unsprung_mass_front - 0.2)
    assert c.mass.unsprung_mass_rear == cfg.mass.unsprung_mass_rear
    assert c.mass.front_weight_fraction < cfg.mass.front_weight_fraction    # mass came off the front axle


@pytest.mark.slow
def test_study_rocker(ic):
    car, res = ic
    st = T.study(car, "rocker", "front", res=res, resolution=40, baseline_mass=0.3, events=("skidpad",))
    assert st["design"].mass < 0.3
    assert st["lap"]["events"]["skidpad"]["delta_s"] < 0                     # a lighter car is not slower
