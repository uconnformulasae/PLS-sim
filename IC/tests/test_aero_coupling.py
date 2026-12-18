"""The coupled aero: the CFD attitude map (fsae_vd.aero.fit_attitude_map), its clamping, the aero <-> ride height loop
converging to its tolerance, the lateral center of pressure, and the stability measures the optimizer limits."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fsae_vd.config import load_config
from fsae_vd.vehicle import Vehicle
from fsae_vd import optimize

IC = Path(__file__).resolve().parents[1]
CFG = IC / "configs" / "ct17_baseline.yaml"
TAB = IC / "data" / "aero" / "cfd_attitude_loads.csv"


@pytest.fixture(scope="module")
def veh():
    return Vehicle(load_config(CFG))


def _share(e):
    return float(e["F_front"][0] / e["F"][0])


def test_map_reproduces_the_cfd_balance_shift(veh):
    """Heave and pitch move the front-axle share as the CFD runs do (the parts' forces and their centers of pressure)."""
    A, t = veh.aero_model, pd.read_csv(TAB, comment="#")
    assert A.att, "attitude map not fitted"
    b = t[t.state == "base"]
    cfd0 = b.front_axle_N.sum() / b.downforce_N.sum()
    v = np.array([float(b.speed.iloc[0])])
    e0 = A.evaluate(v, -A.dz0_front, -A.dz0_rear)
    for st in ("heave", "pitch"):
        r = t[t.state == st]
        zf, zr = float(r.drop_front_m.iloc[0]), float(r.drop_rear_m.iloc[0])
        e = A.evaluate(v, zf - A.dz0_front, zr - A.dz0_rear)
        cfd = r.front_axle_N.sum() / r.downforce_N.sum() - cfd0
        assert _share(e) - _share(e0) == pytest.approx(cfd, abs=0.01)


def test_map_is_held_outside_the_cfd_range(veh):
    """No unbounded extrapolation: far below the runs' range the map's contribution stops changing, drag stays positive."""
    A = veh.aero_model
    v = np.full(4, 20.0)
    z = np.array([0.5 * A.att_lim[0], 0.06, 0.10, 0.30])
    e = A.evaluate(v, z, z, detail=True)
    assert np.all(e["D"] > 0) and np.all(np.isfinite(e["F"]))
    # the rear wing is out of ground effect: far past the edge of the map its downforce no longer moves
    rw = e["comps"]["rear_wing"]["F"]
    assert rw[2] == pytest.approx(rw[3], rel=1e-4)
    assert bool(e["map_held"][3]) and not bool(e["map_held"][0])
    # held smoothly: linear inside the runs' range, no kink at its edge
    m = A.att_lim[0]
    h = A._hold(np.array([0.5 * m, m - 1e-6, m + 1e-6, 5 * m]), m)
    assert h[0] == pytest.approx(0.5 * m) and h[2] - h[1] == pytest.approx(2e-6, rel=1e-3) and h[3] < 1.25 * m


def test_aero_loop_converges_to_its_tolerance(veh):
    v, ax, ay = np.array([15.0, 25.0, 25.0]), np.array([0.0, -12.0, 5.0]), np.array([12.0, 8.0, 0.0])
    st = veh.state(v, ax, ay)
    assert np.max(st["aero_residual"]) < veh.aero_tol


def test_lateral_cop_and_stability_outputs(veh):
    st = veh.state(np.array([20.0]), np.array([0.0]), np.array([12.0]))
    assert np.isfinite(st["aero_cop_y"][0]) and st["aero_cop_y"][0] > 0          # downforce moves to the outside wheels
    assert {"stability_margin", "understeer_grad", "aero_balance_shift"} <= set(st)


def test_more_front_wing_is_less_stable():
    """More front downforce loads the front tires: their cornering stiffness rises and the margin falls."""
    c0, c1 = load_config(CFG), load_config(CFG)
    c1.aero.components["front_wing"]["k_lift"] = 1.5
    args = (np.array([25.0]), np.array([0.0]), np.array([10.0]))
    sm0 = Vehicle(c0).state(*args)["stability_margin"][0]
    sm1 = Vehicle(c1).state(*args)["stability_margin"][0]
    assert sm1 < sm0


def test_stability_limit_is_relative_to_the_car_as_built():
    c = load_config(CFG)
    base = {"stability_margin_min": -0.12}
    assert optimize.stability_limit(c, base) == pytest.approx(-0.12 - c.sim.max_stability_loss)
    c.sim.min_stability_margin = -0.10
    assert optimize.stability_limit(c, base) == pytest.approx(-0.10)
    c.sim.max_stability_loss = c.sim.min_stability_margin = None
    assert optimize.stability_limit(c, base) is None
