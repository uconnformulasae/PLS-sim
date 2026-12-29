"""The rear wheels after a torque cut near standstill (tire_dynamics.carcass_cx, carcass_slip_max)."""
from pathlib import Path

import numpy as np

import fsae_mbd as mbd
import fsae_pt as fp
import fsae_vd as vd

CFGS = Path(__file__).parents[1] / "configs"


def _car(**td):
    cfg = vd.load_config(CFGS / "ct17_baseline.yaml")
    for k, v in td.items():
        cfg.set(f"tire_dynamics.{k}", v)
    return mbd.MultibodyCar(vd.for_model(fp.PTVehicle(cfg, fp.load_pt_config(CFGS / "ct17_powertrain.yaml")), "mbd"))


def test_wheels_settle_after_a_cut():
    def cut(car):
        t, X, _, _ = car.simulate(car.static_state(0.5), lambda t, x, c: (0.0, 900.0 if t < 0.12 else 0.0, 0.0), 0.5)
        slip = X[:, 23:25].mean(1) - X[:, 11] / car.cm.S.R0
        return X[t > 0.12, 23:25].min(), np.ptp(slip[t > 0.37])
    back, swing = cut(_car())
    assert back > -2.0 and swing < 1.0
    back, swing = cut(_car(carcass_cx=0.0, carcass_slip_max=0.0))           # what it fixes
    assert back < -20.0 and swing > 20.0


def test_nothing_changes_above_5_m_s():
    a, b = _car(), _car(carcass_cx=0.0, carcass_slip_max=0.0)
    x = a.static_state(6.0)
    x[25:29] = [0.03, -0.03, 0.08, 0.01]
    x[21:25] *= [0.8, 1.0, 1.4, 1.1]
    np.testing.assert_array_equal(a.rates(x, [0.1, 500.0, 0.0]), b.rates(x, [0.1, 500.0, 0.0]))
    x[11] = 2.0
    assert not np.allclose(a.rates(x, [0.1, 500.0, 0.0]), b.rates(x, [0.1, 500.0, 0.0]))


def test_tightest_corner_has_a_steady_state():
    """The speed search works its way up to 3 m/s on a 3.2 m radius instead of giving up there."""
    from fsae_mbd.car_sym import MBChassisModel
    from fsae_vd.driver_guess import model_limits
    lim = model_limits(MBChassisModel(_car().cm.veh, saturate_drive=False), [0.31])
    assert 5.2 < lim["v_corner"][0] < 5.8
