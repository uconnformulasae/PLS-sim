"""Crank-angle R6 model (fsae_pt.cycle): consistent with the mean-value engine, and the settings move it the right way."""
import numpy as np
import pytest

import fsae_pt as pt
from fsae_pt.cycle import Cycle, CycleSettings

CFG = "configs/ct17_powertrain.yaml"
RPM = np.arange(4000.0, 13001.0, 1000.0)


@pytest.fixture(scope="module")
def engine():
    return pt.Engine(pt.load_pt_config(CFG))


def test_base_matches_mean_value_model(engine):
    r = Cycle(engine).run(RPM, 1.0, full=False)
    assert np.allclose(r["torque"], engine.wot(RPM)["torque"], rtol=2e-3)


def test_crank_torque_averages_to_the_net_torque(engine):
    r = Cycle(engine).run(np.array([9000.0]), 1.0)
    assert r["torque_gas"].mean() == pytest.approx(r["T_net"][0], rel=1e-2)
    assert abs(r["torque_inertia"].mean()) < 1e-6 * np.abs(r["torque_inertia"]).max()


def test_peak_pressure_after_tdc_at_best_spark(engine):
    r = Cycle(engine).run(np.array([10000.0]), 1.0, full=False)
    assert 5 <= r["p_max_atdc"][0] <= 20
    assert 40 < r["p_max_bar"][0] < 120


@pytest.mark.parametrize("change, sign", [({"compression_ratio": 14.5}, +1), ({"compression_ratio": 11.0}, -1),
                                          ({"burn_deg": 70.0}, -1), ({"spark_btdc": 8.0}, -1)])
def test_settings_move_torque(engine, change, sign):
    base = Cycle(engine).run(np.array([10000.0]), 1.0, full=False)["torque"][0]
    new = Cycle(engine, CycleSettings(**change)).run(np.array([10000.0]), 1.0, full=False)["torque"][0]
    assert np.sign(new - base) == sign


def test_knock_rises_with_advance_and_compression(engine):
    k = lambda **kw: Cycle(engine, CycleSettings(**kw)).run(np.array([6000.0]), 1.0, full=False)["knock"][0]
    assert k(spark_btdc=40.0) > k(spark_btdc=20.0)
    assert k(compression_ratio=15.0) > k(compression_ratio=12.0)


def test_part_throttle_lowers_plenum_and_torque(engine):
    c = Cycle(engine)
    full, half = c.run(np.array([8000.0]), 1.0, full=False), c.run(np.array([8000.0]), 0.5, full=False)
    assert half["map"][0] < full["map"][0] and half["torque"][0] < 0.6 * full["torque"][0]


def test_engine_calibrated_to_the_logs_and_the_motor_dyno():
    """The stored engine is the fit to the 2026 full-throttle log points (since 2026-12-28; before, eta_indicated was
    the fit to the 85 hp spec). At the dyno correction air it makes the motor dyno's power (PT17: 79.2 hp), and
    fit_spec_power still finds the efficiency that would give the spec sheet's 85 hp."""
    from fsae_pt.calibrate import fit_spec_power
    from fsae_pt.identify import dyno_engine
    p = pt.load_pt_config(CFG)
    assert dyno_engine(p).summary()["peak_power_hp"] == pytest.approx(79.2, abs=1.0)
    q = p.copy()
    q.engine.eta_indicated = fit_spec_power(p)
    assert q.engine.eta_indicated > p.engine.eta_indicated
    assert dyno_engine(q).summary()["peak_power_hp"] == pytest.approx(85.0, abs=0.3)
