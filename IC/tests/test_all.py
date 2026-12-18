import numpy as np
import pytest

from fsae_vd import load_config, validate, run_events
from fsae_vd.identification import tire_from_two_points
from fsae_vd.track import from_xy

CFG = "configs/ct17_baseline.yaml"


def test_paper_values():
    df = validate.paper_checks(load_config(CFG))
    bad = df[~df["pass"] & (df["check"] != "ARB tip stiffness, 2.42 in blade")]
    assert bad.empty, bad
    arb = df[df["check"].str.startswith("ARB")].iloc[0]
    assert abs(arb.computed / arb.paper - 1) < 1e-3   # binder rounds J to 9.66e-10


def test_lapsim_runs():
    c = load_config(CFG)
    c.tires.mu0, c.tires.mu_fz = tire_from_two_points(222.4, 550, 1112, 2600)
    c.tires.lambda_mu, c.powertrain.max_power, c.aero.CdA = 0.6, 60e3, 1.2
    th = np.linspace(0, 2 * np.pi, 400)
    r = 60 + 25 * np.sin(3 * th)
    tr = from_xy(r * np.cos(th), r * np.sin(th))
    res = run_events(c, tracks={"autocross": tr, "endurance": tr})
    assert set(res.times) == {"acceleration", "skidpad", "autocross", "endurance"}
    assert 3 < res.times["acceleration"] < 6


def test_ct17_hardpoints_reproduce_paper():
    from fsae_vd import validate
    d = validate.hardpoint_checks(load_config(CFG)).set_index("quantity")
    for q in ("front track", "rear track", "front KPI", "front scrub radius", "front pull-rod angle",
              "front damper static length", "rear damper static length", "anti-dive", "anti-lift", "anti-squat"):
        assert d.loc[q, "agrees"], q


def test_ride_height_and_toe_adjustments():
    from fsae_vd.hardpoints import Corner, load_optimumk_csv, ride_height_per_rod_length, toe_per_tie_length
    c = Corner(load_optimumk_csv(load_config(CFG).front.hardpoint_file), True)
    assert ride_height_per_rod_length(c) < 0          # longer pull rod = lower (team notes)
    assert abs(toe_per_tie_length(c)) > 0.1


def test_adjustment_optimizer_never_worse():
    from fsae_vd.adjust import optimize_event, Feature
    from fsae_vd.units import parse_quantity as Q
    c = load_config(CFG)
    c.tires.mu0, c.tires.mu_fz = tire_from_two_points(222.4, 550, 1112, 2600)
    c.tires.lambda_mu, c.powertrain.max_power, c.aero.CdA = 0.6, 60e3, 1.2
    feats = [Feature("front spring", "front.spring_rate", [Q("300 lbf/in"), Q("350 lbf/in"), Q("400 lbf/in")], "lbf/in"),
             Feature("rear spring", "rear.spring_rate", [Q("200 lbf/in"), Q("250 lbf/in")], "lbf/in")]
    r = optimize_event(c, "skidpad", feats)
    assert r["best_time"] <= r["baseline_time"] + 1e-9


CT17_TIR = "data/ttc/ct17_43075_LC0_rim8_mf61.tir"     # baseline (8 in rim) MF 6.1 fitted to the real TTC Round 8 data (+ proxy Fx)


def test_mf61_consistency_and_tir_roundtrip(tmp_path):
    from fsae_vd.mf61 import MF61, write_tir, read_tir
    T = read_tir(CT17_TIR)
    m = MF61(T)
    a, k = np.radians(np.linspace(-12, 12, 25)), np.linspace(-0.2, 0.2, 25)
    assert np.allclose(m.fy(0.0, a, 900, 0.02), m.fy0(a, 900, 0.02))          # combined -> pure at kappa = 0
    assert np.allclose(m.fx(k, 0.0, 900, 0.0), m.fx0(k, 900, 0.0))            # combined -> pure at alpha = 0
    assert np.all(np.abs(m.fy(0.1, a, 900)) <= np.abs(m.fy0(a, 900)) + 1e-6)   # slip reduces lateral force
    write_tir(T, tmp_path / "t.tir")
    m2 = MF61(read_tir(tmp_path / "t.tir"))
    assert np.allclose(m2.fy0(a, 900, 0.03, 9e4), m.fy0(a, 900, 0.03, 9e4))


def test_mf61_fit_on_real_ttc():
    """MF 6.1 lateral fit to the CT17 tire's TTC Round 8 sweeps (43075 LC0, 8 in rim)."""
    from fsae_vd import load_ttc, notebook_utils as nu
    from fsae_vd.mf61_fit import fit_mf61
    files = nu.ttc_files()
    if not files:
        pytest.skip("TTC Round 8 data not present")
    coef, rep = fit_mf61(load_ttc(files), n_max=4000, stages=("lateral",))
    assert rep["lateral"]["r2"] > 0.99


def test_mf61_proxy_longitudinal_on_real_data():
    """Fx from the project-1654 drive/brake runs (other tires) transferred to the CT17 lateral fit:
    peak mu_x = ratio x mu_y, centered at zero slip, physical peak slip and locked-wheel fall-off."""
    from fsae_vd import load_ttc, notebook_utils as nu
    from fsae_vd.mf61 import MF61Tire
    from fsae_vd.mf61_fit import fit_mf61, mux_over_muy_from_ttc, transfer_longitudinal
    groups = nu.ttc_proxy_groups()
    if not nu.ttc_files() or not groups:
        pytest.skip("TTC data not present")
    coef, _ = fit_mf61(load_ttc(nu.ttc_files()), n_max=3000, stages=("lateral",))
    fc, fdb = next(iter(groups.items()))
    ratio = mux_over_muy_from_ttc(load_ttc(fc), load_ttc(list(fdb)))["mean"]
    assert 0.8 < ratio < 1.3
    out, prep, _ = transfer_longitudinal(coef, load_ttc([fc, *fdb]), ratio, n_max=3000)
    assert prep["longitudinal"]["r2"] > 0.9
    t = MF61Tire(out)
    assert t.combined == "mf" and not t.no_longitudinal
    k = np.linspace(-1, 1, 2001)
    f = t.m.fx0(k, 800)
    assert abs(t.m.fx0(0.0, 800)) < 1.0                                     # no drive at zero slip
    assert 0.05 < k[np.argmax(f)] < 0.3                                     # peak slip
    assert 0.7 < f[0] / f.min() < 0.95                                      # locked wheel keeps most of the peak
    assert abs(f.max() / (ratio * float(t.peak_fy(800, 0.0))) - 1) < 0.05   # mu_x = ratio x mu_y


def test_vehicle_runs_with_mf61(tmp_path):
    c = load_config(CFG)
    c.tires.model, c.tires.tir_file, c.tires.lambda_mu = "mf61", CT17_TIR, 0.525
    c.powertrain.max_power, c.aero.CdA = 55e3, 1.1
    res = run_events(c, events=("acceleration", "skidpad"))
    assert 3 < res.times["acceleration"] < 6 and 4 < res.times["skidpad"] < 7


def test_for_model_grip_scaling(tmp_path):
    """tires.lambda_mu_model_ratio: a lap model gets its own grip scaling; the base vehicle is untouched."""
    from fsae_vd import Vehicle, for_model, save_config
    c = load_config(CFG)
    c.tires.lambda_mu_model_ratio = {"corner": 1.2}
    v = Vehicle(c)
    vc = for_model(v, "corner")
    assert vc is not v and vc.cfg.tires.lambda_mu == pytest.approx(1.2 * c.tires.lambda_mu)
    assert v.cfg.tires.lambda_mu == pytest.approx(c.tires.lambda_mu)                     # base unchanged
    assert float(vc.tire.peak_fy(800, 0.0)) == pytest.approx(1.2 * float(v.tire.peak_fy(800, 0.0)), rel=0.02)
    assert for_model(v, "axle") is v                                                     # no ratio: same vehicle
    save_config(c, tmp_path / "c.yaml")
    assert load_config(tmp_path / "c.yaml").tires.lambda_mu_model_ratio["corner"] == pytest.approx(1.2)
