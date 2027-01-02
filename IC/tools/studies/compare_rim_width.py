"""CT17 on a 7 in vs an 8 in rim: same car, only the tire model changes.

Both tire files are MF 6.1 fits to TTC Round 8 (43075 16x7.5-10 LC0), same fitting pipeline and the same
lateral-shape bounds (PCY1 >= 1.4, PEY1 <= 0.3, |PEY3| <= 0.5: Fy peaks at the edge of the +-12 deg data):
  7 in rim: data/ttc/ct17_43075_LC0_rim7_mf61.tir  (runs 18, 19)
  8 in rim: data/ttc/ct17_43075_LC0_rim8_mf61.tir  (runs 15, 16; the baseline in ct17_baseline.yaml)
The engine and gearing are identified from the logs (fsae_pt.calibrate.build_car). Track grip (tires.lambda_mu) is
calibrated ONCE to the logged skidpad with the rim the real car runs (--car-rim), then held fixed, so the rim
difference is not calibrated away.

    cd IC && python tools/studies/compare_rim_width.py             # car-rim 8 = the CT17 (default)
"""
import argparse
import copy
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import fsae_pt as fp  # noqa: E402

TIR = {7: ROOT / "data/ttc/ct17_43075_LC0_rim7_mf61.tir", 8: ROOT / "data/ttc/ct17_43075_LC0_rim8_mf61.tir"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--car-rim", type=int, choices=(7, 8), default=8, help="rim the logged skidpad was run on")
    ap.add_argument("--skidpad", type=float, default=5.092, help="logged skidpad time [s] for the grip calibration")
    a = ap.parse_args()
    warnings.filterwarnings("ignore")
    cfg0, pt, _, _ = fp.calibrate.build_car(ROOT, skidpad_time=None, verbose=False)
    cfg0.set("tires.tir_file", str(TIR[a.car_rim]))
    cfg0, lam = fp.calibrate.grip_to_skidpad(cfg0, pt, a.skidpad)
    print(f"grip calibrated on the {a.car_rim} in rim: lambda_mu = {lam:.3f} (held for both rims)\n")
    res = {}
    for rim in (8, 7):
        cfg = copy.deepcopy(cfg0)
        cfg.set("tires.tir_file", str(TIR[rim]))
        cfg.tires.lambda_mu = lam
        res[rim] = fp.run_events_pt(cfg, copy.deepcopy(pt))
    events = list(res[8].times)
    print(f"{'event':14s}{'8 in':>11s}{'7 in':>11s}{'7 - 8':>10s}   points 8 / 7")
    for e in events:
        t8, t7 = res[8].times[e], res[7].times[e]
        p8, p7 = res[8].points.get(e, float("nan")), res[7].points.get(e, float("nan"))
        print(f"{e:14s}{t8:10.3f}s{t7:10.3f}s{t7 - t8:+9.3f}s   {p8:5.1f} / {p7:5.1f}")
    if "efficiency" in res[8].points:
        print(f"{'efficiency':14s}{'':31s}   {res[8].points['efficiency']:5.1f} / {res[7].points['efficiency']:5.1f}")


if __name__ == "__main__":
    main()
