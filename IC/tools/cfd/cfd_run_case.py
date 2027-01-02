"""Run one full-car case from the command line and save the result folder.

    python tools/cfd/cfd_run_case.py --speed 15 --resolution coarse --out results/cfd/straight_15
    python tools/cfd/cfd_run_case.py --speed 12 --radius 9.125 --out results/cfd/skidpad      # cornering (left)
    python tools/cfd/cfd_run_case.py --speed 20 --yaw 5 --out results/cfd/yaw5                # 5 deg sideslip
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from fsae_cfd.case import CarCase  # noqa: E402
from fsae_cfd.motion import VehicleMotion  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs/ct17_cfd.yaml"))
    ap.add_argument("--speed", type=float, default=15.0)
    ap.add_argument("--radius", type=float, default=None, help="corner radius at the CG [m], + = left")
    ap.add_argument("--yaw", type=float, default=0.0, help="sideslip [deg]")
    ap.add_argument("--wind", type=float, default=0.0)
    ap.add_argument("--wind-from", type=float, default=0.0)
    ap.add_argument("--dz-front", type=float, default=0.0)
    ap.add_argument("--dz-rear", type=float, default=0.0)
    ap.add_argument("--roll", type=float, default=0.0)
    ap.add_argument("--resolution", default="coarse")
    ap.add_argument("--h", type=float, default=None)
    ap.add_argument("--ib", default="hybrid")
    ap.add_argument("--car-lengths", type=float, default=10.0)
    ap.add_argument("--average-from", type=float, default=4.0)
    ap.add_argument("--cfl", type=float, default=0.8)
    ap.add_argument("--symmetric", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    m = VehicleMotion(speed=a.speed, sideslip_deg=a.yaw, corner_radius=a.radius, wind_speed=a.wind,
                      wind_from_deg=a.wind_from, dz_front=a.dz_front, dz_rear=a.dz_rear, roll_deg=a.roll)
    case = CarCase(a.config, m, resolution=a.resolution, h=a.h, ib_method=a.ib, symmetric=a.symmetric or None)
    res = case.run(car_lengths=a.car_lengths, average_from=a.average_from, cfl=a.cfl)
    res.save(a.out)
    print(res.summary_table().to_string())
    print(res.group_table().to_string())


if __name__ == "__main__":
    main()
