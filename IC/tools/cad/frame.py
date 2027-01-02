"""Spaceframe from the command line (the notebook notebooks/frame.ipynb does the same with plots).

    python tools/cad/frame.py tubes "data/cad/A13-17IC Spaceframe.SLDPRT"     # CAD -> data/frame/ct17_spaceframe_tubes.csv
    python tools/cad/frame.py register                                # do the suspension hard points sit on the frame?
    python tools/cad/frame.py report                                  # mass, CG, torsional stiffness, tubes that carry the twist
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools" / "cad"))

import fsae_frame as FF  # noqa: E402

TUBES = ROOT / "data" / "frame" / "ct17_spaceframe_tubes.csv"
HARDPOINTS = (ROOT / "data" / "hardpoints" / "CT17_front.csv", ROOT / "data" / "hardpoints" / "CT17_rear.csv")


def model(tubes=TUBES):
    tb = FF.to_car(FF.load_tubes(tubes))
    return FF.FrameModel(tb, FF.load_pickups(*HARDPOINTS))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["tubes", "register", "report"])
    ap.add_argument("cad", nargs="?", type=Path, help="spaceframe .SLDPRT (for 'tubes')")
    ap.add_argument("--tubes", type=Path, default=TUBES)
    a = ap.parse_args(argv)

    if a.what == "tubes":
        from sw_read import SwFile
        if a.cad is None:
            ap.error("tubes needs the .SLDPRT")
        mesh = next(iter(SwFile(a.cad).meshes().values()))
        tb = FF.extract_tubes(mesh)
        FF.save_tubes(tb, a.tubes, note=f"{a.cad.name}, part axes (x across, y up, z forward; origin front axle center on the ground), meters")
        s = FF.summary(tb)
        print(f"{s['count']} tube pieces, {s['length']:.1f} m, {s['mass']:.1f} kg as steel "
              f"(CAD solid {7850 * mesh.volume():.1f} kg: the pieces overlap at the joints)")
        for (shape, od, wall), (n, length, mass) in sorted(s["sizes"].items()):
            print(f"  {shape:6s} {od:5.3f} x {wall:5.3f} in  {n:3d} pieces {length:6.2f} m {mass:6.2f} kg")
        print(f"wrote {a.tubes}")
        return
    fm = model(a.tubes)
    if a.what == "register":
        r = FF.register(fm.tubes, fm.pickups)
        print(f"pickups to the nearest tube centerline with no shift: rms {1e3 * r['rms_no_shift']:.1f} mm")
        print(f"best shift of the hard points: {1e3 * r['shift_x']:+.1f} mm fore-aft, {1e3 * r['shift_z']:+.1f} mm vertical "
              f"(rms {1e3 * r['rms_best']:.1f} mm)")
        for k, d in r["distance"].items():
            print(f"  {k:24s} {1e3 * d:6.1f} mm")
        return
    mp = fm.mass_properties()
    pieces, free = fm.connectivity()
    tt = fm.torsion_test()
    print(f"{len(fm.tubes)} tube pieces -> {len(fm.nodes)} nodes, {len(fm.elements)} beam elements, {pieces} connected piece(s), "
          f"{len(free)} free tube ends")
    print(f"mass {mp['mass']:.1f} kg, CG x {mp['cg'][0]:.3f} m behind the front axle, z {mp['cg'][2]:.3f} m")
    print(f"inertia about its CG: roll {mp['Ixx_roll']:.2f}, pitch {mp['Iyy_pitch']:.2f}, yaw {mp['Izz_yaw']:.2f} kg m^2")
    print(f"torsional stiffness between the A-arm pickups: {tt['stiffness_per_deg']:.0f} N*m/deg "
          f"({tt['stiffness_per_deg'] / mp['mass']:.0f} N*m/deg per kg)")
    tab = fm.tube_table(tt["energy_by_tube"]).sort_values("energy_share", ascending=False)
    print("\ntubes carrying the most strain energy in twist:")
    print(tab.head(12).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
