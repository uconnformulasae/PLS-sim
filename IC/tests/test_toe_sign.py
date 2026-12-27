"""Toe is + toe-in everywhere: hard-point files, the linkage solution, the config and the suspension designs."""
import copy
from pathlib import Path

import numpy as np
import pytest

import fsae_vd as vd
from fsae_vd import hardpoints as hp
from fsae_vd.axlemodel import AxleModel

ROOT = Path(__file__).resolve().parents[1]
FILES = {w: ROOT / "data" / "hardpoints" / f"CT17_{w}.csv" for w in ("front", "rear")}


@pytest.mark.parametrize("which", ["front", "rear"])
def test_file_toe_in_reads_back_as_toe_in(which):
    d = copy.deepcopy(hp.load_optimumk_csv(FILES[which]))
    d["wheel"]["toe_deg"] = 0.5
    c = hp.Corner(d, which == "front")
    pose = c.solve(0.0)
    assert c.angles(pose)["toe_deg"] == pytest.approx(0.5, abs=1e-6)
    ahead = np.cross(pose.spin, [0.0, 0.0, 1.0])          # the way the left wheel points
    assert ahead[0] > 0 and ahead[1] < 0                  # forward and toward the car


@pytest.mark.parametrize("which", ["front", "rear"])
def test_longer_tie_rod_behind_the_kingpin_toes_in(which):
    c = hp.Corner(hp.load_optimumk_csv(FILES[which]), which == "front")
    assert c.tie_up0[0] < min(c.LBJ0[0], c.UBJ0[0])
    assert hp.toe_per_tie_length(c) > 0.1


def test_design_toe_reaches_the_car_once(tmp_path):
    from fsae_susp.design import SuspensionDesign
    base = vd.load_config(ROOT / "configs" / "ct17_baseline.yaml")
    D = SuspensionDesign.from_config(base)
    D.set_wheel("front", toe_deg=0.3)
    assert float(AxleModel(D.to_config(base, tmp_path), "front").toe(0.0)) == pytest.approx(0.3, abs=1e-6)
