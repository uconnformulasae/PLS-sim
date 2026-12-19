"""The web bridge's subsystem studios (web/bridge/studios_web.py): each one solves for the car it belongs to, returns
JSON-safe numbers, and its options reach the model through the override keys the site's studio pages use."""
import json
import math
import sys
from pathlib import Path

import pytest

BRIDGE = Path(__file__).resolve().parents[2] / "web" / "bridge"
sys.path.insert(0, str(BRIDGE))
lapsim_web = pytest.importorskip("lapsim_web")


def _finite(x):
    """Every number in a nested result is finite (or None) and the whole thing is JSON."""
    json.dumps(x)
    if isinstance(x, dict):
        return all(_finite(v) for v in x.values())
    if isinstance(x, list):
        return all(_finite(v) for v in x)
    return not isinstance(x, float) or math.isfinite(x)


@pytest.mark.parametrize("fn, car", [("tire_studio", "ic"), ("tire_studio", "ev"), ("brake_studio", "ic"), ("chassis_studio", "ic"),
                                     ("chassis_studio", "ev"), ("gear_studio", "ic"), ("cool_studio", "ic"), ("edrive_studio", "ev"),
                                     ("pack_studio", "ev")])
def test_studio_solves(fn, car):
    r = getattr(lapsim_web, fn)(car, {})
    assert r["options"] and _finite(r)


def test_edrive_envelope_is_one_curve_per_charge():
    r = lapsim_web.edrive_studio("ev", {})
    for e in r["envelope"].values():
        assert len(e["torque"]) == len(r["rpm"]) and isinstance(e["torque"][0], float)
    t = {round(x["ratio"], 3): x for x in r["traction"]}
    assert t[3.0]["force"][0] < t[4.0]["force"][0]          # a taller ratio pulls harder at launch
    assert t[3.0]["v_top_kph"] > t[4.0]["v_top_kph"]


def test_edrive_hub_motor_layouts():
    base = lapsim_web.edrive_studio("ev", {})
    assert base["layout"] == "single" and base["motors"] == 1 and [x["layout"] for x in base["layouts"]] == base["options"]["layout"]
    L = {x["layout"]: x for x in base["layouts"]}
    assert L["awd_hub"]["peak_force_N"] == pytest.approx(2 * L["rear_hub"]["peak_force_N"], rel=0.02)
    assert L["awd_hub"]["driven_weight_%"] == 100 and L["awd_hub"]["regen_force_N"] > L["rear_hub"]["regen_force_N"]
    r = lapsim_web.edrive_studio("ev", {"ev:drivetrain.layout": "awd_hub", "ev:hub.ratio": 14.0})
    assert r["hub"] and r["motors"] == 4 and r["ratio"] == 14.0 and r["motor"]["peak_torque"] < 50 and _finite(r)
    assert r["mass_kg"] == L["awd_hub"]["mass_kg"] and r["layout_notes"]
    t = {round(x["ratio"], 3): x for x in r["traction"]}
    assert t[11.0]["force"][0] < t[16.0]["force"][0]
    sw = lapsim_web.studio_sweep("ev", {}, "ev:drivetrain.layout", ["single", "awd_hub"], events=("acceleration",))
    assert sw["rows"][1]["value"] == "awd_hub" and sw["rows"][1]["acceleration"] < sw["rows"][0]["acceleration"]
    run = lapsim_web.run("ev", {"ev:drivetrain.layout": "rear_hub"}, events=["acceleration"])
    assert run["subsystems"]["powertrain"]["motors"] == 2 and "motor_torque_ro" in run["laps"]["acceleration"]["channels"]


def test_studio_values_reads_overrides():
    v = lapsim_web.studio_values("ic", {"vehicle:brakes.front_bias": 0.62}, ["vehicle:brakes.front_bias", "pt:final_drive.rear_sprocket"])
    assert v["vehicle:brakes.front_bias"] == pytest.approx(0.62) and v["pt:final_drive.rear_sprocket"] > 0


def test_sweep_moves_the_lap():
    r = lapsim_web.studio_sweep("ic", {}, "vehicle:brakes.front_bias", [0.55, 0.65], ["autocross"])
    a, b = r["rows"]
    assert a["value"] == 0.55 and a["autocross"] and b["autocross"] and a["autocross"] != b["autocross"]


def test_aero_studio_map_and_wings():
    r = lapsim_web.aero_studio("ic", {}, {"rear_wing": {"main": 0, "flap": 3}})
    assert _finite(r)
    g = r["grid"]
    assert len(g["ClA"]) == len(g["rear_mm"]) and len(g["ClA"][0]) == len(g["front_mm"])
    i, j = g["front_mm"].index(0.0), g["rear_mm"].index(0.0)
    assert g["ClA"][j][i] == pytest.approx(r["static"]["ClA"], rel=1e-3)     # the car at its reference ride height
    assert r["wings"]["rear_wing"]["k_lift"] > 1.0 and r["wings"]["front_wing"]["k_lift"] == pytest.approx(1.0)


def _aero(ov, split=False):
    a = lapsim_web.preview("ic", ov, blocks=("aero",))["blocks"]["aero"]
    f, r = a["downforce_front_N"][20], a["downforce_rear_N"][20]
    return (f + r, f / (f + r)) if split else (f + r, a["drag_N"][20])


def test_wing_change_moves_the_total():
    """k_lift acts after the coast-down calibration: more front wing is more downforce on the car, not just a new split."""
    d0, _ = _aero({})
    d1, _ = _aero({"vehicle:aero.components.front_wing.k_lift": 1.3})
    assert d1 > d0 * 1.1


def test_ride_height_reaches_the_aero():
    """10 mm lower at the front: as the CFD's nose-down run, the total falls and the balance moves forward."""
    d0, s0 = _aero({}, split=True)
    d1, s1 = _aero({"vehicle:front.ride_height": 2.75 * 0.0254 - 0.010}, split=True)
    assert abs(d1 - d0) > 5 and s1 > s0
