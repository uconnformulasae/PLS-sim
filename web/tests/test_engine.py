"""The local engine (web/engine/server.py) answers a call with exactly the JSON the bridge gives directly, which is
what the browser's Python sends the page for the same call. Also: jobs with progress and stopping, sweeps split over
the workers, and answers kept on disk only while no model file has changed.

    python -m pytest web/tests -q            # from the PLS-sim checkout
"""
import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

import os  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402

os.environ["PLS_ENGINE_CACHE_DIR"] = tempfile.mkdtemp(prefix="pls-engine-test-")     # not the real kept answers
os.environ.setdefault("PLS_ENGINE_WORKERS", "3")

_spec = importlib.util.spec_from_file_location("pls_engine_server", Path(__file__).resolve().parents[1] / "engine" / "server.py")
server = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = server
_spec.loader.exec_module(server)
bridge = server.lapsim_web
client = TestClient(server.app)
PAGE = {"Origin": "http://localhost:8000"}

CALLS = [("schema", ["ic"]), ("schema", ["ev"]), ("tracks", ["ic"]), ("hardpoints", []), ("geometry", ["ic"]),
         ("frame_geometry", ["ic"]), ("wing_sections", []), ("design_space", ["ic"]),
         ("run", ["ic", {}, ["acceleration", "skidpad"], False]), ("run", ["ev", {}, ["acceleration"], False])]


def test_health():
    h = client.get("/health").json()
    assert h["engine"] == "pls-engine" and h["api"] == server.API and h["functions"] > 50


@pytest.mark.parametrize("fn,args", CALLS, ids=[f"{f}({', '.join(map(str, a[:1]))})" for f, a in CALLS])
def test_same_json_as_the_bridge(fn, args):
    r = client.post("/call", json={"fn": fn, "args": args}, headers=PAGE)
    assert r.status_code == 200, r.text[-400:]
    json.loads(r.text, parse_constant=lambda c: pytest.fail(f"{c} in the answer: the page cannot read it"))
    direct = json.dumps(getattr(bridge, fn)(*args))
    if fn == "run":                          # a run reports how long it took: the one number that differs
        assert _no_timing(r.text) == _no_timing(direct)
    else:
        assert r.text == direct


def _no_timing(text):
    out = json.loads(text)
    assert out.pop("solve_s") >= 0
    return out


def test_an_override_changes_the_answer():
    """The arguments reach the model: a heavier car is slower in acceleration."""
    key = "vehicle:mass.mass_no_driver"
    mass = next(r["value"] for r in bridge.schema("ic")["inputs"] if r["key"] == key)
    t = lambda ov: client.post("/call", json={"fn": "run", "args": ["ic", ov, ["acceleration"], False]}, headers=PAGE).json()["events"]["acceleration"]["time_s"]  # noqa: E731
    assert t({key: mass * 1.2}) > t({})


def test_errors_and_refusals():
    r = client.post("/call", json={"fn": "schema", "args": ["no-such-car"]}, headers=PAGE)
    assert r.status_code == 500 and r.json()["error"].strip().splitlines()[-1]       # the traceback's last line is the message
    assert client.post("/call", json={"fn": "_load", "args": ["ic"]}, headers=PAGE).status_code == 404       # private
    assert client.post("/call", json={"fn": "os", "args": []}, headers=PAGE).status_code == 404              # not a bridge function
    assert client.post("/call", json={"fn": "schema", "args": ["ic"]}, headers={"Origin": "https://example.com"}).status_code == 403
    assert client.post("/call", content='{"fn": "schema", "args": ["ic"]}', headers={"Content-Type": "text/plain"}).status_code == 422


# --------------------------------------------------------------------------- workers, jobs, sweeps, kept answers
E2 = ["acceleration", "skidpad"]
MASS = "vehicle:mass.mass_no_driver"


def _post(fn, args, **more):
    return client.post("/call", json={"fn": fn, "args": args, **more}, headers=PAGE)


def _wait(job_id, until=("done", "error", "cancelled"), limit=300):
    seen, texts, end = -1, [], time.time() + limit
    while time.time() < end:
        j = client.get(f"/jobs/{job_id}", params={"seen": seen, "wait": 5}).json()
        seen = j["version"]
        if j["progress"] and (not texts or texts[-1] != j["progress"]):
            texts.append(j["progress"])
        if j["state"] in until:
            return j, texts
    raise AssertionError(f"job {job_id} still {j['state']} after {limit} s")


def test_a_sweep_on_several_workers_is_the_sweep():
    """Split over the workers and joined, a sweep is the bridge's own sweep, text for text."""
    args = ["ic", MASS, [200.0, 211.4, 225.0], E2, {}]
    r = _post("sweep", args, fresh=True)
    assert r.status_code == 200, r.text[-400:]
    assert r.text == json.dumps(bridge.sweep(*args))
    assert server.POOL.describe()["started"] >= 2            # it did use more than one process


def test_a_kept_answer_is_reused_until_a_model_file_changes():
    args = ["ic", {MASS: 207.0}, ["acceleration"], False]
    first = _post("run", args)
    again = _post("run", args)
    assert first.headers["X-Reused"] == "0" and again.headers["X-Reused"] == "1" and again.text == first.text
    assert _post("run", args, fresh=True).headers["X-Reused"] == "0"          # asked to compute it again
    cfg = server.ROOT / "IC" / "configs" / "ct17_baseline.yaml"
    st = cfg.stat()
    try:
        os.utime(cfg, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000_000))    # as if the config had been edited
        time.sleep(0.6)                                                        # the stamps are looked up every half second
        assert _post("run", args).headers["X-Reused"] == "0"
    finally:
        os.utime(cfg, ns=(st.st_atime_ns, st.st_mtime_ns))
        time.sleep(0.6)
    assert _post("run", args).headers["X-Reused"] == "1"                       # the file is as it was: the first answer again


def test_a_job_reports_and_finishes():
    args = ["ic", {}, {}, "spring_f", [30000.0, 35000.0], E2]
    j = client.post("/jobs", json={"fn": "susp_sweep", "args": args, "fresh": True}, headers=PAGE).json()
    assert j["state"] in ("queued", "running")
    done, texts = _wait(j["id"])
    assert done["state"] == "done" and done["parts"] == 2, done
    assert any("values" in t for t in texts), texts
    r = client.get(f"/jobs/{j['id']}/result")
    assert r.status_code == 200 and len(r.json()["rows"]) == 2
    assert any(x["id"] == j["id"] for x in client.get("/jobs").json())


def test_a_job_can_be_stopped_and_the_engine_carries_on():
    j = client.post("/jobs", json={"fn": "transient", "args": ["ic"], "fresh": True}, headers=PAGE).json()
    _wait(j["id"], until=("running", "done", "error", "cancelled"))
    time.sleep(2.0)
    t0 = time.time()
    stopped = client.post(f"/jobs/{j['id']}/cancel", headers=PAGE).json()
    assert stopped["state"] == "cancelled" and time.time() - t0 < 6, stopped
    assert client.get(f"/jobs/{j['id']}/result").status_code == 410
    assert _post("schema", ["ic"]).status_code == 200                           # a new worker took its place
    assert server.POOL.describe()["stopped"] >= 1


def test_a_job_that_fails_says_why():
    j = client.post("/jobs", json={"fn": "schema", "args": ["no-such-car"]}, headers=PAGE).json()
    done, _ = _wait(j["id"])
    assert done["state"] == "error" and "no-such-car" in done["error"]
    assert client.get(f"/jobs/{j['id']}/result").status_code == 500
    assert client.post("/jobs", json={"fn": "_load", "args": ["ic"]}, headers=PAGE).status_code == 404
    assert client.get("/jobs/nope").status_code == 404


def test_health_tells_what_the_engine_has():
    _post("tracks", ["ev"], fresh=True)
    _post("tracks", ["ev"])
    h = client.get("/health").json()
    assert h["workers"] == 3 and h["pool"]["calls"] > 0 and h["kept"]["kept"] > 0 and h["kept"]["reused"] > 0
    assert h["kept"]["answers"] > 0 and isinstance(h["native"], list)


# --------------------------------------------------------------------------- what only the engine runs (engine/native.py)
def test_a_live_multibody_event_has_the_shape_of_the_exported_one():
    """mb_live gives the Multibody page an event exactly as assets/data/mb/<car>.json holds one."""
    pytest.importorskip("casadi")
    assert "mb_live" in client.get("/health").json()["native"]
    r = _post("mb_live", ["ic", {}, "skidpad", "axle"])
    assert r.status_code == 200, r.text[-600:]
    out = r.json()
    ev = out["event"]
    assert out["model"] == "axle" and ev["live"] is True and ev["grade"] in "ABCF" and 4.0 < ev["time"] < 7.0
    site = server.ROOT.parent / "PLS" / "assets" / "data" / "mb" / "ic.json"
    if site.exists():                                     # the website checkout next to this one
        ref = json.loads(site.read_text())["events"]["skidpad"]
        assert not set(ref) - set(ev) - {"log_time", "log_name"}, sorted(set(ref) - set(ev))
    heavier = _post("mb_live", ["ic", {MASS: 240.0}, "skidpad", "axle"]).json()
    assert heavier["inputs_changed"] == 1 and heavier["event"]["time"] != ev["time"]      # the page's inputs reach the solve


def test_live_functions_refuse_what_they_do_not_know():
    pytest.importorskip("casadi")
    r = _post("mb_live", ["ic", {}, "skidpad", "no-such-model"])
    assert r.status_code == 500 and "model must be one of" in r.json()["error"]


def test_cfd_states_lists_what_can_be_solved():
    pytest.importorskip("numba")
    r = _post("cfd_states", [])
    assert r.status_code == 200, r.text[-600:]
    rows = r.json()["states"]
    assert {x["state"] for x in rows} >= {"base", "heave", "pitch", "yaw"} and all(isinstance(x["solved"], bool) for x in rows)
    assert _post("cfd_states", []).headers["X-Reused"] == "0"       # never a kept answer: it depends on CAD files


# --------------------------------------------------------------------------- the multibody ladder and the screen
def test_the_ladder_lists_its_rungs_quickest_first():
    pytest.importorskip("casadi")
    r = _post("mb_rungs", ["ic", "acceleration"])
    assert r.status_code == 200, r.text[-600:]
    rungs = r.json()["rungs"]
    assert [x["model"] for x in rungs] == ["axle", "corner", "mbd"]
    assert rungs[0]["estimate_s"] < rungs[1]["estimate_s"] <= rungs[2]["estimate_s"]


def test_a_rung_without_the_quasi_steady_lap():
    """The ladder's rungs are checked against each other: with qss off a solve never touches the archived sim."""
    pytest.importorskip("casadi")
    j = client.post("/jobs", json={"fn": "mb_live", "args": ["ic", {}, "skidpad", "axle", False], "fresh": True}, headers=PAGE).json()
    done, texts = _wait(j["id"])
    assert done["state"] == "done", done
    assert texts and not any("quasi-steady" in t for t in texts), texts
    ev = client.get(f"/jobs/{j['id']}/result").json()["event"]
    assert ev["qss_time"] is None and ev["qss"] is None and 4.0 < ev["time"] < 7.0


def test_a_screen_is_split_over_the_workers_and_ranks_the_values():
    pytest.importorskip("casadi")
    values = [220.0, 260.0]
    r = _post("mb_screen", ["ic", MASS, values, "skidpad", {}, "axle"], fresh=True)
    assert r.status_code == 200, r.text[-600:]
    assert server._values_at("mb_screen", ["ic", MASS, values, "skidpad", {}, "axle"]) == 2      # one worker per value
    rows = r.json()["rows"]
    assert [x["value"] for x in rows] == values and all("error" not in x for x in rows), rows
    assert all(x["grade"] in "ABCF" and 4.0 < x["time"] < 7.0 for x in rows)
    again = _post("mb_screen", ["ic", MASS, values + [240.0], "skidpad", {}, "axle"])
    assert again.headers["X-Reused"] == "2" and len(again.json()["rows"]) == 3      # only the new value is solved


# --------------------------------------------------------------------------- what the stamps watch
def test_the_code_stamp_watches_the_model_and_the_native_calls_only():
    store = server.store
    files = {os.path.relpath(f, store.ROOT) for f in store._files((".py",))}
    assert "web/engine/native.py" in files               # a change to a live solve must not be answered from before it
    assert "web/bridge/lapsim_web.py" in files and "IC/fsae_vd/vehicle.py" in files
    assert "web/engine/server.py" not in files           # the server and the tests do not change an answer
    assert not any(f.startswith(("web/tests/", "IC/tests/")) for f in files)


def test_every_native_call_names_the_package_it_needs():
    text = Path(server.__file__).with_name("native.py").read_text()
    listed = set(re.findall(r'"(\w+)":', text[text.index("FUNCTIONS = {"):]))
    assert set(server.NATIVE) == listed == {"mb_live", "mb_rungs", "mb_screen", "cfd_live", "cfd_states"}
    assert server.SPLIT >= {"sweep", "susp_sweep", "studio_sweep", "diff_sweep", "mb_screen"}
    assert server.NOT_KEPT <= set(server.NATIVE)         # what is not kept is the CFD, which keeps its own runs
