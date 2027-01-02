"""The local engine: the website's bridge (web/bridge/lapsim_web.py) served by native Python on this machine.

The site sends the same message it sends its in-browser Python (assets/js/runtime/worker.js): a bridge function name and
its arguments, and gets back the same JSON text. A page opened from localhost uses this engine when it is running
and the browser's Python when it is not, so nothing changes for the public site.

    python web/engine/server.py                 # http://127.0.0.1:8765
    python web/engine/server.py --reload        # ... and restart when a .py file in web/engine/ changes

What it adds to the browser's Python:
  * worker processes (pool.py): calls run side by side, and a call can be stopped;
  * jobs: start a call, follow what it is doing, stop it (POST /jobs, GET /jobs/<id>, POST /jobs/<id>/cancel);
  * sweeps on several cores: the values of sweep / susp_sweep / studio_sweep / diff_sweep run one per worker;
  * answers kept on disk (store.py): a call asked before, with the same model files, is answered at once;
  * no rebuild after a model or config change: the next call runs the files as they are;
  * what a browser cannot run (native.py): mb_live, a minimum-lap-time multibody solve (CasADi / IPOPT) with the
    page's inputs, and cfd_live, an fsae_cfd run (Numba) with its 3-D flow.

Only this machine can reach it: it listens on 127.0.0.1 and refuses requests from pages that are not local.
"""
from __future__ import annotations

import argparse
import atexit
import importlib.util
import inspect
import json
import os
import platform
import re
import subprocess
import sys
import threading
import time
import traceback
import uuid
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]            # the PLS-sim checkout (IC/, EV/, web/)
os.environ.setdefault("LAPSIM_HOME", str(ROOT))       # as on the site: the bridge then works from IC/
sys.path.insert(0, str(ROOT / "web" / "bridge"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from fastapi import FastAPI, HTTPException, Request  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from fastapi.responses import Response  # noqa: E402
from pydantic import BaseModel  # noqa: E402

import lapsim_web  # noqa: E402
import store  # noqa: E402
from pool import BridgeError, Cancelled, Pool  # noqa: E402

PORT = 8765
API = 2                                               # raised when the messages change
LOCAL = r"^https?://(localhost|127\.0\.0\.1|\[::1\])(:\d+)?$"
NOT_FOR_PAGES = {"stub_matplotlib"}
SPLIT = {"sweep", "susp_sweep", "studio_sweep", "diff_sweep", "mb_screen"}     # one run per value, rows joined in order
KEEP_JOBS = 60                                         # finished jobs remembered


NATIVE = {"mb_live": "casadi", "mb_rungs": "casadi", "mb_screen": "casadi", "cfd_live": "numba", "cfd_states": "numba"}      # engine/native.py: what each needs
NATIVE_VALUES = {"mb_screen": ["car", "key", "values", "event", "overrides", "model"]}     # its arguments (native.py is not imported here)
NOT_KEPT = {"cfd_live", "cfd_states"}                 # they depend on CAD files the stamps do not watch (they keep their own runs)


def _has(module):
    return importlib.util.find_spec(module) is not None


def functions() -> dict:
    """What a page may call: the bridge's public functions, and the engine's own where their package is installed."""
    f = {n: f for n, f in vars(lapsim_web).items()
         if inspect.isfunction(f) and not n.startswith("_") and n not in NOT_FOR_PAGES and f.__module__ == lapsim_web.__name__}
    f.update({n: None for n, needs in NATIVE.items() if _has(needs)})
    return f


def _sim_version() -> str:
    try:
        git = lambda *a: subprocess.run(("git", "-C", str(ROOT)) + a, capture_output=True, text=True, timeout=5).stdout.strip()  # noqa: E731
        return git("rev-parse", "--short", "HEAD") + ("+changes" if git("status", "--porcelain", "--untracked-files=no") else "")
    except Exception:  # noqa: BLE001
        return "unknown"


# --------------------------------------------------------------------------- running a call
STAMPS = store.Stamps()
ANSWERS = store.Answers()
POOL = Pool(ROOT)
POOL.env_for = lambda code: {"PLS_NATIVE": ",".join(NATIVE), **({"LAPSIM_GGV_DIR": str(store.ggv_dir(code))} if store.enabled() else {})}
atexit.register(POOL.close)


def _one(fn, args, cancelled, progress, fresh=False, started=None):
    """One bridge call: the kept answer if nothing it depends on changed, else a worker's. -> (JSON text, reused)."""
    stamps = STAMPS.now()
    key = ANSWERS.key(fn, args, *stamps)
    keep = fn not in NOT_KEPT
    if keep and not fresh:
        text = ANSWERS.get(key)
        if text is not None:
            return text, True
    text = POOL.call(fn, args, stamps[0], cancelled, progress, started)
    if keep and (store.code_stamp(), store.data_stamp()) == stamps:        # a file changed during the call: do not keep it
        ANSWERS.put(key, text)
    return text, False


def _values_at(fn, args):
    """Where the list of values sits in the arguments of a sweep, or None when the call is not to be split."""
    if fn not in SPLIT:
        return None
    names = NATIVE_VALUES.get(fn)
    if names is None:
        f = getattr(lapsim_web._studios, fn, None) or getattr(lapsim_web, fn)
        names = list(inspect.signature(f).parameters)
    i = names.index("values") if "values" in names else -1
    if 0 <= i < len(args) and isinstance(args[i], list) and len(args[i]) > 1:
        return i
    return None


def execute(fn, args, cancelled=None, progress=None, fresh=False, started=None):
    """A bridge call, a sweep split over the workers. -> (JSON text, how many parts were kept answers, parts)."""
    cancelled = cancelled or threading.Event()
    progress = progress or (lambda text: None)
    i = _values_at(fn, args)
    if i is None:
        text, reused = _one(fn, args, cancelled, progress, fresh, started)
        return text, int(reused), 1
    values, done, lock = args[i], [0], threading.Lock()

    def part(v):
        r = _one(fn, args[:i] + [[v]] + args[i + 1:], cancelled, None, fresh, started)
        with lock:
            done[0] += 1
            progress(f"{done[0]} of {len(values)} values done…")
        return r

    progress(f"{len(values)} values on up to {POOL.size} cores…")
    with ThreadPoolExecutor(max_workers=POOL.size) as ex:
        futures = [ex.submit(part, v) for v in values]
        try:
            parts = [f.result() for f in futures]
        except BaseException:
            cancelled.set()                                       # one failed or was stopped: stop the rest
            raise
    out = None
    for text, _ in parts:
        p = json.loads(text)
        if out is None:
            out = p
        else:
            out["rows"].extend(p["rows"])
    return json.dumps(out), sum(r for _, r in parts), len(parts)


# --------------------------------------------------------------------------- jobs
class Job:
    def __init__(self, fn, args, fresh):
        self.id = uuid.uuid4().hex[:12]
        self.fn, self.args, self.fresh = fn, args, fresh
        self.state, self.progress, self.text, self.error = "queued", "", None, None
        self.created, self.started, self.ended = time.time(), None, None
        self.reused = self.parts = 0
        self.version = 0
        self.cancelled = threading.Event()
        said = [str(a) for a in args[:4] if isinstance(a, str) and len(a) < 40]
        n_in = next((len(a) for a in args if isinstance(a, dict) and a), 0)
        self.label = fn + (" · " + ", ".join(said) if said else "") + (f" · {n_in} changed input{'s' if n_in != 1 else ''}" if n_in else "")

    def summary(self):
        now = self.ended or time.time()
        return {"id": self.id, "fn": self.fn, "label": self.label, "at": round(self.created), "state": self.state, "progress": self.progress, "version": self.version,
                "seconds": round(now - (self.started or self.created), 2), "waited": round((self.started or now) - self.created, 2),
                "parts": self.parts, "reused": self.reused, "error": self.error}


JOBS: "OrderedDict[str, Job]" = OrderedDict()
_changed = threading.Condition()


def _touch(job, **k):
    with _changed:
        for name, v in k.items():
            setattr(job, name, v)
        job.version += 1
        _changed.notify_all()


def _run_job(job):
    def started():
        if job.state == "queued":
            _touch(job, state="running", started=time.time())
    try:
        text, reused, parts = execute(job.fn, job.args, job.cancelled, lambda t: _touch(job, progress=t), job.fresh, started)
        _touch(job, state="done", text=text, reused=reused, parts=parts, ended=time.time(), started=job.started or time.time())
    except Cancelled:
        _touch(job, state="cancelled", ended=time.time())
    except BridgeError as e:
        _touch(job, state="cancelled" if job.cancelled.is_set() else "error", error=str(e), ended=time.time())
    except Exception:  # noqa: BLE001
        _touch(job, state="error", error=traceback.format_exc(), ended=time.time())


def _job(job_id) -> Job:
    job = JOBS.get(job_id)
    if job is None:
        raise HTTPException(404, "no such job (the engine remembers the last %d)" % KEEP_JOBS)
    return job


class Call(BaseModel):
    fn: str
    args: list = []
    fresh: bool = False                                # true: compute it again even if the answer is kept


app = FastAPI(title="PLS local engine", docs_url=None, redoc_url=None)
app.add_middleware(CORSMiddleware, allow_origin_regex=LOCAL, allow_methods=["GET", "POST", "DELETE"], allow_headers=["Content-Type"],
                   expose_headers=["X-Run-Seconds", "X-Reused"])
_started = time.time()
_version = _sim_version()


@app.middleware("http")
async def local_pages_only(request: Request, call_next):
    origin = request.headers.get("origin")
    if origin and not re.match(LOCAL, origin):
        return Response('{"error": "the local engine only answers pages opened from this machine"}', 403, media_type="application/json")
    return await call_next(request)


@app.get("/health")
def health():
    has = _has
    pool = POOL.describe()
    n, size = ANSWERS.size()
    return {"engine": "pls-engine", "api": API, "sim": _version, "python": platform.python_version(),
            "machine": platform.machine(), "cores": os.cpu_count(), "workers": pool["size"], "functions": len(functions()),
            "casadi": has("casadi"), "numba": has("numba"), "busy": pool["busy"] > 0, "up_s": round(time.time() - _started),
            "pool": pool, "kept": {"on": store.enabled(), "answers": n, "mb": round(size / 1e6, 1), **ANSWERS.stats},
            "fidelity": {**getattr(lapsim_web, "FIDELITY", {}), "gate": getattr(lapsim_web, "FIDELITY_GATE", {})},
            "native": sorted(n for n, needs in NATIVE.items() if has(needs)),
            "jobs": sum(j.state in ("queued", "running") for j in list(JOBS.values()))}


@app.get("/functions")
def list_functions():
    return sorted(functions())


def _known(fn):
    if fn not in functions():
        raise HTTPException(404, f"no bridge function named {fn!r}")


@app.post("/call")
def call(c: Call):
    """Run one bridge function and wait for it. The answer is the JSON text the browser's Python gives for the same
    call; an error is HTTP 500 with the Python traceback (the page shows its last line)."""
    _known(c.fn)
    t0 = time.perf_counter()
    try:
        text, reused, _ = execute(c.fn, c.args, fresh=c.fresh)
    except BridgeError as e:
        return Response(json.dumps({"error": str(e)}), 500, media_type="application/json")
    return Response(text, media_type="application/json",
                    headers={"X-Run-Seconds": f"{time.perf_counter() - t0:.3f}", "X-Reused": str(reused)})


@app.post("/jobs")
def start_job(c: Call):
    """Start a bridge call and return at once: follow it with GET /jobs/<id>, fetch GET /jobs/<id>/result."""
    _known(c.fn)
    job = Job(c.fn, c.args, c.fresh)
    with _changed:
        JOBS[job.id] = job
        for old in [j for j in JOBS.values() if j.state not in ("queued", "running")][:-KEEP_JOBS]:
            del JOBS[old.id]
    threading.Thread(target=_run_job, args=(job,), daemon=True, name=f"job-{job.id}").start()
    return job.summary()


@app.get("/jobs")
def list_jobs():
    return [j.summary() for j in reversed(list(JOBS.values()))]


@app.get("/jobs/{job_id}")
def job_status(job_id: str, seen: int = -1, wait: float = 0.0):
    """The job's state and what it is doing. With ``seen=<version>&wait=<seconds>`` the answer is held until
    something changes (or the wait runs out), so a page can follow a job without asking over and over."""
    job = _job(job_id)
    end = time.monotonic() + max(0.0, min(float(wait), 30.0))
    with _changed:
        while job.version == seen and job.state in ("queued", "running") and time.monotonic() < end:
            _changed.wait(end - time.monotonic())
    return job.summary()


@app.get("/jobs/{job_id}/result")
def job_result(job_id: str):
    job = _job(job_id)
    if job.state == "done":
        return Response(job.text, media_type="application/json", headers={"X-Reused": str(job.reused)})
    if job.state == "error":
        return Response(json.dumps({"error": job.error}), 500, media_type="application/json")
    if job.state == "cancelled":
        return Response('{"error": "the job was stopped"}', 410, media_type="application/json")
    return Response('{"error": "the job has not finished"}', 409, media_type="application/json")


@app.post("/jobs/{job_id}/cancel")
@app.delete("/jobs/{job_id}")
def cancel_job(job_id: str):
    """Stop a job: its worker process is ended (a new one starts with the next call)."""
    job = _job(job_id)
    if job.state in ("queued", "running"):
        job.cancelled.set()
        end = time.monotonic() + 5
        with _changed:
            while job.state in ("queued", "running") and time.monotonic() < end:
                _changed.wait(0.2)
    return job.summary()


@app.delete("/cache")
def clear_cache():
    """Forget every kept answer and shared envelope."""
    ANSWERS.clear()
    store.forget_old_envelopes("")
    return {"cleared": True}


def main():
    import uvicorn
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--port", type=int, default=PORT, help=f"default {PORT}: the port the site looks for")
    ap.add_argument("--workers", type=int, help=f"worker processes (default {POOL.size} on this machine)")
    ap.add_argument("--reload", action="store_true", help="restart when a .py file in web/engine/ changes")
    a = ap.parse_args()
    if a.workers:
        os.environ["PLS_ENGINE_WORKERS"] = str(a.workers)
        POOL.size = a.workers
    print(f"PLS local engine: sim {_version}, {len(functions())} bridge functions, {POOL.size} workers, http://127.0.0.1:{a.port}")
    if a.reload:
        # the model and the bridge need no restart: a worker started on older code is replaced before its next call
        uvicorn.run("server:app", host="127.0.0.1", port=a.port, reload=True, app_dir=str(Path(__file__).parent),
                    reload_dirs=[str(Path(__file__).parent)])
    else:
        store.forget_old_envelopes(store.code_stamp())
        POOL.warm(store.code_stamp())
        uvicorn.run(app, host="127.0.0.1", port=a.port)


if __name__ == "__main__":
    main()
