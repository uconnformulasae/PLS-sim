"""The local engine's workers: separate Python processes that each hold the bridge and run one call at a time.

Why processes: several calls at once (the values of a sweep on several cores), and a call can be stopped by ending
its process, which a thread cannot be. A worker is started when first needed and kept, so what it has in memory
(the grip envelopes of the cars it has seen) serves the next call. A worker that was started before the model's code
last changed is replaced before it is used again, so an answer always comes from the code on disk.
"""
from __future__ import annotations

import multiprocessing as mp
import os
import threading
import time


class Cancelled(Exception):
    """The call was stopped before it finished."""


class BridgeError(Exception):
    """The bridge function raised: the text is the Python traceback."""


def _worker(conn, root, env):
    """Runs in the worker process: import the bridge once, then answer calls until told to stop."""
    import json
    import sys
    import traceback
    os.environ.update(env)
    os.environ.setdefault("LAPSIM_HOME", root)
    sys.path.insert(0, os.path.join(root, "web", "bridge"))
    try:
        import lapsim_web
    except Exception:  # noqa: BLE001
        conn.send(("failed", traceback.format_exc()))
        return
    conn.send(("ready", os.getpid()))
    sys.path.insert(0, os.path.join(root, "web", "engine"))
    native_names = set(env.get("PLS_NATIVE", "").split(","))
    lapsim_web.PROGRESS = lambda text: conn.send(("progress", text))
    while True:
        try:
            msg = conn.recv()
        except (EOFError, OSError):
            return
        if msg is None:
            return
        fn, args = msg
        try:
            if fn in native_names:                          # what only native Python runs (CasADi, Numba): engine/native.py
                import native
                f = native.FUNCTIONS[fn]
            else:
                f = getattr(lapsim_web, fn)
            conn.send(("done", json.dumps(f(*args))))
        except Exception:  # noqa: BLE001
            conn.send(("error", traceback.format_exc()))


class Worker:
    def __init__(self, root, env, code):
        ctx = mp.get_context("spawn")
        self.conn, child = ctx.Pipe()
        self.code = code
        self.proc = ctx.Process(target=_worker, args=(child, root, env), daemon=True, name="pls-engine-worker")
        self.proc.start()
        child.close()
        self.calls = 0
        self.ready = False

    def wait_ready(self, cancelled):
        while not self.ready:
            if cancelled.is_set():
                raise Cancelled()
            if self.conn.poll(0.1):
                kind, text = self.conn.recv()
                if kind == "failed":
                    raise BridgeError(text)
                self.ready = True
            elif not self.proc.is_alive():
                raise BridgeError("a worker process ended while starting")

    def stop(self):
        try:
            if self.proc.is_alive():
                self.proc.terminate()
                self.proc.join(2)
                if self.proc.is_alive():
                    self.proc.kill()
        finally:
            self.conn.close()


class Pool:
    def __init__(self, root, size=None, env=None):
        cores = os.cpu_count() or 2
        self.size = int(size or os.environ.get("PLS_ENGINE_WORKERS") or max(1, min(4, cores // 2)))
        self.root, self.env = str(root), dict(env or {})
        self._idle: list[Worker] = []                 # the most recently used last: it is the next one taken
        self._busy: set[Worker] = set()
        self._cv = threading.Condition()
        self.stats = {"calls": 0, "started": 0, "stopped": 0, "replaced": 0}

    # ---- taking and returning a worker
    def _take(self, code, cancelled):
        with self._cv:
            while True:
                if cancelled.is_set():
                    raise Cancelled()
                while self._idle:
                    w = self._idle.pop()
                    if w.code == code and w.proc.is_alive():
                        self._busy.add(w)
                        return w
                    w.stop()                           # started on older code, or gone
                    self.stats["replaced"] += 1
                if len(self._busy) < self.size:
                    w = Worker(self.root, self.env_for(code), code)
                    self.stats["started"] += 1
                    self._busy.add(w)
                    return w
                self._cv.wait(0.2)

    def env_for(self, code):
        return dict(self.env)

    def _give_back(self, w, ok):
        with self._cv:
            self._busy.discard(w)
            if ok and w.proc.is_alive():
                self._idle.append(w)
            else:
                w.stop()
            self._cv.notify_all()

    # ---- one call
    def call(self, fn, args, code, cancelled=None, progress=None, started=None) -> str:
        """The JSON text of bridge.fn(*args). Raises BridgeError (the traceback) or Cancelled."""
        cancelled = cancelled or threading.Event()
        w = self._take(code, cancelled)
        ok = False
        try:
            w.wait_ready(cancelled)
            if started:
                started()
            w.conn.send((fn, args))
            w.calls += 1
            self.stats["calls"] += 1
            while True:
                if cancelled.is_set():
                    self.stats["stopped"] += 1
                    raise Cancelled()
                if w.conn.poll(0.1):
                    kind, text = w.conn.recv()
                    if kind == "progress":
                        if progress:
                            progress(text)
                        continue
                    if kind == "done":
                        ok = True
                        return text
                    ok = True                           # the function raised; the worker itself is fine
                    raise BridgeError(text)
                if not w.proc.is_alive():
                    raise BridgeError("the worker process ended during the call (out of memory, or a crash in a library)")
        except (EOFError, OSError) as e:
            raise BridgeError(f"lost the worker process: {e}") from None
        finally:
            self._give_back(w, ok)

    def describe(self):
        with self._cv:
            return {"size": self.size, "idle": len(self._idle), "busy": len(self._busy), **self.stats}

    def close(self):
        with self._cv:
            ws = self._idle + list(self._busy)
            self._idle, self._busy = [], set()
        for w in ws:
            w.stop()

    def warm(self, code):
        """Start one worker now so the first call does not wait for the imports."""
        def go():
            try:
                c = threading.Event()
                w = self._take(code, c)
                try:
                    w.wait_ready(c)
                    self._give_back(w, True)
                except Exception:  # noqa: BLE001
                    self._give_back(w, False)
            except Exception:  # noqa: BLE001
                pass
        threading.Thread(target=go, daemon=True).start()
        time.sleep(0)
