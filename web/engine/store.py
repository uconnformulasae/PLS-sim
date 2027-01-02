"""What the local engine keeps on disk: answers to bridge calls, and the stamps that say when one may be reused.

An answer is reused only when nothing it could depend on has changed: the function, its arguments, every file of
the model (code, configs, tables, tracks, the bridge) and the versions of Python, NumPy, SciPy and pandas. A file
counts by its path, size and time of last change, so an edit to a config or to the model is seen on the next call.

    PLS-sim/web/results/engine_cache/answers/   one gzip file per answer (results/ is not versioned)
    PLS-sim/web/results/engine_cache/ggv/<code stamp>/   grip envelopes shared by the workers (fsae_vd.vehicle)

    PLS_ENGINE_CACHE=0        keep nothing on disk
    PLS_ENGINE_CACHE_MB=1000  the most the answers may take; the oldest go first
    PLS_ENGINE_CACHE_DIR=...  another folder for all of it
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import platform
import shutil
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HOME = Path(os.environ.get("PLS_ENGINE_CACHE_DIR") or ROOT / "web" / "results" / "engine_cache")
CODE = (".py",)
DATA = (".yaml", ".yml", ".csv", ".tir", ".json", ".txt", ".dat")
SKIP_DIRS = {"__pycache__", "results", "logs", "notebooks", "tests", ".work", ".ipynb_checkpoints", "legacy", "engine"}
WATCHED = ("IC", "EV", "web")


def enabled() -> bool:
    return os.environ.get("PLS_ENGINE_CACHE", "1") not in ("0", "off", "false")


def _files(suffixes):
    for top in WATCHED:
        for folder, dirs, names in os.walk(ROOT / top):
            dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS)
            for n in sorted(names):
                if n.endswith(suffixes):
                    yield os.path.join(folder, n)
    native = str(ROOT / "web" / "engine" / "native.py")       # the engine's own model calls count; its server does not
    if native.endswith(suffixes):
        yield native


def _stamp(suffixes, extra=""):
    h = hashlib.blake2b(extra.encode(), digest_size=10)
    for f in _files(suffixes):
        try:
            st = os.stat(f)
        except OSError:
            continue
        h.update(f"{os.path.relpath(f, ROOT)}\0{st.st_size}\0{st.st_mtime_ns}\n".encode())
    return h.hexdigest()


def _versions() -> str:
    import numpy
    import pandas
    import scipy
    return f"py{platform.python_version()} np{numpy.__version__} sp{scipy.__version__} pd{pandas.__version__} {platform.machine()}"


def code_stamp() -> str:
    """Changes when any .py file of the model or the bridge changes, or a numerical library does."""
    return _stamp(CODE, _versions())


def data_stamp() -> str:
    """Changes when any config, table, track or other data file the model can read changes."""
    return _stamp(DATA)


def ggv_dir(code: str) -> Path:
    return HOME / "ggv" / code


def forget_old_envelopes(code: str):
    """Envelopes built by other versions of the code can never be asked for again."""
    for d in (HOME / "ggv").glob("*"):
        if d.is_dir() and d.name != code:
            shutil.rmtree(d, ignore_errors=True)


class Answers:
    """Answers to bridge calls, as the JSON text the bridge gave."""

    def __init__(self):
        self.dir = HOME / "answers"
        self.stats = {"reused": 0, "kept": 0}
        self._lock = threading.Lock()
        self._writes = 0

    def key(self, fn, args, code, data) -> str:
        text = json.dumps([fn, args], sort_keys=True, separators=(",", ":"), allow_nan=True)
        return hashlib.blake2b(f"{code}\0{data}\0{text}".encode(), digest_size=16).hexdigest()

    def _path(self, key) -> Path:
        return self.dir / key[:2] / (key + ".json.gz")

    def get(self, key):
        if not enabled():
            return None
        p = self._path(key)
        try:
            with gzip.open(p, "rt", encoding="utf-8") as fh:
                text = fh.read()
            os.utime(p)                                  # used now: the last to go when space runs out
        except (OSError, EOFError, gzip.BadGzipFile):
            return None
        self.stats["reused"] += 1
        return text

    def put(self, key, text):
        if not enabled():
            return
        p = self._path(key)
        try:
            p.parent.mkdir(parents=True, exist_ok=True)
            tmp = p.with_name(f".{p.name}.{os.getpid()}.{threading.get_ident()}")
            with gzip.open(tmp, "wt", encoding="utf-8", compresslevel=3) as fh:
                fh.write(text)
            os.replace(tmp, p)
        except OSError:
            return
        self.stats["kept"] += 1
        with self._lock:
            self._writes += 1
            if self._writes % 25 == 1:
                self._trim()

    def size(self):
        n = b = 0
        for p in self.dir.glob("*/*.json.gz"):
            try:
                b += p.stat().st_size
                n += 1
            except OSError:
                pass
        return n, b

    def _trim(self):
        limit = float(os.environ.get("PLS_ENGINE_CACHE_MB", "1000")) * 1e6
        files = []
        for p in self.dir.glob("*/*.json.gz"):
            try:
                st = p.stat()
                files.append((st.st_mtime, st.st_size, p))
            except OSError:
                pass
        total = sum(f[1] for f in files)
        for _, size, p in sorted(files):
            if total <= limit:
                break
            try:
                p.unlink()
                total -= size
            except OSError:
                pass

    def clear(self):
        shutil.rmtree(self.dir, ignore_errors=True)
        return True


class Stamps:
    """The stamps, looked up at most every half second (a walk over a few hundred files)."""

    def __init__(self):
        self._at, self._v, self._lock = 0.0, None, threading.Lock()

    def now(self):
        with self._lock:
            if self._v is None or time.monotonic() - self._at > 0.5:
                self._v, self._at = (code_stamp(), data_stamp()), time.monotonic()
            return self._v
