"""A fingerprint of an object's whole state, for keeping results that are a pure function of it.

``fingerprint(veh)`` walks everything the object holds (numbers, text, arrays, tables, config objects, the
closures of its functions) and returns a hash. Two objects with the same fingerprint hold the same numbers, so a
result computed from one (the grip envelope, ``Vehicle.ggv``) can be reused for the other. It is taken from the
object as it is at that moment, so a change made after it was built (a calibration, a flag) is seen.

It refuses rather than guesses: an object it cannot read raises ``Unreadable`` and the caller computes as before.
A file named inside the object counts by its path, size and time of last change.
"""
from __future__ import annotations

import dataclasses as dc
import enum
import functools
import hashlib
import os
import struct
import types
from pathlib import PurePath

import numpy as np


class Unreadable(TypeError):
    """Something inside the object cannot be reduced to its values."""


_SKIP = ("_fp_skip",)                    # an object may list attributes that are only memory of past results


def fingerprint(obj, extra=()) -> str:
    h = hashlib.blake2b(digest_size=16)
    _walk(obj, h.update, {}, 0)
    _walk(extra, h.update, {}, 0)
    return h.hexdigest()


def _file(put, s):
    """A text that names a file: the file's size and time of last change count too."""
    if 2 < len(s) < 400 and "\n" not in s and ("/" in s or "\\" in s or "." in s[-6:]):
        try:
            st = os.stat(s)
        except (OSError, ValueError):
            return
        put(b"F" + struct.pack("<qq", st.st_size, st.st_mtime_ns))


def _walk(o, put, seen, depth):
    if depth > 60:
        raise Unreadable("nested too deep")
    if o is None or o is True or o is False:
        return put(b"N" if o is None else b"T" if o else b"f")
    t = type(o)
    if t is float or isinstance(o, (float, np.floating)):
        return put(b"d" + struct.pack("<d", float(o)))
    if isinstance(o, (int, np.integer)) and not isinstance(o, enum.Enum):
        return put(b"i" + str(int(o)).encode())
    if t is str:
        put(b"s" + o.encode("utf-8", "surrogatepass") + b"\0")
        return _file(put, o)
    if isinstance(o, (bytes, bytearray)):
        return put(b"b" + bytes(o) + b"\0")
    if t is complex:
        return put(b"c" + struct.pack("<dd", o.real, o.imag))
    if isinstance(o, PurePath):
        put(b"P" + str(o).encode() + b"\0")
        return _file(put, str(o))
    if isinstance(o, enum.Enum):
        return put(b"E" + f"{t.__module__}.{t.__qualname__}.{o.name}".encode() + b"\0")
    if isinstance(o, np.ndarray):
        if o.dtype.hasobject:
            put(b"O" + str(o.shape).encode())
            for x in o.ravel():
                _walk(x, put, seen, depth + 1)
            return None
        return put(b"A" + str(o.dtype).encode() + str(o.shape).encode() + np.ascontiguousarray(o).tobytes())
    if isinstance(o, np.generic):
        return put(b"g" + str(o.dtype).encode() + o.tobytes())
    if isinstance(o, (type, types.ModuleType, types.BuiltinFunctionType, np.ufunc)):
        return put(b"M" + f"{getattr(o, '__module__', '')}.{getattr(o, '__qualname__', getattr(o, '__name__', ''))}".encode() + b"\0")

    # containers and objects can refer back to themselves: each is read once, later meetings count by order of first meeting
    k = id(o)
    if k in seen:
        return put(b"R" + str(seen[k][0]).encode() + b"\0")
    seen[k] = (len(seen), o)              # holding o keeps its id from being reused during the walk

    if isinstance(o, dict):
        put(b"D" + str(len(o)).encode())
        try:
            items = sorted(o.items(), key=lambda kv: (type(kv[0]).__name__, kv[0]))
        except TypeError:
            items = sorted(o.items(), key=lambda kv: repr(kv[0]))
        for key, v in items:
            _walk(key, put, seen, depth + 1)
            _walk(v, put, seen, depth + 1)
        return None
    if isinstance(o, (list, tuple)):
        put((b"L" if isinstance(o, list) else b"U") + str(len(o)).encode())
        for v in o:
            _walk(v, put, seen, depth + 1)
        return None
    if isinstance(o, (set, frozenset)):
        put(b"S" + str(len(o)).encode())
        for v in sorted(o, key=repr):
            _walk(v, put, seen, depth + 1)
        return None
    if isinstance(o, (slice, range)):
        return put(b"r" + repr(o).encode())

    mod = t.__module__ or ""
    if mod.startswith("pandas"):
        import pandas as pd
        if isinstance(o, pd.DataFrame):
            put(b"df")
            _walk([str(c) for c in o.columns], put, seen, depth + 1)
            _walk(o.index.to_numpy(), put, seen, depth + 1)
            for c in o.columns:
                _walk(o[c].to_numpy(), put, seen, depth + 1)
            return _walk(dict(o.attrs), put, seen, depth + 1)
        if isinstance(o, (pd.Series, pd.Index)):
            put(b"ps")
            return _walk(o.to_numpy(), put, seen, depth + 1)
        raise Unreadable(f"pandas {t.__name__}")

    if isinstance(o, functools.partial):
        put(b"fp")
        _walk(o.func, put, seen, depth + 1)
        _walk(o.args, put, seen, depth + 1)
        return _walk(o.keywords, put, seen, depth + 1)
    if isinstance(o, types.MethodType):
        put(b"bm")
        _walk(o.__func__, put, seen, depth + 1)
        return _walk(o.__self__, put, seen, depth + 1)
    if isinstance(o, types.FunctionType):
        # a function is its code plus the values it closed over (a lambda made in __init__ carries numbers)
        c = o.__code__
        put(b"fn" + f"{o.__module__}.{o.__qualname__}".encode() + b"\0" + c.co_code)
        _walk([x for x in c.co_consts if not isinstance(x, types.CodeType)], put, seen, depth + 1)
        _walk(o.__defaults__, put, seen, depth + 1)
        _walk(o.__kwdefaults__, put, seen, depth + 1)
        for cell in o.__closure__ or ():
            try:
                _walk(cell.cell_contents, put, seen, depth + 1)
            except ValueError:                   # an empty cell
                put(b"e")
        return None
    if hasattr(o, "__wrapped__") and callable(o):          # functools.lru_cache and the like: the function inside
        put(b"w")
        return _walk(o.__wrapped__, put, seen, depth + 1)

    state = None
    if dc.is_dataclass(o):
        state = {f.name: getattr(o, f.name) for f in dc.fields(o)}
        state.update(getattr(o, "__dict__", {}))
    elif hasattr(o, "__dict__"):
        state = dict(vars(o))
    slots = [s for c in t.__mro__ for s in getattr(c, "__slots__", ()) if isinstance(s, str) and s not in ("__dict__", "__weakref__")]
    if slots:
        state = dict(state or {})
        state.update({s: getattr(o, s) for s in slots if hasattr(o, s)})
    if state is None:
        raise Unreadable(f"{mod}.{t.__qualname__}")
    skip = set(getattr(o, "_fp_skip", ()))
    put(b"o" + f"{mod}.{t.__qualname__}".encode() + b"\0")
    for name in sorted(state):
        if name in skip or name in _SKIP:
            continue
        put(b"a" + name.encode() + b"\0")
        _walk(state[name], put, seen, depth + 1)
    return None
