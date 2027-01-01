"""Reading a YAML file once: the parsed file is kept until the file changes (its size or time of last change).

Every run loads the car's configs again; parsing them is the slow part of that, and they seldom change between
runs. ``load_yaml`` returns a fresh copy each time, so the caller may change what it gets (the config loaders pop
keys off it) without touching the kept one.
"""
from __future__ import annotations

import copy
import os

import yaml

_Loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)      # the C reader where PyYAML has it: same result, faster
_kept: dict = {}


def load_yaml(path):
    """The file's content as ``yaml.safe_load`` gives it (None for an empty file)."""
    p = os.fspath(path)
    st = os.stat(p)
    key = (os.path.abspath(p), st.st_size, st.st_mtime_ns)
    if key not in _kept:
        for k in [k for k in _kept if k[0] == key[0]]:
            del _kept[k]
        with open(p, encoding="utf-8") as fh:
            _kept[key] = yaml.load(fh, Loader=_Loader)
    return copy.deepcopy(_kept[key])
