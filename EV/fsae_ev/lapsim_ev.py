"""Forwards to ``legacy.qss.lapsim_ev``: the quasi-steady EV lap simulation is archived (see legacy/qss/__init__.py).
Loaded on first use, so importing this package does not load it."""
from ._paths import LAPSIM_ROOT  # noqa: F401  (puts IC/ on the import path)


def __getattr__(name):
    if name.startswith("__"):
        raise AttributeError(name)
    import importlib
    return getattr(importlib.import_module("legacy.qss.lapsim_ev"), name)
