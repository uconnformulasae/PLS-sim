"""Forwards to ``legacy.qss.lapsim_pt``: the gear-by-gear quasi-steady lap simulation is archived (see legacy/qss/__init__.py).
Loaded on first use, so importing this package does not load it."""

def __getattr__(name):
    if name.startswith("__"):
        raise AttributeError(name)
    import importlib
    return getattr(importlib.import_module("legacy.qss.lapsim_pt"), name)
