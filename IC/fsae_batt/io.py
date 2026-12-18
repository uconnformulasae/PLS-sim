"""Battery data: loading from AiM .xrk/.xrz, CSV exports and live recordings.

Every channel keeps its native time base (current at 100 Hz and cell voltages
at 10 Hz from a BMS are normal); the estimator merges them exactly.

Conventions after loading: current [A] positive = DISCHARGE, voltages [V],
temperatures [degC], time [s].
"""
from __future__ import annotations

import csv
import dataclasses as dc
import re
from pathlib import Path
from typing import Optional

import numpy as np

_UNIT = {"v": 1.0, "mv": 1e-3, "kv": 1e3, "a": 1.0, "ma": 1e-3, "ka": 1e3,
         "c": 1.0, "degc": 1.0, "°c": 1.0, "k": 1.0, "rpm": 1.0, "": 1.0}


@dc.dataclass
class BatteryData:
    t_i: Optional[np.ndarray] = None       # current time base
    i: Optional[np.ndarray] = None         # pack current, + = discharge
    i_sigma: Optional[np.ndarray] = None   # per-sample 1-sigma of i (model current); None -> sensor spec
    current_source: str = "sensor"         # 'sensor' | 'model'
    t_v: Optional[np.ndarray] = None       # voltage time base
    v_cells: Optional[np.ndarray] = None   # (K, Ns) cell (group) voltages, NaN where missing
    v_pack: Optional[np.ndarray] = None    # (K,) pack voltage on t_v
    t_temp: Optional[np.ndarray] = None
    temp: Optional[np.ndarray] = None      # (K, Ns) or (K, 1) degC
    rpm: Optional[tuple] = None            # (t, rpm) if logged
    meta: dict = dc.field(default_factory=dict)
    source: str = ""

    @property
    def mode(self):
        return "cells" if self.v_cells is not None else "pack"

    def window(self, t0, t1):
        """Copy restricted to t0 <= t <= t1."""
        d = dc.replace(self)
        def cut(t, *arrs):
            if t is None:
                return (None,) * (1 + len(arrs))
            m = (t >= t0) & (t <= t1)
            return (t[m],) + tuple(None if a is None else a[m] for a in arrs)
        d.t_i, d.i, d.i_sigma = cut(self.t_i, self.i, self.i_sigma)
        d.t_v, d.v_cells, d.v_pack = cut(self.t_v, self.v_cells, self.v_pack)
        d.t_temp, d.temp = cut(self.t_temp, self.temp)
        if self.rpm is not None:
            tr, xr = cut(self.rpm[0], self.rpm[1])
            d.rpm = (tr, xr)
        return d


# --------------------------------------------------------------------------- raw readers
def read_raw(path) -> dict:
    """All channels of a log as {raw_name: (t, x, unit)}."""
    path = Path(path)
    ext = path.suffix.lower()
    if ext in (".xrk", ".xrz"):
        return _raw_xrk(path)
    if ext == ".csv":
        with open(path, newline="", encoding="utf-8-sig", errors="replace") as fh:
            head = fh.readline().strip().lower().replace(" ", "")
        if head.startswith("t,kind,index,value"):
            return _raw_events(path)
        return _raw_csv(path)
    raise ValueError(f"unsupported file type {ext}")


def _raw_xrk(path):
    import warnings
    from libxrk import aim_xrk, ChannelMetadata
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        log = aim_xrk(str(path))
    out = {}
    for raw, table in log.channels.items():
        cols = [c for c in table.column_names if c != "timecodes"]
        t = np.asarray(table.column("timecodes").to_numpy(), float) / 1000.0
        x = np.asarray(table.column(cols[0]).to_numpy(zero_copy_only=False), float)
        try:
            unit = ChannelMetadata.from_channel_table(table).units or ""
        except Exception:
            unit = ""
        out[raw] = (t, x, unit)
    return out


def _num(s):
    try:
        return float(s)
    except ValueError:
        return np.nan


def _raw_csv(path):
    """RaceStudio CSV export or plain CSV with a time column (first column)."""
    with open(path, newline="", encoding="utf-8-sig", errors="replace") as fh:
        rows = list(csv.reader(fh))
    hdr = next((i for i, r in enumerate(rows) if r and r[0].strip().lower() in
                ("time", "time (s)", "time [s]", "t", "time_s", "timestamp")
                and sum(1 for c in r[1:] if c.strip()) >= 1), None)
    if hdr is None:
        raise ValueError(f"{path.name}: no time column")
    header = [h.strip() for h in rows[hdr]]
    units = [""] * len(header)
    start = hdr + 1
    if start < len(rows) and rows[start] and not np.isfinite(_num(rows[start][0] or "x")):
        units = ([u.strip() for u in rows[start]] + [""] * len(header))[:len(header)]
        start += 1
    data = np.array([[_num(v) for v in (r + [""] * len(header))[:len(header)]]
                     for r in rows[start:] if r and np.isfinite(_num(r[0]))], float)
    t = data[:, 0] / (1000.0 if units[0].lower() == "ms" else 1.0)
    out = {}
    for j, name in enumerate(header[1:], start=1):
        m = np.isfinite(data[:, j])
        out[name] = (t[m], data[m, j], units[j])
    return out


def _raw_events(path):
    """Live-recorder event log: t,kind,index,value (see live.Recorder)."""
    acc = {}
    with open(path, newline="") as fh:
        rd = csv.reader(fh)
        next(rd)
        for r in rd:
            if len(r) < 4:
                continue
            t, kind, idx, val = float(r[0]), r[1], r[2], float(r[3])
            name = {"current": "pack_current", "pack_voltage": "pack_voltage", "rpm": "rpm",
                    "pack_temp": "pack_temp"}.get(kind) or f"{kind}_{int(idx) + 1}"
            acc.setdefault(name, ([], []))
            acc[name][0].append(t)
            acc[name][1].append(val)
    units = {"pack_current": "A", "pack_voltage": "V"}
    return {k: (np.array(a), np.array(b), units.get(k, "V" if k.startswith("cell_v") else ""))
            for k, (a, b) in acc.items()}


# --------------------------------------------------------------------------- mapping
def _conv(x, unit, override=None):
    u = (override or unit or "").strip().lower()
    if u == "k":
        return x - 273.15
    f = _UNIT.get(u)
    if f is None:
        raise ValueError(f"unrecognized unit '{unit}'")
    return x * f


def _find(raw, spec):
    """Exact name, or 're:<pattern>' -> {index: name} (index 0-based)."""
    if spec is None:
        return None
    if spec.startswith("re:"):
        pat = re.compile(spec[3:], re.I)
        hits = {}
        for name in raw:
            m = pat.match(name.strip())
            if m:
                hits[int(m.group(1)) - 1] = name
        return hits or None
    return spec if spec in raw else None


def _matrix(raw, hits, n, units_override):
    """Put indexed channels on one time base (union of their timestamps, NaN where a cell has no sample)."""
    ts = np.unique(np.concatenate([raw[nm][0] for nm in hits.values()]))
    M = np.full((len(ts), n), np.nan)
    for k, nm in hits.items():
        if k >= n:
            continue
        t, x, u = raw[nm]
        j = np.searchsorted(ts, t)
        M[j, k] = _conv(x, u, units_override.get(nm))
    return ts, M


def from_raw(raw: dict, cfg, ptc=None) -> BatteryData:
    """Map raw channels to a BatteryData using ``cfg.channels``."""
    ch, ns = cfg.channels, int(cfg.pack.series)
    uo = ch.units or {}
    d = BatteryData()
    cells = _find(raw, ch.cell_voltage)
    pv = _find(raw, ch.pack_voltage)
    pc = _find(raw, ch.pack_current)
    if cells:
        d.t_v, d.v_cells = _matrix(raw, cells, ns, uo)
        if len(cells) < ns:
            d.meta["warning_cells"] = f"only {len(cells)} of {ns} cell-voltage channels found"
        if pv:
            t, x, u = raw[pv]
            d.v_pack = np.interp(d.t_v, t, _conv(x, u, uo.get(pv)))
    elif pv:
        t, x, u = raw[pv]
        d.t_v, d.v_pack = t, _conv(x, u, uo.get(pv))
    else:
        raise ValueError("no battery voltage channel found: set channels.pack_voltage or channels.cell_voltage")
    temps = _find(raw, ch.cell_temp)
    if temps:
        d.t_temp, d.temp = _matrix(raw, temps, ns, uo)
        d.temp = _fill_cols(d.temp)
    else:
        pt = _find(raw, ch.pack_temp)
        if pt:
            t, x, u = raw[pt]
            d.t_temp, d.temp = t, _conv(x, u, uo.get(pt))[:, None]
    rp = _find(raw, ch.rpm)
    if rp:
        d.rpm = (raw[rp][0], raw[rp][1])
    if pc:
        t, x, u = raw[pc]
        d.t_i, d.i = t, cfg.sensors.current_sign * _conv(x, u, uo.get(pc)) * (1 + cfg.sensors.current_gain_error)
        d.current_source = "sensor"
    elif cfg.current_model.enabled:
        d.t_i, d.i, d.i_sigma = model_current(d, cfg, ptc)
        d.current_source = "model"
    else:
        raise ValueError("no current channel and current_model.enabled is false")
    return d


def _fill_cols(M):
    """Forward/backward fill NaNs column-wise (temperatures are slow)."""
    M = M.copy()
    for j in range(M.shape[1]):
        c = M[:, j]
        ok = np.isfinite(c)
        if ok.any():
            M[:, j] = np.interp(np.arange(len(c)), np.flatnonzero(ok), c[ok])
    return M


def load_battery_log(path, cfg, ptc=None) -> BatteryData:
    d = from_raw(read_raw(path), cfg, ptc)
    d.source = str(path)
    return d


# --------------------------------------------------------------------------- current model
def model_current(d: BatteryData, cfg, ptc=None):
    """Battery current from the LV electrical model when no current sensor is fitted.

    Engine running: battery supplies (load - alternator), the alternator charges it
    when it has spare output, limited by the regulator (V_set - V)/R_c.
    Engine off (key on): battery supplies the loads.
    Cranking: current from the voltage dip, (V_before - V)/R_pack.
    Uncertainty is returned per sample (much larger during cranking); the
    estimator's current-offset state absorbs slow model error.
    """
    if d.v_pack is None and d.v_cells is None:
        raise ValueError("model current needs the pack voltage")
    t = d.t_v
    v = d.v_pack if d.v_pack is not None else np.nansum(d.v_cells, axis=1)
    cm = cfg.current_model
    if ptc is None:
        from fsae_pt.config import PTConfig
        ptc = PTConfig()
    from fsae_pt.electrical import Electrical
    el = Electrical(ptc)
    p_load = el.base_load()
    p_keyon = p_load - float(ptc.electrical.loads.get("water_pump_electric", 0) or 0)
    rpm = np.interp(t, d.rpm[0], d.rpm[1], left=0, right=0) if d.rpm is not None else np.zeros_like(t)
    idle = float(ptc.engine.idle_rpm)
    running = rpm > 0.6 * idle
    cranking = (rpm > 50) & ~running
    p_avail = el.available(rpm)
    v_safe = np.maximum(v, 6.0)
    p_chg_max = v_safe * np.maximum(cm.charge_voltage - v_safe, 0.0) / cm.charge_resistance
    p_alt = np.minimum(p_avail, p_load + p_chg_max)
    i = np.where(running, (p_load - p_alt) / v_safe, p_keyon / v_safe)
    sig = np.full_like(t, cm.noise)
    if cranking.any():
        p = cfg.params()
        r_pack = float(np.sum(p.r0) + p.r_ic)
        for a, b in _runs(cranking):
            pre = (t >= t[a] - 2.0) & (t < t[a]) & ~cranking
            v0 = float(np.median(v[pre])) if pre.any() else float(np.max(v[a:b + 1]))
            i[a:b + 1] = np.maximum(v0 - v[a:b + 1], 0) / r_pack
            sig[a:b + 1] = np.maximum(0.3 * i[a:b + 1], 10.0)
    return t.copy(), i, sig


def offset_from_window(d: BatteryData, t0, t1):
    """Current-sensor offset from a window where the true current is known to be zero
    (tractive system / master switch off, sensor powered). Returns (offset, 1-sigma).
    Put the result in cfg.sensors.current_offset / current_bias_std."""
    m = (d.t_i >= t0) & (d.t_i <= t1)
    if m.sum() < 10:
        raise ValueError("fewer than 10 current samples in the zero-current window")
    x = d.i[m]
    # samples are correlated (filtering in the sensor): use an effective count of n/10
    return float(np.mean(x)), float(max(np.std(x) / np.sqrt(max(m.sum() / 10, 1)), 0.01))


def _runs(mask):
    idx = np.flatnonzero(np.diff(np.r_[0, mask.astype(int), 0]))
    return list(zip(idx[::2], idx[1::2] - 1))
