"""Which config values move the four-event lap simulation? Writes fsae_compare/lap_effect.csv.

Every numeric / switch / list value of configs/ct17_baseline.yaml and configs/ct17_powertrain.yaml is nudged
(+10 %, +1 for counts, a switch flipped, 0 -> 0.1) on the calibrated car, the four events (+ efficiency) are run, and the
largest change of any time or score is recorded. The comparison panels use the file to mark values that do not move
the quasi-steady lap (dampers, brake hardware, tire temperatures, ...): their effect is in a detail tab only.

    python tools/checks/audit_lap_effect.py            # ~40 min on 7 cores; re-run when the model changes
"""
import contextlib
import dataclasses as dc
import io
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def fields(obj, prefix):
    out = []
    for f in dc.fields(obj):
        v = getattr(obj, f.name)
        p = f"{prefix}.{f.name}"
        if dc.is_dataclass(v):
            out += fields(v, p)
        elif isinstance(v, bool):
            out.append((p, "bool", v))
        elif isinstance(v, (int, float)):
            out.append((p, "num", v))
        elif isinstance(v, list) and v and all(isinstance(x, (int, float)) for x in v):
            out.append((p, "list", v))
    return out


CAR = None


def init():
    global CAR
    import fsae_susp as SU
    from fsae_vd import notebook_utils as nu
    with contextlib.redirect_stdout(io.StringIO()):
        CAR = SU.baseline_car(nu.ROOT, nu.load_track_set("ic_2026"))


def score(cfg, ptc):
    from fsae_vd import aero_study as AS
    with contextlib.redirect_stdout(io.StringIO()):
        return AS.score(AS.run(cfg, ptc))


def job(item):
    path, kind, v = item
    from fsae_pt.sweep import _apply
    c, p = CAR.cfg.copy(), CAR.ptc.copy()
    try:
        if kind == "bool":
            nv = not v
        elif kind == "list":
            nv = [x * 1.05 for x in v]
        elif isinstance(v, int):
            nv = v + 1
        else:
            nv = v * 1.1 if v != 0 else 0.1
        _apply(c, p, path, nv)
        return path, score(c, p), "ok"
    except Exception as e:
        return path, None, f"{type(e).__name__}: {e}"[:150]


def main(workers=7):
    init()
    base = score(CAR.cfg, CAR.ptc)
    items = fields(CAR.cfg, "vd") + fields(CAR.ptc, "pt")
    print(len(items), "values to test", flush=True)
    t = time.time()
    with ProcessPoolExecutor(workers, initializer=init) as ex:
        res = list(ex.map(job, items, chunksize=2))
    rows = []
    for path, s, st in res:
        if s is None:
            rows.append({"key": path, "moves_lap": "error", "largest_change": np.nan, "status": st})
            continue
        d = max(abs(s[k] - base[k]) for k in base
                if isinstance(base[k], float) and np.isfinite(base[k]) and np.isfinite(s.get(k, np.nan)))
        rows.append({"key": path, "moves_lap": "yes" if d >= 1e-6 else "no", "largest_change": d, "status": st})
    out = ROOT / "fsae_compare" / "lap_effect.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"{time.time() - t:.0f} s -> {out}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 7)
