"""Golden laps (roadmap F05): compare the models' lap times with tests/golden/golden_laps.json, or accept new ones.

    python tools/checks/golden_laps.py              # compare the fast laps (what CI runs)
    python tools/checks/golden_laps.py --slow       # also the slow ones (corner autocross ~30 min, full multibody autocross hours)
    python tools/checks/golden_laps.py --update     # write the current values as the new golden laps
    python tools/checks/golden_laps.py --only qss_autocross ocp_corner_skidpad

Update only on purpose (a model fix, a car change) and say in the commit message which laps moved and why.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def main(argv=None):
    from fsae_vd import golden as G
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--update", action="store_true", help="accept the current values")
    ap.add_argument("--slow", action="store_true", help="include the slow laps")
    ap.add_argument("--only", nargs="+", help="these laps only")
    a = ap.parse_args(argv)
    names = a.only or (G.FAST + (G.SLOW if a.slow else ()))
    gold = G.load()
    t0 = time.time()
    S = G.golden_study()
    print(f"golden car built ({time.time() - t0:.0f} s)")
    values, bad = {}, []
    for n in names:
        t1 = time.time()
        v = G.compute(S, n)
        values[n] = v
        msg = G.check(n, v, gold)
        g = gold.get(n, {}).get("time")
        print(f"  {n:24s} {v['time']:8.3f} s   golden {g if g is None else f'{g:8.3f} s'}"
              f"{'   grade ' + v['grade'] if 'grade' in v else ''}   ({time.time() - t1:.0f} s)"
              f"{'   <- ' + msg if msg else ''}")
        if msg:
            bad.append(msg)
    if a.update:
        G.save(values)
        print(f"wrote {len(values)} golden laps -> {G.GOLDEN_FILE.relative_to(ROOT)}")
        return 0
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
