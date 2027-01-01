"""One bridge call from the command line, with no server: for timing a call or stepping through it in a debugger.

    python web/engine/call.py schema '["ic"]'
    python web/engine/call.py run '["ic", {}, ["acceleration", "skidpad", "autocross"], false]'
    python web/engine/call.py run '["ic"]' --out results/run_ic.json

The arguments are the JSON list the page sends. Prints the time taken and the size of the answer.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("fn", help="a bridge function, e.g. run, sweep, transient")
    ap.add_argument("args", nargs="?", default="[]", help="its arguments as a JSON list")
    ap.add_argument("--out", type=Path, help="write the answer to this file")
    a = ap.parse_args()
    out_path = a.out.resolve() if a.out else None            # before the bridge moves to IC/
    os.environ.setdefault("LAPSIM_HOME", str(ROOT))
    sys.path.insert(0, str(ROOT / "web" / "bridge"))
    import lapsim_web
    t0 = time.perf_counter()
    text = json.dumps(getattr(lapsim_web, a.fn)(*json.loads(a.args)))
    print(f"{a.fn}: {time.perf_counter() - t0:.2f} s, {len(text) / 1e3:.0f} kB of JSON", file=sys.stderr)
    if out_path:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text)
    else:
        print(text[:2000] + (" ..." if len(text) > 2000 else ""))


if __name__ == "__main__":
    main()
