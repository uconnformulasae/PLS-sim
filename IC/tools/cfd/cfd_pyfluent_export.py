"""Run on the HPC next to the team's PyFluent workflow, after the Fluent case has converged.

Exports what fsae_cfd needs to check a local run against Fluent:
  * the solution interpolated at the probe points written by fsae_cfd.fluent.write_probe_points
  * force reports (drag / lift) per zone group

    python pyfluent_export.py --case ct17.cas.h5 --data ct17.dat.h5 --points probes.csv --out fluent_points.csv

Zone names, the drag/lift directions and the PyFluent API details differ between projects and
Fluent versions: check the CONFIG block and the calls marked "ADAPT" against your scripts.
"""
import argparse
import json

import numpy as np
import pandas as pd

CONFIG = {
    # Fluent force directions for the car (Fluent axes): drag along the flow, downforce = -lift
    "drag_vector": [1.0, 0.0, 0.0],      # ADAPT: Fluent +x = rearward?
    "lift_vector": [0.0, 0.0, 1.0],
    "groups": {                          # ADAPT: wall zone names per component group
        "front_wing": ["fw-*"],
        "rear_wing": ["rw-*"],
        "body": ["body*", "chassis*", "nose*", "sidepod*", "driver*"],
        "wheels": ["wheel*", "tire*"],
    },
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--points", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--forces-out", default="fluent_forces.json")
    ap.add_argument("--processes", type=int, default=32)
    a = ap.parse_args()

    import ansys.fluent.core as pyfluent
    solver = pyfluent.launch_fluent(mode="solver", precision="double", processor_count=a.processes)
    solver.file.read_case(file_name=a.case)
    solver.file.read_data(file_name=a.data)

    pts = pd.read_csv(a.points)[["x", "y", "z"]].to_numpy()
    # ADAPT: interpolation at points. Newer PyFluent: solver.fields.field_data / "interpolate" APIs;
    # a version-independent route is an interpolation file written through the TUI:
    np.savetxt("probe_points.ip", pts, header="", comments="")
    out = {}
    for field in ("x-velocity", "y-velocity", "z-velocity", "pressure"):
        # ADAPT: /file/interpolate or the point-surface + export-ascii route of your version
        vals = solver.fields.field_data.get_scalar_field_data(field_name=field, surfaces=["probe-points"])
        out[field] = np.asarray(vals)
    df = pd.DataFrame({"x": pts[:, 0], "y": pts[:, 1], "z": pts[:, 2], **out})
    df.to_csv(a.out, index=False)

    forces = {}
    for grp, zones in CONFIG["groups"].items():
        # ADAPT: report definitions (force report on the zone list, along the given vector)
        d = solver.solution.report_definitions.force
        d[f"{grp}-drag"] = {"zones": zones, "force_vector": CONFIG["drag_vector"]}
        d[f"{grp}-lift"] = {"zones": zones, "force_vector": CONFIG["lift_vector"]}
        vals = solver.solution.report_definitions.compute(report_defs=[f"{grp}-drag", f"{grp}-lift"])
        forces[grp] = {"drag": float(list(vals[0].values())[0][0]), "downforce": -float(list(vals[1].values())[0][0])}
    with open(a.forces_out, "w") as f:
        json.dump(forces, f, indent=1)
    solver.exit()


if __name__ == "__main__":
    main()
