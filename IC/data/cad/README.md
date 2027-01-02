# data/cad — team CAD (not in git)

This repository is public, so the CAD stays on the team's machines. Put these here to use the CAD-driven tools:

| file | used by |
|---|---|
| `A13-17IC Spaceframe.SLDPRT` | `tools/cad/frame.py tubes`, `notebooks/frame.ipynb`, `tests/test_frame.py` |
| `633-01-17IC Nood.SLDPRT` | nose cone for the CFD car (`tools/cad/sw_read.py ... --stl`) |
| `Rotor_Corner_Assembly.SLDASM` | `tools/cad/brake_corner.py`, `tests/test_sw_read.py` |
| `Aerodynamic Elements/` | wing STLs read by `configs/ct17_cfd.yaml` and `web/export_wings.py` |

Without them the tools fall back to the saved tables (`data/frame/ct17_spaceframe_tubes.csv`,
`web/bridge/wing_sections.json`) and the CAD tests skip.
