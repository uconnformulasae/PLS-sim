# fsae_cfd — local full-car CFD for the CT17-IC

A 3D CFD solver for the air flowing around the car as it moves through space, written for a laptop
(numba + NumPy/SciPy; no Fluent license, no HPC queue). It answers the same questions as the PyFluent
runs on the HPC — drag, downforce, front/rear split, side force and moments, per component, plus the
whole flow field — at lower resolution, so it is the tool for trends, set-up changes and motion
states (cornering, yaw, crosswind, ride height) between HPC runs, and it is checked against them.

```bash
pip install -r requirements.txt
python -m pytest tests -k cfd         # unit + code-verification tests (~2 min)
python -m pytest tests -m slow        # validation cases (~15-30 min)
python tools/cfd/cfd_run_case.py --speed 15 --resolution coarse --out results/cfd/straight_15
python tools/cfd/cfd_run_case.py --speed 12 --radius 9.125 --out results/cfd/skidpad_left      # cornering
python tools/notebooks/make_cfd_notebooks.py         # regenerate the notebooks
```

**Notebooks**
* `notebooks/cfd_full_car.ipynb` — geometry → motion → run → loads with confidence intervals →
  comparison with the binder / coast-down → per-run checks → flow field (slices, streamlines, wake
  survey, wing-section Cp, 3D surface Cp) → grid convergence → motion studies / aero map → Fluent comparison.
* `notebooks/cfd_verification.ipynb` — the whole verification & validation suite with plots.

```python
from fsae_cfd import CarCase, VehicleMotion
res = CarCase("configs/ct17_cfd.yaml", VehicleMotion(speed=12.0, corner_radius=9.125), resolution="coarse").run()
res.summary_table(); res.group_table(); res.save("results/cfd/skidpad")
```

## Motion through space (`fsae_cfd/motion.py`)

The flow is solved in the car's frame. Inputs: speed, sideslip, corner radius (yaw rate), crosswind,
ride-height change at each axle (heave/pitch), roll, steer (kinematic from the radius with the CT17
Ackermann fraction by default), Michigan ambient air (95.9 kPa, 25 °C → ρ = 1.12 kg/m³).

| effect | how it is modeled |
|---|---|
| straight running | far-field air at −V; ground moves at −V under the car (no ground boundary layer) |
| sideslip / crosswind | far-field velocity vector rotated / added; inflow and outflow decided face by face |
| steady cornering | rotating frame at Ω = V/R about the turn center: Coriolis + centrifugal forces, far field w = −Ω×(x−x_c) varying across the box, ground rotating under the car — the curved flow, the inside/outside speed difference across the wings and the turned wakes all come out of the solution |
| rotating wheels | each tire surface spins so its contact patch is at rest on the (moving) road; corner-dependent spin per wheel |
| attitude | sprung parts (body, wings, driver, radiator) heave, pitch and roll; wheels stay on the ground; front wheels steer |
| radiator | directional porous core (Darcy–Forchheimer, loss coefficient on core velocity) inside the left sidepod duct (the car's only sidepod, per the 2026 photos) |

## Numerical method (`fsae_cfd/solver/`)

* **Equations**: incompressible Navier–Stokes, LES with the Vreman (2004) eddy viscosity in full
  strain-rate form (2ν_t S), so rigid rotation produces no stress.
* **Grid**: Cartesian, stretched along all three axes — fine around the car (h from 60 mm "quick" to
  24 mm "fine"; h/3 vertically under the car and front wing, h/2 at the rear wing), growing 10 % per
  cell to a 21 × 10 × 5 m box (2 % blockage).
* **Discretization**: finite volume, collocated with Rhie–Chow face velocities; TVD advection in
  gradient-ratio form (Koren limiter, valid on stretched cells); every face flux is shared by its two
  cells, so momentum is conserved to round-off.
* **Time**: two-stage SSP Runge–Kutta, incremental pressure projection at each stage, CFL 0.8.
* **Pressure**: exact direct solver — cosine transforms (uniform axes) or dense eigenvector transforms
  (stretched axes) in x and y, tridiagonal solves in z. Continuity holds to ~1e-13 every step.
* **Bodies**: immersed boundary from closed triangle meshes (exact point–triangle signed distance),
  in a hybrid of two methods:
  * *sharp interface* (wings, body, driver, sidepods): cells inside the body take its velocity; the
    first fluid cells get a velocity reconstructed from a probe one cell further out, with the
    tangential part from Spalding's law of the wall (wall-modeled LES), and a mixing-length eddy
    viscosity in the near-wall layer. Faces into the body or across a sheet thinner than a cell are
    blocked and carry a one-sided pressure gradient, so a thin flap or endplate holds a pressure jump.
    This is what lets a wing build circulation (a diffuse boundary smears a stagnant layer over the
    trailing edge and kills most of the lift);
  * *penalty with exact sub-cell volume fractions* (wheels, suspension tubes): robust where the tire
    meets the moving ground (the contact wedge destabilizes the reconstruction) and for tubes thinner
    than a cell; no-penetration plus a probe-based Spalding wall stress.
* **Loads**: the momentum the body takes out of the air (penalization + wall stress + porous core +
  pressure jumps across blocked faces), per part, with moments about the front-axle ground point;
  front/rear axle loads include the pitching moment of drag acting above the ground. Time-averaged,
  with 95 % confidence intervals from batch means.
* `ib_method="penalty"` or `"sharp"` runs the whole car with one method (for comparison).

## Verification and validation (`fsae_cfd/verification/`)

| | case | criterion |
|---|---|---|
| code | Poisson solver on a 3D stretched grid | residual < 1e-11 |
| code | projection continuity | max \|div u\| ≈ 1e-14 (relative) |
| code | Taylor–Green vortex (exact unsteady NS) | observed order > 1.9 |
| code | Kovasznay flow (exact steady NS), stretched grid | order > 1.85 |
| code | Poiseuille flow, stretched wall-normal grid | order > 1.85 |
| code | TVD boundedness of every limiter | no new extrema |
| code | rotating frame keeps the rigid-rotation far field | exact to 1e-9 |
| code | discrete momentum budget incl. body, porous, frame, jump forces | closes to 1e-10 |
| code | Spalding wall law, axle-load algebra, GCI procedure | exact |
| code | mesh → distance / volume / area; car frontal area vs AB22 | facet depth; 1 %; 10 %; 10 % |
| validation | lid-driven cavity Re 100 vs Ghia et al. (1982) | rms < 0.02 |
| validation | Taylor–Couette (immersed rotating cylinder) torque | < 3 % |
| validation | cylinder Re 40: Cd, wake length | literature band ±5 % / ±15 % |
| validation | cylinder Re 100: Cd, Strouhal | literature band ±5 % |
| validation | sphere Re 100 | Cd within 8 % |
| validation | NACA 0012 Re 1.3e6, 4° and 8° | Cl within ±10 % of Abbott & von Doenhoff / Ladson |
| validation | turbulent flat plate Re 1e6 (wall model) | Cf within 20 % |
| validation | wing in ground effect (moving ground) | downforce rises towards the ground |
| validation | Ahmed body 25° (full level) | Cd within 20 % of 0.285 |
| solution | per car run: continuity, statistical CI, symmetry, friction share, blockage; GCI study | notebook §7, §9 |

Latest run (`LEVEL="quick"`, 45 min): **31 / 32 pass** — all 20 code-verification checks, 11 / 12 validation
cases (the sharp-method flat-plate friction is 30 % low, see Limits). Table: `results/cfd/verification_quick.md`.
The Ahmed body runs only at `LEVEL="full"`.

## Geometry and what is assumed (`configs/ct17_cfd.yaml`)

Hard points from the binder (wheelbase, tracks, tires, ride heights, CoP positions, frontal areas).
Shapes not recorded anywhere — body loft, sidepod, driver — are ASSUMED. Single parts already in car
axes can replace or add to them under `stl_parts`.

**Wings from CAD** (`cad` block, `geometry/cad.py`; tag `CAD`). Both wings are the team's SolidWorks
assemblies saved as STL (one file per part) in `../data/cad/Aerodynamic Elements`:

* the exports are in the assembly's own axes and mm, so each assembly is mapped to car axes (`axes`)
  and placed with `anchor`;
* the wing elements are 0.7 mm hollow carbon skins, which a CFD grid cannot see: each is made solid
  from its outer section (`kind: skin`); plates and swan necks are used as they are (`solid`), the
  rear stay becomes a closed cylinder (`tube`);
* the front wing export is the driver's-right half and is mirrored; the rear wing export has one
  endplate and one stay, which are mirrored;
* fasteners, spars, inserts and bungs inside the skins are not listed (they are not in the airflow).

| | from | value |
|---|---|---|
| front wing height | MEASURED 3.75 in ground clearance, applied to the wing's lowest edge (endplates); main plane 20 mm higher | 0.095 m |
| front wing fore-aft | ASSUMED foremost point 8 mm inside the rule limit — measure | x = −0.895 m |
| rear wing height | PHOTO endplate top (rule max 1.2 m) — measure | 1.19 m |
| rear wing fore-aft | ASSUMED trailing edge 23 mm inside the rule limit; this puts the swan-neck tabs at the main hoop and the stay's foot at the rear bulkhead of the model, to within a few cm | x = 1.98 m |

| nose and frame position | CAD: both are drawn in the car's own datum (front axle center on the ground). Checked with the suspension hard points: all 36 chassis pickups lie 6–48 mm from a frame tube with no shift (`python tools/cad/frame.py register`) | nose tip x = −0.997 m, lower edge 0.099 m; front bulkhead x = −0.583 m |

**Nose ("nood", `633-01-17IC Nood.SLDPRT`)**: the nose cone ahead of the front bulkhead plus the cover
running back to the front hoop, 1.156 m long, 0.482 m wide. Its tessellation is read straight from
the SolidWorks part (`python tools/cad/sw_read.py "data/cad/633-01-17IC Nood.SLDPRT" --stl "data/cad/Aerodynamic Elements"`).
It is an open skin, so `kind: shell` closes it: at 48 stations along the car the cut through the
skin is closed across its open side (convex outline) and the rings are lofted (`cad.solid_from_shell`).

**Spaceframe (`A13-17IC Spaceframe.SLDPRT`, `frame:` block)**: every tube of the frame is in the model
as a closed cylinder (round tubes at their OD, square tubes at their side), 124 parts in the group
`frame`, from the tube list `data/frame/ct17_spaceframe_tubes.csv` (`python tools/cad/frame.py tubes
"A13-17IC Spaceframe.SLDPRT"`; see `fsae_frame/`). The CAD roll hoops and braces replace the
parametric hoop. The 1 in tubes are thinner than a `quick` or `coarse` cell (60 / 45 mm), so there
they act through the solid volume fraction of the cells they cross, as the suspension links already
do; `medium` (32 mm) starts to resolve them.

**Body**: up to the main hoop the lofted body is now the frame's own envelope (half-width, lowest
tube, top of the side structure, all CAD), i.e. panels are ASSUMED to close the frame's sides and
the cockpit up to its rim; behind the main hoop its width and floor are the frame's and its top is
the engine (ASSUMED). Against the photo-based guess the car is longer in front (bulkhead at
−0.583 m, was −0.45), the nose much taller, and the main hoop is at x = 0.94 m, 1.106 m high.

**Open point**: with the nose at its CAD position its flat underside (0.10–0.11 m above the ground
between x = −0.70 and −0.58) overlaps the front-wing main plane as currently placed (top 0.159 m,
fore-aft position ASSUMED). The solver takes the union, so it runs, but one of the two is not where
the car has it: measure the front wing's fore-aft position and height under the nose.

**After a geometry change**: `python tools/cfd/cfd_lapsim.py --stage preflight --resolution quick` builds
the case without running it: every part closed on the grid, frontal area, which CFD states are
cached for the geometry as it is now (the cache key covers the config, every CAD STL and the tube
list), and how long the runs took last time.

Dimensions the CAD fixed: front wing 54.5 in wide (to the tires' outer faces), main chord 350 mm, flaps
2 and 3 only between the inner and middle fences (y 0.24–0.475 m); rear wing 34 in between the
endplates (was guessed at 43 in), main chord 475 mm, endplates 27.5 × 20 in. Frontal area
1.048 m² with the CAD nose and frame (1.003 with the wings alone) vs AB22 1.098 m². The parametric `front_wing` / `rear_wing` blocks remain as the fallback for
`cad.enabled: false`. Three loose files in the folder (`MDF 2`, `Sidepod 4`, `ansys floors`) are in
their own part axes with no position on the car, so they are not used yet.

**From the 2026 team photos** (tag `PHOTO`; `post.render_car` draws the model for a side-by-side
check): there is **one sidepod, on the driver's left** (radiator), the right side being open; the
nose is blunt and wide and sits on the front-wing main plane.

## Into the lap simulation (`fsae_vd/aero_cfd.py`)

The lap sim's component aero model (front wing, rear wing, body; ride height, pitch, roll, yaw) is
fitted from CFD runs at straight running plus one change of each attitude, checked against CFD at
operating points taken from the lap itself (skidpad, fastest corner, hardest braking), and used for
the events. See `notebooks/cfd_lapsim.ipynb`, `tools/cfd/cfd_lapsim.py` and
`results/cfd_lapsim/`.

## Comparing with Fluent (`fsae_cfd/fluent.py`, `tools/cfd/cfd_pyfluent_export.py`)

Write probe points from a local run, interpolate the Fluent solution there on the HPC with the
PyFluent template (adapt zone names and the axis transform), load the CSV/JSON back, and get
rms differences of velocity and Cp, correlation, scatter plots and per-component load differences.

## Limits (read before using numbers)

* **Multi-element wings need resolution.** Single sections are fine (NACA 0012 at 4° / 8°: Cl 0.47 / 0.79
  at 50 cells per chord, measured 0.40–0.47 / 0.80–0.92), but at "quick"/"coarse" the 11–14 mm slot gaps
  are smaller than a cell: the flaps of the rear wing (free stream, no ground effect) stall. The CT17 run
  at 15 m/s shows it (geometry before the photo update) — total ClA hardly moves with the grid, the split does:

  | resolution (h) | cells | ClA | CdA | rear-wing ClA | front balance | side force |
  |---|---|---|---|---|---|---|
  | quick (60 mm) | 0.62 M | 1.37 | 0.92 | 0.18 | 104 % | 9.0 N |
  | coarse (45 mm) | 1.13 M | 1.38 | 0.99 | 0.37 | 89 % | −2.3 N |
  | coast-down (AB38) | | 1.99 | 1.21 | | 56 % | |
  | quick, photo geometry, 20.1 m/s | 0.62 M | 1.34 | 0.91 | 0.29 | 91 % | −5.3 N |
  | quick, CAD wings (3.75 in clearance), 20.1 m/s | 0.67 M | 0.90 | 0.99 | 0.13 | 79 % | 15 N |

  | medium (32 mm), CAD wings, 20.1 m/s | 2.53 M | 1.68 | 1.26 | 0.70 | 59 % | 1.1 N |

  With the CAD wings (narrower 34 in rear wing, real front-wing sections) the quick grid gives front wing
  0.64, rear wing 0.13, body 0.13: the rear wing is stalled at this cell size, so the absolute level and
  balance are not usable; the front-wing ground effect (5.8 cells under the main plane) is. At medium
  (55-65 min for one state on 8 cores / 8 GB) the rear wing attaches: front wing 0.94, rear wing 0.70,
  CdA within 4 % of the coast-down, ClA 16 % below it, 59 % of the downforce on the front axle.
  The rear wing still moves between medium states (0.57-0.74, grid lines shift with the attitude), so
  its ride-height and pitch slopes are not trusted; "fine" is the next check.

* **Tire contact patch.** Cells whose six faces all carry a prescribed velocity (inside a spinning
  tire on the ground) cannot respond to the pressure; a net prescribed flux there used to be added
  to p every step (one medium pitch run: Cp -180 in the patch, 120 N of false downforce per rear
  wheel, growing linearly in time). The solver now takes those cells out of the pressure equation
  (`Solver.sealed`). A wheel load that grows steadily with time is the sign to look for.

  Use "medium"/"fine" (and the grid-convergence section) for wing and balance work; at quick/coarse use
  changes between states, or the calibration factors against the coast-down / Fluent in the notebook.
  The parametric geometry (NACA stand-ins, ASSUMED body) also differs from the real car: load the CAD.
* Skin friction on the sharp-interface parts is about 30 % low when the wall-model probe lies outside
  the boundary layer (flat-plate validation at 20 mm cells); friction is ~4 % of the car's drag.
* Wall-modeled LES assumes attached-to-mildly-separated turbulent boundary layers; laminar
  separation / transition (low-speed wings) is not modeled.
* Incompressible (Mach < 0.1 at FSAE speeds: fine). Tire deformation and contact-patch bulge are not modeled.
* Validation-case runtimes are on an 8-core M-series laptop.

## Layout (inside `IC/`, all commands run from there)

```
fsae_cfd/                    the CFD package (this folder)
  motion.py  case.py  forces.py  post.py  aeromap.py  fluent.py
  solver/        grid, kernels, Poisson solver, immersed boundary, Navier-Stokes
  geometry/      meshes, signed distance, airfoils, CAD (STL) import, the car
  verification/  cases, grid convergence, reference data, report
fsae_vd/aero_cfd.py          coupling to the lap simulation (states, fit, trust, lap comparison)
configs/ct17_cfd.yaml        car geometry and domain for the CFD
Aerodynamic Elements/        wing CAD (STL) the config reads
tools/cfd/cfd_run_case.py        one CFD run from the command line
tools/cfd/cfd_lapsim.py          CFD states -> fit -> lap sim report
tools/cfd/cfd_pyfluent_export.py Fluent export (HPC side) for the comparison
tools/notebooks/make_cfd_notebooks.py, tools/notebooks/make_cfd_lapsim_notebook.py
notebooks/cfd_full_car.ipynb, cfd_verification.ipynb, cfd_lapsim.ipynb
tests/test_cfd_*.py, tests/test_aero_cfd.py
results/cfd/runs/            cached CFD runs (one folder per state and grid; reused by every report)
results/cfd/                 single runs, verification table, logs
results/cfd_lapsim/<date_time>/   lap sim reports (results/cfd_lapsim/latest -> newest)
```
