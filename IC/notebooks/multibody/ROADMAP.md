# Multibody lap simulation: robustness, and the road to a full multibody car

## Where it stands (November 2026)
* Two chassis models as smooth CasADi equations in path coordinates: a 15-state lumped-axle model and a 31-state corner
  model (four unsprung masses, wheel spin, tire carcass slip, hardpoint kinematic maps, combined-slip tires, powertrain
  torque limits, engine braking / regen, driveline inertia).
* Minimum-lap-time optimal control (Radau collocation in distance, IPOPT), warm-started from the model's own steady-state
  trims. Converges on skidpad, acceleration and the full 702 m 2026 autocross (axle ~3-7 min, corner ~30 min); the
  autocross lap time moves 0.05 % from a 2 m to a 1 m mesh.
* Every run is checked and graded (constraint violation, optimality, time-domain replay, finer mesh, independent numpy
  model, quasi-steady plausibility, logged runs). Panel + scripted notebooks in this folder.

## Progress (2026-11-30)
* **Single code tree (A1, part):** the copies in `FSAE/lapsim`, `PLS-main` and the CFD worktree were set aside;
  `fsae_lapsim/IC` is the only lap sim. Golden laps and CI are still to do.
* **B4 done - 6-DOF sprung body:** `fsae_mbd/` (new package). Full Newton-Euler with a quaternion attitude and the
  gyroscopic terms (`rigid_body.py`), assembled for the whole car by Kane's method in minimal coordinates (`kane.py`).
* **B5 started - suspension from the hard points:** each wheel center moves on a path fixed in the body built from the
  hard-point kinematic maps; roll-center jacking and anti-dive / lift / squat come out of the path slopes instead of
  being imposed. Next: the full A-arm / rocker linkage with joint reaction forces.
* **B6 started - force elements:** springs with preload along the damper-length curve, bump stops, dampers from a dyno
  force-velocity CSV or bump / rebound coefficients, ARB as a torsion element (`forces.py`).
* **Checks** (`tests/test_mbd.py`, 11 tests): exact static equilibrium; energy conserved to 0.06 % with the losses
  off; steady turn matches the corner model (lateral g and yaw rate within 1 %, wheel loads within 4 %); load
  transfer = m a h within 3 %; anti geometry halves front dive. Two differences from the corner model are physics
  it lacks: the wheels' gyroscopic moment in a turn (+6 % lateral load transfer at 15 m/s, 0.75 g) and the wheels'
  spin-down inertia in braking (+6 % front load).

## What is needed to make it robust / ideal
Ordered by how much each changes the answer or the confidence in it.

1. **Real track boundaries.** The track is a center line with one half width. On slaloms the corridor is much wider than the
   cones allow, so the optimal line straightens them (the 2026 autocross: 33.9 s full width vs 43.5 s center line vs 50.3 s
   logged; the drivers covered 808 m against the file's 702 m). Needed: left / right boundaries as functions of distance,
   from the cone map (survey or drawing) or from the envelope of logged GPS lines. `ocp.py` only needs n_min(s), n_max(s).
2. **Measured car data instead of assumptions.** Yaw / roll / pitch inertias are estimated; tire slip stiffness, carcass
   stiffness, tire damping and wheel inertias are ASSUMED; dampers are damping ratios, not force-velocity curves; brake
   torque is a fit with r^2 0.58. Each feeds the transients that are the reason to run a multibody model. Swing test the
   inertias, use the damper dyno curves (data/dampers), fit the MF 6.1 tire (longitudinal and combined slip) from the TTC data.
3. **Parameters as optimizer inputs.** The car's numbers are compiled into the optimizer, so a setup change rebuilds it and
   warm starts across setups were measured to be slower than fresh trims. Making them CasADi parameters removes the rebuild,
   makes sweeps fast, and gives the exact sensitivity of lap time to every setup value (the multipliers) for free.
4. **Faster, more certain convergence.** HSL linear solvers (MA57 / MA97) instead of MUMPS (typically 3-10x), code generation
   of the model functions, IPOPT warm start with the duals, and continuation (grip, corridor width, mesh) as a fallback when a
   solve stalls. Target: a corner-model autocross in under 5 minutes.
5. **Adaptive mesh.** Refine where the collocation error (or the replay drift) is large - launches, slaloms, braking points -
   and coarsen on straights. Today a uniform mesh is either too coarse at the launch (0.1 s replay gap on acceleration) or
   expensive everywhere.
6. **A better checker driver.** The replay uses a simple path / speed / slip feedback; it follows skidpad, acceleration and
   center-line laps, but not the aggressive slalom transients of the full-width optimum. An MPC or LQR tracking driver on the
   same model would turn "the replay could not follow" into a real pass / fail.
7. **Driver realism.** Steering rate and angle are bounded, but not the steering acceleration, reaction time or preview; the
   optimum uses yaw reversals a driver would not. Add steer rate as a state with a bounded acceleration, and calibrate the
   limits on the logged steering channel.
8. **Model gaps that change lap time:** frame compliance (in the quasi-steady model, not the multibody one), the Drexler
   differential's locking torque (now load-proportional), gear shifts (now a continuous best gear), Ackermann and compliance
   steer, anti geometry over travel, an aero map beyond the quadratic fit (DRS, yaw, steer), tire temperature as states.
9. **Correlation and uncertainty.** Compare channel by channel with the logs on the logged line (speed, ax, ay, yaw rate,
   damper travel, wheel speeds), and run the key events over the parameter uncertainty (Monte Carlo on the ASSUMED values)
   so every lap time carries a band.
10. **One code tree, regression laps, CI.** The multibody code exists in `lapsim/IC` and `fsae_lapsim/IC`; keep one, add golden
    laps (skidpad, acceleration, autocross) whose time and grade a change must not move, and run the tests on every commit.

## Steps to the full multibody simulation of the whole car
Each step ends with a model that runs in the panel, is graded, and is checked against the previous one and the logs.

**A. Foundation**
1. Single code tree, CI, golden laps (see 10 above).
2. Parametric optimizer + HSL solver + code generation (3, 4).
3. Track boundaries from cone maps and logged lines (1); adaptive mesh (5).

**B. Body and suspension**
4. Six-degree-of-freedom sprung body with full rigid-body equations (large angles, gyroscopic terms, gravity in body axes),
   replacing the small-angle heave / pitch / roll about a roll axis.
5. Suspension as constrained linkages per corner (A-arms, upright, push / pull rod, rocker, ARB drop link) from the
   `fsae_susp` hard points, or kinematics-and-compliance maps from them, with joint reaction forces - so link loads come from
   the dynamics (dynamic version of `fsae_susp.loads`).
6. Springs, bump stops and dampers as force elements on the rockers with the dyno force-velocity curves; ARB as a torsion
   element with its blade geometry.
7. Steering system: rack, column, Ackermann from the steering hard points, steering compliance, aligning-moment feedback.
8. Flexible frame: the `fsae_frame` beam model reduced to a few modes (torsion, bending) between the suspension mounts.

**C. Tires, wheels, brakes**
9. MF 6.1 fitted from TTC (pure and combined slip, aligning moment, camber, pressure), tire tread / carcass temperature and
   pressure as states (`tire_dynamic` already has the equations), transient slip from data.
10. Wheels and brakes: hub, rotor and pad thermal model (`brakes.py`), brake torque from caliper hardware and the pedal box,
    bias valve, lock-up.

**D. Powertrain and energy**
11. IC: engine speed state with crank inertia, discrete gears with shift time (fixed shift schedule, then mixed-integer or
    complementarity), clutch and launch, Drexler LSD locking torque, halfshaft compliance, engine and coolant thermal
    (`fsae_pt.thermal`), fuel use for the efficiency score.
12. EV: motor and inverter losses and thermal, accumulator SOC, voltage sag and cell temperature as states (`fsae_ev_bms`),
    regen blending with the hydraulic brakes, the 80 kW rule as a path constraint, the endurance energy budget.

**E. Aero**
13. Aero map from the CFD (`aero_cfd`): forces and moments vs front / rear ride height, pitch, roll, yaw and steer, applied
    at the components; DRS logic; wind.

**F. Driver and events**
14. Driver model limits (steer rate / acceleration, reaction time, preview) calibrated on the logged steering, throttle and
    brake channels; an MPC tracking driver for the replay check.
15. Events by the rules: acceleration from standstill with launch control, the skidpad figure-eight (both circles, timed
    laps), autocross from standstill, endurance as multiple laps with thermal and energy states carried over, the driver
    change and the energy / fuel budget.

**G. Validation and use**
16. Channel-by-channel correlation with the logs; sensor models (IMU position, GPS lag).
17. Uncertainty bands (Monte Carlo on the ASSUMED values), sensitivities from the parametric optimizer, setup optimization
    over the multibody laps.
18. Performance: run sweeps and Monte Carlo on the UConn HPC in parallel; keep the panel for single runs.
