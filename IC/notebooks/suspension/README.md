# Suspension notebooks

The suspension team's way into the lap simulation: change the suspension here, get the lap time, the points and the
vehicle-dynamics numbers back, against the car as built.

| notebook | change | get |
|---|---|---|
| `0_quick_panel` | the common values in boxes: hard points, KPI, caster, camber, toe, track, rod angle, rocker arms, springs, bar blades, tubes, upright mass | a **Run lap sim** button: lap, handling and geometry tables and drawings against the car as built |
| `1_geometry_hardpoints` | frame pickups, any hard point, upright (ball joints, steering arm, KPI, caster), A-arm angle, track, camber, toe | camber / toe / roll-center curves, anti-dive / lift / squat, scrub, trail, pickup-to-frame distance, the lap |
| `2_rods_rockers_springs` | pull or push rod, rod angle, rocker position / arms / angle / axis, damper mount, springs, bars, damping | motion ratio over travel, wheel rate, ride frequency, roll stiffness and its split, damper travel, the lap |
| `3_members_materials_loads` | tube OD, wall thickness and material of every link, upright mass | link and unsprung masses, force in every link over the lap, yield and buckling safety factors, the lap |
| `4_compare_and_sweep` | nothing (reads saved designs), or one change over a range | designs side by side, sweep plots, which dimension the lap cares about |

## How to use them
1. Open a notebook and run the first cell. It builds the car as built (about 5 s).
2. Edit the cell under **"Your changes"**. Every line there is a commented-out example.
3. Run the rest. The lap table compares your design with the car as built; negative time change = faster.
4. To keep the design, set `SAVE_AS = "some_name"` in the first cell. It goes to `designs/suspension/some_name/`.
5. To carry on in another notebook, set `START_FROM = "some_name"` there. Notebook 4 compares everything saved.

Figures and tables of each run are written to `results/suspension_*/<date_time>/`.

## Points, axes, units
* Axes are OptimumK's: **x forward** from the front axle, **y to the car's left** (outboard for the stored corner), **z up** from the ground. Only the left corner is stored; the right is its mirror.
* A plain number is **millimeters**. A string carries its unit: `"0.25 in"`, `"6 mm"`, `"300 lbf/in"`.
* Point names are OptimumK's: `CHAS_` on the frame, `UPRI_` on the upright, `ROCK_` on the rocker. Notebook 1, section 1 lists every point with a plain description.
* A saved design's `front.csv` / `rear.csv` have the layout of the OptimumK exports in `data/hardpoints/`.

## Without a notebook
```python
import fsae_susp as SU
from fsae_vd import notebook_utils as nu
car = SU.baseline_car(ROOT, nu.load_track_set("ic_2026"))
D = SU.SuspensionDesign.from_config(car.cfg)
D.move("front", "UPRI_UppPnt", dz="5 mm")
r = SU.run(D, car)          # r.metrics, r.kin, r.peaks, r.checks
```

## Regenerating
The notebooks are written by `tools/notebooks/make_suspension_notebooks.py`. Change that file and run it rather than editing a
notebook's fixed cells, or the edit is lost the next time they are regenerated. Tests: `tests/test_susp.py`.

## What is not modeled
* **Quasi-steady state.** The lap is a sequence of balanced cornering / braking / accelerating states. Damper rates, yaw inertia and how fast the car takes a set are not in the lap time.
* **Rigid parts.** Links, uprights, rockers and the frame do not flex here (the frame's twist can be added from the frame notebook). A stiffer or softer tube changes the mass and the safety factor in notebook 3, not the wheel's motion.
* **Camber only matters through the tire model.** How much grip a degree of camber is worth comes from the tire fit (`tires.gamma_opt_deg`, `tires.k_gamma` in the car config, both marked CHECK there). Until that fit is trusted, treat camber-driven lap-time changes as a direction, not a number.
* **Left corner only.** The right side is the mirror image.
