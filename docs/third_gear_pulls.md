# Test day: third-gear pulls and coast-downs

**Why.** The four 2026 autocross runs hold only 2-11 clean full-throttle samples per 1000 rpm below 10 000 rpm, so the
engine's low-rpm torque on track cannot be fitted from them. They also show about 1 m/s^2 more acceleration than the
model on one straight, which could be drag, wind, grade or torque. Coast-downs measure the first three; the pulls then
give the torque.

**What the logs already say (2026-12-26, `tools/logs/fit_log_pulls.py`).** Reading the acceleration from the engine speed opens
the endurance logs and gives 41 s more full throttle. At 11 000 to 12 000 rpm the torque on track is 0.88 to 0.95 of the
model with every filter tried, which confirms the stored 0.93. Below 9000 rpm the answer moves between 0.70 and 0.91 with
the filter, so nothing is stored there. Drag area comes out at 1.03 to 1.14 m^2 against the model's 1.23: a hint, not a
measurement. Those two are what this test day has to settle.

## Before you go

- A straight, flat, dry stretch: at least 150 m clear for the pulls plus room to brake. A full coast-down from 25 to
  6 m/s takes about 350 m; it can be split into 25 to 15 and 15 to 6 m/s, about 170 m each.
- Weigh the car with the driver in and the day's fuel: torque scales directly with this number.
- Same wings, sprockets (11/32), tires and hot pressure as at Michigan. Warm engine, coolant above 80 C.
- Wind under about 3 m/s. Note wind speed and direction, air temperature and pressure.
- Logger: GPS speed and position, IMU (inline and lateral), `S8_RPM`, `S8_gear`, `S8_tps1`, `S8_gearCutState`,
  `S8_revLimitActiv`, `FBrakePressCorr`, `S8_map1`, `S8_lam1_01`, `S8_ect1`. Check that GPS speed has no dropouts
  before leaving the pits: the 2026 endurance logs cannot be used because of them.
- Traction control and any torque reduction off, or note its setting.

## What to drive

| Run | How | Repeats |
|---|---|---|
| Coast-down | From 25 m/s (90 km/h): clutch in, off throttle and brake, straight, down to 6 m/s | 3 each way |
| Third-gear pull | Settle in 3rd at about 5000 rpm (10.4 m/s, 37 km/h), then full throttle at once, held to about 12 900 rpm (27 m/s, 97 km/h), just under the limiter | 4 each way |
| Second-gear pull | The same in 2nd | 2 each way |

- Keep the wheel straight, within 0.15 g lateral: cornering drag reads as missing torque.
- Drive both directions on the same piece of road, close together in time, so grade and wind cancel.
- Start at 5000 rpm even though the fit begins at 6000: the speed is smoothed over 0.9 s, so the first and last 0.4 s
  of each pull (about 1000 rpm) are thrown away. The same goes for stopping early at the top.
- Leave 2 s at a steady throttle before each pull. One pull lasts about 3 s and 60 m.
- `S8_gear` reads two higher than the real gear on this car: it shows 5 in third.
- Write down the log time of every run.

## Fitting

Put the `.xrk` files in `data/logs` (they are not committed) and give each run's start and end time in the log:

```bash
python tools/logs/fit_test_day.py --mass 285 --coast DAY.xrk 40 58 --coast DAY.xrk 92 110 --pull DAY.xrk 140 145 --pull DAY.xrk 171 176
```

It prints CdA, rolling resistance and grade, then the torque shape per 1000 rpm band. Bands need at least 15 samples
from two pulls; the others are held at the nearest measured one. Add `--write` to store the shape in
`configs/ct17_powertrain.yaml`. CdA and Crr are printed only: compare them with the aero model before changing it.

**Good enough:** every band from 6000 to 12 000 rpm fitted, spread between pulls under 0.03, CdA known to 0.05 m^2.

**Then:** rerun `python tools/logs/replay_logs.py` (the autocross time errors are -6 to -11 % now, model faster than the logs)
and the golden laps. The second-gear pulls are a check: they should give the same torque at the same rpm.
