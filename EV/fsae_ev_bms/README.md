# fsae_ev_bms — FSAE EV accumulator state estimation and run analysis

Standalone package for an electric FSAE car's accumulator (no dependency on the CT17 IC-car code).
From a raw log it produces cleaned data with a quality report, SOC of every cell with an error band,
current-sensor offset, resistance and capacity per cell, core temperature of every cell (including
the ones without a thermistor), state of power, FSAE rule checks, a balancing plan, per-lap energy,
remaining energy and laps — as CSVs, figures and a single-file HTML report. A live mode runs the
same estimator on CAN / telemetry with a dashboard.

```bash
pip install -r requirements.txt
python tools/ev_bms.py check-config                              # static rule / sanity checks of the pack
python tools/ev_bms.py analyze data/logs/endurance.csv           # -> results/endurance/report.html
python tools/ev_bms.py live --can can0 --record data/logs/live.csv
python tools/ev_bms.py live --replay data/logs/endurance.csv --speed 10
python tools/ev_bms.py offset data/logs/keyoff.csv --from 0 --to 20   # zero the current sensor
python -m pytest tests/
```

**Notebook:** `notebooks/ev_bms.ipynb` runs the whole analysis step by step with every figure and table
(set `LOG` to a logged run; no accumulator log exists yet, see `../../docs/MISSING_DATA.md`). Regenerate it with `python tools/make_notebook.py`.

```python
import fsae_ev_bms as ev
cfg = ev.load_battery_config("configs/ev_accumulator.yaml")
data = ev.load_battery_log("data/logs/endurance.csv", cfg)
res = ev.analyze(data, cfg)
print(res.summary()); res.write("results/endurance")
res.elec.frame()        # per-sample SOC per cell, current, power ...
res.cells, res.laps, res.balance, res.rules, res.sop, res.energy
```

## Pipeline (`analysis.analyze`)

| step | module | what it does |
|---|---|---|
| 1 clean | `clean.py` | sorts / de-duplicates timestamps, reports rates, jitter, gaps; removes out-of-range cell voltages (open wire), thermistor faults, isolated glitches (Hampel test on each cell's deviation from the cross-cell median, so real current-driven dips — which move every cell — are kept), channels frozen while current flows; bridges current gaps with an inflated per-sample uncertainty; cross-checks the inverter DC current (gain, offset) and pack voltage vs sum of cells (interconnect resistance) |
| 2 align | `clean.estimate_delay` | delay of the BMS voltage samples relative to the current sensor, from ohmic steps, sub-sample (parabolic peak); applied to the estimator |
| 3 electrical | `estimator.py`, `filters.py` | pack stage (mean cell + current-sensor offset) then all cells batched: iterated EKF (or UKF) forward, iterated RTS smoother backward |
| 4 thermal | `thermal.py` | heat of every cell from its own measured loss `i·(OCV − v)`; two-node (core, can) model per group, coupled to neighbors and to an estimated air/coolant temperature; exact discretization (matrix exponential), Kalman filter on the thermistors + RTS smoother; then step 3 is repeated with the estimated core temperatures |
| 5 state of power | `sop.py` | largest constant current/power for 2/10/30 s keeping every cell inside its voltage window (model-predicted), SOC bounds at SOC ∓ 2σ, current ratings and temperature derating; limiting cell and reason |
| 6 compliance | `rules.py` | accumulator power (continuous excursion > 100 ms and 500 ms moving average vs 80 kW), pack voltage, cell voltage / temperature (measured and estimated core), regen when cold, cell current ratings, segment voltage/energy and sensor coverage from the config |
| 7 balancing | `analysis.balance` | Ah and hours to bleed each cell to the lowest SOC; low-capacity / high-resistance outlier cells (robust z-score) |
| 8 laps & energy | `analysis.lap_table`, `remaining_energy` | per-lap energy, regen, Ah, ΔSOC, peak power, min cell V, max core T, Wh/km; usable energy to the weakest cell's floor, energy lost to imbalance, laps remaining |

Limits in `configs/ev_accumulator.yaml` (`limits:`) are **configuration, not rule text** — check
them against the current FSAE rulebook and your cell datasheet.

## Estimator details (why it is accurate)

* Equivalent circuit: OCV(SOC,T) + hysteresis − R0·i − two RC branches; resistances follow Arrhenius.
  Discretized exactly for current linear between samples; between voltage samples every current
  sample is folded into one exact composite step (so 140 cells × 30 min runs at the voltage rate).
* States per cell: SOC, RC voltages, hysteresis, current offset (pack stage), **R0 multiplier and a
  separate R1/R2 multiplier** (temperature scales all resistances; with only an R0 factor a 2 K
  core-temperature error turned into a 4 A offset error and 2 % SOC error — with both it is < 0.3 %),
  capacity multiplier (NMC), slowly varying voltage-model error.
* The current-sample noise that enters both the prediction and the voltage through R0 is carried as
  a cross-covariance; Joseph-form updates; χ² gating with re-opening; consistency checked with NIS.
* Multiple-hypothesis start (likelihood-scored) on flat OCV regions (LFP); skipped where the OCV is steep.
* Thermal model at 1 s: cell cores move several kelvin within a few seconds of a pulse; at a 6 s step
  the SOC error rose from 0.05 % to 0.34 %. The thermal Kalman covariance is time-invariant once
  converged, so only the steps where it changes are stored.

## Accuracy

Not verified yet: there is no logged run of the pack (MISSING DATA). Peak memory is bounded per chunk of
cells, not by log length.

## Limitations

* All cell, thermal and sensor values in the config are ASSUMED. Fit the cells (`identify.py`:
  `ocv_from_low_rate` for a C/20 test, `fit_ecm` + `hppc_profile` for pulses) before trusting
  fractions of a percent.
* Zero the current sensor (`offset` command) — with it unknown, SOC error is ~3–5× larger.
* Thermistors on the can cannot see the core-to-can gradient; its uncertainty (`gradient_uncertainty`)
  is in the core-temperature ±. The live dashboard's core temperature is a simpler online estimate (±3 K).
* LiFePO4 cells: SOC on the flat plateau is weakly observable from voltage (a few %); start from a
  known SOC (`--initial-soc 1.0` after a full charge).
* CAN ids/bit positions in the config are placeholders; take them from your BMS / sensor DBC.
