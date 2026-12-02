# Seasonal Data & Concept Drift Report (Hà Nội)

PSI thresholds: `< 0.10` stable · `0.10–0.25` moderate shift · `>= 0.25` major drift.

## 1. Feature & Target PSI

| Feature | Wet (May–Sep) vs Winter (Nov–Mar) PSI | Status | Recent 30d vs History PSI | Status |
|---|---:|---|---:|---|
| `pm2_5_now` | 0.036 | stable | 0.477 | major_drift |
| `pm10_now` | 0.039 | stable | 0.828 | major_drift |
| `temp_now` | 3.488 | major_drift | 0.757 | major_drift |
| `rh_now` | 0.205 | moderate_drift | 0.065 | stable |
| `wind_speed_now` | 0.038 | stable | 0.097 | stable |
| `pressure_now` | 4.133 | major_drift | 5.335 | major_drift |
| `stagnation_now` | 0.036 | stable | 0.095 | stable |
| `precip_roll_24` | 1.309 | major_drift | 0.089 | stable |

## 2. Cross-Season Concept Drift Experiment (Hanoi Winter Holdout)

Test window: `2026-11-01 00:00:00` → `2026-12-02 23:00:00` (768 hours).

| Training Regime | Train Hours | MAE (µg/m³) | RMSE | Bias | Spike F1 (≥35.5) | Unhealthy F1 (≥55.5) |
|---|---:|---:|---:|---:|---:|---:|
| Wet/Monsoon only (May–Sep) | 14,016 | 19.19 | 23.54 | +17.21 | 0.608 | 0.583 |
| **Multi-season (all prior)** | 32,160 | **12.53** | **16.61** | +8.08 | **0.700** | **0.660** |

A model trained only on monsoon months suffers **+53.1% higher MAE** and severe over-prediction bias (+17.21 µg/m³) when deployed into Hanoi winter, demonstrating why multi-season backfill and ongoing drift monitoring are mandatory.
