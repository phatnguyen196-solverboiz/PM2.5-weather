# Evaluation Report — Multi-Horizon PM2.5 Forecasting

Validation protocol: **Purged Expanding-Window Walk-Forward CV** (chronological folds with explicit `horizon`-hour purge gap; zero future leakage).

## 1. Overall Comparison Across Horizons (All 3 Cities)

| Horizon | Model | MAE (µg/m³) | RMSE | R² | Spike F1 (≥35.5) | Unhealthy F1 (≥55.5) | P10–P90 Coverage |
|---|---|---:|---:|---:|---:|---:|---:|
| +6h | persistence | 12.11 | 20.16 | 0.294 | 0.653 | 0.512 | — |
| +6h | seasonal_24h | 11.08 | 18.18 | 0.426 | 0.692 | 0.571 | — |
| +6h | ridge | 9.00 | 13.78 | 0.670 | 0.770 | 0.663 | — |
| +6h | **lightgbm** | **7.19** | 11.36 | 0.776 | 0.800 | 0.754 | 73.8% |
| +12h | persistence | 15.69 | 25.34 | -0.116 | 0.549 | 0.325 | — |
| +12h | seasonal_24h | 11.08 | 18.18 | 0.426 | 0.692 | 0.571 | — |
| +12h | ridge | 9.95 | 15.00 | 0.609 | 0.748 | 0.617 | — |
| +12h | **lightgbm** | **8.21** | 12.74 | 0.718 | 0.784 | 0.712 | 73.0% |
| +24h | persistence | 11.08 | 18.18 | 0.426 | 0.692 | 0.571 | — |
| +24h | seasonal_24h | 13.40 | 21.99 | 0.160 | 0.626 | 0.472 | — |
| +24h | ridge | 10.00 | 15.16 | 0.601 | 0.749 | 0.620 | — |
| +24h | **lightgbm** | **8.45** | 13.16 | 0.699 | 0.772 | 0.700 | 72.9% |

## 2. Per-City Breakdown (+24h Horizon)

| City | Persistence MAE | Seasonal 24h MAE | Ridge MAE | **LightGBM MAE** | Improvement vs Persistence | Spike F1 (≥35.5) |
|---|---:|---:|---:|---:|---:|---:|
| Hà Nội | 18.97 | 23.69 | 15.75 | **13.45** | **-29.1%** | 0.830 |
| TP.HCM | 8.70 | 9.84 | 7.83 | **6.89** | **-20.8%** | 0.674 |
| Đà Nẵng | 5.58 | 6.69 | 6.43 | **5.01** | **-10.2%** | 0.501 |

## 3. Error Analysis by Pollution Regime (+24h)

| Regime (µg/m³) | Hours | Persistence MAE | LightGBM MAE | LightGBM Bias |
|---|---:|---:|---:|---:|
| Clean (<12) | 3,356 | 5.47 | 5.83 | +5.75 |
| Moderate (12–35.5) | 15,118 | 7.43 | 5.84 | +3.18 |
| USG (35.5–55.5) | 4,430 | 14.41 | 9.70 | -0.31 |
| Unhealthy (>=55.5) | 3,019 | 30.70 | 22.59 | -16.40 |

## 4. Top Physical & Temporal Drivers (+24h Gain Share)

| Rank | Feature | Gain Share |
|---:|---|---:|
| 1 | `pm2_5_now` | 38.12% |
| 2 | `pm2_5_lag_1` | 9.67% |
| 3 | `fc_wind_speed` | 4.45% |
| 4 | `city_id` | 4.12% |
| 5 | `pm2_5_roll_mean_6` | 2.62% |
| 6 | `target_doy_sin` | 2.39% |
| 7 | `fc_wind_u` | 2.15% |
| 8 | `target_doy_cos` | 1.85% |
| 9 | `fc_precip_sum_h` | 1.76% |
| 10 | `pm_fine_ratio` | 1.71% |
| 11 | `fc_temp` | 1.63% |
| 12 | `temp_now` | 1.60% |

## 5. Largest Failure Cases (+24h)

| City | Target Time | Actual | Pred | Abs Err | Origin PM2.5 | Forecast Wind (km/h) | Forecast Rain (mm) |
|---|---|---:|---:|---:|---:|---:|---:|
| hanoi | 2026-09-04 00:00:00 | 204.0 | 79.5 | 124.5 | 167.6 | 7.1 | 0.0 |
| hanoi | 2026-09-03 22:00:00 | 212.8 | 93.6 | 119.2 | 158.8 | 4.7 | 0.0 |
| hanoi | 2026-09-03 01:00:00 | 180.2 | 61.8 | 118.4 | 41.2 | 5.1 | 0.0 |
| hanoi | 2026-09-03 02:00:00 | 175.1 | 56.8 | 118.3 | 30.6 | 5.5 | 0.0 |
| hanoi | 2026-08-31 22:00:00 | 178.3 | 62.4 | 115.9 | 50.9 | 5.2 | 6.7 |
