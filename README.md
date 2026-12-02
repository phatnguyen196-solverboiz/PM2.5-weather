# PM2.5-weather

This system forecasts **PM2.5 at multiple horizons (`+6h / +12h / +24h`)**, estimates uncertainty (**P10–P90**), and monitors **seasonal data and concept drift** for three major Vietnamese cities: **Hà Nội, Ho Chi Minh City, and Đà Nẵng**.

The project uses the custom **[crawlkit](https://github.com/phatnguyen196-solverboiz/crawlkit)** data engine and keeps data collection separate from the ML layer.

```mermaid
flowchart LR
  subgraph Data["Data Layer (crawlkit + DuckDB)"]
    BF["Historical Backfill (2023–2026)<br/>~103k hourly rows / table"] --> U["DuckDB Unified View<br/>dedup by (city, time)"]
    CR["Daily crawlkit run<br/>air_quality + meteo adapters"] --> U
  end
  subgraph ML["ML Layer (pm25_weather)"]
    U --> F["Point-in-Time Features (64)<br/>strict <= t lags + NWP t+h"]
    F --> CV["Purged Walk-Forward CV<br/>6 folds · horizon purge gap"]
    CV --> M["LightGBM Point + P10/P90<br/>vs Persistence / Seasonal / Ridge"]
    M --> R["Error Analysis · PSI Drift · Plots"]
    M --> P["Live Forecast + EPA Alert"]
  end
```

---

## Experimental results (103,000+ hours of observations, 2023–2026)

### 1. Four models across six walk-forward cross-validation folds (all three cities)

| Horizon | Model | MAE (µg/m³) | RMSE | R² | Spike F1 (≥35.5) | Unhealthy F1 (≥55.5) | P10–P90 coverage |
|---|---|---:|---:|---:|---:|---:|---:|
| **+6h** | Persistence (`y_t`) | 12.11 | 20.16 | 0.294 | 0.653 | 0.512 | — |
| **+6h** | Seasonal 24h | 11.08 | 18.18 | 0.426 | 0.692 | 0.571 | — |
| **+6h** | Ridge | 9.00 | 13.78 | 0.670 | 0.770 | 0.663 | — |
| **+6h** | **LightGBM** | **7.19 (-40.6%)** | **11.36** | **0.776** | **0.800** | **0.754** | **73.8%** |
| **+12h** | Persistence (`y_t`) | 15.69 | 25.34 | -0.116 | 0.549 | 0.325 | — |
| **+12h** | Seasonal 24h | 11.08 | 18.18 | 0.426 | 0.692 | 0.571 | — |
| **+12h** | Ridge | 9.95 | 15.00 | 0.609 | 0.748 | 0.617 | — |
| **+12h** | **LightGBM** | **8.21 (-47.7%)** | **12.74** | **0.718** | **0.784** | **0.712** | **73.0%** |
| **+24h** | Persistence (`y_t`) | 11.08 | 18.18 | 0.426 | 0.692 | 0.571 | — |
| **+24h** | Seasonal 24h | 13.40 | 21.99 | 0.160 | 0.626 | 0.472 | — |
| **+24h** | Ridge | 10.00 | 15.16 | 0.601 | 0.749 | 0.620 | — |
| **+24h** | **LightGBM** | **8.45 (-23.7%)** | **13.16** | **0.699** | **0.772** | **0.700** | **72.9%** |

Results by city at the **+24h** horizon:
- **Hà Nội:** Persistence MAE `18.97` → LightGBM **`13.45` (-29.1%)**, Spike F1 **`0.830`**
- **Ho Chi Minh City:** Persistence MAE `8.70` → LightGBM **`6.89` (-20.8%)**, Spike F1 **`0.674`**
- **Đà Nẵng:** Persistence MAE `5.58` → LightGBM **`5.01` (-10.2%)**, Spike F1 **`0.501`**

![MAE comparison across forecast horizons](reports/figures/horizon_comparison.png)

### 2. Peak pollution episode in Hà Nội (+24h forecast with a P10–P90 uncertainty band)

![Peak pollution episode in Hà Nội](reports/figures/hanoi_forecast_episode.png)

### 3. Leading weather predictors (+24h)

After the most recent PM2.5 readings (`pm2_5_now`, `pm2_5_lag_1`), the largest contributors are **forecast wind speed (`fc_wind_speed`, 4.45%)**, **the north–south wind component (`fc_wind_u`, 2.15%)**, **the seasonal cycle (`target_doy_sin/cos`, 4.24%)**, **cumulative precipitation associated with washout (`fc_precip_sum_h`, 1.76%)**, and **the fine-to-coarse particle ratio (`pm_fine_ratio`, 1.71%)**.

![Top 15 features by importance](reports/figures/feature_importance.png)

### 4. Seasonal concept drift in Hà Nội

Weather variables shifted substantially between the rainy season (May–Sep) and winter (Nov–Mar): `pressure_now` PSI = `4.13`, `temp_now` PSI = `3.49`, and `precip_roll_24` PSI = `1.31`. Using a held-out winter evaluation set for Hà Nội (`2026-11-01` → `2026-12-02`, 768 hours):

| Training set | Training hours | MAE (µg/m³) | RMSE | Bias | Spike F1 (≥35.5) | Unhealthy F1 (≥55.5) |
|---|---:|---:|---:|---:|---:|---:|
| Rainy season only (May–Sep) | 14,016 | 19.19 | 23.54 | +17.21 | 0.608 | 0.583 |
| **Multiple seasons (all earlier observations)** | 32,160 | **12.53** | **16.61** | +8.08 | **0.700** | **0.660** |

The rainy-season-only model recorded **53.1% higher MAE** in early winter than the model trained across seasons. This highlights the value of backfilling multiple seasons and monitoring PSI continuously.

![Seasonal distribution drift in Hà Nội](reports/figures/seasonal_drift.png)

---

## Error analysis and current limitations

See [reports/evaluation.md](reports/evaluation.md) and [reports/drift.md](reports/drift.md) for details. The error analysis identified these limitations:

1. **Regression toward the mean at extreme peaks (`≥ 55.5 µg/m³`):** In the Unhealthy range, LightGBM reduces MAE from `30.70` to `22.59` but still underpredicts (`bias = -16.40`), especially during overnight spikes above `180–210 µg/m³` in Hà Nội when winds are light (~5 km/h).
   - *Potential improvements:* transform the target with `log1p(pm2_5)`, use an asymmetric loss for extreme observations, and add satellite detections of crop-residue burning and wildfires (NASA FIRMS).
2. **Perfect-prognosis assumption for historical weather:** The historical backfill uses ERA5 reanalysis (`archive-api`) at `t + h`, whereas production uses weather forecasts (`api.open-meteo.com`). The gap between the two can be measured using Open-Meteo's `previous-runs-api`.
3. **P10–P90 interval coverage (~73% versus an 80% target):** Quantile regression tends to yield intervals that are slightly too narrow in the tails. **Conformalized quantile regression (CQR)** on the most recent fold could calibrate them toward the 80% target.

---

## Repository structure

```text
PM2.5-weather/
├── crawlkit.yaml                 # crawlkit project configuration
├── adapters/
│   ├── air_quality.py            # crawlkit adapter (live data + historical_url backfill)
│   └── meteo.py                  # crawlkit adapter (8 weather variables shared by training and serving)
├── pm25_weather/
│   ├── backfill.py               # Fetch historical data by year using the adapter's parser
│   ├── features.py               # DuckDB union + 64 point-in-time features (no leakage)
│   ├── splits.py                 # Purged expanding-window walk-forward CV
│   ├── metrics.py                # MAE/RMSE/R2 + EPA Spike F1 + P10–P90 coverage
│   ├── train.py                  # Benchmark four models, analyze errors, and save models
│   ├── drift.py                  # Seasonal PSI + cross-season concept drift experiment
│   ├── plots.py                  # Generate four evaluation and drift charts
│   ├── predict.py                # Live forecasts + Telegram alerts
│   └── cli.py                    # CLI `pm25`
├── reports/                      # Evaluation and drift reports, JSON outputs, and figures/
├── tests/test_pipeline.py        # Data leakage, purge gap, and synthetic end-to-end tests
└── .github/workflows/            # CI (ruff + pytest) & daily crawlkit cron
```
