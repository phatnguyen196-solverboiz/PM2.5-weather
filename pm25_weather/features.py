"""Point-in-time feature engineering over unified backfill + crawlkit Parquet layers.

Strict anti-leakage contract for origin time `t` and forecast horizon `h`:
- Pollutant observations, lags, and rolling stats ONLY use timestamps `<= t`.
- Target-time meteorology (`fc_*`) uses values at `t + h` (available via NWP forecast at `t`).
- Target `target_pm2_5` is `pm2_5` at `t + h`.
"""
from __future__ import annotations

from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from .config import CITIES, DEFAULT_DATA_DIR

AQ_COLS = [
    "city",
    "time",
    "pm2_5",
    "pm10",
    "carbon_monoxide",
    "nitrogen_dioxide",
    "sulphur_dioxide",
    "ozone",
    "us_aqi",
]

METEO_COLS = [
    "city",
    "time",
    "temperature_2m",
    "relative_humidity_2m",
    "dew_point_2m",
    "precipitation",
    "surface_pressure",
    "cloud_cover",
    "wind_speed_10m",
    "wind_direction_10m",
]


def _union_sql(data_dir: Path, name: str, cols: list[str]) -> str:
    col_sql = ", ".join(cols)
    sources: list[str] = []
    bf = data_dir / "backfill" / f"{name}.parquet"
    ex = data_dir / "export" / f"{name}.parquet"
    if bf.exists():
        sources.append(f"SELECT {col_sql}, 1 AS _prio FROM read_parquet('{bf.as_posix()}')")
    if ex.exists():
        sources.append(f"SELECT {col_sql}, 2 AS _prio FROM read_parquet('{ex.as_posix()}')")
    if not sources:
        raise FileNotFoundError(
            f"No Parquet for {name!r} in {data_dir}. Run `pm25 backfill` or `crawlkit export`."
        )
    union = " UNION ALL ".join(sources)
    return f"""
        SELECT {col_sql} FROM (
            SELECT *, row_number() OVER (PARTITION BY city, time ORDER BY _prio DESC) AS _rn
            FROM ({union})
        ) WHERE _rn = 1
    """


def load_unified_hourly(data_dir: Path = DEFAULT_DATA_DIR) -> pd.DataFrame:
    """Merge historical backfill and live crawlkit exports via DuckDB, deduped by (city, time)."""
    data_dir = Path(data_dir)
    con = duckdb.connect()
    aq_sql = _union_sql(data_dir, "air_quality", AQ_COLS)
    met_sql = _union_sql(data_dir, "meteo", METEO_COLS)
    met_select = ", ".join(f"m.{c}" for c in METEO_COLS if c not in ("city", "time"))
    df = con.execute(f"""
        SELECT a.*, {met_select}
        FROM ({aq_sql}) a
        INNER JOIN ({met_sql}) m
          ON a.city = m.city AND a.time = m.time
        ORDER BY a.city, a.time
    """).df()
    df["ts"] = pd.to_datetime(df["time"])
    return df


def _regularize_city(g: pd.DataFrame) -> pd.DataFrame:
    """Reindex onto a strict 1-hour grid so `.shift(k)` is ALWAYS exact `k` hours."""
    city = g["city"].iloc[0]
    g = g.drop_duplicates(subset=["ts"], keep="last").sort_values("ts").set_index("ts")
    full_idx = pd.date_range(g.index.min(), g.index.max(), freq="1h")
    g = g.reindex(full_idx)
    g.index.name = "ts"
    g["city"] = city
    return g.reset_index()


def build_features(
    df: pd.DataFrame,
    horizon: int,
    include_target: bool = True,
) -> tuple[pd.DataFrame, list[str]]:
    """Build point-in-time feature matrix for predicting `pm2_5(t + horizon)` from origin `t`."""
    city_map = {c: i for i, c in enumerate(CITIES)}
    frames: list[pd.DataFrame] = []

    for _, raw_g in df.groupby("city", sort=True):
        g = _regularize_city(raw_g)
        pm = g["pm2_5"]

        # Wind vector decomposition (meteorological degrees -> u, v components)
        rad = np.deg2rad(g["wind_direction_10m"])
        wind_u = g["wind_speed_10m"] * np.cos(rad)
        wind_v = g["wind_speed_10m"] * np.sin(rad)
        dew_dep = g["temperature_2m"] - g["dew_point_2m"]
        stag = 1.0 / (g["wind_speed_10m"] + 0.5)

        out = pd.DataFrame({"city": g["city"], "ts": g["ts"]})
        out["target_ts"] = g["ts"] + pd.Timedelta(hours=horizon)
        out["city_id"] = g["city"].map(city_map).fillna(-1).astype(int)

        # ---- Observed pollutants at <= t ----
        out["pm2_5_now"] = pm
        for lag in (1, 3, 6, 12, 24, 48, 168):
            out[f"pm2_5_lag_{lag}"] = pm.shift(lag)
        for win in (6, 24, 72):
            r = pm.rolling(win, min_periods=max(2, win // 3))
            out[f"pm2_5_roll_mean_{win}"] = r.mean()
            out[f"pm2_5_roll_std_{win}"] = r.std()
        out["pm2_5_roll_max_24"] = pm.rolling(24, min_periods=6).max()
        out["pm2_5_roll_min_24"] = pm.rolling(24, min_periods=6).min()
        out["pm2_5_diff_3"] = pm - pm.shift(3)
        out["pm2_5_diff_6"] = pm - pm.shift(6)
        out["pm2_5_diff_24"] = pm - pm.shift(24)

        out["pm10_now"] = g["pm10"]
        out["pm_fine_ratio"] = pm / (g["pm10"] + 1.0)
        out["co_now"] = g["carbon_monoxide"]
        out["no2_now"] = g["nitrogen_dioxide"]
        out["so2_now"] = g["sulphur_dioxide"]
        out["o3_now"] = g["ozone"]
        out["no2_lag_24"] = g["nitrogen_dioxide"].shift(24)

        # ---- Current meteorology at <= t ----
        out["temp_now"] = g["temperature_2m"]
        out["rh_now"] = g["relative_humidity_2m"]
        out["dew_dep_now"] = dew_dep
        out["precip_now"] = g["precipitation"]
        out["precip_roll_6"] = g["precipitation"].rolling(6, min_periods=1).sum()
        out["precip_roll_24"] = g["precipitation"].rolling(24, min_periods=1).sum()
        out["pressure_now"] = g["surface_pressure"]
        out["pressure_diff_6"] = g["surface_pressure"] - g["surface_pressure"].shift(6)
        out["pressure_diff_24"] = g["surface_pressure"] - g["surface_pressure"].shift(24)
        out["cloud_now"] = g["cloud_cover"]
        out["wind_speed_now"] = g["wind_speed_10m"]
        out["wind_u_now"] = wind_u
        out["wind_v_now"] = wind_v
        out["stagnation_now"] = stag
        out["stagnation_x_pm25"] = pm * stag

        # ---- Forecasted meteorology at target time t + h ----
        out["fc_temp"] = g["temperature_2m"].shift(-horizon)
        out["fc_rh"] = g["relative_humidity_2m"].shift(-horizon)
        out["fc_dew_dep"] = dew_dep.shift(-horizon)
        out["fc_precip"] = g["precipitation"].shift(-horizon)
        out["fc_precip_sum_h"] = (
            g["precipitation"].rolling(horizon, min_periods=1).sum().shift(-horizon)
        )
        out["fc_pressure"] = g["surface_pressure"].shift(-horizon)
        out["fc_cloud"] = g["cloud_cover"].shift(-horizon)
        out["fc_wind_speed"] = g["wind_speed_10m"].shift(-horizon)
        out["fc_wind_u"] = wind_u.shift(-horizon)
        out["fc_wind_v"] = wind_v.shift(-horizon)
        out["fc_stagnation"] = stag.shift(-horizon)

        # Weather trajectory between t and t + h
        out["delta_temp"] = out["fc_temp"] - out["temp_now"]
        out["delta_rh"] = out["fc_rh"] - out["rh_now"]
        out["delta_wind"] = out["fc_wind_speed"] - out["wind_speed_now"]
        out["delta_pressure"] = out["fc_pressure"] - out["pressure_now"]

        # ---- Cyclical calendar at target time t + h ----
        t_hr = out["target_ts"].dt.hour
        t_dow = out["target_ts"].dt.day_of_week
        t_doy = out["target_ts"].dt.day_of_year
        out["target_hour_sin"] = np.sin(2 * np.pi * t_hr / 24.0)
        out["target_hour_cos"] = np.cos(2 * np.pi * t_hr / 24.0)
        out["target_dow_sin"] = np.sin(2 * np.pi * t_dow / 7.0)
        out["target_dow_cos"] = np.cos(2 * np.pi * t_dow / 7.0)
        out["target_doy_sin"] = np.sin(2 * np.pi * t_doy / 365.25)
        out["target_doy_cos"] = np.cos(2 * np.pi * t_doy / 365.25)
        out["is_weekend"] = (t_dow >= 5).astype(int)

        # ---- Reference baselines (metadata, excluded from feature_cols) ----
        out["baseline_persistence"] = pm
        # Same hour on previous day (strictly <= t): shift(24 - h) for h < 24, shift(24) for h == 24
        same_hr_lag = (24 - horizon) if horizon < 24 else 24
        out["baseline_seasonal_24h"] = pm.shift(same_hr_lag)

        if include_target:
            out["target_pm2_5"] = pm.shift(-horizon)

        frames.append(out)

    full = pd.concat(frames, ignore_index=True)
    meta_cols = {
        "city",
        "ts",
        "target_ts",
        "baseline_persistence",
        "baseline_seasonal_24h",
        "target_pm2_5",
    }
    feature_cols = [c for c in full.columns if c not in meta_cols]

    # Require essential current observations and target-time weather
    req = ["pm2_5_now", "pm2_5_lag_24", "fc_wind_speed", "fc_temp"]
    if include_target:
        req.append("target_pm2_5")
    full = full.dropna(subset=req).sort_values(["ts", "city"]).reset_index(drop=True)
    return full, feature_cols
