"""Unit tests: anti-leakage checks, purge-gap invariants, metrics, PSI, and synthetic E2E."""
from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd

from pm25_weather.drift import compute_psi, run_drift_analysis
from pm25_weather.features import build_features
from pm25_weather.metrics import evaluate_predictions
from pm25_weather.predict import predict_latest
from pm25_weather.splits import walk_forward_splits
from pm25_weather.train import train_all


def _synthetic_hourly(days: int = 90, cities: tuple[str, ...] = ("hanoi", "hcmc")) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    idx = pd.date_range("2025-01-01", periods=days * 24, freq="1h")
    frames = []
    for ci, city in enumerate(cities):
        hrs = np.arange(len(idx))
        temp = 24.0 + 4.0 * np.sin(2 * np.pi * hrs / 24.0) - 3.0 * ci
        rh = 75.0 - 10.0 * np.sin(2 * np.pi * hrs / 24.0)
        wind = np.clip(6.0 + 3.0 * np.cos(2 * np.pi * hrs / 24.0) + rng.normal(0, 1.5, len(idx)), 0.3, 25)
        pm = np.clip(
            35.0 - 1.8 * wind + 8.0 * np.sin(2 * np.pi * hrs / 24.0) + rng.normal(0, 3.5, len(idx)),
            5.0,
            180.0,
        )
        frames.append(pd.DataFrame({
            "city": city,
            "time": idx.strftime("%Y-%m-%dT%H:%M"),
            "ts": idx,
            "pm2_5": pm,
            "pm10": pm * 1.45,
            "carbon_monoxide": 300.0 + pm * 4.0,
            "nitrogen_dioxide": 18.0 + pm * 0.3,
            "sulphur_dioxide": 6.0 + pm * 0.1,
            "ozone": 45.0 - pm * 0.2,
            "us_aqi": pm * 2.1,
            "temperature_2m": temp,
            "relative_humidity_2m": rh,
            "dew_point_2m": temp - 3.5,
            "precipitation": np.where(rng.random(len(idx)) < 0.08, rng.exponential(2.0, len(idx)), 0.0),
            "surface_pressure": 1012.0 + rng.normal(0, 2.0, len(idx)),
            "cloud_cover": rng.uniform(0, 100, len(idx)),
            "wind_speed_10m": wind,
            "wind_direction_10m": rng.uniform(0, 360, len(idx)),
        }))
    return pd.concat(frames, ignore_index=True)


def test_no_pollutant_future_leakage():
    """Perturbing pm2_5 strictly AFTER timestamp t0 MUST NOT change any feature at ts <= t0."""
    base = _synthetic_hourly(days=20, cities=("hanoi",))
    perturbed = base.copy()
    cutoff = pd.Timestamp("2025-01-12 00:00:00")
    perturbed.loc[perturbed["ts"] > cutoff, "pm2_5"] += 999.0

    f_base, cols = build_features(base, horizon=24, include_target=True)
    f_pert, _ = build_features(perturbed, horizon=24, include_target=True)

    b_pre = f_base[f_base["ts"] <= cutoff][cols].reset_index(drop=True)
    p_pre = f_pert[f_pert["ts"] <= cutoff][cols].reset_index(drop=True)
    pd.testing.assert_frame_equal(b_pre, p_pre)


def test_walk_forward_purge_gap():
    df, _ = build_features(_synthetic_hourly(days=90, cities=("hanoi",)), horizon=24)
    folds = walk_forward_splits(df, horizon=24, n_folds=4)
    assert len(folds) >= 3
    for f in folds:
        assert f.train_end + pd.Timedelta(hours=24) <= f.val_start
        assert len(set(f.train_idx) & set(f.val_idx)) == 0


def test_metrics_and_psi():
    y = np.array([10.0, 20.0, 40.0, 60.0, 80.0])
    p = np.array([12.0, 22.0, 38.0, 58.0, 75.0])
    m = evaluate_predictions(y, p, p - 5.0, p + 5.0)
    assert m["mae"] > 0 and m["usg_f1"] == 1.0 and m["unhealthy_f1"] == 1.0
    assert m["interval_coverage_80"] == 1.0

    rng = np.random.default_rng(0)
    a = rng.normal(20, 5, 500)
    b_same = rng.normal(20, 5, 500)
    b_shift = rng.normal(45, 5, 500)
    assert compute_psi(a, b_same) < 0.10
    assert compute_psi(a, b_shift) > 0.25


def test_end_to_end_train_drift_predict(tmp_path):
    raw = _synthetic_hourly(days=120, cities=("hanoi", "hcmc"))
    bf = tmp_path / "data" / "backfill"
    bf.mkdir(parents=True)
    con = duckdb.connect()
    aq = raw[["city", "time", "pm2_5", "pm10", "carbon_monoxide", "nitrogen_dioxide",
              "sulphur_dioxide", "ozone", "us_aqi"]]
    met = raw[["city", "time", "temperature_2m", "relative_humidity_2m", "dew_point_2m",
               "precipitation", "surface_pressure", "cloud_cover", "wind_speed_10m",
               "wind_direction_10m"]]
    con.register("_aq", aq)
    con.register("_met", met)
    con.execute(f"COPY _aq TO '{(bf / 'air_quality.parquet').as_posix()}' (FORMAT parquet)")
    con.execute(f"COPY _met TO '{(bf / 'meteo.parquet').as_posix()}' (FORMAT parquet)")

    res = train_all(
        data_dir=tmp_path / "data",
        models_dir=tmp_path / "models",
        reports_dir=tmp_path / "reports",
        horizons=(6, 24),
        n_folds=3,
        val_days=10,
    )
    assert "6" in res["horizons"] and "24" in res["horizons"]
    assert (tmp_path / "models" / "lgbm_h24.joblib").exists()
    assert (tmp_path / "reports" / "evaluation.md").exists()

    drift = run_drift_analysis(
        data_dir=tmp_path / "data", reports_dir=tmp_path / "reports", horizon=24
    )
    assert "seasonal_psi_wet_vs_dry" in drift

    preds = predict_latest(
        data_dir=tmp_path / "data",
        models_dir=tmp_path / "models",
        reports_dir=tmp_path / "reports",
        horizons=(6, 24),
        alert=False,
    )
    assert len(preds) == 4  # 2 cities * 2 horizons
