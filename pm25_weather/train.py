"""Walk-forward training, multi-baseline benchmarking, error analysis, and model saving."""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import duckdb
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import (
    CITIES,
    CITY_LABELS,
    DEFAULT_DATA_DIR,
    DEFAULT_MODELS_DIR,
    DEFAULT_REPORTS_DIR,
    HORIZONS,
)
from .features import build_features, load_unified_hourly
from .metrics import evaluate_predictions
from .splits import walk_forward_splits

log = logging.getLogger("pm25.train")


def _make_lgbm(objective: str = "regression", alpha: float | None = None,
               n_estimators: int = 350) -> lgb.LGBMRegressor:
    params: dict[str, Any] = {
        "objective": objective,
        "n_estimators": n_estimators,
        "learning_rate": 0.045,
        "num_leaves": 48,
        "min_child_samples": 30,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.5,
        "reg_lambda": 1.0,
        "random_state": 42,
        "n_jobs": -1,
        "verbosity": -1,
    }
    if alpha is not None:
        params["alpha"] = alpha
    return lgb.LGBMRegressor(**params)


def _make_ridge() -> Pipeline:
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("ridge", Ridge(alpha=10.0)),
    ])


def _regime_error_analysis(oof: pd.DataFrame) -> list[dict[str, Any]]:
    bins = [
        ("Clean (<12)", 0.0, 12.0),
        ("Moderate (12–35.5)", 12.0, 35.5),
        ("USG (35.5–55.5)", 35.5, 55.5),
        ("Unhealthy (>=55.5)", 55.5, 1e9),
    ]
    rows = []
    for label, lo, hi in bins:
        sub = oof[(oof["target_pm2_5"] >= lo) & (oof["target_pm2_5"] < hi)]
        if len(sub) == 0:
            continue
        err = sub["pred_lightgbm"] - sub["target_pm2_5"]
        rows.append({
            "regime": label,
            "n": int(len(sub)),
            "mae": round(float(np.mean(np.abs(err))), 3),
            "bias": round(float(np.mean(err)), 3),
            "persistence_mae": round(
                float(np.mean(np.abs(sub["pred_persistence"] - sub["target_pm2_5"]))), 3
            ),
        })
    return rows


def _worst_cases(oof: pd.DataFrame, top_k: int = 5) -> list[dict[str, Any]]:
    tmp = oof.copy()
    tmp["abs_err"] = np.abs(tmp["pred_lightgbm"] - tmp["target_pm2_5"])
    top = tmp.nlargest(top_k, "abs_err")
    return [
        {
            "city": r["city"],
            "origin_ts": str(r["ts"]),
            "target_ts": str(r["target_ts"]),
            "actual": round(float(r["target_pm2_5"]), 1),
            "pred": round(float(r["pred_lightgbm"]), 1),
            "abs_err": round(float(r["abs_err"]), 1),
            "pm2_5_now": round(float(r["pm2_5_now"]), 1),
            "fc_wind_speed": round(float(r["fc_wind_speed"]), 1),
            "fc_precip_sum_h": round(float(r["fc_precip_sum_h"]), 1),
        }
        for _, r in top.iterrows()
    ]


def evaluate_horizon(
    raw_df: pd.DataFrame,
    horizon: int,
    models_dir: Path,
    data_dir: Path,
    n_folds: int = 6,
    val_days: int = 60,
    save_model: bool = True,
) -> dict[str, Any]:
    df, feature_cols = build_features(raw_df, horizon=horizon, include_target=True)
    folds = walk_forward_splits(df, horizon=horizon, n_folds=n_folds, val_days=val_days)
    log.info("Horizon +%dh: %d rows, %d features, %d walk-forward folds",
             horizon, len(df), len(feature_cols), len(folds))

    oof_frames: list[pd.DataFrame] = []
    importances = np.zeros(len(feature_cols), dtype=float)
    fold_summaries: list[dict[str, Any]] = []

    for f in folds:
        tr = df.loc[f.train_idx]
        va = df.loc[f.val_idx]
        x_tr, y_tr = tr[feature_cols], tr["target_pm2_5"].to_numpy()
        x_va, y_va = va[feature_cols], va["target_pm2_5"].to_numpy()

        ridge = _make_ridge().fit(x_tr, y_tr)
        pred_ridge = np.clip(ridge.predict(x_va), 0.0, None)

        lgbm = _make_lgbm("regression", n_estimators=350).fit(x_tr, y_tr)
        pred_lgb = np.clip(lgbm.predict(x_va), 0.0, None)
        importances += lgbm.booster_.feature_importance(importance_type="gain") / len(folds)

        lgb_lo = _make_lgbm("quantile", alpha=0.10, n_estimators=220).fit(x_tr, y_tr)
        lgb_hi = _make_lgbm("quantile", alpha=0.90, n_estimators=220).fit(x_tr, y_tr)
        pred_lo = np.clip(lgb_lo.predict(x_va), 0.0, None)
        pred_hi = np.maximum(np.clip(lgb_hi.predict(x_va), 0.0, None), pred_lo)

        fold_df = va[
            ["city", "ts", "target_ts", "target_pm2_5", "pm2_5_now",
             "fc_wind_speed", "fc_precip_sum_h"]
        ].copy()
        fold_df["fold"] = f.fold_id
        fold_df["pred_persistence"] = va["baseline_persistence"].to_numpy()
        fold_df["pred_seasonal_24h"] = va["baseline_seasonal_24h"].fillna(
            va["baseline_persistence"]
        ).to_numpy()
        fold_df["pred_ridge"] = pred_ridge
        fold_df["pred_lightgbm"] = pred_lgb
        fold_df["pred_p10"] = pred_lo
        fold_df["pred_p90"] = pred_hi
        oof_frames.append(fold_df)

        fold_summaries.append({
            "fold": f.fold_id,
            "train_end": str(f.train_end),
            "val_start": str(f.val_start),
            "val_end": str(f.val_end),
            "persistence_mae": evaluate_predictions(y_va, fold_df["pred_persistence"])["mae"],
            "lightgbm_mae": evaluate_predictions(y_va, pred_lgb)["mae"],
            "usg_f1": evaluate_predictions(y_va, pred_lgb)["usg_f1"],
        })

    oof = pd.concat(oof_frames, ignore_index=True)
    y_true = oof["target_pm2_5"].to_numpy()
    overall = {
        "persistence": evaluate_predictions(y_true, oof["pred_persistence"]),
        "seasonal_24h": evaluate_predictions(y_true, oof["pred_seasonal_24h"]),
        "ridge": evaluate_predictions(y_true, oof["pred_ridge"]),
        "lightgbm": evaluate_predictions(
            y_true, oof["pred_lightgbm"], oof["pred_p10"], oof["pred_p90"]
        ),
    }

    by_city: dict[str, dict[str, Any]] = {}
    for city in CITIES:
        sub = oof[oof["city"] == city]
        if len(sub) == 0:
            continue
        yt = sub["target_pm2_5"].to_numpy()
        by_city[city] = {
            "persistence": evaluate_predictions(yt, sub["pred_persistence"]),
            "seasonal_24h": evaluate_predictions(yt, sub["pred_seasonal_24h"]),
            "ridge": evaluate_predictions(yt, sub["pred_ridge"]),
            "lightgbm": evaluate_predictions(
                yt, sub["pred_lightgbm"], sub["pred_p10"], sub["pred_p90"]
            ),
        }

    total_gain = float(np.sum(importances)) or 1.0
    top_features = sorted(
        [
            {"feature": col, "gain_pct": round(100.0 * float(g) / total_gain, 2)}
            for col, g in zip(feature_cols, importances, strict=True)
        ],
        key=lambda x: x["gain_pct"],
        reverse=True,
    )[:20]

    # Persist OOF predictions locally for plotting / diagnostics
    oof_out = Path(data_dir) / f"oof_h{horizon}.parquet"
    oof_out.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.register("_oof", oof)
    con.execute(f"COPY _oof TO '{oof_out.as_posix()}' (FORMAT parquet)")

    if save_model:
        x_all, y_all = df[feature_cols], df["target_pm2_5"].to_numpy()
        final_point = _make_lgbm("regression", n_estimators=350).fit(x_all, y_all)
        final_lo = _make_lgbm("quantile", alpha=0.10, n_estimators=220).fit(x_all, y_all)
        final_hi = _make_lgbm("quantile", alpha=0.90, n_estimators=220).fit(x_all, y_all)
        models_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "horizon": horizon,
                "feature_cols": feature_cols,
                "point": final_point,
                "p10": final_lo,
                "p90": final_hi,
                "trained_rows": int(len(df)),
                "trained_through": str(df["ts"].max()),
            },
            models_dir / f"lgbm_h{horizon}.joblib",
        )

    return {
        "horizon": horizon,
        "rows": int(len(df)),
        "features": len(feature_cols),
        "n_folds": len(folds),
        "eval_span": [str(oof["ts"].min()), str(oof["ts"].max())],
        "overall": overall,
        "by_city": by_city,
        "folds": fold_summaries,
        "regime_errors": _regime_error_analysis(oof),
        "worst_cases": _worst_cases(oof, top_k=5),
        "top_features": top_features,
    }


def _render_markdown(results: dict[str, Any]) -> str:
    lines = [
        "# Evaluation Report — Multi-Horizon PM2.5 Forecasting",
        "",
        "Validation protocol: **Purged Expanding-Window Walk-Forward CV** "
        "(chronological folds with explicit `horizon`-hour purge gap; zero future leakage).",
        "",
        "## 1. Overall Comparison Across Horizons (All 3 Cities)",
        "",
        "| Horizon | Model | MAE (µg/m³) | RMSE | R² | Spike F1 (≥35.5) | Unhealthy F1 (≥55.5) | P10–P90 Coverage |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for h_key, res in results["horizons"].items():
        for m_name in ("persistence", "seasonal_24h", "ridge", "lightgbm"):
            m = res["overall"][m_name]
            cov = f"{100 * m['interval_coverage_80']:.1f}%" if "interval_coverage_80" in m else "—"
            bold = "**" if m_name == "lightgbm" else ""
            lines.append(
                f"| +{h_key}h | {bold}{m_name}{bold} | {bold}{m['mae']:.2f}{bold} | "
                f"{m['rmse']:.2f} | {m['r2']:.3f} | {m['usg_f1']:.3f} | "
                f"{m['unhealthy_f1']:.3f} | {cov} |"
            )

    h24 = results["horizons"].get("24") or next(iter(results["horizons"].values()))
    lines += [
        "",
        f"## 2. Per-City Breakdown (+{h24['horizon']}h Horizon)",
        "",
        "| City | Persistence MAE | Seasonal 24h MAE | Ridge MAE | **LightGBM MAE** | Improvement vs Persistence | Spike F1 (≥35.5) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for city, cm in h24["by_city"].items():
        p_mae = cm["persistence"]["mae"]
        l_mae = cm["lightgbm"]["mae"]
        imp = 100.0 * (p_mae - l_mae) / p_mae if p_mae else 0.0
        lines.append(
            f"| {CITY_LABELS.get(city, city)} | {p_mae:.2f} | {cm['seasonal_24h']['mae']:.2f} | "
            f"{cm['ridge']['mae']:.2f} | **{l_mae:.2f}** | **-{imp:.1f}%** | "
            f"{cm['lightgbm']['usg_f1']:.3f} |"
        )

    lines += [
        "",
        f"## 3. Error Analysis by Pollution Regime (+{h24['horizon']}h)",
        "",
        "| Regime (µg/m³) | Hours | Persistence MAE | LightGBM MAE | LightGBM Bias |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in h24["regime_errors"]:
        lines.append(
            f"| {r['regime']} | {r['n']:,} | {r['persistence_mae']:.2f} | "
            f"{r['mae']:.2f} | {r['bias']:+.2f} |"
        )

    lines += [
        "",
        f"## 4. Top Physical & Temporal Drivers (+{h24['horizon']}h Gain Share)",
        "",
        "| Rank | Feature | Gain Share |",
        "|---:|---|---:|",
    ]
    for i, feat in enumerate(h24["top_features"][:12], 1):
        lines.append(f"| {i} | `{feat['feature']}` | {feat['gain_pct']:.2f}% |")

    lines += [
        "",
        f"## 5. Largest Failure Cases (+{h24['horizon']}h)",
        "",
        "| City | Target Time | Actual | Pred | Abs Err | Origin PM2.5 | Forecast Wind (km/h) | Forecast Rain (mm) |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for wc in h24["worst_cases"]:
        lines.append(
            f"| {wc['city']} | {wc['target_ts']} | {wc['actual']} | {wc['pred']} | "
            f"{wc['abs_err']} | {wc['pm2_5_now']} | {wc['fc_wind_speed']} | "
            f"{wc['fc_precip_sum_h']} |"
        )

    return "\n".join(lines) + "\n"


def train_all(
    data_dir: Path = DEFAULT_DATA_DIR,
    models_dir: Path = DEFAULT_MODELS_DIR,
    reports_dir: Path = DEFAULT_REPORTS_DIR,
    horizons: tuple[int, ...] = HORIZONS,
    n_folds: int = 6,
    val_days: int = 60,
) -> dict[str, Any]:
    raw_df = load_unified_hourly(data_dir)
    results: dict[str, Any] = {
        "dataset": {
            "rows": int(len(raw_df)),
            "cities": sorted(raw_df["city"].unique().tolist()),
            "start": str(raw_df["ts"].min()),
            "end": str(raw_df["ts"].max()),
        },
        "horizons": {},
    }
    for h in horizons:
        results["horizons"][str(h)] = evaluate_horizon(
            raw_df,
            horizon=h,
            models_dir=Path(models_dir),
            data_dir=Path(data_dir),
            n_folds=n_folds,
            val_days=val_days,
        )

    reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "metrics.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), "utf-8"
    )
    (reports_dir / "evaluation.md").write_text(_render_markdown(results), "utf-8")
    return results
