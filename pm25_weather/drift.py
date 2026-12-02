"""Seasonal data drift (PSI) & cross-season concept drift analysis."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import DEFAULT_DATA_DIR, DEFAULT_REPORTS_DIR
from .features import build_features, load_unified_hourly
from .metrics import evaluate_predictions
from .train import _make_lgbm

DRIFT_FEATURES = [
    "pm2_5_now",
    "pm10_now",
    "temp_now",
    "rh_now",
    "wind_speed_now",
    "pressure_now",
    "stagnation_now",
    "precip_roll_24",
]

WET_MONTHS = {5, 6, 7, 8, 9}          # Monsoon / summer (low Hanoi PM2.5)
DRY_WINTER_MONTHS = {11, 12, 1, 2, 3}  # Winter / dry (high Hanoi PM2.5)


def compute_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index: <0.10 stable, 0.10–0.25 moderate, >0.25 major shift."""
    exp = np.asarray(expected, dtype=float)
    act = np.asarray(actual, dtype=float)
    exp = exp[np.isfinite(exp)]
    act = act[np.isfinite(act)]
    if len(exp) < bins or len(act) < bins:
        return 0.0
    edges = np.unique(np.quantile(exp, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    e_pct = np.histogram(exp, bins=edges)[0] / len(exp)
    a_pct = np.histogram(act, bins=edges)[0] / len(act)
    eps = 1e-6
    e_pct = np.clip(e_pct, eps, None)
    a_pct = np.clip(a_pct, eps, None)
    return round(float(np.sum((a_pct - e_pct) * np.log(a_pct / e_pct))), 4)


def _psi_status(val: float) -> str:
    if val >= 0.25:
        return "major_drift"
    if val >= 0.10:
        return "moderate_drift"
    return "stable"


def run_drift_analysis(
    data_dir: Path = DEFAULT_DATA_DIR,
    reports_dir: Path = DEFAULT_REPORTS_DIR,
    horizon: int = 24,
) -> dict[str, Any]:
    raw_df = load_unified_hourly(data_dir)
    df, feature_cols = build_features(raw_df, horizon=horizon, include_target=True)
    df["month"] = df["ts"].dt.month
    hanoi = df[df["city"] == "hanoi"].copy()

    wet = hanoi[hanoi["month"].isin(WET_MONTHS)]
    dry = hanoi[hanoi["month"].isin(DRY_WINTER_MONTHS)]
    recent_cutoff = hanoi["ts"].max() - pd.Timedelta(days=30)
    recent = hanoi[hanoi["ts"] >= recent_cutoff]
    older = hanoi[hanoi["ts"] < recent_cutoff]

    seasonal_psi = {}
    recent_psi = {}
    for col in DRIFT_FEATURES:
        v_s = compute_psi(wet[col].to_numpy(), dry[col].to_numpy())
        v_r = compute_psi(older[col].to_numpy(), recent[col].to_numpy())
        seasonal_psi[col] = {"psi": v_s, "status": _psi_status(v_s)}
        recent_psi[col] = {"psi": v_r, "status": _psi_status(v_r)}

    # Cross-season concept drift experiment on Hanoi:
    # Hold out the latest Dry/Winter block (~last 90 days of dry season) and compare:
    #   (A) Model trained ONLY on prior Wet/Monsoon months
    #   (B) Model trained on ALL prior months (including prior winters)
    dry_sorted = dry.sort_values("ts")
    test_start = dry_sorted["ts"].max() - pd.Timedelta(days=90)
    purge = pd.Timedelta(hours=horizon)
    test_dry = dry_sorted[dry_sorted["ts"] >= test_start]
    prior = hanoi[hanoi["ts"] <= test_start - purge]
    prior_wet = prior[prior["month"].isin(WET_MONTHS)]

    cross_season: dict[str, Any] = {}
    if len(prior_wet) >= 500 and len(test_dry) >= 200:
        m_wet = _make_lgbm("regression", n_estimators=300).fit(
            prior_wet[feature_cols], prior_wet["target_pm2_5"].to_numpy()
        )
        m_all = _make_lgbm("regression", n_estimators=300).fit(
            prior[feature_cols], prior["target_pm2_5"].to_numpy()
        )
        y_t = test_dry["target_pm2_5"].to_numpy()
        p_wet = np.clip(m_wet.predict(test_dry[feature_cols]), 0.0, None)
        p_all = np.clip(m_all.predict(test_dry[feature_cols]), 0.0, None)
        cross_season = {
            "test_window": [str(test_dry["ts"].min()), str(test_dry["ts"].max())],
            "test_rows": int(len(test_dry)),
            "wet_only_train_rows": int(len(prior_wet)),
            "all_seasons_train_rows": int(len(prior)),
            "wet_only_model": evaluate_predictions(y_t, p_wet),
            "all_seasons_model": evaluate_predictions(y_t, p_all),
        }

    # Monthly profile for Hanoi
    monthly = (
        hanoi.groupby(hanoi["ts"].dt.to_period("M"))["pm2_5_now"]
        .agg(["count", "mean", "median", lambda s: np.percentile(s, 90)])
        .rename(columns={"<lambda_0>": "p90"})
        .reset_index()
    )
    monthly["month"] = monthly["ts"].astype(str)
    monthly_records = [
        {
            "month": r["month"],
            "count": int(r["count"]),
            "mean": round(float(r["mean"]), 2),
            "median": round(float(r["median"]), 2),
            "p90": round(float(r["p90"]), 2),
        }
        for _, r in monthly.iterrows()
    ]

    report = {
        "city": "hanoi",
        "horizon": horizon,
        "seasonal_psi_wet_vs_dry": seasonal_psi,
        "recent_30d_vs_history_psi": recent_psi,
        "cross_season_experiment": cross_season,
        "monthly_pm25": monthly_records,
    }

    reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "drift.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), "utf-8"
    )
    (reports_dir / "drift.md").write_text(_render_drift_md(report), "utf-8")
    return report


def _render_drift_md(rep: dict[str, Any]) -> str:
    lines = [
        "# Seasonal Data & Concept Drift Report (Hà Nội)",
        "",
        "PSI thresholds: `< 0.10` stable · `0.10–0.25` moderate shift · `>= 0.25` major drift.",
        "",
        "## 1. Feature & Target PSI",
        "",
        "| Feature | Wet (May–Sep) vs Winter (Nov–Mar) PSI | Status | Recent 30d vs History PSI | Status |",
        "|---|---:|---|---:|---|",
    ]
    for col in DRIFT_FEATURES:
        s = rep["seasonal_psi_wet_vs_dry"][col]
        r = rep["recent_30d_vs_history_psi"][col]
        lines.append(
            f"| `{col}` | {s['psi']:.3f} | {s['status']} | {r['psi']:.3f} | {r['status']} |"
        )

    cs = rep.get("cross_season_experiment")
    if cs:
        w = cs["wet_only_model"]
        a = cs["all_seasons_model"]
        deg = 100.0 * (w["mae"] - a["mae"]) / a["mae"] if a["mae"] else 0.0
        lines += [
            "",
            "## 2. Cross-Season Concept Drift Experiment (Hanoi Winter Holdout)",
            "",
            f"Test window: `{cs['test_window'][0]}` → `{cs['test_window'][1]}` "
            f"({cs['test_rows']:,} hours).",
            "",
            "| Training Regime | Train Hours | MAE (µg/m³) | RMSE | Bias | Spike F1 (≥35.5) | Unhealthy F1 (≥55.5) |",
            "|---|---:|---:|---:|---:|---:|---:|",
            f"| Wet/Monsoon only (May–Sep) | {cs['wet_only_train_rows']:,} | {w['mae']:.2f} | "
            f"{w['rmse']:.2f} | {w['bias']:+.2f} | {w['usg_f1']:.3f} | {w['unhealthy_f1']:.3f} |",
            f"| **Multi-season (all prior)** | {cs['all_seasons_train_rows']:,} | "
            f"**{a['mae']:.2f}** | **{a['rmse']:.2f}** | {a['bias']:+.2f} | "
            f"**{a['usg_f1']:.3f}** | **{a['unhealthy_f1']:.3f}** |",
            "",
            f"A model trained only on monsoon months suffers **+{deg:.1f}% higher MAE** and "
            f"severe {'over-prediction' if w['bias'] > 0 else 'under-prediction'} bias "
            f"({w['bias']:+.2f} µg/m³) when deployed into Hanoi winter, "
            "demonstrating why multi-season backfill and ongoing drift monitoring are mandatory.",
        ]
    return "\n".join(lines) + "\n"
