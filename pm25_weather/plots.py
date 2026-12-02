"""Generate publication-quality evaluation & drift figures into reports/figures/."""
from __future__ import annotations

import json
from pathlib import Path

import duckdb
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .config import (  # noqa: E402
    CITY_LABELS,
    DEFAULT_DATA_DIR,
    DEFAULT_REPORTS_DIR,
    EPA_UNHEALTHY_THRESHOLD,
    EPA_USG_THRESHOLD,
)

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "#fafafa",
    "axes.grid": True,
    "grid.alpha": 0.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 10,
})


def _plot_horizon_comparison(metrics: dict, out: Path) -> Path:
    horizons = sorted(metrics["horizons"], key=int)
    models = ["persistence", "seasonal_24h", "ridge", "lightgbm"]
    labels = ["Persistence", "Seasonal 24h", "Ridge", "LightGBM"]
    colors = ["#9ca3af", "#cbd5e1", "#60a5fa", "#2563eb"]

    x = np.arange(len(horizons))
    w = 0.19
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    for i, (m, lbl, col) in enumerate(zip(models, labels, colors, strict=True)):
        vals = [metrics["horizons"][h]["overall"][m]["mae"] for h in horizons]
        bars = ax.bar(x + (i - 1.5) * w, vals, width=w, label=lbl, color=col)
        for b in bars:
            ax.text(
                b.get_x() + b.get_width() / 2,
                b.get_height() + 0.12,
                f"{b.get_height():.2f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    ax.set_xticks(x)
    ax.set_xticklabels([f"+{h}h" for h in horizons])
    ax.set_ylabel("Walk-Forward MAE (µg/m³)")
    ax.set_title("PM2.5 Multi-Horizon Forecasting — Model Comparison (All 3 Cities)")
    ax.legend(frameon=False, ncol=4, loc="upper left")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.15)
    p = out / "horizon_comparison.png"
    fig.tight_layout()
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def _plot_hanoi_episode(data_dir: Path, out: Path) -> Path | None:
    oof_path = data_dir / "oof_h24.parquet"
    if not oof_path.exists():
        return None
    oof = duckdb.sql(f"SELECT * FROM read_parquet('{oof_path.as_posix()}')").df()
    hn = oof[oof["city"] == "hanoi"].sort_values("target_ts").reset_index(drop=True)
    if len(hn) < 240:
        return None

    # Pick the 14-day window containing Hanoi's highest pollution peak in OOF
    peak_idx = int(hn["target_pm2_5"].idxmax())
    lo = max(0, peak_idx - 168)
    hi = min(len(hn), lo + 336)
    ep = hn.iloc[lo:hi]

    fig, ax = plt.subplots(figsize=(10.5, 4.5))
    ax.fill_between(
        ep["target_ts"], ep["pred_p10"], ep["pred_p90"],
        color="#93c5fd", alpha=0.35, label="LightGBM P10–P90 interval"
    )
    ax.plot(ep["target_ts"], ep["target_pm2_5"], color="#111827", lw=1.6, label="Observed PM2.5")
    ax.plot(ep["target_ts"], ep["pred_lightgbm"], color="#2563eb", lw=1.4, ls="--",
            label="LightGBM +24h forecast")
    ax.axhline(EPA_USG_THRESHOLD, color="#f59e0b", ls=":", lw=1.2,
               label=f"EPA USG ({EPA_USG_THRESHOLD})")
    ax.axhline(EPA_UNHEALTHY_THRESHOLD, color="#dc2626", ls=":", lw=1.2,
               label=f"EPA Unhealthy ({EPA_UNHEALTHY_THRESHOLD})")
    ax.set_ylabel("PM2.5 (µg/m³)")
    ax.set_title("Hà Nội Peak Pollution Episode — Observed vs +24h Forecast & P10–P90 Band")
    ax.legend(frameon=False, ncol=3, loc="upper right", fontsize=8.5)
    fig.autofmt_xdate()
    p = out / "hanoi_forecast_episode.png"
    fig.tight_layout()
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def _plot_feature_importance(metrics: dict, out: Path) -> Path:
    h24 = metrics["horizons"].get("24") or next(iter(metrics["horizons"].values()))
    feats = h24["top_features"][:15][::-1]
    names = [f["feature"] for f in feats]
    vals = [f["gain_pct"] for f in feats]
    colors = [
        "#2563eb" if any(k in n for k in ("wind", "temp", "rh", "dew", "precip", "stag", "press"))
        else "#0d9488" if "target_" in n or "city" in n
        else "#64748b"
        for n in names
    ]
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    ax.barh(names, vals, color=colors)
    ax.set_xlabel("LightGBM Gain Share (%)")
    ax.set_title(
        f"Top 15 Feature Drivers (+{h24['horizon']}h) — "
        "Blue: Weather | Teal: Calendar/City | Gray: Pollutant Lag"
    )
    p = out / "feature_importance.png"
    fig.tight_layout()
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def _plot_seasonal_drift(drift: dict, metrics: dict, out: Path) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5))

    # Left: Monthly PM2.5 seasonality in Hanoi
    monthly = pd.DataFrame(drift["monthly_pm25"])
    ax1.plot(monthly["month"], monthly["median"], color="#2563eb", lw=1.8, marker="o",
             ms=3, label="Median")
    ax1.plot(monthly["month"], monthly["p90"], color="#dc2626", lw=1.4, ls="--",
             label="90th percentile")
    ax1.axhline(EPA_USG_THRESHOLD, color="#f59e0b", ls=":", lw=1.0)
    step = max(1, len(monthly) // 8)
    ax1.set_xticks(range(0, len(monthly), step))
    ax1.set_xticklabels(monthly["month"].iloc[::step], rotation=35, ha="right", fontsize=8)
    ax1.set_ylabel("PM2.5 (µg/m³)")
    ax1.set_title(f"{CITY_LABELS['hanoi']} Monthly PM2.5 Seasonality")
    ax1.legend(frameon=False, fontsize=8.5)

    # Right: Seasonal PSI per feature (Wet vs Winter)
    psi_items = sorted(
        drift["seasonal_psi_wet_vs_dry"].items(), key=lambda kv: kv[1]["psi"]
    )
    f_names = [k for k, _ in psi_items]
    f_vals = [v["psi"] for _, v in psi_items]
    bar_cols = ["#dc2626" if v >= 0.25 else "#f59e0b" if v >= 0.10 else "#10b981" for v in f_vals]
    ax2.barh(f_names, f_vals, color=bar_cols)
    ax2.axvline(0.10, color="#f59e0b", ls="--", lw=1.0, label="Moderate (0.10)")
    ax2.axvline(0.25, color="#dc2626", ls="--", lw=1.0, label="Major drift (0.25)")
    ax2.set_xlabel("PSI (Wet May–Sep vs Winter Nov–Mar)")
    ax2.set_title("Seasonal Feature & Target Drift (PSI)")
    ax2.legend(frameon=False, fontsize=8.5)

    p = out / "seasonal_drift.png"
    fig.tight_layout()
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def generate_all_plots(
    data_dir: Path = DEFAULT_DATA_DIR,
    reports_dir: Path = DEFAULT_REPORTS_DIR,
) -> list[Path]:
    reports_dir = Path(reports_dir)
    fig_dir = reports_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    metrics = json.loads((reports_dir / "metrics.json").read_text("utf-8"))
    drift = json.loads((reports_dir / "drift.json").read_text("utf-8"))

    paths = [
        _plot_horizon_comparison(metrics, fig_dir),
        _plot_feature_importance(metrics, fig_dir),
        _plot_seasonal_drift(drift, metrics, fig_dir),
    ]
    ep = _plot_hanoi_episode(Path(data_dir), fig_dir)
    if ep:
        paths.append(ep)
    return paths
