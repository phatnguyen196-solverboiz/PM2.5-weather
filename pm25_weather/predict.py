"""Live multi-horizon PM2.5 inference & optional Telegram alerting."""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from crawlkit.core.notify import notify

from .config import (
    CITY_LABELS,
    DEFAULT_DATA_DIR,
    DEFAULT_MODELS_DIR,
    DEFAULT_REPORTS_DIR,
    EPA_UNHEALTHY_THRESHOLD,
    EPA_USG_THRESHOLD,
    HORIZONS,
)
from .features import build_features, load_unified_hourly


def _epa_level(pm25: float) -> str:
    if pm25 >= 150.5:
        return "Very Unhealthy"
    if pm25 >= EPA_UNHEALTHY_THRESHOLD:
        return "Unhealthy"
    if pm25 >= EPA_USG_THRESHOLD:
        return "USG"
    if pm25 >= 12.1:
        return "Moderate"
    return "Good"


def predict_latest(
    data_dir: Path = DEFAULT_DATA_DIR,
    models_dir: Path = DEFAULT_MODELS_DIR,
    reports_dir: Path = DEFAULT_REPORTS_DIR,
    horizons: tuple[int, ...] = HORIZONS,
    alert: bool = False,
) -> list[dict[str, Any]]:
    """Produce +6h / +12h / +24h PM2.5 forecasts from the latest observed local hour."""
    raw_df = load_unified_hourly(data_dir)
    # Current wall-clock hour in Asia/Bangkok (UTC+7); clamp to available data
    now_vn = (datetime.now(timezone(timedelta(hours=7)))).replace(
        tzinfo=None, minute=0, second=0, microsecond=0
    )

    forecasts: list[dict[str, Any]] = []
    for h in horizons:
        bundle_path = Path(models_dir) / f"lgbm_h{h}.joblib"
        if not bundle_path.exists():
            raise FileNotFoundError(f"Model not found: {bundle_path}. Run `pm25 train` first.")
        bundle = joblib.load(bundle_path)
        feat_df, _ = build_features(raw_df, horizon=h, include_target=False)

        # Lookup Open-Meteo's own future PM2.5 forecast at target_ts for side-by-side comparison
        om_lookup = raw_df.set_index(["city", "ts"])["pm2_5"].to_dict()

        for city, g in feat_df.groupby("city", sort=True):
            eligible = g[g["ts"] <= now_vn]
            row = eligible.iloc[-1] if len(eligible) else g.iloc[-1]
            x = pd.DataFrame([row[bundle["feature_cols"]].to_dict()])
            pred = float(np.clip(bundle["point"].predict(x)[0], 0.0, None))
            p10 = float(np.clip(bundle["p10"].predict(x)[0], 0.0, None))
            p90 = float(max(np.clip(bundle["p90"].predict(x)[0], 0.0, None), p10))
            om_fc = om_lookup.get((city, row["target_ts"]))
            forecasts.append({
                "city": city,
                "city_label": CITY_LABELS.get(city, city),
                "origin_ts": str(row["ts"]),
                "horizon_h": h,
                "target_ts": str(row["target_ts"]),
                "current_pm2_5": round(float(row["pm2_5_now"]), 1),
                "pred_pm2_5": round(pred, 1),
                "p10": round(p10, 1),
                "p90": round(p90, 1),
                "openmeteo_pm2_5": round(float(om_fc), 1) if pd.notna(om_fc) else None,
                "epa_level": _epa_level(pred),
            })

    forecasts.sort(key=lambda r: (r["city"], r["horizon_h"]))
    out = Path(reports_dir) / "latest_forecast.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(forecasts, indent=2, ensure_ascii=False), "utf-8")

    if alert:
        high = [f for f in forecasts if f["pred_pm2_5"] >= EPA_UNHEALTHY_THRESHOLD]
        if high:
            lines = ["⚠️ PM2.5 Unhealthy Forecast Alert (≥55.5 µg/m³):"]
            for f in high:
                lines.append(
                    f"- {f['city_label']} (+{f['horizon_h']}h, {f['target_ts']}): "
                    f"{f['pred_pm2_5']} µg/m³ (P10–P90: {f['p10']}–{f['p90']})"
                )
            notify("\n".join(lines))

    return forecasts
