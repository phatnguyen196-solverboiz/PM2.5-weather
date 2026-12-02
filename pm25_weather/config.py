"""Project constants: cities, forecast horizons, EPA PM2.5 alert thresholds, paths."""
from __future__ import annotations

from pathlib import Path

CITIES: tuple[str, ...] = ("hanoi", "hcmc", "danang")
CITY_LABELS: dict[str, str] = {
    "hanoi": "Hà Nội",
    "hcmc": "TP.HCM",
    "danang": "Đà Nẵng",
}

HORIZONS: tuple[int, ...] = (6, 12, 24)

# US EPA PM2.5 24h breakpoints (µg/m³) used for operational spike alerting
EPA_USG_THRESHOLD: float = 35.5        # Unhealthy for Sensitive Groups (AQI >= 101)
EPA_UNHEALTHY_THRESHOLD: float = 55.5  # Unhealthy (AQI >= 151)

DEFAULT_DATA_DIR = Path("data")
DEFAULT_MODELS_DIR = Path("models")
DEFAULT_REPORTS_DIR = Path("reports")
