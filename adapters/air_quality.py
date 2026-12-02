"""Hourly air quality for Vietnam's 3 major cities (Open-Meteo Air Quality API, no key).

Used both by `crawlkit run` (rolling past_days=7 + forecast_days=2) and `pm25 backfill`
via `historical_url()` so historical and live ingestion share the exact same schema and parser.
"""
from __future__ import annotations

from urllib.parse import parse_qs, urlparse

from crawlkit import Adapter, RawResponse
from pydantic import BaseModel

CITIES: dict[str, tuple[float, float]] = {
    "hanoi": (21.03, 105.85),
    "hcmc": (10.82, 106.63),
    "danang": (16.05, 108.20),
}

HOURLY_VARS = (
    "pm2_5,pm10,carbon_monoxide,nitrogen_dioxide,sulphur_dioxide,ozone,us_aqi"
)

LIVE_URL = (
    "https://air-quality-api.open-meteo.com/v1/air-quality"
    "?latitude={lat}&longitude={lon}&hourly={vars}"
    "&past_days=7&forecast_days=2&timezone=Asia%2FBangkok&_city={city}"
)

ARCHIVE_URL = (
    "https://air-quality-api.open-meteo.com/v1/air-quality"
    "?latitude={lat}&longitude={lon}&hourly={vars}"
    "&start_date={start}&end_date={end}&timezone=Asia%2FBangkok&_city={city}"
)


class AirQualityHour(BaseModel):
    city: str
    time: str
    pm2_5: float | None = None
    pm10: float | None = None
    carbon_monoxide: float | None = None
    nitrogen_dioxide: float | None = None
    sulphur_dioxide: float | None = None
    ozone: float | None = None
    us_aqi: float | None = None


class AirQuality(Adapter):
    name = "air_quality"
    description = "Open-Meteo hourly PM2.5, PM10, gases & US AQI (Hanoi, HCMC, Da Nang)."
    schema = AirQualityHour
    min_delay = 0.5
    respect_robots = False  # public JSON API designed for programmatic access

    def seeds(self) -> list[str]:
        return [
            LIVE_URL.format(lat=lat, lon=lon, vars=HOURLY_VARS, city=city)
            for city, (lat, lon) in CITIES.items()
        ]

    @staticmethod
    def historical_url(city: str, start_date: str, end_date: str) -> str:
        lat, lon = CITIES[city]
        return ARCHIVE_URL.format(
            lat=lat, lon=lon, vars=HOURLY_VARS, start=start_date, end=end_date, city=city
        )

    def parse(self, raw: RawResponse) -> list[AirQualityHour]:
        qs = parse_qs(urlparse(raw.url).query)
        city = qs.get("_city", ["unknown"])[0]
        h = raw.json()["hourly"]
        cols = [
            "time",
            "pm2_5",
            "pm10",
            "carbon_monoxide",
            "nitrogen_dioxide",
            "sulphur_dioxide",
            "ozone",
            "us_aqi",
        ]
        rows = zip(*(h[c] for c in cols), strict=False)
        return [
            AirQualityHour(
                city=city,
                time=t,
                pm2_5=pm25,
                pm10=pm10,
                carbon_monoxide=co,
                nitrogen_dioxide=no2,
                sulphur_dioxide=so2,
                ozone=o3,
                us_aqi=aqi,
            )
            for t, pm25, pm10, co, no2, so2, o3, aqi in rows
            if pm25 is not None
        ]

    def key(self, record: AirQualityHour) -> str:
        return f"{record.city}|{record.time}"


ADAPTER = AirQuality
