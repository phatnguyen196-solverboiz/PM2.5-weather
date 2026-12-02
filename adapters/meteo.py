"""Hourly meteorology matching Open-Meteo Archive & Forecast schemas identically.

Zero train-serve skew: both `archive-api.open-meteo.com` (backfill) and `api.open-meteo.com`
(live daily `crawlkit run`) return the exact same 8 variables.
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
    "temperature_2m,relative_humidity_2m,dew_point_2m,precipitation,"
    "surface_pressure,cloud_cover,wind_speed_10m,wind_direction_10m"
)

LIVE_URL = (
    "https://api.open-meteo.com/v1/forecast"
    "?latitude={lat}&longitude={lon}&hourly={vars}"
    "&past_days=7&forecast_days=2&timezone=Asia%2FBangkok&_city={city}"
)

ARCHIVE_URL = (
    "https://archive-api.open-meteo.com/v1/archive"
    "?latitude={lat}&longitude={lon}&hourly={vars}"
    "&start_date={start}&end_date={end}&timezone=Asia%2FBangkok&_city={city}"
)


class MeteoHour(BaseModel):
    city: str
    time: str
    temperature_2m: float | None = None
    relative_humidity_2m: float | None = None
    dew_point_2m: float | None = None
    precipitation: float | None = None
    surface_pressure: float | None = None
    cloud_cover: float | None = None
    wind_speed_10m: float | None = None
    wind_direction_10m: float | None = None


class Meteo(Adapter):
    name = "meteo"
    description = "Open-Meteo hourly meteorology (temp, humidity, wind, pressure, rain)."
    schema = MeteoHour
    min_delay = 0.5
    respect_robots = False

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

    def parse(self, raw: RawResponse) -> list[MeteoHour]:
        qs = parse_qs(urlparse(raw.url).query)
        city = qs.get("_city", ["unknown"])[0]
        h = raw.json()["hourly"]
        cols = [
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
        rows = zip(*(h[c] for c in cols), strict=False)
        return [
            MeteoHour(
                city=city,
                time=t,
                temperature_2m=temp,
                relative_humidity_2m=rh,
                dew_point_2m=dew,
                precipitation=precip,
                surface_pressure=pres,
                cloud_cover=cloud,
                wind_speed_10m=wspd,
                wind_direction_10m=wdir,
            )
            for t, temp, rh, dew, precip, pres, cloud, wspd, wdir in rows
            if temp is not None
        ]

    def key(self, record: MeteoHour) -> str:
        return f"{record.city}|{record.time}"


ADAPTER = Meteo
