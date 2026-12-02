"""Historical bulk backfill reusing the exact same crawlkit adapters & Pydantic schemas.

Bulk history (2023 -> today-5d, ~100k rows/table) lands in `data/backfill/*.parquet`
so daily `crawlkit run` stays lightweight (rolling 7d past + 2d forecast) while DuckDB
unifies both layers transparently.
"""
from __future__ import annotations

import logging
from datetime import date, timedelta
from pathlib import Path

import duckdb
import pandas as pd
from crawlkit import load_adapter
from crawlkit.core.fetcher import HttpFetcher

from .config import CITIES, DEFAULT_DATA_DIR

log = logging.getLogger("pm25.backfill")


def _date_chunks(start: date, end: date, chunk_days: int = 365) -> list[tuple[str, str]]:
    chunks: list[tuple[str, str]] = []
    cur = start
    while cur <= end:
        nxt = min(cur + timedelta(days=chunk_days - 1), end)
        chunks.append((cur.isoformat(), nxt.isoformat()))
        cur = nxt + timedelta(days=1)
    return chunks


def backfill_adapter(
    adapter_name: str,
    start_date: str = "2023-01-01",
    end_date: str | None = None,
    data_dir: Path = DEFAULT_DATA_DIR,
    cities: tuple[str, ...] = CITIES,
) -> Path:
    """Fetch historical chunks via `adapter.historical_url()` and save deduplicated Parquet."""
    adapter = load_adapter(adapter_name)
    start = date.fromisoformat(start_date)
    # ERA5 archive lags ~5 days; daily `crawlkit run` (past_days=7) covers the tail seamlessly.
    end = date.fromisoformat(end_date) if end_date else (date.today() - timedelta(days=5))
    chunks = _date_chunks(start, end, chunk_days=365)

    fetcher = HttpFetcher(min_delay=0.3, respect_robots=False, retries=4, timeout=45.0)
    rows: list[dict] = []
    try:
        for city in cities:
            for c_start, c_end in chunks:
                url = adapter.historical_url(city, c_start, c_end)
                raw = fetcher.fetch(url)
                parsed = adapter.parse(raw)
                rows.extend(r.model_dump() for r in parsed)
                log.info(
                    "%s [%s] %s..%s -> %d rows", adapter_name, city, c_start, c_end, len(parsed)
                )
    finally:
        fetcher.close()

    df = pd.DataFrame(rows).drop_duplicates(subset=["city", "time"], keep="last")
    df = df.sort_values(["city", "time"]).reset_index(drop=True)
    out = Path(data_dir) / "backfill" / f"{adapter_name}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.register("_df", df)
    con.execute(f"COPY _df TO '{out.as_posix()}' (FORMAT parquet)")
    return out


def backfill_all(
    start_date: str = "2023-01-01",
    end_date: str | None = None,
    data_dir: Path = DEFAULT_DATA_DIR,
) -> dict[str, Path]:
    return {
        name: backfill_adapter(name, start_date=start_date, end_date=end_date, data_dir=data_dir)
        for name in ("air_quality", "meteo")
    }
