"""Lightweight Open-Meteo HTTP helpers shared by ml-service and unit tests.

Kept free of heavy ML/plotting imports (torch, pandas, matplotlib, seaborn) so
CI can exercise the real rate-limiting, Retry-After parsing, and Open-Meteo
field contracts deterministically without installing PyTorch.
"""

from __future__ import annotations

import datetime
from email.utils import parsedate_to_datetime
import time
from typing import Any

import requests

OPEN_METEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
OPEN_METEO_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
OPEN_METEO_DAILY_FIELDS = (
    "temperature_2m_mean",
    "temperature_2m_max",
    "temperature_2m_min",
    "relative_humidity_2m_mean",
    "precipitation_sum",
    "wind_speed_10m_max",
    "shortwave_radiation_sum",
    "dew_point_2m_mean",
    "snowfall_sum",
    "wind_gusts_10m_max",
    "soil_temperature_0_to_7cm_mean",
    "soil_moisture_0_to_7cm_mean",
)
OPEN_METEO_DAILY_PARAM = ",".join(OPEN_METEO_DAILY_FIELDS)


def _utcnow() -> datetime.datetime:
    return datetime.datetime.now(datetime.timezone.utc)


def _parse_retry_after(header_value: str | None, max_wait: float = 60.0) -> float | None:
    if not header_value:
        return None
    try:
        return max(1.0, min(float(header_value), max_wait))
    except ValueError:
        try:
            dt = parsedate_to_datetime(header_value)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=datetime.timezone.utc)
            delta = (dt - _utcnow()).total_seconds()
            return max(1.0, min(delta, max_wait))
        except Exception:
            return None


def get_with_rate_limit(url: str, params: dict[str, Any], timeout: float = 15) -> requests.Response:
    max_retries = 3
    base_backoff = 2.0
    max_wait = 60.0
    for attempt in range(max_retries):
        response = requests.get(url, params=params, timeout=timeout)
        if response.status_code == 429:
            retry_after = _parse_retry_after(response.headers.get("Retry-After"), max_wait=max_wait)
            sleep_time = retry_after if retry_after is not None else min(max_wait, base_backoff * (2**attempt))
            print(
                f"[RATE_LIMIT] 429 Error from API. Retrying in {sleep_time:.1f}s "
                f"(attempt {attempt + 1}/{max_retries})..."
            )
            time.sleep(sleep_time)
            continue
        return response
    raise requests.HTTPError("Failed after maximum retries due to rate limits (429)")
