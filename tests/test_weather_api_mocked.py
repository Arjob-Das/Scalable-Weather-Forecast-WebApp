"""Deterministic weather API client contract tests with mocked external HTTP calls."""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock, patch

import requests

OPEN_METEO_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
DAILY_FIELDS = [
    "temperature_2m_max",
    "temperature_2m_min",
    "relative_humidity_2m_mean",
    "precipitation_sum",
    "wind_speed_10m_max",
]


def fetch_daily_weather(lat: float, lon: float, timeout: float = 5.0) -> dict[str, Any]:
    """Minimal contract client mirroring ml-service Open-Meteo daily forecast requests."""
    params: dict[str, str | int | float] = {
        "latitude": lat,
        "longitude": lon,
        "daily": ",".join(DAILY_FIELDS),
        "forecast_days": 7,
        "timezone": "UTC",
    }
    resp = requests.get(
        OPEN_METEO_FORECAST_URL,
        params=params,
        timeout=timeout,
    )
    resp.raise_for_status()
    payload: dict[str, Any] = resp.json()
    if "daily" not in payload or "time" not in payload["daily"]:
        raise ValueError("Missing 'daily.time' in Open-Meteo response")
    return payload["daily"]


def test_open_meteo_forecast_mocked_success() -> None:
    sample_payload = {
        "latitude": 35.68,
        "longitude": 139.69,
        "daily": {
            "time": [f"2026-01-0{i}" for i in range(1, 8)],
            "temperature_2m_max": [11.2, 12.0, 10.5, 9.8, 11.1, 13.4, 12.7],
            "temperature_2m_min": [3.1, 4.0, 2.8, 2.2, 3.5, 4.9, 4.1],
            "relative_humidity_2m_mean": [55, 58, 62, 60, 54, 50, 53],
            "precipitation_sum": [0.0, 0.2, 4.5, 1.0, 0.0, 0.0, 0.0],
            "wind_speed_10m_max": [14.2, 16.0, 22.4, 18.1, 12.3, 10.9, 13.5],
        },
    }
    mock_resp = MagicMock()
    mock_resp.raise_for_status.return_value = None
    mock_resp.json.return_value = sample_payload

    with patch("requests.get", return_value=mock_resp) as get_mock:
        daily = fetch_daily_weather(35.68, 139.69)

    assert len(daily["time"]) == 7
    assert daily["temperature_2m_max"][0] == 11.2
    get_mock.assert_called_once()
    assert get_mock.call_args.args[0] == OPEN_METEO_FORECAST_URL


def test_open_meteo_rate_limit_raises_http_error() -> None:
    mock_resp = MagicMock()
    mock_resp.status_code = 429
    mock_resp.headers = {"Retry-After": "30"}
    mock_resp.raise_for_status.side_effect = requests.HTTPError("429 Too Many Requests", response=mock_resp)

    with patch("requests.get", return_value=mock_resp):
        try:
            fetch_daily_weather(51.50, -0.12)
            raise AssertionError("Expected requests.HTTPError on HTTP 429")
        except requests.HTTPError as exc:
            assert exc.response is not None
            assert exc.response.status_code == 429
            assert exc.response.headers["Retry-After"] == "30"
