"""Deterministic tests exercising the real ml-service/weather_http.py production module."""

from __future__ import annotations

import datetime
from email.utils import format_datetime
import importlib.util
from pathlib import Path
import sys
from types import ModuleType
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
import requests

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_weather_http() -> ModuleType:
    module_name = "ml_service_weather_http"
    spec = importlib.util.spec_from_file_location(module_name, REPO_ROOT / "ml-service" / "weather_http.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


weather_http: Any = _load_weather_http()


def test_open_meteo_daily_fields_contract() -> None:
    assert weather_http.OPEN_METEO_ARCHIVE_URL == "https://archive-api.open-meteo.com/v1/archive"
    assert weather_http.OPEN_METEO_FORECAST_URL == "https://api.open-meteo.com/v1/forecast"
    assert len(weather_http.OPEN_METEO_DAILY_FIELDS) == 12
    assert weather_http.OPEN_METEO_DAILY_PARAM == ",".join(weather_http.OPEN_METEO_DAILY_FIELDS)
    assert "temperature_2m_mean" in weather_http.OPEN_METEO_DAILY_FIELDS
    assert "soil_moisture_0_to_7cm_mean" in weather_http.OPEN_METEO_DAILY_FIELDS


def test_parse_retry_after_handles_numeric_clamping_http_date_and_invalid() -> None:
    assert weather_http._parse_retry_after(None) is None
    assert weather_http._parse_retry_after("") is None
    assert weather_http._parse_retry_after("0") == 1.0
    assert weather_http._parse_retry_after("12.5") == 12.5
    assert weather_http._parse_retry_after("999", max_wait=60.0) == 60.0
    assert weather_http._parse_retry_after("not-a-date") is None

    fixed_now = datetime.datetime(2026, 12, 31, 10, 0, 0, tzinfo=datetime.timezone.utc)
    future_header = format_datetime(fixed_now + datetime.timedelta(seconds=25), usegmt=True)
    with patch.object(weather_http, "_utcnow", return_value=fixed_now):
        assert weather_http._parse_retry_after(future_header, max_wait=60.0) == 25.0


def test_get_with_rate_limit_returns_200_without_sleeping() -> None:
    mock_resp = MagicMock(status_code=200)
    params = {
        "latitude": 35.68,
        "longitude": 139.69,
        "daily": weather_http.OPEN_METEO_DAILY_PARAM,
        "timezone": "auto",
    }

    with (
        patch.object(weather_http.requests, "get", return_value=mock_resp) as get_mock,
        patch.object(weather_http.time, "sleep") as sleep_mock,
    ):
        resp = weather_http.get_with_rate_limit(weather_http.OPEN_METEO_FORECAST_URL, params, timeout=15)

    assert resp is mock_resp
    get_mock.assert_called_once_with(weather_http.OPEN_METEO_FORECAST_URL, params=params, timeout=15)
    sleep_mock.assert_not_called()


def test_get_with_rate_limit_retries_429_with_retry_after_then_backoff() -> None:
    resp_429_header = MagicMock(status_code=429, headers={"Retry-After": "7"})
    resp_429_backoff = MagicMock(status_code=429, headers={})
    resp_200 = MagicMock(status_code=200, headers={})

    with (
        patch.object(weather_http.requests, "get", side_effect=[resp_429_header, resp_429_backoff, resp_200]),
        patch.object(weather_http.time, "sleep") as sleep_mock,
    ):
        resp = weather_http.get_with_rate_limit(weather_http.OPEN_METEO_ARCHIVE_URL, {"latitude": 0.0})

    assert resp is resp_200
    assert [call.args[0] for call in sleep_mock.call_args_list] == [7.0, 4.0]


def test_get_with_rate_limit_raises_after_max_retries() -> None:
    resp_429 = MagicMock(status_code=429, headers={})

    with (
        patch.object(weather_http.requests, "get", return_value=resp_429) as get_mock,
        patch.object(weather_http.time, "sleep") as sleep_mock,
    ):
        with pytest.raises(requests.HTTPError, match="maximum retries"):
            weather_http.get_with_rate_limit(weather_http.OPEN_METEO_FORECAST_URL, {"latitude": 51.5})

    assert get_mock.call_count == 3
    assert [call.args[0] for call in sleep_mock.call_args_list] == [2.0, 4.0, 8.0]
