"""
weather_api.py — Weather data fetching and caching for ml-service
==================================================================

Handles Open-Meteo API calls for historical and forecast data,
with rate-limit handling, retries, and local file caching.
"""

import os
import json
import datetime
import tempfile
import threading
import time
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
import pandas as pd
import numpy as np

from config import (
    get_data_path,
    get_legacy_weather_cache_paths,
    get_weather_cache_path,
    haversine_km,
    is_file_fresh,
    resolve_pretrained_file,
    utc_now,
)
from data_utils import fill_missing_columns
from weather_http import (
    OPEN_METEO_ARCHIVE_URL,
    OPEN_METEO_DAILY_FIELDS,
    OPEN_METEO_DAILY_PARAM,
    OPEN_METEO_FORECAST_URL,
    _parse_retry_after,
)

__all__ = [
    "OPEN_METEO_ARCHIVE_URL",
    "OPEN_METEO_DAILY_FIELDS",
    "OPEN_METEO_DAILY_PARAM",
    "OPEN_METEO_FORECAST_URL",
    "get_training_coords",
    "get_cached_weather_data",
    "get_with_rate_limit",
    "scrape_last_30_days_daily_data",
    "fetch_daily_forecast",
]

# ------------------------------------------------------------------ #
# Per-thread reusable HTTP session with retry support
# ------------------------------------------------------------------ #

_thread_local = threading.local()


def _get_session() -> requests.Session:
    """Return a thread-local requests.Session configured with retry adapters."""
    sess = getattr(_thread_local, "session", None)
    if sess is None:
        sess = requests.Session()
        retry_adapter = HTTPAdapter(
            max_retries=Retry(
                total=3,
                backoff_factor=1,
                status_forcelist=[500, 502, 503, 504],
                allowed_methods=["GET"],
            )
        )
        sess.mount("http://", retry_adapter)
        sess.mount("https://", retry_adapter)
        _thread_local.session = sess
    return sess


def get_training_coords() -> list:
    cities_path = resolve_pretrained_file("training_cities.json")
    if os.path.exists(cities_path):
        try:
            with open(cities_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return []


def get_cached_weather_data(lat: float, lon: float, num_days: int = 40) -> pd.DataFrame:
    """
    Search for a cached CSV file in weather_cache/ that matches the closest city
    in the training set index, and extract a window of `num_days`
    matching the current season.
    """
    training_coords = get_training_coords()
    if not training_coords:
        return pd.DataFrame()
    try:
        # Find the training city with the minimum great-circle distance
        min_dist_km = float("inf")
        closest_city = None

        for c in training_coords:
            if "lat" in c and "lon" in c:
                dist_km = haversine_km(lat, lon, float(c["lat"]), float(c["lon"]))
                if dist_km < min_dist_km:
                    min_dist_km = dist_km
                    closest_city = c

        if closest_city and min_dist_km <= 200.0:  # Match if within ~200 km
            city_name = closest_city.get("name")
            if city_name:
                candidates = [
                    get_weather_cache_path(
                        city_name,
                        float(closest_city["lat"]),
                        float(closest_city["lon"]),
                    ),
                    *get_legacy_weather_cache_paths(city_name),
                ]
                cache_file = next((p for p in candidates if os.path.exists(p)), None)
                if cache_file:
                    print(f"[fallback cache MATCH] Closest cached city: {city_name} at distance {min_dist_km:.1f} km")
                    df = pd.read_csv(cache_file)
                    if df.empty or "date" not in df.columns:
                        return pd.DataFrame()
                    df["date"] = pd.to_datetime(df["date"], errors="coerce")
                    df = df.dropna(subset=["date"])

                    # Fill missing columns using shared utility
                    df = fill_missing_columns(df).ffill().bfill().dropna().reset_index(drop=True)
                    if df.empty:
                        return pd.DataFrame()

                    # Align with current season
                    today = utc_now().date()
                    df["month"] = df["date"].dt.month
                    df["day"] = df["date"].dt.day

                    matches = df[(df["month"] == today.month) & (df["day"] == today.day)]
                    if not matches.empty:
                        idx = matches.index[-1]
                    else:
                        idx = len(df) - 1

                    start_idx = max(0, idx - num_days + 1)
                    sub_df = df.iloc[start_idx: idx + 1].copy()
                    sub_df = sub_df.drop(columns=["month", "day"])

                    # Overwrite the dates to match the current date ending yesterday
                    target_dates = [pd.Timestamp(today - datetime.timedelta(days=i)) for i in range(1, len(sub_df) + 1)]
                    sub_df["date"] = list(reversed(target_dates))

                    print(f"[fallback cache season aligned] Extracted {len(sub_df)} days ending on {sub_df['date'].max().strftime('%Y-%m-%d')}")
                    return sub_df
    except (OSError, pd.errors.EmptyDataError, ValueError, KeyError) as e:
        print(f"Error matching city cache for ({lat}, {lon}): {e}")
    except Exception as e:
        print(f"Error matching city cache for ({lat}, {lon}): {e}")
    return pd.DataFrame()


def get_with_rate_limit(url: str, params: dict, timeout: float = 15) -> requests.Response:
    """GET with bounded exponential backoff on 429 rate-limit responses, honoring Retry-After."""
    max_retries = 5
    max_backoff_seconds = 120.0
    sess = _get_session()
    for attempt in range(max_retries):
        response = sess.get(url, params=params, timeout=(5, timeout))
        if response.status_code == 429:
            if attempt < max_retries - 1:
                retry_after = _parse_retry_after(
                    response.headers.get("Retry-After"),
                    max_wait=max_backoff_seconds,
                )
                if retry_after is not None:
                    sleep_time = retry_after
                else:
                    sleep_time = min(2.0 * (2 ** attempt), max_backoff_seconds)
                print(
                    f"[RATE_LIMIT] 429 Error from API (attempt {attempt + 1}/{max_retries}). "
                    f"Retrying in {sleep_time:.1f} seconds..."
                )
                time.sleep(sleep_time)
                continue
            break
        return response
    raise requests.HTTPError("Failed after maximum retries due to rate limits (429)")


def _write_hist_atomic(df: pd.DataFrame, hist_path: str) -> None:
    """Persist daily history atomically, rejecting empty or insufficient (<37 row) frames."""
    if df is None or df.empty or len(df) < 37:
        print(f"[cache SKIP] Refusing to cache insufficient history ({0 if df is None else len(df)} rows) at {hist_path}")
        return
    target_dir = os.path.dirname(os.path.abspath(hist_path))
    os.makedirs(target_dir, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=target_dir, suffix=".hist.tmp", prefix="hist_")
    os.close(fd)
    try:
        df.to_csv(tmp_path, index=False)
        os.replace(tmp_path, hist_path)
    except Exception:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise


def scrape_last_30_days_daily_data(lat: float, lon: float) -> pd.DataFrame:
    """
    Fetches daily weather data from the last 90 days using the Open-Meteo Archive API.
    Uses Forecast API past_days parameter as a robust fallback.
    If both fail, falls back to reading from local cached csv.
    """
    hist_path = get_data_path(lat, lon) + ".hist"
    if is_file_fresh(hist_path):
        try:
            print(f"[cache HIT] Fresh daily history exists at {hist_path}, loading directly.")
            df_hist = pd.read_csv(hist_path)
            if df_hist.empty or "date" not in df_hist.columns:
                raise ValueError("Cached history CSV is empty or missing 'date' column")
            df_hist["date"] = pd.to_datetime(df_hist["date"], errors="coerce")
            df_hist = df_hist.dropna(subset=["date"])
            df_hist = fill_missing_columns(df_hist).ffill().bfill().dropna().reset_index(drop=True)
            if len(df_hist) >= 37:
                return df_hist
            print(f"[cache WARN] Cached history at {hist_path} has only {len(df_hist)} valid rows; re-fetching.")
        except (OSError, pd.errors.EmptyDataError, ValueError, KeyError) as e:
            print(f"[cache WARN] Failed to read cached history {hist_path}: {e}; re-fetching.")

    today = utc_now().date()
    # Fetch past 95 days to ensure we have at least 90 clean daily records
    start_date = (today - datetime.timedelta(days=95)).strftime("%Y-%m-%d")
    end_date = (today - datetime.timedelta(days=1)).strftime("%Y-%m-%d")

    url = OPEN_METEO_ARCHIVE_URL
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start_date,
        "end_date": end_date,
        "daily": OPEN_METEO_DAILY_PARAM,
        "timezone": "auto",
    }

    print(f"Fetching last 90 days of daily history for lat={lat}, lon={lon}...")

    try:
        response = get_with_rate_limit(url, params, timeout=15)
        if response.status_code != 200:
            raise requests.RequestException(f"Archive API failed with status {response.status_code}")
    except Exception as e:
        print(f"Warning: Archive API failed: {e}. Falling back to Forecast API (past_days)...")
        url = OPEN_METEO_FORECAST_URL
        params = {
            "latitude": lat,
            "longitude": lon,
            "daily": OPEN_METEO_DAILY_PARAM,
            "past_days": 90,
            "forecast_days": 0,
            "timezone": "auto",
        }
        try:
            response = get_with_rate_limit(url, params, timeout=15)
            response.raise_for_status()
        except Exception as e2:
            print(f"Warning: Forecast API failed: {e2}. Falling back to local cache...")
            df_cache = get_cached_weather_data(lat, lon, 90)
            if not df_cache.empty:
                print(f"[fallback cache success] Retrieved data from cached CSV for ({lat}, {lon})")
                df_cache = df_cache.tail(90).reset_index(drop=True)
                _write_hist_atomic(df_cache, hist_path)
                return df_cache
            else:
                raise e2

    daily = response.json().get("daily", {})
    if not daily.get("time"):
        df_cache = get_cached_weather_data(lat, lon, 90)
        if not df_cache.empty and len(df_cache) >= 37:
            print(f"[fallback cache success] Empty API payload; retrieved {len(df_cache)} rows from cached CSV for ({lat}, {lon})")
            df_cache = df_cache.tail(90).reset_index(drop=True)
            _write_hist_atomic(df_cache, hist_path)
            return df_cache
        raise ValueError(f"Empty daily weather payload from Open-Meteo for ({lat}, {lon})")

    df = pd.DataFrame({
        "date": pd.to_datetime(daily.get("time"), errors="coerce"),
        "temp_mean": daily.get("temperature_2m_mean"),
        "temp_max": daily.get("temperature_2m_max"),
        "temp_min": daily.get("temperature_2m_min"),
        "humidity_mean": daily.get("relative_humidity_2m_mean"),
        "precipitation": daily.get("precipitation_sum"),
        "wind_speed": daily.get("wind_speed_10m_max"),
        "shortwave_radiation": daily.get("shortwave_radiation_sum"),
        "dew_point": daily.get("dew_point_2m_mean"),
        "snowfall": daily.get("snowfall_sum"),
        "wind_gusts": daily.get("wind_gusts_10m_max"),
        "soil_temp": daily.get("soil_temperature_0_to_7cm_mean"),
        "soil_moisture": daily.get("soil_moisture_0_to_7cm_mean"),
    })

    df = df.dropna(subset=["date"])
    df = df[df["date"] < pd.Timestamp(utc_now().date())]
    df = fill_missing_columns(df).ffill().bfill().dropna()
    df = df.tail(90).reset_index(drop=True)  # Take exact last 90 days

    if len(df) < 37:
        print(
            f"Warning: Parsed history has only {len(df)} valid rows (< 37) for ({lat}, {lon}). "
            f"Falling back to local cache..."
        )
        df_cache = get_cached_weather_data(lat, lon, 90)
        if not df_cache.empty and len(df_cache) >= 37:
            df = df_cache.tail(90).reset_index(drop=True)
            print(f"[fallback cache success] Retrieved {len(df)} rows from cached CSV for ({lat}, {lon})")

    # Save the daily history for plotting
    _write_hist_atomic(df, hist_path)
    return df


def fetch_daily_forecast(lat: float, lon: float, df_hist: pd.DataFrame = None) -> pd.DataFrame:
    """
    Fetches the 7-day daily forecast from Open-Meteo.
    If it fails, generates a fallback physical forecast from df_hist.
    """
    url = OPEN_METEO_FORECAST_URL
    params = {
        "latitude": lat,
        "longitude": lon,
        "daily": OPEN_METEO_DAILY_PARAM,
        "timezone": "auto",
    }
    try:
        response = get_with_rate_limit(url, params, timeout=15)
        response.raise_for_status()
        daily = response.json().get("daily", {})
        if not daily.get("time"):
            raise ValueError(f"Empty daily forecast payload from Open-Meteo for ({lat}, {lon})")
        return pd.DataFrame({
            "date": pd.to_datetime(daily.get("time")),
            "temp_mean": daily.get("temperature_2m_mean"),
            "temp_max": daily.get("temperature_2m_max"),
            "temp_min": daily.get("temperature_2m_min"),
            "humidity_mean": daily.get("relative_humidity_2m_mean"),
            "precipitation": daily.get("precipitation_sum"),
            "wind_speed": daily.get("wind_speed_10m_max"),
            "shortwave_radiation": daily.get("shortwave_radiation_sum"),
            "dew_point": daily.get("dew_point_2m_mean"),
            "snowfall": daily.get("snowfall_sum"),
            "wind_gusts": daily.get("wind_gusts_10m_max"),
            "soil_temp": daily.get("soil_temperature_0_to_7cm_mean"),
            "soil_moisture": daily.get("soil_moisture_0_to_7cm_mean"),
        })
    except Exception as e:
        print(f"Warning: Forecast API failed for physical forecast: {e}. Generating fallback forecast...")
        if df_hist is not None and not df_hist.empty:
            last_date = df_hist["date"].max()
            fallback_dates = [last_date + datetime.timedelta(days=i) for i in range(1, 8)]
            avg_temp = df_hist["temp_mean"].tail(7).mean()
            avg_temp_max = df_hist["temp_max"].tail(7).mean()
            avg_temp_min = df_hist["temp_min"].tail(7).mean()
            avg_hum = df_hist["humidity_mean"].tail(7).mean()
            avg_prec = df_hist["precipitation"].tail(7).mean()
            avg_wind = df_hist["wind_speed"].tail(7).mean()
            avg_rad = df_hist["shortwave_radiation"].tail(7).mean()
            avg_dew_point = df_hist["dew_point"].tail(7).mean() if "dew_point" in df_hist.columns else avg_temp - ((100 - avg_hum) / 5)
            avg_snowfall = df_hist["snowfall"].tail(7).mean() if "snowfall" in df_hist.columns else 0.0
            avg_wind_gusts = df_hist["wind_gusts"].tail(7).mean() if "wind_gusts" in df_hist.columns else avg_wind * 1.3
            avg_soil_temp = df_hist["soil_temp"].tail(7).mean() if "soil_temp" in df_hist.columns else avg_temp
            avg_soil_moisture = df_hist["soil_moisture"].tail(7).mean() if "soil_moisture" in df_hist.columns else 0.25
            return pd.DataFrame({
                "date": pd.to_datetime(fallback_dates),
                "temp_mean": [avg_temp + np.random.uniform(-1, 1) for _ in range(7)],
                "temp_max": [avg_temp_max + np.random.uniform(-1, 1) for _ in range(7)],
                "temp_min": [avg_temp_min + np.random.uniform(-1, 1) for _ in range(7)],
                "humidity_mean": [np.clip(avg_hum + np.random.uniform(-5, 5), 0, 100) for _ in range(7)],
                "precipitation": [np.clip(avg_prec + np.random.uniform(-1, 1), 0, None) for _ in range(7)],
                "wind_speed": [np.clip(avg_wind + np.random.uniform(-2, 2), 0, None) for _ in range(7)],
                "shortwave_radiation": [np.clip(avg_rad + np.random.uniform(-10, 10), 0, None) for _ in range(7)],
                "dew_point": [avg_dew_point + np.random.uniform(-1, 1) for _ in range(7)],
                "snowfall": [np.clip(avg_snowfall + np.random.uniform(-0.5, 0.5), 0, None) for _ in range(7)],
                "wind_gusts": [np.clip(avg_wind_gusts + np.random.uniform(-3, 3), 0, None) for _ in range(7)],
                "soil_temp": [avg_soil_temp + np.random.uniform(-1, 1) for _ in range(7)],
                "soil_moisture": [np.clip(avg_soil_moisture + np.random.uniform(-0.02, 0.02), 0, 1) for _ in range(7)],
            })
        else:
            raise e
