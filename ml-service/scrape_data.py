import argparse
import os
import sys
import tempfile
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from threading import Lock

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from config import (
    BASE_DIR,
    CACHE_DIR,
    coord_key,
    get_legacy_weather_cache_paths,
    get_weather_cache_path,
    sanitize_city_name,
    utc_now,
)
from data_utils import fill_missing_columns
from weather_http import OPEN_METEO_ARCHIVE_URL, OPEN_METEO_DAILY_PARAM, _parse_retry_after

# Prevent UTF-8 printing crash on Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

os.makedirs(CACHE_DIR, exist_ok=True)

# Global lock + timestamp-reservation rate limiter
request_lock = Lock()
next_request_time = [0.0]

# Per-thread reusable HTTP session
_thread_local = threading.local()


def safe_str(s):
    return str(s).encode("ascii", "replace").decode("ascii")


def _get_session() -> requests.Session:
    """Return a thread-local requests.Session with retry support."""
    sess = getattr(_thread_local, "session", None)
    if sess is None:
        sess = requests.Session()
        retry_strategy = Retry(
            total=3,
            backoff_factor=1,
            status_forcelist=[500, 502, 503, 504],
            allowed_methods=["GET"],
        )
        adapter = HTTPAdapter(max_retries=retry_strategy)
        sess.mount("http://", adapter)
        sess.mount("https://", adapter)
        _thread_local.session = sess
    return sess


def _write_csv_atomic(df: pd.DataFrame, target_path: str) -> None:
    target_dir = os.path.dirname(os.path.abspath(target_path))
    os.makedirs(target_dir, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=target_dir, suffix=".csv.tmp", prefix="cache_")
    os.close(fd)
    try:
        df.to_csv(tmp_path, index=False)
        os.replace(tmp_path, target_path)
    except Exception:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise


def download_worldcities_dataset():
    csv_path = os.path.join(BASE_DIR, "worldcities.csv")

    if os.path.exists(csv_path):
        print("worldcities.csv already exists.")
        return csv_path

    print("Downloading world cities dataset...")

    zip_url = (
        "https://simplemaps.com/static/data/"
        "world-cities/basic/simplemaps_worldcities_basicv1.76.zip"
    )

    zip_path = os.path.join(BASE_DIR, "worldcities.zip")

    response = _get_session().get(zip_url, stream=True, timeout=(10, 60))
    response.raise_for_status()

    with open(zip_path, "wb") as f:
        for chunk in response.iter_content(chunk_size=8192):
            f.write(chunk)

    print("Extracting dataset...")

    base_real = os.path.realpath(BASE_DIR)
    with zipfile.ZipFile(zip_path, "r") as zip_ref:
        for member in zip_ref.namelist():
            if os.path.basename(member) != "worldcities.csv":
                continue
            target_path = os.path.realpath(os.path.join(BASE_DIR, "worldcities.csv"))
            if not target_path.startswith(base_real + os.sep):
                raise ValueError(f"Unsafe zip member path: {member}")
            with zip_ref.open(member) as src, open(target_path, "wb") as dst:
                dst.write(src.read())

    os.remove(zip_path)

    if not os.path.exists(csv_path):
        raise FileNotFoundError(
            "worldcities.csv not found after extraction."
        )

    print("worldcities.csv downloaded successfully.")
    return csv_path


def load_top_cities(limit=10000):
    csv_path = download_worldcities_dataset()

    print("Loading city dataset...")

    df = pd.read_csv(csv_path)

    required_cols = [
        "city",
        "lat",
        "lng",
        "population",
    ]

    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"Missing column: {col}")

    df = df[required_cols]
    df = df.dropna(subset=required_cols)
    df = df.sort_values(
        by="population",
        ascending=False,
    )

    cities = []
    seen_coords = set()

    for _, row in df.iterrows():
        lat_val = float(row["lat"])
        lon_val = float(row["lng"])
        ck = coord_key(lat_val, lon_val)
        if ck in seen_coords:
            continue
        seen_coords.add(ck)
        cities.append({
            "name": str(row["city"]),
            "lat": lat_val,
            "lon": lon_val,
        })
        if len(cities) >= limit:
            break

    print(f"Loaded top {len(cities)} cities.")
    return cities


def _find_existing_cache(city: dict, allow_legacy_fallback: bool = True) -> str | None:
    primary = get_weather_cache_path(city["name"], city["lat"], city["lon"])
    if os.path.exists(primary):
        return primary
    if allow_legacy_fallback:
        for legacy_path in get_legacy_weather_cache_paths(city["name"]):
            if os.path.exists(legacy_path):
                return legacy_path
    return None


def scrape_daily_data(city, allow_legacy_fallback: bool = True):
    cache_file = get_weather_cache_path(city["name"], city["lat"], city["lon"])

    # Use cache (preferring coordinate-keyed file, with optional legacy fallback)
    existing_cache = _find_existing_cache(city, allow_legacy_fallback=allow_legacy_fallback)
    if existing_cache is not None:
        try:
            df = pd.read_csv(existing_cache)
            if not df.empty and "date" in df.columns:
                print(f"[CACHE] {safe_str(city['name'])}")
                return df
        except (OSError, pd.errors.EmptyDataError, ValueError, KeyError):
            pass

    try:
        print(f"[DOWNLOAD] {safe_str(city['name'])}")

        url = OPEN_METEO_ARCHIVE_URL

        one_day_before_current_date = (
            utc_now().date() - timedelta(days=1)
        ).strftime("%Y-%m-%d")
        params = {
            "latitude": city["lat"],
            "longitude": city["lon"],
            "start_date": "2022-01-01",
            "end_date": one_day_before_current_date,
            "daily": OPEN_METEO_DAILY_PARAM,
            "timezone": "auto",
        }

        max_retries = 5
        max_backoff_seconds = 120
        min_delay = 3.0
        sess = _get_session()
        response = None
        for attempt in range(max_retries):
            # Hold request_lock ONLY to reserve the next dispatch timestamp
            with request_lock:
                now = time.monotonic()
                scheduled = max(now, next_request_time[0])
                next_request_time[0] = scheduled + min_delay
            wait_seconds = scheduled - now
            if wait_seconds > 0:
                time.sleep(wait_seconds)

            response = sess.get(
                url,
                params=params,
                timeout=(10, 60),
            )

            if response.status_code == 429:
                if attempt < max_retries - 1:
                    retry_after = _parse_retry_after(
                        response.headers.get("Retry-After"),
                        max_wait=max_backoff_seconds,
                    )
                    sleep_time = (
                        retry_after
                        if retry_after is not None
                        else min(10 * (2 ** attempt), max_backoff_seconds)
                    )
                    print(
                        f"[RATE_LIMIT] 429 for {safe_str(city['name'])} (attempt {attempt + 1}/{max_retries}). "
                        f"Waiting {sleep_time:.1f}s before retrying..."
                    )
                    time.sleep(sleep_time)
                    continue
                break
            else:
                break

        response.raise_for_status()

        data = response.json()
        daily_data = data.get("daily")

        if not daily_data:
            print(f"[EMPTY] {safe_str(city['name'])}")
            return pd.DataFrame()

        df = pd.DataFrame({
            "date": daily_data["time"],
            "temp_mean": daily_data["temperature_2m_mean"],
            "temp_max": daily_data["temperature_2m_max"],
            "temp_min": daily_data["temperature_2m_min"],
            "humidity_mean": daily_data["relative_humidity_2m_mean"],
            "precipitation": daily_data["precipitation_sum"],
            "wind_speed": daily_data["wind_speed_10m_max"],
            "shortwave_radiation": daily_data["shortwave_radiation_sum"],
            "dew_point": daily_data.get("dew_point_2m_mean"),
            "snowfall": daily_data.get("snowfall_sum"),
            "wind_gusts": daily_data.get("wind_gusts_10m_max"),
            "soil_temp": daily_data.get("soil_temperature_0_to_7cm_mean"),
            "soil_moisture": daily_data.get("soil_moisture_0_to_7cm_mean"),
        })

        df = (
            fill_missing_columns(df)
            .ffill()
            .bfill()
            .dropna()
        )

        _write_csv_atomic(df, cache_file)

        print(
            f"[SUCCESS] "
            f"{safe_str(city['name'])} "
            f"({len(df)} rows)"
        )

        return df

    except Exception as e:
        print(
            f"[FAILED] "
            f"{safe_str(city['name'])} : {e}"
        )
        return pd.DataFrame()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Standalone weather data scraper")
    parser.add_argument("--limit", type=int, default=50,
                        help="Number of top cities to scrape")
    parser.add_argument("--workers", type=int, default=5,
                        help="Number of parallel scraping threads")
    args = parser.parse_args()

    print(f"Standalone Scraper: loading top {args.limit} cities...")
    cities = load_top_cities(limit=args.limit)

    missing_cities = []
    seen_legacy_names = set()

    # Scan for missing cached files (deduplicating colliding city names for legacy fallback)
    for city in cities:
        name_key = sanitize_city_name(city["name"]).lower()
        allow_legacy = name_key not in seen_legacy_names
        seen_legacy_names.add(name_key)

        if _find_existing_cache(city, allow_legacy_fallback=allow_legacy) is not None:
            print(f"[CACHE] Already have cache for {city['name']}")
        else:
            missing_cities.append((city, allow_legacy))

    if missing_cities:
        print(
            f"\nScraping weather data for {len(missing_cities)} missing cities in parallel...")
        executor = ThreadPoolExecutor(max_workers=args.workers)
        try:
            futures = {
                executor.submit(scrape_daily_data, city, allow_legacy): city
                for city, allow_legacy in missing_cities
            }

            active_futures = list(futures.keys())
            while active_futures:
                # Sleep in small chunks so that KeyboardInterrupt (Ctrl+C) can be raised immediately
                time.sleep(0.5)

                completed = [f for f in active_futures if f.done()]
                for future in completed:
                    active_futures.remove(future)
                    city = futures[future]
                    try:
                        df = future.result()
                        if df is not None and not df.empty:
                            pass
                    except Exception as e:
                        print(
                            f"[ERROR] Scraper failed for {city['name']}: {e}")
        except KeyboardInterrupt:
            print("\n[Ctrl+C] Stopping scraper execution and exiting...")
            # Cancel any pending futures and shutdown immediately without waiting
            for f in futures.keys():
                f.cancel()
            executor.shutdown(wait=False)
            sys.exit(1)
    else:
        print("\nAll requested cities are already cached.")
