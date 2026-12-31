"""
config.py — Shared path resolution and utility helpers for ml-service
======================================================================

Single source of truth for directory paths, coordinate keys, UTC helpers,
and file freshness checks.
"""

import datetime
import math
import os
import re
import time

# ------------------------------------------------------------------ #
# Base directories
# ------------------------------------------------------------------ #

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# MODEL_DIR: writable runtime directory for per-city data/predictions.
# In K8s, /app/models is a mounted volume. Locally, fall back to ./models.
if os.path.exists(os.path.join(BASE_DIR, "..", "models", "ml-service")):
    MODEL_DIR = os.path.abspath(os.path.join(BASE_DIR, "..", "models", "ml-service"))
else:
    MODEL_DIR = os.path.join(BASE_DIR, "models")

PRETRAINED_DIR = os.path.join(BASE_DIR, "pretrained")
PRETRAINED_BAKED_DIR = os.path.join(BASE_DIR, "pretrained_baked")
FINETUNED_DIR = os.path.join(MODEL_DIR, "finetuned")
CACHE_DIR = os.path.join(BASE_DIR, "weather_cache")
CITIES_INDEX_PATH = os.path.join(PRETRAINED_DIR, "training_cities.json")

ALLOWED_CHART_TYPES = frozenset({
    "temperature",
    "humidity",
    "precipitation",
    "wind_radiation",
})

# Ensure critical directories exist
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(PRETRAINED_DIR, exist_ok=True)
os.makedirs(FINETUNED_DIR, exist_ok=True)
os.makedirs(CACHE_DIR, exist_ok=True)


# ------------------------------------------------------------------ #
# Coordinate, path, and time helpers
# ------------------------------------------------------------------ #


def utc_now() -> datetime.datetime:
    """Return a timezone-naive UTC datetime without deprecated utcnow()."""
    return datetime.datetime.now(datetime.timezone.utc).replace(tzinfo=None)


def resolve_pretrained_file(filename: str) -> str:
    """
    Resolve a pretrained artifact path.
    Prefers the writable PRETRAINED_DIR and falls back to read-only
    PRETRAINED_BAKED_DIR inside container images when unseeded.
    """
    primary = os.path.join(PRETRAINED_DIR, filename)
    if os.path.exists(primary):
        return primary
    baked = os.path.join(PRETRAINED_BAKED_DIR, filename)
    if os.path.exists(baked):
        return baked
    return primary


def coord_key(lat: float, lon: float) -> str:
    """Stable filename-safe key for a coordinate pair, rounded to 2 decimals (normalizing -0.0)."""
    lat_r = round(float(lat), 2) + 0.0
    lon_r = round(float(lon), 2) + 0.0
    return f"{lat_r}_{lon_r}"


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in kilometres between two (lat, lon) points."""
    earth_radius_km = 6371.0
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lon2 - lon1)
    a = (
        math.sin(dphi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(dlam / 2.0) ** 2
    )
    return 2.0 * earth_radius_km * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))


def sanitize_city_name(name: str) -> str:
    """Sanitize a city name to a strict filename-safe allowlist."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(name)).strip("._")
    return cleaned or "city"


def get_weather_cache_path(name: str, lat: float, lon: float) -> str:
    """Canonical coordinate-keyed weather_cache CSV path for a city."""
    return os.path.join(CACHE_DIR, f"{sanitize_city_name(name)}_{coord_key(lat, lon)}.csv")


def get_legacy_weather_cache_paths(name: str) -> list:
    """Legacy name-only weather_cache CSV paths for read fallback."""
    legacy_safe = (
        str(name)
        .replace(" ", "_")
        .replace("/", "_")
        .replace("\\", "_")
    )
    strict_safe = sanitize_city_name(name)
    paths = [os.path.join(CACHE_DIR, f"{strict_safe}.csv")]
    legacy_path = os.path.join(CACHE_DIR, f"{legacy_safe}.csv")
    if legacy_path not in paths:
        paths.append(legacy_path)
    return paths


def get_data_path(lat: float, lon: float) -> str:
    """Path for per-city CSV data files (history, predictions, etc.)."""
    return os.path.join(MODEL_DIR, f"data_{coord_key(lat, lon)}.csv")


def is_file_fresh(path: str, max_age_seconds: float = 86400) -> bool:
    """Return True if the file exists and is less than max_age_seconds old."""
    try:
        mtime = os.path.getmtime(path)
    except OSError:
        return False
    age = time.time() - mtime
    return age < max_age_seconds


# ------------------------------------------------------------------ #
# Pod identity (used by distributed locking)
# ------------------------------------------------------------------ #

POD_ID = os.environ.get("POD_ID", os.environ.get("HOSTNAME", "unknown"))
