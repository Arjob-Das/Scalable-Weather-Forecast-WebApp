from contextlib import asynccontextmanager, closing
import datetime
import json
import os
import random
import re
import sqlite3
import sys
import tempfile
import threading
import time
from typing import Any, Dict, List

import requests
import torch
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

# Configure Hugging Face home directory (respects explicit override if set)
os.environ.setdefault("HF_HOME", "/app/cache")

# Prevent UTF-8 printing crash on Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ALLOWED_INSIGHT_TYPES = frozenset(
    {"temperature", "humidity", "precipitation", "wind_radiation"}
)


def _utcnow() -> datetime.datetime:
    return datetime.datetime.now(datetime.timezone.utc).replace(tzinfo=None)


def normalize_insight_type(raw_type: str) -> str:
    normalized = (raw_type or "").replace("-", "_").lower().strip()
    if normalized not in ALLOWED_INSIGHT_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid insight type '{raw_type}'. Allowed values: {sorted(ALLOWED_INSIGHT_TYPES)}",
        )
    return normalized


# Determine optimal thread count from environment (set by K8s manifest).
# Benchmark results (Qwen2.5-0.5B bfloat16):
#   1 thread: 258s, 0.58 tok/s, 50% JSON valid
#   2 threads: 228s, 0.67 tok/s, 100% JSON valid (OPTIMAL)
#   3 threads: 288s, 0.53 tok/s, 100% JSON valid
#   4 threads: 318s, 0.51 tok/s, 50% JSON valid (WORST)
RUN_BACKGROUND_CRAWLER = os.environ.get(
    "RUN_BACKGROUND_CRAWLER", "false").lower() == "true"
_default_threads = 1 if RUN_BACKGROUND_CRAWLER else 2
_torch_threads = int(os.environ.get("TORCH_THREADS", str(_default_threads)))
torch.set_num_threads(_torch_threads)
print(
    f"[config] PyTorch threads={_torch_threads} (background={RUN_BACKGROUND_CRAWLER})")

# Lock to serialize LLM execution and prevent CPU thrashing
llm_lock = threading.Lock()

# Use shared DB dir if specified (e.g. for multi-container Kubernetes PV / HostPath mount)
DB_DIR = os.environ.get("DB_DIR")
if not DB_DIR:
    # If not set, check if we are running locally and models/ai-service exists
    _BASE = os.path.dirname(os.path.abspath(__file__))
    _local_models_ai = os.path.abspath(
        os.path.join(_BASE, "..", "models", "ai-service"))
    if os.path.exists(_local_models_ai):
        DB_DIR = _local_models_ai
    else:
        DB_DIR = _BASE
DB_PATH = os.path.join(DB_DIR, "cache.db")

# Load open LLM model (Qwen/Qwen2.5-0.5B-Instruct) on startup
print("Loading open LLM model (Qwen/Qwen2.5-0.5B-Instruct in bfloat16)...")
model_name = "Qwen/Qwen2.5-0.5B-Instruct"
model = AutoModelForCausalLM.from_pretrained(
    model_name, torch_dtype=torch.bfloat16)
tokenizer = AutoTokenizer.from_pretrained(model_name)
generator = pipeline("text-generation", model=model, tokenizer=tokenizer)
print("Model loaded successfully.")


def get_db_connection():
    # Use WAL (Write-Ahead Logging) mode and normal sync for safe, lock-free concurrency.
    # Set a generous 30 seconds busy timeout retry window.
    for attempt in range(10):
        try:
            conn = sqlite3.connect(DB_PATH, timeout=30.0)
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            return conn
        except sqlite3.OperationalError as e:
            if "locked" in str(e) and attempt < 9:
                time.sleep(0.5 + attempt * 0.5)
            else:
                raise e


def init_db():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    os.makedirs(os.path.join(DB_DIR, "finetuned"), exist_ok=True)
    for attempt in range(10):
        try:
            with closing(get_db_connection()) as conn:
                c = conn.cursor()
                c.execute("""
                    CREATE TABLE IF NOT EXISTS insights_cache (
                        key TEXT PRIMARY KEY,
                        response TEXT,
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                    )
                """)
                c.execute("""
                    CREATE TABLE IF NOT EXISTS system_metadata (
                        key TEXT PRIMARY KEY,
                        value TEXT
                    )
                """)
                # Tracks when ML predictions were last fetched per city so the background
                # crawler avoids redundant ML predict calls within the 24-hour TTL window.
                c.execute("""
                    CREATE TABLE IF NOT EXISTS city_training_state (
                        city_key  TEXT PRIMARY KEY,
                        lat       REAL,
                        lon       REAL,
                        fetched_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                    )
                """)
                conn.commit()
            return
        except sqlite3.OperationalError as e:
            if "locked" in str(e) and attempt < 9:
                print(
                    f"[db] Database locked during init_db, retrying in 1s (attempt {attempt+1}/10)...")
                time.sleep(1.0)
            else:
                raise e


# Initialise database on startup
init_db()


def _city_key(lat: float, lon: float) -> str:
    """Canonical key for a (lat, lon) pair rounded to 2 decimal places."""
    return f"{round(lat, 2)}_{round(lon, 2)}"


def record_city_ml_fetched(lat: float, lon: float):
    """Record that ML predictions were successfully fetched for this city now."""
    key = _city_key(lat, lon)
    try:
        with closing(get_db_connection()) as conn:
            now_str = _utcnow().strftime("%Y-%m-%d %H:%M:%S")
            conn.execute(
                "INSERT OR REPLACE INTO city_training_state (city_key, lat, lon, fetched_at) VALUES (?, ?, ?, ?)",
                (key, lat, lon, now_str)
            )
            conn.commit()
    except Exception as e:
        print(
            f"[city_state] Failed to record ML fetch for ({lat}, {lon}): {e}")


def is_city_ml_fetched_recently(lat: float, lon: float, ttl_hours: float = 24.0) -> bool:
    """Return True if ML predictions were fetched for this city within ttl_hours."""
    key = _city_key(lat, lon)
    try:
        with closing(get_db_connection()) as conn:
            c = conn.cursor()
            c.execute(
                "SELECT fetched_at FROM city_training_state WHERE city_key = ?", (key,))
            row = c.fetchone()
        if row:
            fetched_at = datetime.datetime.strptime(
                row[0].split(".")[0], "%Y-%m-%d %H:%M:%S")
            age_seconds = (_utcnow() - fetched_at).total_seconds()
            return age_seconds < ttl_hours * 3600
    except Exception as e:
        print(
            f"[city_state] Failed to check ML fetch state for ({lat}, {lon}): {e}")
    return False


class ForecastData(BaseModel):
    location: str
    latitude: float = Field(..., ge=-90.0, le=90.0)
    longitude: float = Field(..., ge=-180.0, le=180.0)
    weather: Dict[str, Any] = {}
    ml: Dict[str, Any] | List[Dict[str, Any]] = {}


def update_last_activity():
    try:
        with closing(get_db_connection()) as conn:
            conn.execute("BEGIN IMMEDIATE;")
            c = conn.cursor()
            now_str = str(time.time())
            c.execute(
                "INSERT OR REPLACE INTO system_metadata (key, value) VALUES ('last_activity_time', ?)", (now_str,))
            conn.commit()
    except Exception as e:
        print(f"Error updating last activity: {e}")


def get_last_activity() -> float:
    try:
        with closing(get_db_connection()) as conn:
            c = conn.cursor()
            c.execute(
                "SELECT value FROM system_metadata WHERE key = 'last_activity_time'")
            row = c.fetchone()
        if row:
            return float(row[0])
    except Exception:
        pass
    return 0.0


def get_insight_db_status(key: str) -> str | None:
    try:
        with closing(get_db_connection()) as conn:
            c = conn.cursor()
            c.execute("SELECT response FROM insights_cache WHERE key = ?", (key,))
            row = c.fetchone()
        if row:
            data = json.loads(row[0])
            return data.get("status") or "completed"
    except Exception:
        pass
    return None


def get_forecast_signature(type_name: str, ml_list: List[Dict[str, Any]]) -> str:
    if not ml_list:
        return ""
    normalized_type = type_name.replace("-", "_").lower().strip()
    keys_map = {
        "temperature": "ml_pred",
        "humidity": "ml_pred_humidity",
        "precipitation": "ml_pred_precipitation",
        "wind_radiation": "ml_pred_wind_speed"
    }
    key = keys_map.get(normalized_type, "ml_pred")
    vals = []
    for d in ml_list:
        val = d.get(key)
        if val is not None:
            try:
                vals.append(f"{round(float(val), 2)}")
            except (ValueError, TypeError):
                pass
    return ",".join(vals)


def _ai_finetuned_path_from_key(key: str) -> str | None:
    parts = key.split("_")
    if len(parts) >= 3:
        lat = parts[0]
        lon = parts[1]
        insight_type = "_".join(parts[2:])
        if insight_type not in ALLOWED_INSIGHT_TYPES:
            return None
        try:
            float(lat)
            float(lon)
        except ValueError:
            return None
        base_dir = os.path.abspath(os.path.join(DB_DIR, "finetuned"))
        candidate = os.path.abspath(
            os.path.join(base_dir, f"insights_{lat}_{lon}_{insight_type}.json")
        )
        if os.path.commonpath([base_dir, candidate]) != base_dir:
            return None
        return candidate
    return None


def get_cache(key: str) -> Dict[str, Any] | None:
    try:
        with closing(get_db_connection()) as conn:
            c = conn.cursor()
            c.execute(
                "SELECT response, created_at FROM insights_cache WHERE key = ?", (key,))
            row = c.fetchone()
        if row:
            response_str, created_at_str = row
            data = json.loads(response_str)

            # Return generating state if it hasn't timed out (10 minutes)
            if data.get("status") == "generating":
                try:
                    created_at = datetime.datetime.strptime(
                        created_at_str.split(".")[0], "%Y-%m-%d %H:%M:%S")
                except Exception:
                    created_at = _utcnow()
                now = _utcnow()
                if (now - created_at).total_seconds() > 600:
                    return None  # Stale generating placeholder, treat as cache miss
                return data

            # Callers check if forecast_signature matches.
            data["cached"] = True
            data["generated_at"] = created_at_str
            return data
    except Exception as e:
        print(f"Cache read error: {e}")

    # Fallback to secondary file cache
    try:
        path = _ai_finetuned_path_from_key(key)
        if path and os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)

            generated_at_str = data.get("generated_at") or _utcnow().strftime("%Y-%m-%d %H:%M:%S")
            print(f"[cache HIT] Secondary file cache hit for {key}")
            # Write it back to database to keep DB populated
            try:
                with closing(get_db_connection()) as conn:
                    c = conn.cursor()
                    c.execute(
                        "INSERT OR REPLACE INTO insights_cache (key, response, created_at) VALUES (?, ?, ?)",
                        (key, json.dumps(data), generated_at_str)
                    )
                    conn.commit()
            except Exception as db_err:
                print(
                    f"Failed to restore DB cache from file: {db_err}")

            data["cached"] = True
            return data
    except Exception as e:
        print(f"Secondary file cache read error for {key}: {e}")

    return None


def set_cache(key: str, data: Dict[str, Any]):
    now_str = _utcnow().strftime("%Y-%m-%d %H:%M:%S")
    try:
        with closing(get_db_connection()) as conn:
            c = conn.cursor()
            c.execute(
                "INSERT OR REPLACE INTO insights_cache (key, response, created_at) VALUES (?, ?, ?)",
                (key, json.dumps(data), now_str)
            )
            conn.commit()
    except Exception as e:
        print(f"Cache write error: {e}")

    # Save to secondary file for local host persistence (atomic write)
    try:
        path = _ai_finetuned_path_from_key(key)
        if path:
            target_dir = os.path.dirname(path)
            os.makedirs(target_dir, exist_ok=True)
            if "generated_at" not in data or not data["generated_at"]:
                data["generated_at"] = now_str
            data["updated_at"] = now_str
            # Atomic write: write to temp file then rename to prevent race conditions
            fd, tmp_path = tempfile.mkstemp(dir=target_dir, suffix=".tmp", prefix="insight_")
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    json.dump(data, f, indent=2)
                os.replace(tmp_path, path)
                print(f"[cache] Secondary cache file persisted (atomic): {path}")
            except Exception:
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass
                raise
    except Exception as e:
        print(f"Secondary file cache write error for {key}: {e}")


def reserve_cache_key(key: str, reserved_by: str = "normal") -> bool:
    conn = None
    try:
        conn = get_db_connection()
        conn.execute("BEGIN IMMEDIATE;")
        c = conn.cursor()
        now = _utcnow()
        now_str = now.strftime("%Y-%m-%d %H:%M:%S")

        # Check existing row
        c.execute(
            "SELECT response, created_at FROM insights_cache WHERE key = ?", (key,))
        row = c.fetchone()
        if row:
            response_str, created_at_str = row
            try:
                created_at = datetime.datetime.strptime(
                    created_at_str.split(".")[0], "%Y-%m-%d %H:%M:%S")
            except Exception:
                created_at = now

            try:
                data = json.loads(response_str)
            except Exception:
                data = {}

            is_generating = (data.get("status") == "generating")
            age_seconds = (now - created_at).total_seconds()

            if (is_generating and age_seconds > 600) or (not is_generating and age_seconds > 86400):
                c.execute("UPDATE insights_cache SET response = ?, created_at = ? WHERE key = ?",
                          (json.dumps({"status": "generating", "by": reserved_by}), now_str, key))
                conn.commit()
                return True
            else:
                conn.rollback()
                return False
        else:
            # Key does not exist, insert generating placeholder
            c.execute("INSERT INTO insights_cache (key, response, created_at) VALUES (?, ?, ?)",
                      (key, json.dumps({"status": "generating", "by": reserved_by}), now_str))
            conn.commit()
            return True
    except sqlite3.IntegrityError:
        if conn is not None:
            try:
                conn.rollback()
            except Exception:
                pass
        return False
    except Exception as e:
        print(f"Error reserving key {key}: {e}")
        if conn is not None:
            try:
                conn.rollback()
            except Exception:
                pass
        return False
    finally:
        if conn is not None:
            conn.close()


def delete_cache_key(key: str):
    try:
        with closing(get_db_connection()) as conn:
            c = conn.cursor()
            c.execute("DELETE FROM insights_cache WHERE key = ?", (key,))
            conn.commit()
    except Exception as e:
        print(f"Error deleting key {key}: {e}")

    # Delete secondary cache file too
    try:
        path = _ai_finetuned_path_from_key(key)
        if path and os.path.exists(path):
            os.remove(path)
            print(f"[cache] Deleted secondary cache file: {path}")
    except Exception as e:
        print(f"Error deleting secondary cache file for {key}: {e}")


def clean_json_output(text: str) -> str:
    text = text.strip()
    # Isolate only the JSON object boundaries if present
    first_brace = text.find('{')
    last_brace = text.rfind('}')
    if first_brace != -1 and last_brace != -1 and last_brace > first_brace:
        text = text[first_brace:last_brace+1]

    if text.startswith("```json"):
        text = text[len("```json"):].strip()
    elif text.startswith("```"):
        text = text[len("```"):].strip()
    if text.endswith("```"):
        text = text[:-len("```")].strip()
    return text.strip()


def get_rich_recommendations(field_type: str, avg_val: float, diff_val: float, unit: str) -> Dict[str, List[str]]:
    if field_type == "temperature":
        if avg_val > 38.0:
            return {
                "clothing": ["Wear loose, lightweight clothing and apply SPF 50+ sunscreen. Cover exposed skin.", "Use a wide-brimmed hat and UV-blocking sunglasses."],
                "activities": ["Avoid direct sun exposure. Prefer air-conditioned indoor environments.", "Watch closely for signs of heat exhaustion or heatstroke; keep hydrated with electrolytes."],
                "travel": ["Avoid travel during peak heat if possible. Ensure vehicle cooling is fully operational.", "Carry extra drinking water in the vehicle and check tire pressure (blowout risk)."],
                "custom_advice": ["Severe heat warning: High risk of power grid strain. Set thermostats to 26°C.", "Agricultural warning: Irrigate crops in the evening or early morning to prevent thermal shock."]
            }
        elif avg_val > 30.0:
            return {
                "clothing": ["Wear lightweight, light-colored cotton or linen clothing to stay cool.", "Ensure solar protection (sunscreen, wide-brimmed hats)."],
                "activities": ["Limit strenuous outdoor workouts to cooler morning or late evening hours.", "Prefer indoor/low-intensity activities during peak mid-day heat."],
                "travel": ["Ensure vehicle coolant levels and air conditioning are functional before departure.", "Exercise standard travel cautions; do not leave children or pets in parked cars."],
                "custom_advice": ["High air conditioning demand. Set indoor cooling to 24-26°C to optimize grid load.", "Ensure crops are watered early to mitigate evaporative loss."]
            }
        elif avg_val < 0.0:
            return {
                "clothing": ["Wear heavy winter gear: thermal base layer, insulated winter coat, gloves, and a warm hat/scarf.", "Wear waterproof or insulated boots with thick socks."],
                "activities": ["Restrict outdoor activities to avoid hypothermia. Seek warm shelter immediately if shivering.", "Avoid prolonged exposure to freezing winds."],
                "travel": ["Drive with extreme caution. Watch for black ice on bridges and clear windows completely of frost.", "Ensure vehicle emergency kit is stocked and winter tires or chains are used if required."],
                "custom_advice": ["Hard freeze warning: High heating load on grid. Protect outdoor pipes from freezing.", "Cover sensitive crops or bring potted plants indoors to prevent frost damage."]
            }
        elif avg_val < 15.0:
            return {
                "clothing": ["Dress in multiple insulating layers, including a thermal base, sweater, and a windproof jacket.", "Keep hands and ears protected in the morning/evening."],
                "activities": ["Enjoy brisk outdoor walks or active sports to maintain body heat.", "Warm up properly before outdoor training."],
                "travel": ["Allow vehicle engine to warm up. Watch for patchy frost on shaded road sections.", "Exercise standard travel cautions; check heater functions."],
                "custom_advice": ["Increased heating load on the power grid. Ensure home insulation is optimal.", "Monitor frost-sensitive crops or greenhouses."]
            }
        else:
            return {
                "clothing": ["Wear comfortable seasonal layers (e.g., light shirt with a sweater or light jacket).", "Dress in breathable fabrics suitable for mild temperatures."],
                "activities": ["Excellent conditions for outdoor recreation, sports, walking, or field work.", "Enjoy standard outdoor and indoor activities."],
                "travel": ["Clear weather and standard road conditions. Exercise normal travel precautions.", "No specific travel constraints are expected."],
                "custom_advice": ["Optimal climate conditions. Power grid and agriculture operations can follow normal routines.", "No specific sector warnings are active."]
            }
    elif field_type == "humidity":
        if avg_val > 75.0:
            return {
                "clothing": ["Wear breathable, moisture-wicking synthetic fabrics or lightweight cotton to aid sweat evaporation.", "Keep a clean towel or sweatbands handy for outdoor tasks."],
                "activities": ["Reduce intensity of outdoor workouts as high humidity reduces sweat cooling efficiency.", "Prefer indoor or air-conditioned spaces if conditions feel oppressive."],
                "travel": ["Use vehicle windshield defoggers/AC to maintain clear visibility.", "Reduce speed in case of sudden fog or moisture haze on roads."],
                "custom_advice": ["Elevated mold and mildew risk. Run dehumidifiers and maximize air circulation.", "Monitor crops for fungal diseases and apply treatment if necessary."]
            }
        elif avg_val < 35.0:
            return {
                "clothing": ["Wear comfortable fabrics, apply moisturizer, and use lip balm to protect skin.", "Protect eyes with sunglasses from dry, dusty air."],
                "activities": ["Maintain high fluid intake to combat rapid dehydration.", "Avoid open burning as low humidity increases wildfire ignition risks."],
                "travel": ["Keep drinking water inside the vehicle. Keep cabin ventilation moderate.", "Exercise standard travel cautions."],
                "custom_advice": ["Elevated static electricity risk. Monitor equipment grounding.", "Increase irrigation frequency for shallow-root crops due to dry soil conditions."]
            }
        else:
            return {
                "clothing": ["Wear standard comfortable layers appropriate for current temperatures.", "Standard apparel is suitable."],
                "activities": ["Comfortable humidity levels. Enjoy normal indoor or outdoor activities.", "No humidity-related activity adjustments needed."],
                "travel": ["Standard travel conditions. Keep windows or cabin ventilation normal.", "Exercise normal travel precautions."],
                "custom_advice": ["Humidity is within normal bounds. Standard agricultural routines apply.", "No specific sector warnings are active."]
            }
    elif field_type == "precipitation":
        if avg_val > 5.0:
            return {
                "clothing": ["Wear a fully waterproof raincoat with a hood, water-resistant pants, and waterproof boots.", "Carry a heavy-duty, wind-resistant umbrella."],
                "activities": ["Postpone outdoor events and prefer indoor activities.", "Avoid low-lying pathways, hiking trails near streams, or zones prone to waterlogging."],
                "travel": ["Slippery roads and reduced visibility. Reduce speed, double following distance, and turn on headlights.", "Avoid driving through standing water or flooded underpasses under any circumstances."],
                "custom_advice": ["Flood warning: Inspect sump pumps, clear building gutters, and check site drainage.", "Ensure agricultural fields have clear drainage channels to prevent root rot."]
            }
        elif avg_val > 0.5:
            return {
                "clothing": ["Wear a water-repellent jacket or windbreaker and carry a compact umbrella.", "Wear closed-toe shoes to handle damp surfaces."],
                "activities": ["Plan outdoor activities with flexible timing; have indoor backups ready.", "Avoid slippery outdoor stairs or decks."],
                "travel": ["Roads may be slick, especially immediately after rain begins. Drive with extra care.", "Use windshield wipers and keep defoggers on low."],
                "custom_advice": ["Favorable soil moisture replenishment. Monitor local rain gauges.", "Drainage systems should be clear. No special warnings."]
            }
        else:
            return {
                "clothing": ["Standard dry-weather clothing based on temperature conditions.", "No wet-weather gear needed."],
                "activities": ["Great conditions for outdoor events, construction, and sports.", "Enjoy normal outdoor activities."],
                "travel": ["Dry road surfaces and normal visibility. Exercise standard travel precautions.", "Normal commuting conditions."],
                "custom_advice": ["Monitor soil moisture depletion in agricultural zones.", "Standard crop watering schedules apply. No specific warnings."]
            }
    else:  # wind_radiation
        if avg_val > 50.0:
            return {
                "clothing": ["Wear windproof outerwear, secure hats/glasses, and protect eyes from dust/debris.", "Avoid loose clothing or accessories that can catch the wind."],
                "activities": ["Stay indoors if possible. High risk of falling branches, power outages, and wind damage.", "Do not work at heights or handle large open boards/signs."],
                "travel": ["Extreme crosswinds. Hold steering wheel with both hands, reduce speed, and watch for debris on road.", "High-profile vehicles should avoid driving on bridges or open highways."],
                "custom_advice": ["High wind warning: Secure all structural installations and outdoor equipment.", "High wind generation capacity, but expect potential grid disruptions due to fallen lines."]
            }
        elif avg_val > 30.0:
            return {
                "clothing": ["Wear windbreaker jackets and secure any loose personal items.", "Keep sunglasses on to protect eyes from wind-blown dust."],
                "activities": ["Great for wind sports, but avoid areas directly under older trees or power lines.", "Keep outdoor dining or tent events secured."],
                "travel": ["Watch for gusty crosswinds, especially on open roads. Keep a steady grip on the wheel.", "Expect minor delays due to small debris on roadways."],
                "custom_advice": ["Wind alert: Secure outdoor furniture, trash bins, and loose building materials.", "Wind power generation potential is high; optimize grid intake."]
            }
        else:
            return {
                "clothing": ["Standard seasonal clothing. No special wind protection required.", "Normal apparel is suitable."],
                "activities": ["Calm conditions. Excellent for hiking, cycling, tennis, and other outdoor sports.", "Enjoy standard activities."],
                "travel": ["Calm and clear travel conditions. Exercise standard travel cautions.", "Normal commuting conditions."],
                "custom_advice": ["Wind loads are minimal. Standard solar power generation potential.", "No specific sector warnings are active."]
            }


def generate_insights_llm(city: str, field_type: str, ml_data: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not ml_data:
        return {
            "summary": "No forecast data was available for analysis.",
            "highlights": ["Data unavailable"],
            "recommendations": {
                "clothing": ["Bring standard seasonal clothing"],
                "activities": ["Check real-time weather details"],
                "travel": ["Standard caution"],
                "custom_advice": ["No specific sector suggestions available"]
            }
        }

    # Extract averages to feed into the prompt
    if field_type == "temperature":
        ml_vals = [d.get("ml_pred", 0) for d in ml_data]
        api_vals = [d.get("temp_mean", 0) for d in ml_data]
        unit = "°C"
    elif field_type == "humidity":
        ml_vals = [d.get("ml_pred_humidity", 0) for d in ml_data]
        api_vals = [d.get("humidity_mean", 0) for d in ml_data]
        unit = "%"
    elif field_type == "precipitation":
        ml_vals = [d.get("ml_pred_precipitation", 0) for d in ml_data]
        api_vals = [d.get("precipitation", 0) for d in ml_data]
        unit = "mm"
    else:  # wind_radiation
        ml_vals = [d.get("ml_pred_wind_speed", 0) for d in ml_data]
        api_vals = [d.get("wind_speed", 0) for d in ml_data]
        unit = "km/h"

    avg_val = sum(ml_vals) / len(ml_vals) if ml_vals else 0.0
    api_avg = sum(api_vals) / len(api_vals) if api_vals else 0.0
    diff_val = avg_val - api_avg

    # Static, condition-neutral few-shot examples (NEVER interpolate live city or forecast values)
    _STATIC_EXAMPLES = {
        "temperature": (
            "- City: Sampleville\n"
            "- Weather variable: temperature\n"
            "- Weekly Average: 18.0°C\n"
            "- Physical Forecast Normal: 17.2°C\n"
            "- Difference from Physical Forecast: +0.8°C",
            """{
  "summary": "Sampleville is forecast to experience mild temperatures averaging 18.0°C, close to the 17.2°C baseline.",
  "highlights": [
    "Weekly mean temperature is projected around 18.0°C (+0.8°C vs physical forecast).",
    "Moderate diurnal swings make layered seasonal attire practical."
  ],
  "recommendations": {
    "clothing": [
      "Wear adaptable seasonal layers such as a breathable shirt with a light jacket for cooler mornings and evenings."
    ],
    "activities": [
      "Favorable conditions for outdoor walking, cycling, and daytime recreation."
    ],
    "travel": [
      "Standard road and commuting conditions are expected with no temperature-driven hazards."
    ],
    "custom_advice": [
      "Moderate heating and cooling demand across residential and commercial buildings."
    ]
  }
}""",
        ),
        "humidity": (
            "- City: Sampleville\n"
            "- Weather variable: humidity\n"
            "- Weekly Average: 62.0%\n"
            "- Physical Forecast Normal: 58.0%\n"
            "- Difference from Physical Forecast: +4.0%",
            """{
  "summary": "Sampleville is expected to see moderate relative humidity averaging 62.0%, slightly above the 58.0% baseline.",
  "highlights": [
    "Average humidity sits near 62.0% (+4.0% above physical forecast).",
    "Indoor ventilation keeps ambient comfort balanced."
  ],
  "recommendations": {
    "clothing": [
      "Choose breathable fabrics matched to the ambient temperature."
    ],
    "activities": [
      "Normal outdoor and indoor routines can proceed comfortably with standard hydration."
    ],
    "travel": [
      "Maintain normal cabin ventilation and check visibility during early-morning dew."
    ],
    "custom_advice": [
      "Keep indoor airflow steady in enclosed storage areas."
    ]
  }
}""",
        ),
        "precipitation": (
            "- City: Sampleville\n"
            "- Weather variable: precipitation\n"
            "- Weekly Average: 3.2mm\n"
            "- Physical Forecast Normal: 2.5mm\n"
            "- Difference from Physical Forecast: +0.7mm",
            """{
  "summary": "Sampleville is forecast to receive light daily precipitation averaging 3.2mm compared to the 2.5mm baseline.",
  "highlights": [
    "Expected precipitation averages 3.2mm (+0.7mm vs physical forecast).",
    "Intermittent damp surfaces are likely during passing showers."
  ],
  "recommendations": {
    "clothing": [
      "Carry a compact umbrella and wear water-resistant outerwear and closed-toe footwear."
    ],
    "activities": [
      "Keep flexible outdoor schedules and watch for slick paths during showers."
    ],
    "travel": [
      "Allow extra braking distance on wet roadways and keep windshield wipers ready."
    ],
    "custom_advice": [
      "Check rooftop gutters and local drainage channels to ensure smooth runoff."
    ]
  }
}""",
        ),
        "wind_radiation": (
            "- City: Sampleville\n"
            "- Weather variable: wind_radiation\n"
            "- Weekly Average: 22.0km/h\n"
            "- Physical Forecast Normal: 19.5km/h\n"
            "- Difference from Physical Forecast: +2.5km/h",
            """{
  "summary": "Sampleville expects moderate breezes averaging 22.0km/h, slightly brisker than the 19.5km/h baseline.",
  "highlights": [
    "Average wind speed is forecast around 22.0km/h (+2.5km/h vs physical forecast).",
    "Gusty intervals may occur on exposed corridors."
  ],
  "recommendations": {
    "clothing": [
      "Wear a light wind-resistant outer layer matched to the local temperature."
    ],
    "activities": [
      "Suitable for most outdoor activities; secure lightweight gear in open areas."
    ],
    "travel": [
      "Stay alert for minor crosswinds on bridges and open highways."
    ],
    "custom_advice": [
      "Check loose patio items and monitor steady wind-generation output."
    ]
  }
}""",
        ),
    }

    example_input, example_output = _STATIC_EXAMPLES.get(
        field_type, _STATIC_EXAMPLES["wind_radiation"]
    )

    prompt = f"""You are a professional meteorologist. Follow the JSON schema shown in the example below, then analyze the ACTUAL forecast at the bottom.
Rules:
1. Tailor ALL clothing, activity, travel, and sector recommendations strictly to the ACTUAL forecast numbers (for example: insulated winter gear below 10°C, layered attire for 10-24°C, light breathable heat protection only above 28°C).
2. Mention the ACTUAL city name and numbers — never copy "Sampleville" or the example numbers.
3. Output STRICTLY a single valid JSON object with no markdown fences or extra text.

Example Input:
{example_input}

Example Output:
{example_output}

Actual Input:
- City: {city}
- Weather variable: {field_type}
- Weekly Average: {avg_val:.1f}{unit}
- Physical Forecast Normal: {api_avg:.1f}{unit}
- Difference from Physical Forecast: {diff_val:+.1f}{unit}

Actual Output (JSON only):"""

    messages = [
        {"role": "system", "content": "You are a professional weather analyst. You output responses strictly in JSON format. Do not write markdown blocks or explanation outside the JSON."},
        {"role": "user", "content": prompt}
    ]
    formatted_prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True)

    try:
        with llm_lock:
            outputs = generator(
                formatted_prompt,
                max_new_tokens=300,
                do_sample=True,
                temperature=0.1,  # Lower temperature for precise following
                top_p=0.9,
                repetition_penalty=1.1,  # Repetition penalty to prevent repeating phrases
                pad_token_id=tokenizer.eos_token_id
            )
        gen_text = outputs[0]["generated_text"]
        result = gen_text[len(formatted_prompt):].strip()
        cleaned_result = clean_json_output(result)

        parsed_data = None
        # Try direct JSON parsing
        try:
            parsed_data = json.loads(cleaned_result)
        except Exception as json_err:
            print(
                f"Direct JSON parse failed: {json_err}. Attempting brace balancing.")
            # Try to balance braces and brackets in case of truncation
            try:
                temp_clean = cleaned_result
                open_b = temp_clean.count('{')
                close_b = temp_clean.count('}')
                if open_b > close_b:
                    temp_clean += '}' * (open_b - close_b)
                open_sq = temp_clean.count('[')
                close_sq = temp_clean.count(']')
                if open_sq > close_sq:
                    temp_clean += ']' * (open_sq - close_sq)
                parsed_data = json.loads(temp_clean)
            except Exception as balance_err:
                print(
                    f"Brace balancing failed: {balance_err}. Attempting regex recovery.")

        # If still failed, try regex key-value recovery
        if parsed_data is None:
            summary_match = re.search(
                r'"summary"\s*:\s*"([^"]*)"', cleaned_result)
            summary = summary_match.group(1) if summary_match else None

            highlights_match = re.search(
                r'"highlights"\s*:\s*\[([^\]]*)\]', cleaned_result)
            highlights = []
            if highlights_match:
                highlights = [h.strip().strip('"')
                              for h in highlights_match.group(1).split(',')]

            clothing_match = re.search(
                r'"clothing"\s*:\s*\[([^\]]*)\]', cleaned_result)
            clothing = [c.strip().strip('"') for c in clothing_match.group(
                1).split(',')] if clothing_match else []

            activities_match = re.search(
                r'"activities"\s*:\s*\[([^\]]*)\]', cleaned_result)
            activities = [a.strip().strip('"') for a in activities_match.group(
                1).split(',')] if activities_match else []

            travel_match = re.search(
                r'"travel"\s*:\s*\[([^\]]*)\]', cleaned_result)
            travel = [t.strip().strip('"') for t in travel_match.group(
                1).split(',')] if travel_match else []

            custom_match = re.search(
                r'"custom_advice"\s*:\s*\[([^\]]*)\]', cleaned_result)
            custom_advice = [c.strip().strip('"') for c in custom_match.group(
                1).split(',')] if custom_match else []

            if not custom_advice:
                custom_match_str = re.search(
                    r'"custom_advice"\s*:\s*"([^"]*)"', cleaned_result)
                if custom_match_str:
                    custom_advice = [custom_match_str.group(1)]

            if summary:
                rich_recs = get_rich_recommendations(
                    field_type, avg_val, diff_val, unit)
                parsed_data = {
                    "summary": summary,
                    "highlights": highlights if highlights else [f"Historical norm: {api_avg:.1f}{unit}, predicted: {avg_val:.1f}{unit}."],
                    "recommendations": {
                        "clothing": clothing if clothing else rich_recs["clothing"],
                        "activities": activities if activities else rich_recs["activities"],
                        "travel": travel if travel else rich_recs["travel"],
                        "custom_advice": custom_advice if custom_advice else rich_recs["custom_advice"]
                    }
                }

        # Verify JSON properties exist and sanity-check against example leakage / thermal contradictions
        if parsed_data and "summary" in parsed_data and "highlights" in parsed_data and "recommendations" in parsed_data:
            recs = parsed_data["recommendations"]
            if isinstance(recs, dict) and all(k in recs for k in ["clothing", "activities", "travel", "custom_advice"]):
                for k in ["clothing", "activities", "travel", "custom_advice"]:
                    if isinstance(recs[k], str):
                        recs[k] = [recs[k]]

                raw_dump = json.dumps(parsed_data).lower()
                leaked_example = "sampleville" in raw_dump and "sampleville" not in city.lower()
                cold_heat_contradiction = (
                    field_type == "temperature"
                    and avg_val < 12.0
                    and any(
                        phrase in " ".join(recs.get("clothing", [])).lower()
                        for phrase in ("stay cool", "heat exhaustion", "linen clothing", "lightweight cotton")
                    )
                )
                hot_freeze_contradiction = (
                    field_type == "temperature"
                    and avg_val > 25.0
                    and any(
                        phrase in " ".join(recs.get("clothing", [])).lower()
                        for phrase in ("heavy winter", "thermal base", "insulated boots")
                    )
                )
                if leaked_example:
                    print(f"[llm-guard] Detected few-shot example leakage for {city}; falling back to deterministic advice.")
                else:
                    if cold_heat_contradiction or hot_freeze_contradiction:
                        print(f"[llm-guard] Replaced contradictory clothing recommendations for {city} ({avg_val:.1f}°C).")
                        parsed_data["recommendations"] = get_rich_recommendations(
                            field_type, avg_val, diff_val, unit
                        )
                    return parsed_data
    except Exception as e:
        print(
            f"LLM generation or JSON parsing failed for {city} ({field_type}): {e}")

    # Fallback response in case parsing or schema validation failed
    rich_recs = get_rich_recommendations(field_type, avg_val, diff_val, unit)
    return {
        "summary": f"The 7-day weather forecast indicates a weekly average {field_type} of {avg_val:.1f}{unit}, compared to historical normal of {api_avg:.1f}{unit}.",
        "highlights": [
            f"Physical forecast suggests average {field_type} of {api_avg:.1f}{unit}.",
            f"AI prediction estimates average {field_type} of {avg_val:.1f}{unit}."
        ],
        "recommendations": rich_recs
    }


# ------------------------------------------------------------------ #
# Trigger & Queue mechanism for background services
# ------------------------------------------------------------------ #

class TriggerRequest(BaseModel):
    city: str
    latitude: float = Field(..., ge=-90.0, le=90.0)
    longitude: float = Field(..., ge=-180.0, le=180.0)
    priority: str = "low"
    insight_type: str | None = None
    forecast_signature: str | None = None


triggered_tasks: List[Dict[str, Any]] = []
triggered_tasks_lock = threading.Lock()
crawler_wakeup_event = threading.Event()
current_task_interrupt = threading.Event()


def _resolve_pod_field_types() -> List[str]:
    env_type = os.environ.get("INSIGHT_TYPE")
    if env_type:
        norm = env_type.replace("-", "_").lower().strip()
        if norm in ALLOWED_INSIGHT_TYPES:
            return [norm]
    return ["temperature", "humidity", "precipitation", "wind_radiation"]


@asynccontextmanager
async def lifespan(_app: FastAPI):
    update_last_activity()
    print("Starting crawler thread on startup...")
    start_background_crawler()
    yield


app = FastAPI(
    title="Scalable Weather App - AI Insights Service",
    version="1.1.0",
    lifespan=lifespan,
)


@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "model": model_name,
        "background_crawler": RUN_BACKGROUND_CRAWLER,
        "insight_types": _resolve_pod_field_types(),
    }


@app.post("/api/ai/trigger")
def trigger_endpoint(req: TriggerRequest):
    if req.insight_type:
        target_types = [normalize_insight_type(req.insight_type)]
    else:
        target_types = _resolve_pod_field_types()

    types_to_queue = []
    for normalized_type in target_types:
        cache_key = f"{round(req.latitude, 2)}_{round(req.longitude, 2)}_{normalized_type}"
        cached_data = get_cache(cache_key)
        if cached_data:
            if cached_data.get("status") == "generating":
                print(
                    f"[trigger] Ignored trigger for {req.city} ({normalized_type}) - status is generating")
                continue

            cached_sig = cached_data.get("forecast_signature")
            if req.forecast_signature and cached_sig == req.forecast_signature:
                print(
                    f"[trigger] Ignored trigger for {req.city} ({normalized_type}) - identical forecast signature: {cached_sig}")
                continue

            print(
                f"[trigger] Invalidation trigger for {req.city} ({normalized_type}) - signature changed from {cached_sig} to {req.forecast_signature}")
            delete_cache_key(cache_key)
        types_to_queue.append(normalized_type)

    if not types_to_queue:
        return {"status": "ignored", "reason": "up_to_date_or_generating"}

    print(
        f"[trigger] Received trigger for {req.city} ({req.latitude}, {req.longitude}) "
        f"types={types_to_queue} with priority={req.priority}")

    with triggered_tasks_lock:
        task_key = (round(req.latitude, 2), round(req.longitude, 2), tuple(types_to_queue))
        already_queued = any(
            (round(t["lat"], 2), round(t["lon"], 2), tuple(t.get("field_types", []))) == task_key
            for t in triggered_tasks
        )
        if not already_queued:
            task = {
                "city": req.city,
                "lat": req.latitude,
                "lon": req.longitude,
                "priority": req.priority,
                "field_types": types_to_queue,
                "timestamp": time.time(),
            }
            if req.priority == "high":
                triggered_tasks.insert(0, task)
                current_task_interrupt.set()
            else:
                triggered_tasks.append(task)

    crawler_wakeup_event.set()
    return {
        "status": "success",
        "message": f"Trigger queued for {types_to_queue} with priority {req.priority}",
    }


def process_city_insights(city_name: str, lat: float, lon: float, field_types: list, is_high_priority: bool = False):
    for field_type in field_types:
        # Check if we should abort low-priority crawl due to a high-priority interrupt
        if not is_high_priority and current_task_interrupt.is_set():
            print(
                f"[crawler] Aborted insights generation for {city_name} due to high-priority interrupt.")
            break

        # Check if we should abort due to user activity (only for low priority crawler tasks)
        if not is_high_priority and (time.time() - get_last_activity() <= 60):
            print(
                f"[crawler] Aborted insights generation for {city_name} due to user activity.")
            break

        normalized_field_type = field_type.replace("-", "_")
        cache_key = f"{round(lat, 2)}_{round(lon, 2)}_{normalized_field_type.lower().strip()}"

        # 1. Fetch ML predictions to get the incoming signature
        ml_host = os.environ.get("ML_HOST", "localhost")
        ml_port = os.environ.get("ML_PORT", "8000")
        predict_url = f"http://{ml_host}:{ml_port}/api/ml/predict?latitude={lat}&longitude={lon}&background=true"

        try:
            resp = requests.get(predict_url, timeout=300)
            if resp.status_code != 200:
                print(
                    f"Failed to fetch ML predictions for {city_name}: HTTP {resp.status_code}")
                continue

            forecast_data = resp.json()
            ml_list = forecast_data.get("predictions", [])
            incoming_sig = get_forecast_signature(
                normalized_field_type, ml_list)

            # Record successful ML fetch
            record_city_ml_fetched(lat, lon)

            # 2. Check cache against incoming signature
            cached = get_cache(cache_key)
            if cached:
                cached_sig = cached.get("forecast_signature")
                if cached.get("status") == "generating":
                    # Lock is held by someone else, skip
                    continue
                if cached_sig == incoming_sig:
                    print(
                        f"Skipping background generation for {city_name} ({normalized_field_type}) - identical forecast signature.")
                    continue
                else:
                    # Invalidate stale cache
                    print(
                        f"Invalidating stale cache for {city_name} ({normalized_field_type}) - signature mismatch.")
                    delete_cache_key(cache_key)

            # 3. Try to reserve key lock
            if not reserve_cache_key(cache_key, reserved_by="background" if RUN_BACKGROUND_CRAWLER else "normal"):
                continue

            if not is_high_priority and current_task_interrupt.is_set():
                print(
                    f"[crawler] Aborting before LLM generation for {city_name} due to interrupt.")
                delete_cache_key(cache_key)
                break

            if not is_high_priority and (time.time() - get_last_activity() <= 60):
                print(
                    f"[crawler] Aborting before LLM generation for {city_name} due to user activity.")
                delete_cache_key(cache_key)
                break

            # 4. Generate insights
            insights = generate_insights_llm(
                city_name, normalized_field_type, ml_list)

            response_data = {
                "city": city_name,
                "latitude": lat,
                "longitude": lon,
                "type": normalized_field_type,
                "cached": False,
                "generated_at": _utcnow().strftime("%Y-%m-%d %H:%M:%S"),
                "insights": insights,
                "forecast_signature": incoming_sig
            }

            set_cache(cache_key, response_data)
            print(
                f"Successfully cached insights for {city_name} ({normalized_field_type}).")

        except Exception as e:
            print(f"Error in background generation for {city_name}: {e}")
            delete_cache_key(cache_key)

        # Sleep with sub-interval checks so low-priority tasks can abort quickly
        for _ in range(25):
            if not is_high_priority and current_task_interrupt.is_set():
                break
            time.sleep(0.1)


def background_crawler():
    time.sleep(15)  # Wait for initial start
    print("Background crawler thread started.")

    candidate_cities_files = [
        os.path.join(os.path.dirname(__file__), "training_cities.json"),
        "/app/training_cities.json",
        "/app/pretrained/training_cities.json",
        os.path.join(DB_DIR, "training_cities.json"),
    ]
    cities_file = next((p for p in candidate_cities_files if os.path.exists(p)), None)

    cities = []
    if cities_file:
        try:
            with open(cities_file, "r", encoding="utf-8") as f:
                cities = json.load(f)
            random.shuffle(cities)
        except Exception as e:
            print(f"Failed to load training cities from {cities_file}: {e}")
    else:
        print("Warning: training_cities.json not found. Idle crawler skipped (triggered tasks still processed).")

    field_types = _resolve_pod_field_types()
    print(f"[crawler] Pod configured to handle insight types: {field_types}")

    while True:
        try:
            # First check if there are any triggered tasks in the queue
            task_to_run = None
            with triggered_tasks_lock:
                if triggered_tasks:
                    task_to_run = triggered_tasks.pop(0)

            if task_to_run:
                is_high = task_to_run["priority"] == "high"
                if is_high:
                    current_task_interrupt.clear()

                city_name = task_to_run["city"]
                lat = task_to_run["lat"]
                lon = task_to_run["lon"]
                task_field_types = task_to_run.get("field_types") or field_types
                print(
                    f"[crawler] Processing triggered task: {city_name} ({lat}, {lon}) "
                    f"types={task_field_types} high_priority={is_high}")

                process_city_insights(
                    city_name, lat, lon, task_field_types, is_high_priority=is_high)
                continue

            # If we are a normal service, we only process triggered tasks.
            if not RUN_BACKGROUND_CRAWLER or not cities:
                crawler_wakeup_event.clear()
                crawler_wakeup_event.wait(10)
                continue

            # Standard background crawler loop
            # Check if user has been inactive for 60 seconds
            idle_time = time.time() - get_last_activity()
            if idle_time > 60:
                print(
                    f"System idle for {idle_time:.1f}s. Pre-generating background insights...")

                for city_info in cities:
                    # Check if a new triggered task arrived or user activity detected
                    if current_task_interrupt.is_set() or len(triggered_tasks) > 0 or time.time() - get_last_activity() <= 60:
                        break

                    city_name = city_info["name"]
                    lat = city_info["lat"]
                    lon = city_info["lon"]

                    # Fast skip check
                    if is_city_ml_fetched_recently(lat, lon, ttl_hours=24.0):
                        all_field_cached = all(
                            get_cache(
                                f"{round(lat, 2)}_{round(lon, 2)}_{ft.lower().strip()}")
                            for ft in field_types
                        )
                        if all_field_cached:
                            time.sleep(0.02)
                            continue

                    process_city_insights(
                        city_name, lat, lon, field_types, is_high_priority=False)

            # Sleep 10 seconds or until woken up by a trigger
            crawler_wakeup_event.clear()
            crawler_wakeup_event.wait(10)
        except Exception as e:
            print(f"Error in background crawler main loop: {e}")
            time.sleep(10)


def start_background_crawler():
    t = threading.Thread(target=background_crawler, daemon=True)
    t.start()


@app.post("/api/ai/activity")
def report_activity():
    update_last_activity()
    return {"status": "success"}


@app.post("/api/ai/insights")
def get_insights(
    city: str = Query(..., description="City name"),
    latitude: float = Query(..., ge=-90.0, le=90.0, description="Latitude"),
    longitude: float = Query(..., ge=-180.0, le=180.0, description="Longitude"),
    type: str = Query(
        "temperature", description="Weather field type: temperature, humidity, precipitation, wind_radiation"),
    forecast: ForecastData = None
):
    update_last_activity()

    if not forecast:
        raise HTTPException(
            status_code=400, detail="Forecast data must be provided in request body")

    # Validate and normalize insight type (prevents cache-key path traversal)
    normalized_type = normalize_insight_type(type)
    cache_key = f"{round(latitude, 2)}_{round(longitude, 2)}_{normalized_type}"

    # Pre-compute incoming signature from the forecast data
    ml_list = []
    if isinstance(forecast.ml, dict):
        ml_list = forecast.ml.get("predictions", [])
    elif isinstance(forecast.ml, list):
        ml_list = forecast.ml
    incoming_sig = get_forecast_signature(normalized_type, ml_list)

    # Phase 1: Check cache and poll if a background pod is already generating.
    # Wait up to 60 seconds total. On the first few attempts, also wait briefly
    # for a background pod to start (ml-service triggers all pods after forecast,
    # so a "generating" placeholder may appear shortly after the user searches).
    for attempt in range(60):
        cached_data = get_cache(cache_key)
        if cached_data:
            if cached_data.get("status") == "generating":
                # A background or normal pod is already working on this — wait for it
                time.sleep(1.0)
                continue

            # Completed result found — check if forecast signature matches
            cached_sig = cached_data.get("forecast_signature")
            if cached_sig == incoming_sig:
                print(
                    f"[get_insights] Cache HIT for {cache_key} (signature match)")
                return cached_data
            else:
                # Signature mismatch — stale cache, delete and regenerate
                print(
                    f"[get_insights] Cache STALE for {cache_key} (sig {cached_sig} != {incoming_sig})")
                delete_cache_key(cache_key)
                break
        else:
            # No cached data. On the first 5 attempts, wait 1s to see if a
            # triggered background pod starts generating (ml-service triggers
            # pods after forecast, but there's a short delay).
            if attempt < 5:
                time.sleep(1.0)
                continue
            break

    # Phase 2: Try to reserve the cache key so we generate it ourselves.
    # If another pod just reserved it (race condition), we poll for their result.
    if reserve_cache_key(cache_key, reserved_by="normal"):
        try:
            insights = generate_insights_llm(
                forecast.location, normalized_type, ml_list)

            response_data = {
                "city": forecast.location,
                "latitude": forecast.latitude,
                "longitude": forecast.longitude,
                "type": normalized_type,
                "cached": False,
                "generated_at": _utcnow().strftime("%Y-%m-%d %H:%M:%S"),
                "insights": insights,
                "forecast_signature": incoming_sig
            }

            set_cache(cache_key, response_data)
            print(
                f"[get_insights] Generated and cached insights for {cache_key}")
            return response_data
        except Exception as e:
            delete_cache_key(cache_key)
            raise e
    else:
        # Another pod (background crawler or parallel request) reserved the key.
        # Poll for completion rather than returning 202 immediately.
        print(
            f"[get_insights] Key {cache_key} reserved by another pod. Polling for result...")
        for wait_attempt in range(60):
            time.sleep(1.0)
            cached_data = get_cache(cache_key)
            if cached_data and cached_data.get("status") != "generating":
                print(
                    f"[get_insights] Got result from other pod for {cache_key} after {wait_attempt+1}s")
                return cached_data
        # Timed out — return 202 so frontend can continue polling
        return JSONResponse(
            status_code=202,
            content={
                "status": "generating",
                "message": "AI insights are being generated. Poll /api/ai/insights/status for completion.",
                "city": city,
                "type": normalized_type,
                "cache_key": cache_key,
            }
        )


@app.get("/api/ai/insights/status")
def get_insights_status(
    city: str = Query(...),
    latitude: float = Query(..., ge=-90.0, le=90.0),
    longitude: float = Query(..., ge=-180.0, le=180.0),
    type: str = Query("temperature"),
):
    """Lightweight poll endpoint — does NOT trigger generation, just checks cache."""
    update_last_activity()
    normalized_type = normalize_insight_type(type)
    cache_key = f"{round(latitude, 2)}_{round(longitude, 2)}_{normalized_type}"
    cached_data = get_cache(cache_key)
    if cached_data is None:
        return JSONResponse(status_code=404, content={"status": "not_found"})
    if cached_data.get("status") == "generating":
        return JSONResponse(status_code=202, content={"status": "generating"})
    return cached_data
