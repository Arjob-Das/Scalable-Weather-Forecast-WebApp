"""
trigger_queue.py — Trigger queue and background crawler for ai-service
========================================================================

Extracted from app.py to keep the FastAPI application layer thin.
Contains:
  - Trigger queue state & priority-aware deduplication
  - process_city_insights()   — single city processing
  - background_crawler()      — the long-running crawler loop
  - start_background_crawler()— startup helper
"""

import json
import os
import random
import threading
import time
import uuid

import requests

from db import (
    _parse_created_at,
    coord_key,
    delete_cache_key,
    get_cache,
    get_configured_insight_types,
    get_last_activity,
    heartbeat_city,
    insight_cache_key,
    is_city_ml_fetched_recently,
    mark_outdated_cities,
    normalize_insight_type,
    record_city_ml_fetched,
    release_city,
    reserve_cache_key,
    set_cache,
    try_claim_city,
    utc_now,
)
from insights_generator import generate_insights_llm, get_forecast_signature

# ------------------------------------------------------------------ #
# Pod identity & configuration
# ------------------------------------------------------------------ #

POD_ID = os.environ.get("POD_ID", os.environ.get("HOSTNAME", "unknown"))
RUN_BACKGROUND_CRAWLER = os.environ.get("RUN_BACKGROUND_CRAWLER", "false").lower() == "true"

MAX_QUEUE_SIZE = 200
DEDUP_TTL_SECONDS = 30.0

# ------------------------------------------------------------------ #
# Queue state (shared across the FastAPI process)
# ------------------------------------------------------------------ #

triggered_tasks: list = []
triggered_tasks_lock = threading.Lock()
queue_condition = threading.Condition(triggered_tasks_lock)
current_task_interrupt = threading.Event()

# Map (coord_key, insight_types_tuple_or_none) -> (expiry_monotonic, priority) for priority-aware deduplication
_recent_queue_keys: dict[tuple[str, tuple[str, ...] | None], tuple[float, str]] = {}


def enqueue_task(
    city: str,
    lat: float,
    lon: float,
    priority: str = "low",
    insight_type: str | None = None,
) -> bool:
    """
    Add a task to the queue. Returns True if enqueued, False if deduplicated or full.

    Uses a monotonic-timestamp dict pruned on insert (spawning zero timer threads),
    allows 'high' priority to supersede an existing 'low' priority entry, caps queue
    length at MAX_QUEUE_SIZE, and notifies the crawler via queue_condition.
    """
    if priority not in ("low", "high"):
        raise ValueError(f"Invalid priority '{priority}'. Must be 'low' or 'high'.")

    normalized_insight_type = (
        normalize_insight_type(insight_type)
        if insight_type and insight_type.strip()
        else None
    )
    insight_types = [normalized_insight_type] if normalized_insight_type else None
    dedup_key = (coord_key(lat, lon), tuple(insight_types) if insight_types else None)
    now_mono = time.monotonic()

    with queue_condition:
        # Prune expired dedup entries lazily on insert
        expired = [k for k, (exp, _prio) in _recent_queue_keys.items() if exp <= now_mono]
        for k in expired:
            del _recent_queue_keys[k]

        existing = _recent_queue_keys.get(dedup_key)
        if existing is not None:
            _exp, existing_prio = existing
            # Allow 'high' priority to supersede 'low' priority
            if not (priority == "high" and existing_prio == "low"):
                return False
            # Remove only the matching queued low-priority copy before promoting to high
            triggered_tasks[:] = [
                t
                for t in triggered_tasks
                if (coord_key(t["lat"], t["lon"]), tuple(t["insight_types"]) if t.get("insight_types") else None)
                != dedup_key
            ]

        # Enforce queue capacity limit
        if len(triggered_tasks) >= MAX_QUEUE_SIZE:
            if priority == "high":
                low_idx = next(
                    (
                        i
                        for i in range(len(triggered_tasks) - 1, -1, -1)
                        if triggered_tasks[i]["priority"] == "low"
                    ),
                    None,
                )
                if low_idx is not None:
                    evicted = triggered_tasks.pop(low_idx)
                    evicted_key = (
                        coord_key(evicted["lat"], evicted["lon"]),
                        tuple(evicted["insight_types"]) if evicted.get("insight_types") else None,
                    )
                    _recent_queue_keys.pop(evicted_key, None)
                else:
                    print(
                        f"[trigger] Queue full ({MAX_QUEUE_SIZE} high-priority tasks); "
                        f"dropping trigger for {city}"
                    )
                    return False
            else:
                print(
                    f"[trigger] Queue full ({MAX_QUEUE_SIZE}); "
                    f"dropping low-priority trigger for {city}"
                )
                return False

        task = {
            "city": city,
            "lat": lat,
            "lon": lon,
            "priority": priority,
            "insight_types": insight_types,
            "timestamp": time.time(),
        }
        if priority == "high":
            insert_idx = 0
            while (
                insert_idx < len(triggered_tasks)
                and triggered_tasks[insert_idx]["priority"] == "high"
            ):
                insert_idx += 1
            triggered_tasks.insert(insert_idx, task)
            current_task_interrupt.set()
        else:
            triggered_tasks.append(task)

        _recent_queue_keys[dedup_key] = (now_mono + DEDUP_TTL_SECONDS, priority)
        queue_condition.notify_all()
        return True


# ------------------------------------------------------------------ #
# Training cities loader & freshness checks
# ------------------------------------------------------------------ #


def _load_training_cities() -> list:
    """Load training cities, preferring mounted /app/pretrained/training_cities.json."""
    candidate_cities_files = [
        "/app/pretrained/training_cities.json",
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "training_cities.json"),
        "/app/training_cities.json",
    ]
    cities_file = next((p for p in candidate_cities_files if os.path.exists(p)), None)
    if not cities_file:
        print(
            "Warning: training_cities.json not found. "
            "Background city pre-generation skipped; triggered tasks will still be serviced."
        )
        return []
    try:
        with open(cities_file, "r", encoding="utf-8") as f:
            cities = json.load(f)
        if not isinstance(cities, list):
            print(f"Warning: {cities_file} did not contain a JSON list.")
            return []
        random.shuffle(cities)
        return cities
    except Exception as e:
        print(
            f"Failed to load training cities from {cities_file}: {e}. "
            "Background city pre-generation skipped; triggered tasks will still be serviced."
        )
        return []


def _is_field_fresh_and_cached(
    lat: float,
    lon: float,
    field_type: str,
    ttl_hours: float = 24.0,
) -> bool:
    """
    Return True only if this specific (lat, lon, field_type) was fetched recently
    AND has a non-generating cached entry younger than ttl_hours.
    """
    normalized_type = normalize_insight_type(field_type)
    if not is_city_ml_fetched_recently(lat, lon, ttl_hours=ttl_hours, field_type=normalized_type):
        return False
    cached = get_cache(insight_cache_key(lat, lon, normalized_type))
    if not cached or cached.get("status") == "generating":
        return False
    ts = _parse_created_at(cached.get("updated_at") or cached.get("generated_at"))
    if ts is None:
        return False
    return (utc_now() - ts).total_seconds() < ttl_hours * 3600


# ------------------------------------------------------------------ #
# City processing
# ------------------------------------------------------------------ #


def _fetch_ml_predictions(city_name: str, lat: float, lon: float) -> list | None:
    """Fetch ML predictions once for a city across all configured field types."""
    ml_host = os.environ.get("ML_HOST", "localhost")
    ml_port = os.environ.get("ML_PORT", "8000")
    predict_url = f"http://{ml_host}:{ml_port}/api/ml/predict"

    resp = requests.get(
        predict_url,
        params={"latitude": lat, "longitude": lon, "background": "true"},
        timeout=300,
    )
    if resp.status_code != 200:
        print(f"Failed to fetch ML predictions for {city_name}: HTTP {resp.status_code}")
        return None

    forecast_data = resp.json()
    ml_list = forecast_data.get("predictions", []) if isinstance(forecast_data, dict) else []
    if not isinstance(ml_list, list) or not ml_list or not all(isinstance(d, dict) for d in ml_list):
        print(f"Empty or malformed ML predictions returned for {city_name}.")
        return None
    return ml_list


def process_city_insights(
    city_name: str,
    lat: float,
    lon: float,
    field_types: list,
    is_high_priority: bool = False,
    force_reclaim: bool = False,
) -> bool:
    """Process insight generation for one city across its configured field types."""
    did_work = False
    normalized_fields = [normalize_insight_type(ft) for ft in field_types]
    ml_list = None
    ml_fetched = False

    for normalized_field_type in normalized_fields:
        # Only interrupt low-priority tasks so a second high-priority trigger never drops an active one
        if not is_high_priority and current_task_interrupt.is_set():
            print(f"[crawler] Aborted insights generation for {city_name} due to high-priority interrupt.")
            break

        # Check if we should abort due to user activity (only for low-priority tasks)
        if not is_high_priority and (time.time() - get_last_activity() <= 60):
            print(f"[crawler] Aborted insights generation for {city_name} due to user activity.")
            break

        cache_key = insight_cache_key(lat, lon, normalized_field_type)

        # 0. Distributed city lock — prevent duplicate work across pods
        if not try_claim_city(cache_key, pod_id=POD_ID, force_reclaim=force_reclaim):
            print(f"[crawler] Skipping {city_name} ({normalized_field_type}) — locked or completed.")
            continue

        reserved = False
        owner_token = uuid.uuid4().hex

        try:
            # 1. Fetch ML predictions lazily ONCE per city across all field_types
            if not ml_fetched:
                ml_list = _fetch_ml_predictions(city_name, lat, lon)
                ml_fetched = True
            if not ml_list:
                release_city(cache_key, status="pending", pod_id=POD_ID)
                break

            incoming_sig = get_forecast_signature(normalized_field_type, ml_list)
            if not incoming_sig:
                print(
                    f"[crawler] Empty/invalid forecast signature for {city_name} "
                    f"({normalized_field_type}); skipping without modifying cache."
                )
                release_city(cache_key, status="pending", pod_id=POD_ID)
                continue

            # 2. Check cache against incoming signature
            cached = get_cache(cache_key)
            if cached:
                if cached.get("status") == "generating":
                    # Active reservation held by someone else; release lock as pending
                    release_city(cache_key, status="pending", pod_id=POD_ID)
                    continue
                if cached.get("forecast_signature") == incoming_sig:
                    print(
                        f"Skipping background generation for {city_name} ({normalized_field_type}) "
                        f"- identical forecast signature."
                    )
                    record_city_ml_fetched(lat, lon, field_type=normalized_field_type)
                    release_city(cache_key, status="completed", pod_id=POD_ID)
                    continue

            # 3. Atomically reserve key (replaces expired or mismatched-signature entries in one txn)
            reserved_by = "background" if RUN_BACKGROUND_CRAWLER else "normal"
            if not reserve_cache_key(
                cache_key,
                reserved_by=reserved_by,
                owner_token=owner_token,
                expected_sig=incoming_sig,
            ):
                latest = get_cache(cache_key)
                if (
                    latest
                    and latest.get("status") != "generating"
                    and latest.get("forecast_signature") == incoming_sig
                ):
                    record_city_ml_fetched(lat, lon, field_type=normalized_field_type)
                    release_city(cache_key, status="completed", pod_id=POD_ID)
                else:
                    release_city(cache_key, status="pending", pod_id=POD_ID)
                continue
            reserved = True

            if not is_high_priority and current_task_interrupt.is_set():
                print(f"[crawler] Aborting before LLM generation for {city_name} due to interrupt.")
                delete_cache_key(cache_key, owner_token=owner_token)
                release_city(cache_key, status="pending", pod_id=POD_ID)
                break

            if not is_high_priority and (time.time() - get_last_activity() <= 60):
                print(f"[crawler] Aborting before LLM generation for {city_name} due to user activity.")
                delete_cache_key(cache_key, owner_token=owner_token)
                release_city(cache_key, status="pending", pod_id=POD_ID)
                break

            # Heartbeat while generating (prevents stale-lock reclaim)
            heartbeat_city(cache_key, pod_id=POD_ID)

            # 4. Generate insights
            insights = generate_insights_llm(city_name, normalized_field_type, ml_list)

            response_data = {
                "city": city_name,
                "latitude": lat,
                "longitude": lon,
                "type": normalized_field_type,
                "cached": False,
                "generated_at": utc_now().strftime("%Y-%m-%d %H:%M:%S"),
                "insights": insights,
                "forecast_signature": incoming_sig,
            }

            written = set_cache(cache_key, response_data, owner_token=owner_token)
            if not written:
                print(
                    f"[crawler] Cache write failed or lost ownership for {city_name} "
                    f"({normalized_field_type}); cleaning up reservation."
                )
                delete_cache_key(cache_key, owner_token=owner_token)
                release_city(cache_key, status="pending", pod_id=POD_ID)
            else:
                did_work = True
                record_city_ml_fetched(lat, lon, field_type=normalized_field_type)
                release_city(cache_key, status="completed", pod_id=POD_ID)
                print(f"Successfully cached insights for {city_name} ({normalized_field_type}).")

        except Exception as e:
            print(f"Error in background generation for {city_name}: {e}")
            if reserved:
                delete_cache_key(cache_key, owner_token=owner_token)
            release_city(cache_key, status="pending", pod_id=POD_ID)
            if not ml_fetched:
                break

        # Sleep with sub-interval checks so low-priority tasks can abort quickly
        for _ in range(25):
            if not is_high_priority and current_task_interrupt.is_set():
                break
            time.sleep(0.1)

    return did_work


# ------------------------------------------------------------------ #
# Background crawler loop
# ------------------------------------------------------------------ #

# Exponential backoff state for idle loop
_idle_backoff = 10.0
_IDLE_BACKOFF_MAX = 60.0


def background_crawler():
    global _idle_backoff

    time.sleep(15)  # Wait for initial start
    print("Background crawler thread started.")

    # Normalize & validate INSIGHT_TYPE configuration
    try:
        field_types = get_configured_insight_types()
    except ValueError as exc:
        print(f"[crawler] Invalid INSIGHT_TYPE configuration; crawler exiting: {exc}")
        return
    if len(field_types) == 1:
        print(f"[crawler] Pod configured to handle ONLY insight type: {field_types[0]}")
    else:
        print(f"[crawler] Pod configured to handle ALL insight types: {field_types}")

    while True:
        try:
            # Atomically check/pop triggered tasks or wait on normal pods (no lost wakeups)
            task_to_run = None
            with queue_condition:
                if not triggered_tasks and not RUN_BACKGROUND_CRAWLER:
                    queue_condition.wait(timeout=10.0)
                if triggered_tasks:
                    task_to_run = triggered_tasks.pop(0)
                    if not any(t["priority"] == "high" for t in triggered_tasks):
                        current_task_interrupt.clear()

            if task_to_run:
                _idle_backoff = 10.0  # Reset backoff when there's work
                is_high = task_to_run["priority"] == "high"
                city_name = task_to_run["city"]
                lat = task_to_run["lat"]
                lon = task_to_run["lon"]
                print(
                    f"[crawler] Processing triggered task: {city_name} ({lat}, {lon}) "
                    f"with high_priority={is_high}"
                )
                process_city_insights(
                    city_name,
                    lat,
                    lon,
                    task_to_run.get("insight_types") or field_types,
                    is_high_priority=is_high,
                    force_reclaim=True,
                )
                continue

            # Normal pods only service triggered tasks
            if not RUN_BACKGROUND_CRAWLER:
                continue

            # Standard background crawler loop
            processed_any = False
            idle_time = time.time() - get_last_activity()
            if idle_time > 60:
                print(f"System idle for {idle_time:.1f}s. Pre-generating background insights...")

                # Refresh outdated city lock entries and reload cities each crawl cycle
                mark_outdated_cities()
                cities = _load_training_cities()

                for city_info in cities:
                    with queue_condition:
                        has_pending_triggers = len(triggered_tasks) > 0
                    if (
                        current_task_interrupt.is_set()
                        or has_pending_triggers
                        or time.time() - get_last_activity() <= 60
                    ):
                        break

                    lat = city_info.get("lat")
                    lon = city_info.get("lon")
                    if lat is None or lon is None:
                        continue
                    city_name = city_info.get("name") or f"City_{coord_key(lat, lon)}"

                    # Scoped fast-skip check per (lat, lon, field_type) + non-generating fresh cache
                    if all(_is_field_fresh_and_cached(lat, lon, ft, ttl_hours=24.0) for ft in field_types):
                        time.sleep(0.02)
                        continue

                    did_work = process_city_insights(
                        city_name,
                        lat,
                        lon,
                        field_types,
                        is_high_priority=False,
                        force_reclaim=False,
                    )
                    processed_any = processed_any or did_work

            if processed_any:
                _idle_backoff = 10.0  # Reset only when work was actually performed
            else:
                # Exponential backoff wait under queue_condition (zero lost wakeups)
                with queue_condition:
                    if not triggered_tasks:
                        queue_condition.wait(timeout=_idle_backoff)
                _idle_backoff = min(_idle_backoff * 1.5, _IDLE_BACKOFF_MAX)
        except Exception as e:
            print(f"Error in background crawler main loop: {e}")
            time.sleep(10)


def start_background_crawler():
    t = threading.Thread(target=background_crawler, daemon=True)
    t.start()
