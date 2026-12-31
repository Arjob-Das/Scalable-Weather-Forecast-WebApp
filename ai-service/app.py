import math
import os
import sys
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Literal

import torch
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

# Configure Hugging Face home directory (respecting external override if set)
os.environ.setdefault("HF_HOME", "/app/cache")

# Prevent UTF-8 printing crash on Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# Single source of truth for background mode BEFORE setting PyTorch threads
RUN_BACKGROUND_CRAWLER = os.environ.get("RUN_BACKGROUND_CRAWLER", "false").lower() == "true"
_default_threads = 1 if RUN_BACKGROUND_CRAWLER else 2
_torch_threads = int(os.environ.get("TORCH_THREADS", str(_default_threads)))
torch.set_num_threads(_torch_threads)
print(f"[config] PyTorch threads={_torch_threads} (background={RUN_BACKGROUND_CRAWLER})")

MAX_ML_PREDICTIONS = 30
COORD_TOLERANCE_DEG = 0.05
INLINE_POLL_MAX_WAIT_SECONDS = float(os.environ.get("INLINE_POLL_MAX_WAIT_SECONDS", "10.0"))

# Import modular DB and LLM blocks
from db import (
    delete_cache_key,
    get_cache,
    get_configured_insight_types,
    init_db,
    insight_cache_key,
    normalize_insight_type,
    reserve_cache_key,
    set_cache,
    update_last_activity,
    utc_now,
)
from insights_generator import (
    _unavailable_response,
    generate_insights_llm,
    get_forecast_signature,
    get_gpu_status,
    sanitize_city_name,
)
from trigger_queue import enqueue_task, start_background_crawler


@asynccontextmanager
async def lifespan(app: FastAPI):
    update_last_activity()
    print("Starting crawler thread on startup...")
    start_background_crawler()
    yield


app = FastAPI(title="Scalable Weather App - AI Insights Service", lifespan=lifespan)

# Initialise database on startup
init_db()


@app.get("/health")
async def health_check():
    raw_type = os.environ.get("INSIGHT_TYPE")
    if raw_type and raw_type.strip():
        try:
            configured = normalize_insight_type(raw_type)
        except ValueError:
            configured = raw_type.strip()
    else:
        configured = "all"
    return {
        "status": "ok",
        "background_crawler": RUN_BACKGROUND_CRAWLER,
        "insight_type": configured,
        "gpu": get_gpu_status(),
    }


def _validate_insight_type(raw_type: str) -> str:
    try:
        return normalize_insight_type(raw_type)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


class ForecastData(BaseModel):
    location: str = Field(..., min_length=1, max_length=100)
    latitude: float = Field(..., ge=-90.0, le=90.0, allow_inf_nan=False)
    longitude: float = Field(..., ge=-180.0, le=180.0, allow_inf_nan=False)
    weather: Dict[str, Any] = Field(default_factory=dict)
    ml: Dict[str, Any] | List[Dict[str, Any]] = Field(default_factory=dict)

    @field_validator("ml")
    @classmethod
    def validate_ml_payload(cls, v: Any) -> Any:
        if isinstance(v, list):
            if len(v) > MAX_ML_PREDICTIONS:
                raise ValueError(f"ml predictions cannot exceed {MAX_ML_PREDICTIONS} entries")
            if not all(isinstance(item, dict) for item in v):
                raise ValueError("Each entry in ml predictions must be a JSON object")
            return v
        if isinstance(v, dict):
            if "predictions" in v:
                preds = v["predictions"]
                if not isinstance(preds, list):
                    raise ValueError("ml.predictions must be a list of JSON objects")
                if len(preds) > MAX_ML_PREDICTIONS:
                    raise ValueError(f"ml.predictions cannot exceed {MAX_ML_PREDICTIONS} entries")
                if not all(isinstance(item, dict) for item in preds):
                    raise ValueError("Each entry in ml.predictions must be a JSON object")
            return v
        raise ValueError("ml payload must be a JSON object or list of prediction objects")


class TriggerRequest(BaseModel):
    city: str = Field(..., min_length=1, max_length=100)
    latitude: float = Field(..., ge=-90.0, le=90.0, allow_inf_nan=False)
    longitude: float = Field(..., ge=-180.0, le=180.0, allow_inf_nan=False)
    priority: Literal["low", "high"] = "low"
    insight_type: str | None = Field(default=None, max_length=64)
    forecast_signature: str | None = Field(default=None, max_length=1024)


def _extract_validated_ml_list(ml_payload: Any) -> List[Dict[str, Any]]:
    """Extract and validate ml predictions list (defensive check for direct calls too)."""
    if isinstance(ml_payload, dict):
        if "predictions" not in ml_payload:
            return []
        preds = ml_payload["predictions"]
    elif isinstance(ml_payload, list):
        preds = ml_payload
    else:
        raise HTTPException(status_code=400, detail="Invalid ml payload shape")

    if not isinstance(preds, list):
        raise HTTPException(status_code=400, detail="ml.predictions must be a list of JSON objects")
    if len(preds) > MAX_ML_PREDICTIONS:
        raise HTTPException(
            status_code=400,
            detail=f"ml.predictions cannot exceed {MAX_ML_PREDICTIONS} entries",
        )
    if not all(isinstance(item, dict) for item in preds):
        raise HTTPException(
            status_code=400,
            detail="Each entry in ml.predictions must be a JSON object",
        )
    return preds


def _short_poll_for_result(
    cache_key: str,
    incoming_sig: str,
    max_wait_seconds: float | None = None,
) -> tuple[str, dict | None]:
    """
    Short, bounded inline poll while another worker is actively generating.

    Returns one of:
      ("hit", cached_data)       — completed with matching signature
      ("mismatch", cached_data)  — completed with different signature
      ("aborted", None)          — reservation disappeared (other worker aborted)
      ("generating", None)       — still generating when max_wait_seconds elapsed
    """
    budget = INLINE_POLL_MAX_WAIT_SECONDS if max_wait_seconds is None else max_wait_seconds
    deadline = time.monotonic() + max(0.0, budget)
    poll_wait = 0.5
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return ("generating", None)
        time.sleep(min(poll_wait, remaining))
        poll_wait = min(poll_wait * 1.5, 2.0)

        cached_data = get_cache(cache_key)
        if cached_data is None:
            return ("aborted", None)
        if cached_data.get("status") != "generating":
            if cached_data.get("forecast_signature") == incoming_sig:
                return ("hit", cached_data)
            return ("mismatch", cached_data)


@app.post("/api/ai/trigger")
def trigger_endpoint(req: TriggerRequest):
    safe_city = sanitize_city_name(req.city)
    if not RUN_BACKGROUND_CRAWLER and req.priority == "low":
        print(f"[trigger] Ignored low priority trigger for {safe_city} on normal pod")
        return {"status": "ignored", "reason": "normal_pod_ignores_low_priority"}

    try:
        configured_types = get_configured_insight_types()
    except ValueError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    if req.insight_type and req.insight_type.strip():
        requested_type = _validate_insight_type(req.insight_type)
        if requested_type not in configured_types:
            return {"status": "ignored", "reason": "insight_type_not_configured"}
        target_types = [requested_type]
    else:
        target_types = configured_types

    all_generating = True
    all_identical_or_generating = True
    any_identical = False

    for normalized_type in target_types:
        cache_key = insight_cache_key(req.latitude, req.longitude, normalized_type)
        cached_data = get_cache(cache_key)
        if not cached_data:
            all_generating = False
            all_identical_or_generating = False
            continue
        if cached_data.get("status") == "generating":
            continue

        all_generating = False
        cached_sig = cached_data.get("forecast_signature")
        if req.forecast_signature and cached_sig == req.forecast_signature:
            any_identical = True
        else:
            all_identical_or_generating = False
            if req.forecast_signature:
                print(
                    f"[trigger] Invalidation trigger for {safe_city} ({normalized_type}) "
                    f"- signature changed from {cached_sig} to {req.forecast_signature}"
                )

    if all_generating:
        print(f"[trigger] Ignored trigger for {safe_city} ({target_types}) - status is generating")
        return {"status": "ignored", "reason": "already_generating"}

    if all_identical_or_generating and any_identical:
        print(
            f"[trigger] Ignored trigger for {safe_city} ({target_types}) "
            f"- identical forecast signature: {req.forecast_signature}"
        )
        return {"status": "ignored", "reason": "identical_signature"}

    print(
        f"[trigger] Received trigger for {safe_city} ({req.latitude}, {req.longitude}) "
        f"with priority={req.priority}, insight_type={req.insight_type}"
    )
    enqueued = enqueue_task(
        safe_city,
        req.latitude,
        req.longitude,
        req.priority,
        insight_type=target_types[0] if len(target_types) == 1 else None,
    )
    if not enqueued:
        print(f"[trigger] Deduplicated or dropped trigger for {safe_city}")
        return {"status": "deduplicated", "message": "Trigger already queued recently"}

    return {"status": "success", "message": f"Trigger queued with priority {req.priority}"}


@app.post("/api/ai/activity")
def report_activity():
    update_last_activity()
    return {"status": "success"}


def _fallback_insights_payload(
    city: str,
    latitude: float,
    longitude: float,
    normalized_type: str,
    forecast_signature: str,
) -> Dict[str, Any]:
    return {
        "city": city,
        "latitude": latitude,
        "longitude": longitude,
        "type": normalized_type,
        "cached": False,
        "generated_at": utc_now().strftime("%Y-%m-%d %H:%M:%S"),
        "insights": _unavailable_response(),
        "forecast_signature": forecast_signature,
    }


@app.post("/api/ai/insights")
def get_insights(
    city: str = Query(..., min_length=1, max_length=100, description="City name"),
    latitude: float = Query(..., ge=-90.0, le=90.0, allow_inf_nan=False, description="Latitude"),
    longitude: float = Query(..., ge=-180.0, le=180.0, allow_inf_nan=False, description="Longitude"),
    type: str = Query("temperature", description="Weather field type: temperature, humidity, precipitation, wind_radiation"),
    forecast: ForecastData = None,
):
    update_last_activity()

    if not forecast:
        raise HTTPException(status_code=400, detail="Forecast data must be provided in request body")

    if not (
        math.isfinite(latitude)
        and math.isfinite(longitude)
        and math.isfinite(forecast.latitude)
        and math.isfinite(forecast.longitude)
    ):
        raise HTTPException(status_code=400, detail="Coordinates must be finite numbers")

    if (
        abs(forecast.latitude - latitude) > COORD_TOLERANCE_DEG
        or abs(forecast.longitude - longitude) > COORD_TOLERANCE_DEG
    ):
        raise HTTPException(
            status_code=400,
            detail=f"Body coordinates must match query coordinates within {COORD_TOLERANCE_DEG} degrees",
        )

    normalized_type = _validate_insight_type(type)
    cache_key = insight_cache_key(latitude, longitude, normalized_type)
    safe_city = sanitize_city_name(city)
    safe_location = sanitize_city_name(forecast.location)

    ml_list = _extract_validated_ml_list(forecast.ml)
    if not ml_list:
        return _fallback_insights_payload(
            safe_location, forecast.latitude, forecast.longitude, normalized_type, ""
        )

    incoming_sig = get_forecast_signature(normalized_type, ml_list)
    if not incoming_sig:
        return _fallback_insights_payload(
            safe_location, forecast.latitude, forecast.longitude, normalized_type, ""
        )

    # Fast cache check before attempting reservation
    cached_data = get_cache(cache_key)
    if cached_data and cached_data.get("status") != "generating":
        cached_sig = cached_data.get("forecast_signature")
        if cached_sig == incoming_sig:
            print(f"[get_insights] Cache HIT for {cache_key} (signature match)")
            return cached_data
        print(f"[get_insights] Cache STALE for {cache_key} (sig {cached_sig} != {incoming_sig})")

    # Single-pass reserve + at most ONE short bounded inline poll (never double-poll)
    already_polled = False
    for attempt in range(2):
        owner_token = uuid.uuid4().hex
        if reserve_cache_key(
            cache_key,
            reserved_by="normal",
            owner_token=owner_token,
            expected_sig=incoming_sig,
        ):
            try:
                insights = generate_insights_llm(safe_location, normalized_type, ml_list)
                response_data = {
                    "city": safe_location,
                    "latitude": forecast.latitude,
                    "longitude": forecast.longitude,
                    "type": normalized_type,
                    "cached": False,
                    "generated_at": utc_now().strftime("%Y-%m-%d %H:%M:%S"),
                    "insights": insights,
                    "forecast_signature": incoming_sig,
                }
                written = set_cache(cache_key, response_data, owner_token=owner_token)
                if not written:
                    print(
                        f"[get_insights] Cache write failed or lost ownership for {cache_key}; "
                        f"cleaning up reservation"
                    )
                    delete_cache_key(cache_key, owner_token=owner_token)
                else:
                    print(f"[get_insights] Generated and cached insights for {cache_key}")
                return response_data
            except Exception:
                delete_cache_key(cache_key, owner_token=owner_token)
                raise

        latest = get_cache(cache_key)
        if latest is not None and latest.get("status") != "generating":
            if latest.get("forecast_signature") == incoming_sig:
                print(f"[get_insights] Cache HIT after reservation check for {cache_key}")
                return latest
            if attempt == 0:
                continue
            return _fallback_insights_payload(
                safe_location, forecast.latitude, forecast.longitude, normalized_type, incoming_sig
            )

        if latest is None:
            if attempt == 0:
                continue
            return _fallback_insights_payload(
                safe_location, forecast.latitude, forecast.longitude, normalized_type, incoming_sig
            )

        # latest.get("status") == "generating"
        if already_polled:
            break

        already_polled = True
        print(f"[get_insights] Key {cache_key} reserved by another pod. Short-polling for result...")
        outcome, polled_data = _short_poll_for_result(cache_key, incoming_sig)
        if outcome == "hit":
            print(f"[get_insights] Got result from other pod for {cache_key}")
            return polled_data
        if outcome == "aborted":
            print(f"[get_insights] Other pod aborted generation for {cache_key}; retrying reservation once")
            continue
        if outcome == "mismatch":
            print(
                f"[get_insights] Polled result for {cache_key} has mismatched signature "
                f"({polled_data.get('forecast_signature')} != {incoming_sig}); returning fallback response"
            )
            return _fallback_insights_payload(
                safe_location, forecast.latitude, forecast.longitude, normalized_type, incoming_sig
            )
        break

    return JSONResponse(
        status_code=202,
        content={
            "status": "generating",
            "message": "AI insights are being generated. Poll /api/ai/insights/status for completion.",
            "city": safe_city,
            "type": normalized_type,
            "cache_key": cache_key,
        },
    )


@app.get("/api/ai/insights/status")
def get_insights_status(
    city: str = Query(..., min_length=1, max_length=100),
    latitude: float = Query(..., ge=-90.0, le=90.0, allow_inf_nan=False),
    longitude: float = Query(..., ge=-180.0, le=180.0, allow_inf_nan=False),
    type: str = Query("temperature"),
):
    update_last_activity()
    normalized_type = _validate_insight_type(type)
    cache_key = insight_cache_key(latitude, longitude, normalized_type)
    cached_data = get_cache(cache_key)
    if cached_data is None:
        return JSONResponse(status_code=404, content={"status": "not_found"})
    if cached_data.get("status") == "generating":
        return JSONResponse(status_code=202, content={"status": "generating"})
    return cached_data


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8010, reload=True)
