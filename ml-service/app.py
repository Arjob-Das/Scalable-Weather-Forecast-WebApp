import logging
import math
import os
import re
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, Field
import numpy as np
import pandas as pd
import model
import ml_lock
from config import ALLOWED_CHART_TYPES, coord_key, resolve_pretrained_file

logger = logging.getLogger("ml_service")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Initialize lock DB for distributed coordination
    ml_lock.init_lock_db()

    role = os.environ.get("ML_SERVICE_ROLE", "active")
    if role == "background":
        print("[config] Starting background crawler on ml-service-background pod...")
        start_background_crawler()
    else:
        print("[config] ml-service role is 'active', background crawler disabled.")
    yield


app = FastAPI(title="Weather ML Prediction Service", version="1.1.0", lifespan=lifespan)

def _wildcard_origin_to_regex(pattern: str) -> str:
    """Convert a wildcard CORS origin pattern (including Spring-style ':*') to a regex fragment."""
    if pattern.endswith(":*"):
        host_part = pattern[:-2]
        host_regex = r"[^/@:]+".join(re.escape(part) for part in host_part.split("*"))
        return f"{host_regex}(?::\\d+)?"
    return r"[^/@:]+".join(re.escape(part) for part in pattern.split("*"))


def _parse_cors_origins(raw_origins: str) -> tuple[list[str], str | None, bool]:
    """Parse CORS_ALLOWED_ORIGINS into (allow_origins, allow_origin_regex, allow_credentials)."""
    entries = [o.strip() for o in raw_origins.split(",") if o.strip()]
    exact_origins: list[str] = []
    wildcard_patterns: list[str] = []
    for origin in entries:
        if "*" in origin and origin != "*":
            wildcard_patterns.append(origin)
        else:
            exact_origins.append(origin)

    allow_origin_regex = None
    if wildcard_patterns:
        allow_origin_regex = (
            "^(?:" + "|".join(_wildcard_origin_to_regex(p) for p in wildcard_patterns) + ")$"
        )
        re.compile(allow_origin_regex)

    has_wildcard = ("*" in exact_origins) or bool(wildcard_patterns)
    allow_credentials = bool(exact_origins) and not has_wildcard
    return exact_origins, allow_origin_regex, allow_credentials


# Enable CORS (never combine wildcard origin/pattern with allow_credentials=True)
_cors_origins, _cors_origin_regex, _cors_allow_credentials = _parse_cors_origins(
    os.environ.get("CORS_ALLOWED_ORIGINS", "*")
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_origin_regex=_cors_origin_regex,
    allow_credentials=_cors_allow_credentials,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


class TrainRequest(BaseModel):
    latitude: float = Field(..., ge=-90.0, le=90.0)
    longitude: float = Field(..., ge=-180.0, le=180.0)


@app.get("/health")
async def health_check():
    with model._model_load_lock:
        model_loaded = model.GLOBAL_MODEL is not None
        scaler_loaded = model.SCALER is not None
    return {
        "status": "ok",
        "model_loaded": model_loaded,
        "scaler_loaded": scaler_loaded,
        "role": os.environ.get("ML_SERVICE_ROLE", "active"),
        "gpu": model.get_gpu_status(),
    }


@app.get("/ready")
async def readiness_check():
    with model._model_load_lock:
        model_loaded = model.GLOBAL_MODEL is not None
        scaler_loaded = model.SCALER is not None
    ready = model_loaded and scaler_loaded
    return JSONResponse(
        status_code=200 if ready else 503,
        content={
            "status": "ready" if ready else "not_ready",
            "model_loaded": model_loaded,
            "scaler_loaded": scaler_loaded,
            "role": os.environ.get("ML_SERVICE_ROLE", "active"),
            "gpu": model.get_gpu_status(),
        },
    )


@app.post("/api/ml/train")
def train_endpoint(req: TrainRequest):
    try:
        mse, r2 = model.train_model(req.latitude, req.longitude)
        return {
            "status": "success",
            "message": "Model trained successfully",
            "metrics": {
                "mse": mse,
                "r2": r2
            }
        }
    except Exception:
        logger.exception("Error in /api/ml/train for (%s, %s)", req.latitude, req.longitude)
        raise HTTPException(status_code=500, detail="Internal error during model training.")


def _sanitize_json_value(v):
    """Map NaN/NaT/non-finite floats to None and convert numpy scalars for JSON compliance."""
    if v is None:
        return None
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        fv = float(v)
        return fv if math.isfinite(fv) else None
    if pd.isna(v):
        return None
    return v


@app.get("/api/ml/predict")
def predict_endpoint(
    latitude: float = Query(..., ge=-90.0, le=90.0, description="Latitude of location"),
    longitude: float = Query(..., ge=-180.0, le=180.0, description="Longitude of location"),
    background: bool = Query(False, description="Whether this is a background pre-training request")
):
    try:
        df_pred = model.make_predictions(latitude, longitude, background=background)
        # Convert date to string format for JSON response
        df_pred["date"] = df_pred["date"].dt.strftime("%Y-%m-%d")

        # Replace NaN/NaT and non-finite floats with None for JSON compliance (using dictionary comprehension to avoid pandas dtype coercion)
        results = [{k: _sanitize_json_value(v) for k, v in r.items()} for r in df_pred.to_dict(orient="records")]

        # Load recent 14 days of history to send to frontend for interactive charts
        history_results = []
        hist_path = model.get_data_path(latitude, longitude) + ".hist"
        if os.path.exists(hist_path):
            try:
                df_hist = pd.read_csv(hist_path)
                if not df_hist.empty and "date" in df_hist.columns:
                    # Take last 14 days
                    df_hist_recent = df_hist.tail(14).copy()
                    df_hist_recent["date"] = pd.to_datetime(df_hist_recent["date"]).dt.strftime("%Y-%m-%d")
                    history_results = [{k: _sanitize_json_value(v) for k, v in r.items()} for r in df_hist_recent.to_dict(orient="records")]
            except (OSError, pd.errors.EmptyDataError, ValueError, KeyError) as hist_err:
                logger.warning("Failed to read cached history %s: %s", hist_path, hist_err)

        return {
            "latitude": latitude,
            "longitude": longitude,
            "predictions": results,
            "history": history_results
        }
    except Exception:
        logger.exception("Error in /api/ml/predict for (%s, %s)", latitude, longitude)
        raise HTTPException(status_code=500, detail="Internal error generating weather predictions.")


@app.get("/api/ml/chart")
def chart_endpoint(
    latitude: float = Query(..., ge=-90.0, le=90.0, description="Latitude of location"),
    longitude: float = Query(..., ge=-180.0, le=180.0, description="Longitude of location"),
    chart_type: str = Query("temperature", description="Type of chart to generate: temperature, humidity, precipitation, wind_radiation")
):
    normalized_chart_type = chart_type.replace("-", "_").lower().strip()
    if normalized_chart_type not in ALLOWED_CHART_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid chart_type '{chart_type}'. Allowed values: {sorted(ALLOWED_CHART_TYPES)}"
        )
    try:
        # Render chart PNG directly in memory to avoid unbounded disk accumulation and file lock races
        png_bytes = model.generate_forecast_chart(
            latitude, longitude, save_path=None, chart_type=normalized_chart_type
        )
        if not png_bytes:
            raise HTTPException(
                status_code=500, detail="Failed to generate chart"
            )

        return Response(content=png_bytes, media_type="image/png")
    except HTTPException:
        raise
    except Exception:
        logger.exception("Error in /api/ml/chart for (%s, %s, %s)", latitude, longitude, normalized_chart_type)
        raise HTTPException(status_code=500, detail="Internal error generating forecast chart.")


@app.post("/api/ml/retrain-new-city")
def retrain_new_city_endpoint(req: TrainRequest):
    """
    Explicitly trigger a full global model retraining to incorporate a new city.
    Retraining runs in the background — the endpoint returns immediately.
    The new city's data will be included in the next run of train_local.py.

    Use GET /api/ml/retrain-status to check whether retraining is in progress.
    """
    if os.environ.get("ML_SERVICE_ROLE", "active") == "background":
        raise HTTPException(
            status_code=409,
            detail="New-city retraining is disabled on read-only background ml-service pods.",
        )
    try:
        is_known = model._is_known_city(req.latitude, req.longitude)
        started = model.trigger_new_city_retrain(req.latitude, req.longitude)
        if not started:
            raise HTTPException(
                status_code=409,
                detail="Global model retraining is already in progress.",
            )
        return {
            "status": "accepted",
            "message": (
                "Full retraining started in background for new city."
                if not is_known else
                "City is already in training set; retraining triggered anyway."
            ),
            "latitude": req.latitude,
            "longitude": req.longitude,
        }
    except HTTPException:
        raise
    except Exception:
        logger.exception("Error in /api/ml/retrain-new-city for (%s, %s)", req.latitude, req.longitude)
        raise HTTPException(status_code=500, detail="Internal error triggering model retraining.")


@app.get("/api/ml/retrain-status")
def retrain_status_endpoint():
    """
    Returns whether a background retraining job is currently running.
    """
    is_running = model._retrain_lock.locked()
    return {
        "retraining_in_progress": is_running,
        "message": (
            "Global model retraining is currently running in the background."
            if is_running else
            "No retraining in progress."
        ),
    }


def start_background_crawler():
    import threading
    import time
    import json

    def run_crawler():
        time.sleep(15)  # Wait for service to initialize
        print("[ml-crawler] Background prediction crawler thread started.")

        last_model_mtime = 0.0
        resolved_model_path = resolve_pretrained_file("global_weather_model.pth")
        if os.path.exists(resolved_model_path):
            try:
                last_model_mtime = os.path.getmtime(resolved_model_path)
            except OSError:
                last_model_mtime = 0.0

        pod_id = os.environ.get("POD_ID", os.environ.get("HOSTNAME", "unknown"))

        while True:
            try:
                # Check if global model weights were updated
                resolved_model_path = resolve_pretrained_file("global_weather_model.pth")
                if os.path.exists(resolved_model_path):
                    try:
                        current_mtime = os.path.getmtime(resolved_model_path)
                    except OSError:
                        current_mtime = last_model_mtime
                    if current_mtime > last_model_mtime:
                        print("[ml-crawler] Detected updated global model weights. Reloading model...")
                        try:
                            if model.load_pretrained_model():
                                last_model_mtime = current_mtime
                            else:
                                print("[ml-crawler] Global model reload failed; will retry on next iteration.")
                        except Exception as ex:
                            print(f"[ml-crawler] Failed to reload global model: {ex}")

                # Refresh outdated city lock entries at the start of each iteration
                ml_lock.mark_outdated_cities()

                # Re-resolve training_cities.json on every iteration (retries instead of exiting)
                cities_path = resolve_pretrained_file("training_cities.json")
                if not os.path.exists(cities_path):
                    print(f"[ml-crawler] Warning: training cities index not found at {cities_path}; retrying...")
                    time.sleep(30.0)
                    continue

                cities = []
                try:
                    with open(cities_path, "r", encoding="utf-8") as f:
                        cities = json.load(f)
                except Exception as e:
                    print(f"[ml-crawler] Failed to load cities from index: {e}")
                    time.sleep(10.0)
                    continue

                for city in cities:
                    lat = city.get("lat")
                    lon = city.get("lon")
                    name = city.get("name", "Unknown")
                    if lat is None or lon is None:
                        continue

                    ck = coord_key(lat, lon)

                    # Distributed city lock — skip if another pod is working on it
                    if not ml_lock.try_claim_city(ck, pod_id=pod_id):
                        time.sleep(0.05)
                        continue

                    ran_update = False
                    try:
                        pred_path = model.get_data_path(lat, lon) + ".pred"
                        needs_update = not model.is_file_fresh(pred_path, max_age_seconds=86400)

                        if needs_update:
                            ran_update = True
                            print(f"[ml-crawler] City {name} ({lat}, {lon}) prediction is missing or stale. Updating...")
                            # Run prediction pipeline (scrapes history, fine-tunes if miss, saves predictions, triggers AI background)
                            model.make_predictions(lat, lon, background=True, force_refresh=True, lock_held=True)
                            print(f"[ml-crawler] Successfully updated predictions for {name} ({lat}, {lon}).")
                            ml_lock.release_city(ck, status="completed", pod_id=pod_id)
                        else:
                            # Prediction is fresh — mark as completed
                            ml_lock.release_city(ck, status="completed", pod_id=pod_id)
                    except Exception as ex:
                        print(f"[ml-crawler] Error updating predictions for {name} ({lat}, {lon}): {ex}")
                        ml_lock.release_city(ck, status="pending", pod_id=pod_id)

                    # Sleep 15 seconds after update to respect API limits and reduce CPU contention
                    time.sleep(15.0 if ran_update else 0.05)
            except Exception as e:
                print(f"[ml-crawler] Loop error: {e}")

            # Sleep 60 seconds before scanning cities again
            time.sleep(60.0)

    t = threading.Thread(target=run_crawler, daemon=True, name="ml-bg-crawler")
    t.start()


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
