from contextlib import asynccontextmanager
import json
import os
import threading
import time

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

import model


def start_background_crawler():
    def run_crawler():
        time.sleep(15)  # Wait for service to initialize
        print("[ml-crawler] Background prediction crawler thread started.")
        cities_path = model.resolve_pretrained_file("training_cities.json")
        if not os.path.exists(cities_path):
            print(f"[ml-crawler] Error: training cities index not found at {cities_path}")
            return

        last_model_mtime = 0.0
        model_path = model.resolve_pretrained_file("global_weather_model.pth")
        if os.path.exists(model_path):
            last_model_mtime = os.path.getmtime(model_path)

        while True:
            try:
                model_path = model.resolve_pretrained_file("global_weather_model.pth")
                if os.path.exists(model_path):
                    current_mtime = os.path.getmtime(model_path)
                    if current_mtime > last_model_mtime:
                        print("[ml-crawler] Detected updated global model weights. Reloading model...")
                        try:
                            model.load_pretrained_model()
                            last_model_mtime = current_mtime
                        except Exception as ex:
                            print(f"[ml-crawler] Failed to reload global model: {ex}")

                cities_path = model.resolve_pretrained_file("training_cities.json")
                try:
                    with open(cities_path, "r", encoding="utf-8") as f:
                        cities = json.load(f)
                except Exception as e:
                    print(f"[ml-crawler] Failed to load cities from index: {e}")
                    time.sleep(10)
                    continue

                for city in cities:
                    lat = city.get("lat")
                    lon = city.get("lon")
                    name = city.get("name", "Unknown")
                    if lat is None or lon is None:
                        continue

                    pred_path = model.get_data_path(lat, lon) + ".pred"
                    needs_update = not model.is_file_fresh(pred_path, max_age_seconds=86400)

                    if needs_update:
                        print(f"[ml-crawler] City {name} ({lat}, {lon}) prediction is missing or stale. Updating...")
                        try:
                            model.make_predictions(lat, lon, background=True, force_refresh=True)
                            print(f"[ml-crawler] Successfully updated predictions for {name} ({lat}, {lon}).")
                        except Exception as ex:
                            print(f"[ml-crawler] Error updating predictions for {name} ({lat}, {lon}): {ex}")
                        # Respect API rate limits and reduce CPU contention
                        time.sleep(15.0)
            except Exception as e:
                print(f"[ml-crawler] Loop error: {e}")

            time.sleep(60.0)

    t = threading.Thread(target=run_crawler, daemon=True, name="ml-bg-crawler")
    t.start()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    role = os.environ.get("ML_SERVICE_ROLE", "active")
    if role == "background":
        print("[config] Starting background crawler on ml-service-background pod...")
        start_background_crawler()
    else:
        print("[config] ml-service role is 'active', background crawler disabled.")
    yield


app = FastAPI(
    title="Weather ML Prediction Service",
    version="1.1.0",
    lifespan=lifespan,
)

# Enable CORS without insecure wildcard+credentials combination
_allowed_origins = [
    o.strip()
    for o in os.environ.get("CORS_ALLOWED_ORIGINS", "*").split(",")
    if o.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_allowed_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


class TrainRequest(BaseModel):
    latitude: float = Field(..., ge=-90.0, le=90.0)
    longitude: float = Field(..., ge=-180.0, le=180.0)


@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "model_loaded": model.GLOBAL_MODEL is not None,
        "scaler_loaded": model.SCALER is not None,
        "role": os.environ.get("ML_SERVICE_ROLE", "active"),
    }


@app.get("/ready")
def readiness_check():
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
        },
    )


@app.post("/api/ml/train")
def train_endpoint(req: TrainRequest):
    try:
        mse, r2 = model.train_model(req.latitude, req.longitude)
        return {
            "status": "success",
            "message": "Global model is active; per-city fine-tuning occurs automatically during prediction.",
            "metrics": {
                "mse": mse,
                "r2": r2,
            },
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/ml/predict")
def predict_endpoint(
    latitude: float = Query(..., ge=-90.0, le=90.0, description="Latitude of location"),
    longitude: float = Query(..., ge=-180.0, le=180.0, description="Longitude of location"),
    background: bool = Query(False, description="Whether this is a background pre-training request"),
):
    try:
        df_pred = model.make_predictions(latitude, longitude, background=background)
        df_pred = df_pred.copy()
        df_pred["date"] = df_pred["date"].dt.strftime("%Y-%m-%d")

        # Replace NaN/NaT with None for JSON compliance
        results = [
            {k: (None if pd.isna(v) else v) for k, v in r.items()}
            for r in df_pred.to_dict(orient="records")
        ]

        # Load recent 14 days of history to send to frontend for interactive charts
        history_results = []
        hist_path = model.get_data_path(latitude, longitude) + ".hist"
        if os.path.exists(hist_path):
            df_hist = pd.read_csv(hist_path)
            df_hist_recent = df_hist.tail(14).copy()
            df_hist_recent["date"] = pd.to_datetime(df_hist_recent["date"]).dt.strftime("%Y-%m-%d")
            history_results = [
                {k: (None if pd.isna(v) else v) for k, v in r.items()}
                for r in df_hist_recent.to_dict(orient="records")
            ]

        return {
            "latitude": latitude,
            "longitude": longitude,
            "predictions": results,
            "history": history_results,
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/ml/chart")
def chart_endpoint(
    latitude: float = Query(..., ge=-90.0, le=90.0, description="Latitude of location"),
    longitude: float = Query(..., ge=-180.0, le=180.0, description="Longitude of location"),
    chart_type: str = Query(
        "temperature",
        description="Type of chart to generate: temperature, humidity, precipitation, wind_radiation",
    ),
):
    normalized_chart_type = chart_type.replace("-", "_").lower().strip()
    if normalized_chart_type not in model.ALLOWED_CHART_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid chart_type '{chart_type}'. Allowed values: {sorted(model.ALLOWED_CHART_TYPES)}",
        )

    try:
        charts_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "charts")
        os.makedirs(charts_dir, exist_ok=True)
        chart_path = os.path.join(
            charts_dir,
            f"forecast_{round(latitude, 2)}_{round(longitude, 2)}_{normalized_chart_type}.png",
        )

        model.generate_forecast_chart(latitude, longitude, chart_path, normalized_chart_type)

        if not os.path.exists(chart_path):
            raise HTTPException(status_code=500, detail="Failed to generate chart")

        return FileResponse(chart_path, media_type="image/png")
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/ml/retrain-new-city")
def retrain_new_city_endpoint(req: TrainRequest):
    """
    Explicitly trigger a new-city adaptation run on CPU in a background thread.
    Use GET /api/ml/retrain-status to check whether retraining is in progress.
    """
    if os.environ.get("ML_SERVICE_ROLE", "active") == "background":
        raise HTTPException(
            status_code=409,
            detail="New-city retraining is disabled on read-only background ml-service pods.",
        )
    try:
        is_known = model._is_known_city(req.latitude, req.longitude)
        model.trigger_new_city_retrain(req.latitude, req.longitude)
        return {
            "status": "accepted",
            "message": (
                "Background retraining started for new city."
                if not is_known
                else "City is already in training set; retraining triggered anyway."
            ),
            "latitude": req.latitude,
            "longitude": req.longitude,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/ml/retrain-status")
def retrain_status_endpoint():
    """Returns whether a background retraining job is currently running."""
    is_running = model._retrain_lock.locked()
    return {
        "retraining_in_progress": is_running,
        "message": (
            "Global model retraining is currently running in the background."
            if is_running
            else "No retraining in progress."
        ),
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
