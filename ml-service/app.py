import os
from fastapi import FastAPI, HTTPException, Query, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
import model

app = FastAPI(title="Weather ML Prediction Service", version="1.0.0")

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class TrainRequest(BaseModel):
    latitude: float
    longitude: float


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
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/ml/predict")
def predict_endpoint(
    latitude: float = Query(..., description="Latitude of location"),
    longitude: float = Query(..., description="Longitude of location"),
    background: bool = Query(False, description="Whether this is a background pre-training request")
):
    try:
        df_pred = model.make_predictions(latitude, longitude, background=background)
        # Convert date to string format for JSON response
        df_pred["date"] = df_pred["date"].dt.strftime("%Y-%m-%d")
        
        # Replace NaN/NaT with None for JSON compliance (using dictionary comprehension to avoid pandas dtype coercion)
        import pandas as pd
        results = [{k: (None if pd.isna(v) else v) for k, v in r.items()} for r in df_pred.to_dict(orient="records")]
        
        # Load recent 14 days of history to send to frontend for interactive charts
        history_results = []
        hist_path = model.get_data_path(latitude, longitude) + ".hist"
        if os.path.exists(hist_path):
            df_hist = pd.read_csv(hist_path)
            # Take last 14 days
            df_hist_recent = df_hist.tail(14).copy()
            df_hist_recent["date"] = pd.to_datetime(df_hist_recent["date"]).dt.strftime("%Y-%m-%d")
            history_results = [{k: (None if pd.isna(v) else v) for k, v in r.items()} for r in df_hist_recent.to_dict(orient="records")]
            
        return {
            "latitude": latitude,
            "longitude": longitude,
            "predictions": results,
            "history": history_results
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/ml/chart")
def chart_endpoint(
    latitude: float = Query(..., description="Latitude of location"),
    longitude: float = Query(..., description="Longitude of location"),
    chart_type: str = Query("temperature", description="Type of chart to generate: temperature, humidity, precipitation, wind_radiation")
):
    try:
        charts_dir = os.path.join(os.path.dirname(__file__), "charts")
        os.makedirs(charts_dir, exist_ok=True)
        chart_path = os.path.join(
            charts_dir,
            f"forecast_{round(latitude, 2)}_{round(longitude, 2)}_{chart_type}.png"
        )

        # Generate forecast chart (internal data validation is handled inside model.py)
        model.generate_forecast_chart(latitude, longitude, chart_path, chart_type)

        if not os.path.exists(chart_path):
            raise HTTPException(
                status_code=500, detail="Failed to generate chart"
            )

        return FileResponse(chart_path, media_type="image/png")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/ml/retrain-new-city")
def retrain_new_city_endpoint(req: TrainRequest, background_tasks: BackgroundTasks):
    """
    Explicitly trigger a full global model retraining to incorporate a new city.
    Retraining runs in the background — the endpoint returns immediately.
    The new city's data will be included in the next run of train_local.py.

    Use GET /api/ml/retrain-status to check whether retraining is in progress.
    """
    try:
        is_known = model._is_known_city(req.latitude, req.longitude)
        model.trigger_new_city_retrain(req.latitude, req.longitude)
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
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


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
        time.sleep(15) # Wait for service to initialize
        print("[ml-crawler] Background prediction crawler thread started.")
        cities_path = model.CITIES_INDEX_PATH
        if not os.path.exists(cities_path):
            print(f"[ml-crawler] Error: training cities index not found at {cities_path}")
            return
            
        last_model_mtime = 0
        if os.path.exists(model.MODEL_PATH):
            last_model_mtime = os.path.getmtime(model.MODEL_PATH)
            
        while True:
            try:
                # Check if global model weights were updated
                if os.path.exists(model.MODEL_PATH):
                    current_mtime = os.path.getmtime(model.MODEL_PATH)
                    if current_mtime > last_model_mtime:
                        print(f"[ml-crawler] Detected updated global model weights. Reloading model...")
                        try:
                            model.load_pretrained_model()
                            last_model_mtime = current_mtime
                        except Exception as ex:
                            print(f"[ml-crawler] Failed to reload global model: {ex}")

                # Load training cities dynamically
                cities = []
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
                    needs_update = False
                    if not os.path.exists(pred_path):
                        needs_update = True
                    else:
                        is_fresh = model.is_file_fresh(pred_path, max_age_seconds=86400)
                        if not is_fresh:
                            needs_update = True
                            
                    if needs_update:
                        print(f"[ml-crawler] City {name} ({lat}, {lon}) prediction is missing or stale. Updating...")
                        try:
                            # Run prediction pipeline (scrapes history, fine-tunes if miss, saves predictions, triggers AI background)
                            model.make_predictions(lat, lon, background=True, force_refresh=True)
                            print(f"[ml-crawler] Successfully updated predictions for {name} ({lat}, {lon}).")
                        except Exception as ex:
                            print(f"[ml-crawler] Error updating predictions for {name} ({lat}, {lon}): {ex}")
                        # Sleep 15 seconds to respect API limits and reduce CPU contention
                        time.sleep(15.0)
            except Exception as e:
                print(f"[ml-crawler] Loop error: {e}")
            
            # Sleep 60 seconds before scanning cities again
            time.sleep(60.0)
            
    t = threading.Thread(target=run_crawler, daemon=True, name="ml-bg-crawler")
    t.start()


@app.on_event("startup")
def startup_event():
    role = os.environ.get("ML_SERVICE_ROLE", "active")
    if role == "background":
        print("[config] Starting background crawler on ml-service-background pod...")
        start_background_crawler()
    else:
        print("[config] ml-service role is 'active', background crawler disabled.")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
