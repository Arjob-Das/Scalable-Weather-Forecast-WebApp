"""
train_city.py  —  runs INSIDE the container / Kubernetes pod.
================================================================

Used for continuing global model training when a NEW city (not in
training_cities.json) is requested.

Behaviour
---------
1. Download 365 days of daily weather data for the new city only.
2. Load the existing global model weights as a starting point.
3. Split chronologically (80/20 train/val) and fine-tune with low LR.
4. Atomically save updated weights to pretrained/global_weather_model.pth.
5. Register the new city (with name + coordinates) in training_cities.json.
"""

import argparse
import contextlib
import datetime
import gc
import json
import math
import os
import sys
import tempfile
import time

import numpy as np
import pandas as pd
import requests
import torch
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

from config import (
    BASE_DIR,
    MODEL_DIR,
    PRETRAINED_DIR,
    coord_key,
    resolve_pretrained_file,
    utc_now,
)
from data_utils import fill_missing_columns, scale_dataframe
from weather_http import OPEN_METEO_ARCHIVE_URL, OPEN_METEO_DAILY_PARAM, OPEN_METEO_FORECAST_URL
from model_arch import WeatherLSTM, WeightedMSELoss, _DEFAULT_CONFIG

try:
    import gpu_scheduler
except ImportError:
    _shared_dir = os.path.abspath(os.path.join(BASE_DIR, "..", "shared"))
    if _shared_dir not in sys.path:
        sys.path.insert(0, _shared_dir)
    import gpu_scheduler

# Honor TORCH_THREADS at startup to avoid CPU oversubscription inside pods
_torch_threads = int(os.environ.get("TORCH_THREADS", "2"))
torch.set_num_threads(_torch_threads)
print(f"[train_city] PyTorch threads={_torch_threads}")

MODEL_PATH = os.path.join(PRETRAINED_DIR, "global_weather_model.pth")
SCALER_PATH = os.path.join(PRETRAINED_DIR, "scaler_params.json")
CONFIG_PATH = os.path.join(PRETRAINED_DIR, "model_config.json")
CITIES_INDEX_PATH = os.path.join(PRETRAINED_DIR, "training_cities.json")

# Training hyperparams for new-city adaptation
NEW_CITY_EPOCHS = 20
NEW_CITY_LR = 1e-4  # conservative LR to avoid catastrophic forgetting
NEW_CITY_BATCH_SIZE = 32
NEW_CITY_DATA_DAYS = 365


def _resolve_city_name(lat: float, lon: float, max_distance_km: float = 50.0) -> str:
    """Resolve nearest city name from worldcities.csv within max_distance_km, else coordinate label."""
    worldcities_path = os.path.join(BASE_DIR, "worldcities.csv")
    if os.path.exists(worldcities_path):
        try:
            world_df = pd.read_csv(worldcities_path, usecols=["city", "lat", "lng"]).dropna(
                subset=["city", "lat", "lng"]
            )
            if not world_df.empty:
                lat1 = np.radians(lat)
                lon1 = np.radians(lon)
                lat2 = np.radians(world_df["lat"].to_numpy(dtype=float))
                lon2 = np.radians(world_df["lng"].to_numpy(dtype=float))
                dlat = lat2 - lat1
                dlon = lon2 - lon1
                a = (
                    np.sin(dlat / 2.0) ** 2
                    + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
                )
                dists_km = 2.0 * 6371.0 * np.arctan2(
                    np.sqrt(a), np.sqrt(np.maximum(0.0, 1.0 - a))
                )
                min_pos = int(np.argmin(dists_km))
                if float(dists_km[min_pos]) <= max_distance_km:
                    return str(world_df.iloc[min_pos]["city"])
        except Exception:
            pass
    return f"City_{coord_key(lat, lon)}"


def fetch_city_data(lat: float, lon: float, days: int = NEW_CITY_DATA_DAYS) -> pd.DataFrame:
    """Download `days` of historical daily weather for (lat, lon) from Open-Meteo."""
    today = utc_now().date()
    start_date = (today - datetime.timedelta(days=days)).strftime("%Y-%m-%d")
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

    print(f"[train_city] Downloading {days} days of data for lat={lat}, lon={lon}...")
    try:
        resp = requests.get(url, params=params, timeout=(10, 120))
        if resp.status_code != 200:
            raise requests.RequestException(f"Archive API failed with status {resp.status_code}")
    except requests.RequestException as e:
        print(f"[train_city] Archive API failed ({e}) — falling back to forecast past_days.")
        url = OPEN_METEO_FORECAST_URL
        params = {
            "latitude": lat,
            "longitude": lon,
            "daily": OPEN_METEO_DAILY_PARAM,
            "past_days": min(days, 92),
            "forecast_days": 0,
            "timezone": "auto",
        }
        resp = requests.get(url, params=params, timeout=(10, 120))
        resp.raise_for_status()

    daily = resp.json().get("daily", {})
    if not daily.get("time"):
        raise ValueError(f"Empty Open-Meteo response for ({lat}, {lon})")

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
    df = fill_missing_columns(df).ffill().bfill().dropna().reset_index(drop=True)
    print(f"[train_city] Downloaded {len(df)} rows.")
    return df


def _atomic_save_csv(df: pd.DataFrame, path: str) -> None:
    target_dir = os.path.dirname(os.path.abspath(path))
    os.makedirs(target_dir, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=target_dir, suffix=".csv.tmp", prefix="city_")
    os.close(fd)
    try:
        df.to_csv(tmp_path, index=False)
        os.replace(tmp_path, path)
    except Exception:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise


def _atomic_save_weights(state_dict, path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=os.path.dirname(path), suffix=".pth.tmp", prefix="city_")
    os.close(fd)
    try:
        torch.save(state_dict, tmp_path)
        os.replace(tmp_path, path)
    except Exception:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise


def _run_retrain_loop(
    cfg: dict,
    source_model_path: str,
    train_loader: DataLoader,
    val_loader: DataLoader | None,
    train_count: int,
    val_count: int,
    device: torch.device,
):
    """Run new-city retraining on `device` with AMP on CUDA; returns (best_state_cpu, best_loss)."""
    model = WeatherLSTM(
        input_dim=cfg["input_dim"],
        hidden_dim=cfg["hidden_dim"],
        num_layers=cfg["num_layers"],
        output_len=cfg["output_len"],
        output_dim=cfg["output_dim"],
        dropout=cfg["dropout"],
        bidirectional=cfg.get("bidirectional", True),
    )

    if os.path.exists(source_model_path):
        model.load_state_dict(torch.load(source_model_path, map_location="cpu", weights_only=True))
        print("[train_city] Loaded existing global model weights.")
    else:
        print("[train_city] Warning: no existing model found — training from scratch.")

    try:
        model = model.to(device)
        optimizer = optim.AdamW(model.parameters(), lr=NEW_CITY_LR, weight_decay=1e-3)
        criterion = WeightedMSELoss()

        use_amp = device.type == "cuda"
        amp_dtype = gpu_scheduler.select_torch_cuda_dtype(torch) if use_amp else torch.float32
        use_scaler = use_amp and (amp_dtype == torch.float16)
        amp_scaler = torch.amp.GradScaler("cuda", enabled=use_scaler) if use_amp else None

        print(f"[train_city] Fine-tuning for {NEW_CITY_EPOCHS} epochs on {device}...\n")

        best_loss = float("inf")
        best_state = None
        for epoch in range(NEW_CITY_EPOCHS):
            model.train()
            train_loss = 0.0
            t0 = time.time()
            for bx, by in train_loader:
                bx = bx.to(device)
                by = by.to(device)
                optimizer.zero_grad(set_to_none=True)
                autocast_ctx = (
                    torch.amp.autocast("cuda", enabled=True, dtype=amp_dtype)
                    if use_amp
                    else contextlib.nullcontext()
                )
                with autocast_ctx:
                    pred = model(bx)
                    loss = criterion(pred, by)
                if not torch.isfinite(loss):
                    print(f"[train_city] ERROR: Non-finite training loss ({loss.item()}) at epoch {epoch + 1}.")
                    sys.exit(1)
                if amp_scaler is not None:
                    amp_scaler.scale(loss).backward()
                    amp_scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    amp_scaler.step(optimizer)
                    amp_scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    optimizer.step()
                train_loss += loss.item() * bx.size(0)
            train_loss /= train_count

            if val_loader is not None:
                model.eval()
                val_loss = 0.0
                with torch.inference_mode():
                    for bx, by in val_loader:
                        bx = bx.to(device)
                        by = by.to(device)
                        autocast_ctx = (
                            torch.amp.autocast("cuda", enabled=True, dtype=amp_dtype)
                            if use_amp
                            else contextlib.nullcontext()
                        )
                        with autocast_ctx:
                            batch_loss = criterion(model(bx), by)
                        if not torch.isfinite(batch_loss):
                            print(f"[train_city] ERROR: Non-finite val loss ({batch_loss.item()}) at epoch {epoch + 1}.")
                            sys.exit(1)
                        val_loss += batch_loss.item() * bx.size(0)
                val_loss /= val_count
            else:
                val_loss = train_loss

            if not math.isfinite(train_loss) or not math.isfinite(val_loss):
                print(
                    f"[train_city] ERROR: Non-finite epoch loss "
                    f"(train={train_loss}, val={val_loss}) at epoch {epoch + 1}."
                )
                sys.exit(1)

            elapsed = time.time() - t0
            print(
                f"  Epoch [{epoch + 1:>2}/{NEW_CITY_EPOCHS}] | "
                f"Train Loss: {train_loss:.6f} | Val Loss: {val_loss:.6f} | Time: {elapsed:.1f}s"
            )
            if val_loss < best_loss:
                candidate_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                if not all(
                    torch.isfinite(v).all()
                    for v in candidate_state.values()
                    if v.is_floating_point()
                ):
                    print(f"[train_city] ERROR: Non-finite model weights detected at epoch {epoch + 1}.")
                    sys.exit(1)
                best_loss = val_loss
                best_state = candidate_state

        return best_state, best_loss
    finally:
        if device.type == "cuda":
            try:
                if torch.cuda.is_initialized():
                    torch.cuda.synchronize()
            except Exception:
                pass
            try:
                model.to("cpu")
            except Exception:
                pass


def retrain_for_new_city(lat: float, lon: float) -> None:
    """Continue training the global model on 365 days of data from a new city."""
    print(f"\n[train_city] ===== Retraining for new city lat={lat}, lon={lon} =====")

    cfg_path = resolve_pretrained_file("model_config.json")
    if os.path.exists(cfg_path):
        with open(cfg_path, encoding="utf-8") as f:
            cfg = json.load(f)
    else:
        cfg = dict(_DEFAULT_CONFIG)
        print("[train_city] Warning: model_config.json not found — using defaults.")

    scaler_path = resolve_pretrained_file("scaler_params.json")
    if not os.path.exists(scaler_path):
        print("[train_city] ERROR: scaler_params.json not found — cannot scale data.")
        sys.exit(1)

    with open(scaler_path, encoding="utf-8") as f:
        scaler = json.load(f)

    df = fetch_city_data(lat, lon, days=NEW_CITY_DATA_DAYS)
    df = df.sort_values("date").reset_index(drop=True)
    seq_len = cfg["seq_len"]
    pred_len = cfg["output_len"]
    min_window = seq_len + pred_len
    if len(df) < min_window:
        print(f"[train_city] Insufficient data ({len(df)} rows) — aborting.")
        sys.exit(1)

    os.makedirs(MODEL_DIR, exist_ok=True)
    city_file_path = os.path.join(MODEL_DIR, f"data_{coord_key(lat, lon)}_365.csv")
    _atomic_save_csv(df, city_file_path)
    print(f"[train_city] Saved 365-day city data to: {city_file_path}")

    arr = scale_dataframe(df, scaler)

    # Split time series BEFORE windowing to prevent temporal target leakage.
    # Validation receives only a seq_len lookback context prior to split_idx so
    # every validation target lies strictly in the future of all training targets.
    n = len(arr)
    val_target_days = max(pred_len, int(n * 0.2))
    split_idx = n - val_target_days
    if split_idx >= min_window:
        train_arr = arr[:split_idx]
        val_arr = arr[max(0, split_idx - seq_len):]
    else:
        train_arr = arr
        val_arr = np.empty((0, arr.shape[1]), dtype=arr.dtype)

    def _build_windows(segment: np.ndarray):
        w_xs, w_ys = [], []
        for i in range(len(segment) - seq_len - pred_len + 1):
            w_xs.append(segment[i: i + seq_len])
            w_ys.append(segment[i + seq_len: i + seq_len + pred_len, :12])
        return w_xs, w_ys

    train_xs, train_ys = _build_windows(train_arr)
    val_xs, val_ys = _build_windows(val_arr)
    if not train_xs:
        print(f"[train_city] Zero training windows built from {len(df)} rows — aborting.")
        sys.exit(1)
    print(f"[train_city] Built {len(train_xs)} train / {len(val_xs)} val sequences from {len(df)} rows.")

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(np.array(train_xs)), torch.from_numpy(np.array(train_ys))),
        batch_size=NEW_CITY_BATCH_SIZE,
        shuffle=True,
    )
    val_loader = (
        DataLoader(
            TensorDataset(torch.from_numpy(np.array(val_xs)), torch.from_numpy(np.array(val_ys))),
            batch_size=NEW_CITY_BATCH_SIZE,
            shuffle=False,
        )
        if val_xs
        else None
    )

    source_model_path = resolve_pretrained_file("global_weather_model.pth")
    manager = gpu_scheduler.get_default_manager()
    required_mb = gpu_scheduler.estimate_ml_vram_mb(model_config=cfg)
    decision = manager.acquire_persistent_slot(
        workload="ml_retrain",
        required_mb=required_mb,
    )
    device = torch.device(decision.device)
    print(
        f"[train_city] Selected device={device} "
        f"(reason={decision.reason}, slot={decision.slot_name}, required_mb={required_mb})"
    )

    try:
        oom_triggered = False
        try:
            best_state, best_loss = _run_retrain_loop(
                cfg=cfg,
                source_model_path=source_model_path,
                train_loader=train_loader,
                val_loader=val_loader,
                train_count=len(train_xs),
                val_count=len(val_xs),
                device=device,
            )
        except Exception as exc:
            if gpu_scheduler.is_cuda_oom_error(exc, torch_mod=torch, device_type=device.type):
                print(f"[train_city] CUDA OOM detected ({exc}); falling back to CPU.")
                oom_triggered = True
            else:
                raise

        if oom_triggered:
            gc.collect()
            manager.mark_oom_fallback(reason="cuda_oom")
            best_state, best_loss = _run_retrain_loop(
                cfg=cfg,
                source_model_path=source_model_path,
                train_loader=train_loader,
                val_loader=val_loader,
                train_count=len(train_xs),
                val_count=len(val_xs),
                device=torch.device("cpu"),
            )

        if best_state is None or not math.isfinite(best_loss):
            print("[train_city] ERROR: Training failed to produce a valid finite model checkpoint.")
            sys.exit(1)

        _atomic_save_weights(best_state, MODEL_PATH)
        print(f"\n[train_city] Best val loss: {best_loss:.6f}")
        print(f"[train_city] Updated model saved -> {MODEL_PATH}")

        # Register new city in training_cities.json atomically (with name field)
        cities_src = resolve_pretrained_file("training_cities.json")
        coords = []
        if os.path.exists(cities_src):
            with open(cities_src, encoding="utf-8") as f:
                coords = json.load(f)

        already_registered = any(
            abs(c.get("lat", 999) - lat) < 0.05 and abs(c.get("lon", 999) - lon) < 0.05
            for c in coords
        )
        if not already_registered:
            coords.append({
                "name": _resolve_city_name(lat, lon),
                "lat": round(float(lat), 4) + 0.0,
                "lon": round(float(lon), 4) + 0.0,
            })
            os.makedirs(PRETRAINED_DIR, exist_ok=True)
            fd_c, tmp_cities = tempfile.mkstemp(dir=PRETRAINED_DIR, suffix=".json.tmp", prefix="cities_")
            try:
                with os.fdopen(fd_c, "w", encoding="utf-8") as f:
                    json.dump(coords, f)
                    f.write("\n")
                os.replace(tmp_cities, CITIES_INDEX_PATH)
            except Exception:
                if os.path.exists(tmp_cities):
                    try:
                        os.remove(tmp_cities)
                    except OSError:
                        pass
                raise
            print(f"[train_city] City registered in training_cities.json ({len(coords)} total).")
        else:
            print("[train_city] City already in training_cities.json.")

        print("[train_city] ===== Done =====\n")
    finally:
        manager.release_slot()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Retrain global model for a single new city (runs in container with dynamic GPU/CPU fallback)"
    )
    parser.add_argument("--lat", type=float, required=True, help="Latitude")
    parser.add_argument("--lon", type=float, required=True, help="Longitude")
    args = parser.parse_args()
    retrain_for_new_city(args.lat, args.lon)
