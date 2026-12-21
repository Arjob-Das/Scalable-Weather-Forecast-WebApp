"""
model.py  —  ml-service inference engine
===========================================

Execution flow per predict request
-----------------------------------
1. load_pretrained_model()         — runs at startup
2. make_predictions(lat, lon)
     a. Is (lat,lon) a "known" city from training? (nearest-match check)
        - YES → fine-tune the global model on last 30 days, cache weights
        - NO  → trigger train_city.py in background (downloads 365 days for
                the new city, continues training from global weights),
                then fine-tune once training completes
     b. Return 7-day forecast

Fine-tuning cache
------------------
Per-city fine-tuned weights are stored at:
    models/finetuned/finetuned_{lat_r}_{lon_r}.pth
These are re-used on subsequent requests so the fine-tuning step is only
paid once (or when the cached weights are older than CACHE_TTL_DAYS days).

New-city retraining
--------------------
train_city.py (inside the container) handles new-city retraining.
train_local.py is run LOCALLY (with CUDA) before the Docker image is built.
"""

import copy
import datetime
from email.utils import parsedate_to_datetime
import json
import os
import subprocess
import sys
import tempfile
import threading
import time

import requests
import pandas as pd
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

# Configure PyTorch CPU thread count dynamically based on TORCH_THREADS env var.
# Default to 2 for optimal CPU performance, or use env value.
_torch_threads = int(os.environ.get("TORCH_THREADS", "2"))
torch.set_num_threads(_torch_threads)
print(f"[config] PyTorch threads={_torch_threads}")

# ------------------------------------------------------------------ #
# Matplotlib theme
# ------------------------------------------------------------------ #

sns.set_theme(style="darkgrid")
plt.rcParams.update({
    "figure.facecolor": "#1e1e24",
    "axes.facecolor": "#2a2a35",
    "text.color": "#f8f9fa",
    "axes.labelcolor": "#f8f9fa",
    "xtick.color": "#f8f9fa",
    "ytick.color": "#f8f9fa",
    "grid.color": "#444455",
})

# ------------------------------------------------------------------ #
# Paths
# ------------------------------------------------------------------ #

_BASE = os.path.dirname(os.path.abspath(__file__))
if os.path.exists(os.path.join(_BASE, "..", "models", "ml-service")):
    MODEL_DIR = os.path.abspath(os.path.join(_BASE, "..", "models", "ml-service"))
else:
    MODEL_DIR = os.path.join(_BASE, "models")
PRETRAINED_DIR = os.path.join(_BASE, "pretrained")
PRETRAINED_BAKED_DIR = os.path.join(_BASE, "pretrained_baked")
FINETUNED_DIR = os.path.join(MODEL_DIR, "finetuned")

MODEL_PATH = os.path.join(PRETRAINED_DIR, "global_weather_model.pth")
SCALER_PATH = os.path.join(PRETRAINED_DIR, "scaler_params.json")
CONFIG_PATH = os.path.join(PRETRAINED_DIR, "model_config.json")
CITIES_INDEX_PATH = os.path.join(PRETRAINED_DIR, "training_cities.json")

ALLOWED_CHART_TYPES = frozenset(
    {"temperature", "humidity", "precipitation", "wind_radiation"}
)


def resolve_pretrained_file(filename: str) -> str:
    """Return path in writable pretrained/ if present, else fall back to pretrained_baked/."""
    primary = os.path.join(PRETRAINED_DIR, filename)
    if os.path.exists(primary):
        return primary
    baked = os.path.join(PRETRAINED_BAKED_DIR, filename)
    if os.path.exists(baked):
        return baked
    return primary


def _utcnow() -> datetime.datetime:
    return datetime.datetime.now(datetime.timezone.utc)


def _atomic_to_csv(df: pd.DataFrame, target_path: str) -> None:
    target_dir = os.path.dirname(target_path) or "."
    os.makedirs(target_dir, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=target_dir, suffix=".tmp", prefix="weather_")
    os.close(fd)
    try:
        df.to_csv(tmp_path, index=False)
        os.replace(tmp_path, target_path)
    except Exception:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(FINETUNED_DIR, exist_ok=True)

# Fine-tuned model cache TTL: refresh after this many days
CACHE_TTL_DAYS = 7

# Distance threshold (decimal degrees ≈ ~15 km) to consider a
# coordinate "matched" to a known training city.
KNOWN_CITY_RADIUS = 0.15

# ------------------------------------------------------------------ #
# Default arch config (fallback if model_config.json absent).
# These MUST match train_local.py MODEL_CONFIG.
# ------------------------------------------------------------------ #

def get_dynamic_model_config():
    hidden_dim = 128
    num_layers = 3

    if torch.cuda.is_available():
        try:
            free_mem, total_mem = torch.cuda.mem_get_info(0)
            free_vram_gb = free_mem / (1024 ** 3)
            
            if free_vram_gb > 6.0:
                hidden_dim = 512
                num_layers = 7
            elif free_vram_gb > 3.0:
                hidden_dim = 256
                num_layers = 3
            else:
                hidden_dim = 128
                num_layers = 3
        except Exception:
            hidden_dim = 256
            num_layers = 3
            
    return {
        "input_dim": 17,
        "hidden_dim": hidden_dim,
        "num_layers": num_layers,
        "output_len": 7,
        "output_dim": 12,
        "dropout": 0.3,
        "seq_len": 30,
    }

_DEFAULT_CONFIG = get_dynamic_model_config()

# ------------------------------------------------------------------ #
# Model Architecture
# ------------------------------------------------------------------ #


class WeatherLSTM(nn.Module):
    """
    Multi-layer LSTM for multi-step weather forecasting.
    Instantiated with parameters read from model_config.json so it always
    matches the architecture used by train_local.py.
    """

    def __init__(
        self,
        input_dim: int = _DEFAULT_CONFIG["input_dim"],
        hidden_dim: int = _DEFAULT_CONFIG["hidden_dim"],
        num_layers: int = _DEFAULT_CONFIG["num_layers"],
        output_len: int = _DEFAULT_CONFIG["output_len"],
        output_dim: int = _DEFAULT_CONFIG["output_dim"],
        dropout: float = _DEFAULT_CONFIG["dropout"],
    ):
        super(WeatherLSTM, self).__init__()
        self.lstm = nn.LSTM(
            input_dim,
            hidden_dim,
            num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.fc = nn.Linear(hidden_dim, output_len * output_dim)
        self.output_len = output_len
        self.output_dim = output_dim

    def forward(self, x):
        out, _ = self.lstm(x)
        last_out = out[:, -1, :]  # [batch, hidden_dim]
        out = self.fc(last_out)   # [batch, output_len * output_dim]
        return out.view(-1, self.output_len, self.output_dim)


# ------------------------------------------------------------------ #
# Global state
# ------------------------------------------------------------------ #

SCALER = None
GLOBAL_MODEL = None
MODEL_CONFIG = dict(_DEFAULT_CONFIG)

# Inference device — CPU is fine for the service; CUDA used if present
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Set of (lat, lon) tuples from training, for new-city detection
_TRAINING_COORDS: list = []

# Lock for new-city retraining (only one background job at a time)
_retrain_lock = threading.Lock()

# Lock for fine-tuning and cache operations (prevents concurrent CPU/OOM spikes)
fine_tune_lock = threading.Lock()


# ------------------------------------------------------------------ #
# Model Loading
# ------------------------------------------------------------------ #


def load_pretrained_model() -> None:
    """
    Load scaler, arch config, and model weights from pretrained/.
    Also loads the training cities index for new-city detection.
    Safe to call multiple times (reloads after retraining).
    """
    global SCALER, GLOBAL_MODEL, MODEL_CONFIG, _TRAINING_COORDS

    # 1. Scaler params
    scaler_path = resolve_pretrained_file("scaler_params.json")
    if os.path.exists(scaler_path):
        with open(scaler_path, "r", encoding="utf-8") as f:
            SCALER = json.load(f)
        print("Successfully loaded scaler parameters:", SCALER)
    else:
        print(f"Warning: scaler parameters not found at {scaler_path}")

    # 2. Arch config (written by train_local.py)
    config_path = resolve_pretrained_file("model_config.json")
    if os.path.exists(config_path):
        with open(config_path, "r", encoding="utf-8") as f:
            MODEL_CONFIG = json.load(f)
        print(f"Model config loaded: {MODEL_CONFIG}")
    else:
        MODEL_CONFIG = dict(_DEFAULT_CONFIG)
        print(
            f"Warning: model_config.json not found at {config_path}. "
            f"Using defaults: {MODEL_CONFIG}"
        )

    # 3. Model weights
    model_path = resolve_pretrained_file("global_weather_model.pth")
    if os.path.exists(model_path):
        try:
            GLOBAL_MODEL = WeatherLSTM(
                input_dim=MODEL_CONFIG["input_dim"],
                hidden_dim=MODEL_CONFIG["hidden_dim"],
                num_layers=MODEL_CONFIG["num_layers"],
                output_len=MODEL_CONFIG["output_len"],
                output_dim=MODEL_CONFIG["output_dim"],
                dropout=MODEL_CONFIG["dropout"],
            )
            GLOBAL_MODEL.load_state_dict(
                torch.load(model_path, map_location="cpu", weights_only=True)
            )
            GLOBAL_MODEL.eval()
            print(
                f"Successfully loaded pre-trained LSTM model weights "
                f"(hidden={MODEL_CONFIG['hidden_dim']}, "
                f"layers={MODEL_CONFIG['num_layers']})"
            )
        except Exception as e:
            print(f"Error loading PyTorch LSTM weights: {e}")
            GLOBAL_MODEL = None
    else:
        print(f"Warning: PyTorch model weights not found at {model_path}")

    # 4. Training cities index (lat/lon pairs used during initial training)
    cities_index_path = resolve_pretrained_file("training_cities.json")
    if os.path.exists(cities_index_path):
        with open(cities_index_path, "r", encoding="utf-8") as f:
            _TRAINING_COORDS = json.load(f)
        print(f"Training cities index loaded: {len(_TRAINING_COORDS)} cities")
    else:
        _TRAINING_COORDS = []
        print(
            "Warning: training_cities.json not found. "
            "New-city detection disabled until training is run."
        )


def get_cached_weather_data(lat: float, lon: float, num_days: int = 40) -> pd.DataFrame:
    """
    Search for a cached CSV file in weather_cache/ that matches the closest city
    in the training set (_TRAINING_COORDS), and extract a window of `num_days`
    matching the current season.
    """
    if not _TRAINING_COORDS:
        return pd.DataFrame()
    try:
        # Find the training city with the minimum distance
        min_dist = float('inf')
        closest_city = None
        
        for c in _TRAINING_COORDS:
            if "lat" in c and "lon" in c:
                dist = np.sqrt((c["lat"] - lat)**2 + (c["lon"] - lon)**2)
                if dist < min_dist:
                    min_dist = dist
                    closest_city = c
                    
        if closest_city and min_dist < 2.0: # Match if within ~200km
            city_name = closest_city.get("name")
            if city_name:
                safe_name = city_name.replace(" ", "_").replace("/", "_").replace("\\", "_")
                cache_file = os.path.join(_BASE, "weather_cache", f"{safe_name}.csv")
                if os.path.exists(cache_file):
                    print(f"[fallback cache MATCH] Closest cached city: {city_name} at distance {min_dist:.4f} deg")
                    df = pd.read_csv(cache_file)
                    df["date"] = pd.to_datetime(df["date"])
                    
                    # Fill missing columns for robustness
                    if "dew_point" not in df.columns:
                        df["dew_point"] = df["temp_mean"] - ((100.0 - df["humidity_mean"]) / 5.0)
                    if "snowfall" not in df.columns:
                        df["snowfall"] = 0.0
                    if "wind_gusts" not in df.columns:
                        df["wind_gusts"] = df["wind_speed"] * 1.3
                    if "soil_temp" not in df.columns:
                        df["soil_temp"] = df["temp_mean"]
                    if "soil_moisture" not in df.columns:
                        df["soil_moisture"] = 0.25

                    # Align with current season: find a date in the cache matching the current month and day
                    today = datetime.date.today()
                    df["month"] = df["date"].dt.month
                    df["day"] = df["date"].dt.day
                    
                    matches = df[(df["month"] == today.month) & (df["day"] == today.day)]
                    if not matches.empty:
                        idx = matches.index[-1]
                    else:
                        idx = len(df) - 1
                        
                    start_idx = max(0, idx - num_days + 1)
                    sub_df = df.iloc[start_idx : idx + 1].copy()
                    sub_df = sub_df.drop(columns=["month", "day"])
                    
                    # Overwrite the dates to match the current date ending yesterday
                    target_dates = [pd.Timestamp(today - datetime.timedelta(days=i)) for i in range(1, len(sub_df) + 1)]
                    sub_df["date"] = list(reversed(target_dates))
                    
                    print(f"[fallback cache season aligned] Extracted {len(sub_df)} days ending on {sub_df['date'].max().strftime('%Y-%m-%d')}")
                    return sub_df
    except Exception as e:
        print(f"Error matching city cache for ({lat}, {lon}): {e}")
    return pd.DataFrame()


# Load on import
load_pretrained_model()


# ------------------------------------------------------------------ #
# Utility helpers
# ------------------------------------------------------------------ #


def get_data_path(lat: float, lon: float) -> str:
    lat_r, lon_r = round(lat, 2), round(lon, 2)
    return os.path.join(MODEL_DIR, f"data_{lat_r}_{lon_r}.csv")


def _coord_key(lat: float, lon: float) -> str:
    """Stable filename-safe key for a coordinate pair."""
    return f"{round(lat, 2)}_{round(lon, 2)}"


def _finetuned_path(lat: float, lon: float) -> str:
    return os.path.join(FINETUNED_DIR, f"finetuned_{_coord_key(lat, lon)}.pth")


def _finetuned_meta_path(lat: float, lon: float) -> str:
    return os.path.join(FINETUNED_DIR, f"finetuned_{_coord_key(lat, lon)}.meta.json")


def is_file_fresh(path: str, max_age_seconds: float = 86400) -> bool:
    """Return True if the file exists and is less than max_age_seconds old."""
    if not os.path.exists(path):
        return False
    mtime = os.path.getmtime(path)
    age = time.time() - mtime
    return age < max_age_seconds


def _scale_df(df: pd.DataFrame) -> np.ndarray:
    """Normalise df columns and add seasonal date features. Returns float32 [N, 17]."""
    temp = (df["temp_mean"].values - SCALER["temp_mean"]) / SCALER["temp_std"]
    temp_max = (df["temp_max"].values - SCALER["temp_max"]) / SCALER["temp_max_std"]
    temp_min = (df["temp_min"].values - SCALER["temp_min"]) / SCALER["temp_min_std"]
    hum = (df["humidity_mean"].values - SCALER["humidity_mean"]) / SCALER["humidity_std"]
    prec = (df["precipitation"].values - SCALER["precipitation_mean"]) / SCALER["precipitation_std"]
    wind = (df["wind_speed"].values - SCALER["wind_speed"]) / SCALER["wind_speed_std"]
    rad = (df["shortwave_radiation"].values - SCALER["shortwave_radiation"]) / SCALER["shortwave_radiation_std"]
    dew_point = (df["dew_point"].values - SCALER["dew_point"]) / SCALER["dew_point_std"]
    snowfall = (df["snowfall"].values - SCALER["snowfall"]) / SCALER["snowfall_std"]
    wind_gusts = (df["wind_gusts"].values - SCALER["wind_gusts"]) / SCALER["wind_gusts_std"]
    soil_temp = (df["soil_temp"].values - SCALER["soil_temp"]) / SCALER["soil_temp_std"]
    soil_moisture = (df["soil_moisture"].values - SCALER["soil_moisture"]) / SCALER["soil_moisture_std"]
    
    # Extract separate date features and focus on month
    dates = pd.to_datetime(df["date"])
    year = dates.dt.year.values
    month = dates.dt.month.values
    day = dates.dt.day.values
    
    year_scaled = (year - 2021.0) / 10.0
    month_scaled = (month - 1.0) / 11.0
    day_scaled = (day - 1.0) / 30.0
    
    sin_month = np.sin(2 * np.pi * month / 12.0)
    cos_month = np.cos(2 * np.pi * month / 12.0)
    
    return np.stack(
        [
            temp,
            temp_max,
            temp_min,
            hum,
            prec,
            wind,
            rad,
            dew_point,
            snowfall,
            wind_gusts,
            soil_temp,
            soil_moisture,
            year_scaled,
            month_scaled,
            day_scaled,
            sin_month,
            cos_month
        ],
        axis=1
    ).astype(np.float32)


def _is_known_city(lat: float, lon: float) -> bool:
    """
    Return True if (lat, lon) is within KNOWN_CITY_RADIUS decimal degrees
    of any city used during initial training.
    """
    if not _TRAINING_COORDS:
        return True  # If no index exists, assume known (safe default)
    for c in _TRAINING_COORDS:
        if abs(c["lat"] - lat) < KNOWN_CITY_RADIUS and abs(c["lon"] - lon) < KNOWN_CITY_RADIUS:
            return True
    return False


def _is_cache_fresh(lat: float, lon: float) -> bool:
    """Return True if the per-city fine-tuned weights exist and are within CACHE_TTL_DAYS."""
    meta_path = _finetuned_meta_path(lat, lon)
    pt_path = _finetuned_path(lat, lon)
    if not os.path.exists(meta_path) or not os.path.exists(pt_path):
        return False
    try:
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        # Prefer updated_at over created_at for freshness check
        ts_str = meta.get("updated_at") or meta.get("created_at")
        if not ts_str:
            return False
        created = datetime.datetime.fromisoformat(ts_str)
        if created.tzinfo is None:
            created = created.replace(tzinfo=datetime.timezone.utc)
        age_seconds = (_utcnow() - created).total_seconds()
        return 0 <= age_seconds < CACHE_TTL_DAYS * 86400
    except Exception:
        return False


def _save_finetuned_cache(model: "WeatherLSTM", lat: float, lon: float) -> None:
    """Persist fine-tuned weights (float16 precision) + metadata atomically to disk."""
    os.makedirs(FINETUNED_DIR, exist_ok=True)
    pt_path = _finetuned_path(lat, lon)

    # Save model weights in float16 precision to halve checkpoint disk size
    state_dict = model.state_dict()
    half_state_dict = {k: v.detach().cpu().half() for k, v in state_dict.items()}
    fd_pt, tmp_pt = tempfile.mkstemp(dir=FINETUNED_DIR, suffix=".tmp", prefix="ft_")
    os.close(fd_pt)
    try:
        torch.save(half_state_dict, tmp_pt)
        os.replace(tmp_pt, pt_path)
    except Exception:
        if os.path.exists(tmp_pt):
            os.remove(tmp_pt)
        raise

    now_str = _utcnow().isoformat()
    meta_path = _finetuned_meta_path(lat, lon)
    existing_meta = {}
    if os.path.exists(meta_path):
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                existing_meta = json.load(f)
        except Exception:
            pass

    meta = {
        "lat": lat,
        "lon": lon,
        "created_at": existing_meta.get("created_at", now_str),
        "updated_at": now_str,
        "ttl_days": CACHE_TTL_DAYS,
    }
    fd_meta, tmp_meta = tempfile.mkstemp(dir=FINETUNED_DIR, suffix=".tmp", prefix="ft_meta_")
    try:
        with os.fdopen(fd_meta, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
        os.replace(tmp_meta, meta_path)
    except Exception:
        if os.path.exists(tmp_meta):
            os.remove(tmp_meta)
        raise

    # Clean up any legacy compressed file (.pth.gz) if it exists
    gz_path = os.path.join(FINETUNED_DIR, f"finetuned_{_coord_key(lat, lon)}.pth.gz")
    if os.path.exists(gz_path):
        try:
            os.remove(gz_path)
            print(f"[cache] Removed legacy gzip compressed file: {gz_path}")
        except OSError:
            pass

    print(f"Fine-tuned weights cached (float16, atomic): {pt_path}")


def _load_finetuned_cache(lat: float, lon: float) -> "WeatherLSTM | None":
    """Load cached fine-tuned weights if they exist and are fresh."""
    if not _is_cache_fresh(lat, lon):
        return None
    try:
        ft = WeatherLSTM(
            input_dim=MODEL_CONFIG["input_dim"],
            hidden_dim=MODEL_CONFIG["hidden_dim"],
            num_layers=MODEL_CONFIG["num_layers"],
            output_len=MODEL_CONFIG["output_len"],
            output_dim=MODEL_CONFIG["output_dim"],
            dropout=MODEL_CONFIG["dropout"],
        )
        pt_path = _finetuned_path(lat, lon)
        if os.path.exists(pt_path):
            state_dict = torch.load(pt_path, map_location="cpu", weights_only=True)
            # Convert float16 weights back to float32 for CPU/GPU model consistency during inference
            float_state_dict = {k: v.float() for k, v in state_dict.items()}
            ft.load_state_dict(float_state_dict)
            ft.eval()
            print(f"[cache HIT] Loaded fine-tuned float16 weights for lat={lat}, lon={lon}")
            return ft
        return None
    except Exception as e:
        print(f"[cache] Failed to load cached fine-tuned model: {e}")
        return None


# ------------------------------------------------------------------ #
# Fine-tuning on last 30 days
# ------------------------------------------------------------------ #


def fine_tune_on_recent_data(
    arr_scaled: np.ndarray,
    seq_len: int = 30,
    pred_len: int = 7,
    epochs: int = 10,
    lr: float = 5e-4,
    background: bool = False,
) -> "WeatherLSTM":
    """
    Deep-copy the global model and fine-tune it on recent city data.
    The global model weights are NEVER mutated.

    Args:
        arr_scaled  : float32 ndarray [N, 17] of normalised weather + calendar features
        seq_len     : input window (must match training config)
        pred_len    : forecast horizon (must match training config)
        epochs      : light fine-tuning passes (10 by default)
        lr          : learning rate
        background  : lower thread priority / yield CPU if background task

    Returns:
        A fine-tuned WeatherLSTM in eval() mode.
    """
    if GLOBAL_MODEL is None:
        raise RuntimeError("Global model not loaded — call load_pretrained_model() first.")

    ft_model = copy.deepcopy(GLOBAL_MODEL).to(DEVICE)
    ft_model.train()

    input_dim = arr_scaled.shape[1]
    output_dim = MODEL_CONFIG.get("output_dim", 12)

    # Build sliding-window samples from the recent array
    xs, ys = [], []
    for i in range(len(arr_scaled) - seq_len - pred_len + 1):
        xs.append(arr_scaled[i: i + seq_len])
        ys.append(arr_scaled[i + seq_len: i + seq_len + pred_len, :output_dim])

    if not xs:
        # Fewer than seq_len+pred_len rows — use a padded single sample
        print("[fine-tune] Insufficient rows; using padded single-sample mode.")
        x_np = arr_scaled[-seq_len:] if len(arr_scaled) >= seq_len else arr_scaled
        if len(x_np) < seq_len:
            pad = np.zeros((seq_len - len(x_np), input_dim), dtype=np.float32)
            x_np = np.vstack([pad, x_np])
        y_np = arr_scaled[-pred_len:, :output_dim] if len(arr_scaled) >= pred_len else arr_scaled[:, :output_dim]
        if len(y_np) < pred_len:
            pad = np.zeros((pred_len - len(y_np), output_dim), dtype=np.float32)
            y_np = np.vstack([y_np, pad])
        xs, ys = [x_np], [y_np]

    X_t = torch.from_numpy(np.array(xs)).to(DEVICE)  # [S, seq_len, 17]
    Y_t = torch.from_numpy(np.array(ys)).to(DEVICE)  # [S, pred_len, 12]

    loader = DataLoader(
        TensorDataset(X_t, Y_t),
        batch_size=min(16, len(xs)),
        shuffle=True,
    )

    optimizer = optim.Adam(ft_model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    use_amp = DEVICE.type == "cuda"
    amp_scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    for ep in range(epochs):
        ep_loss = 0.0
        for bx, by in loader:
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                pred = ft_model(bx)
                loss = criterion(pred, by)
            amp_scaler.scale(loss).backward()
            amp_scaler.step(optimizer)
            amp_scaler.update()
            ep_loss += loss.item()
            if background:
                time.sleep(0.25) # Yield CPU control to other processes/containers (increased from 0.08)
        if background:
            time.sleep(0.6) # Yield CPU control between epochs (increased from 0.3)
        print(
            f"  [fine-tune] epoch {ep+1}/{epochs}  "
            f"loss={ep_loss/len(loader):.6f}"
        )

    ft_model.eval()
    return ft_model


# ------------------------------------------------------------------ #
# New-city full retraining (runs in background thread inside container)
# ------------------------------------------------------------------ #


def _run_full_retrain_for_new_city(lat: float, lon: float) -> None:
    """
    Run train_city.py inside the container to update the global model
    with 365 days of data from the new city.

    train_city.py:
    - Downloads 365 days of historical data for (lat, lon) only
    - Continues training from existing global model weights (low LR)
    - Saves updated weights to pretrained/global_weather_model.pth
    - Registers the new city in training_cities.json

    Executed in a daemon thread so it does not block the HTTP response.
    After retraining completes, the global model is reloaded automatically.
    """
    with _retrain_lock:
        print(
            f"\n[retrain] New city detected (lat={lat}, lon={lon}). "
            f"Starting city-specific retraining via train_city.py...\n"
        )
        train_script = os.path.join(_BASE, "train_city.py")
        if not os.path.exists(train_script):
            print(f"[retrain] train_city.py not found at {train_script} — skipping.")
            return

        try:
            result = subprocess.run(
                [
                    sys.executable, train_script,
                    "--lat", str(lat),
                    "--lon", str(lon),
                ],
                capture_output=True,
                text=True,
                timeout=3600,  # 1-hour safety cap (city retraining is fast)
            )
            if result.returncode == 0:
                print("[retrain] City retraining completed successfully.")
                print(result.stdout[-2000:] if len(result.stdout) > 2000 else result.stdout)
                # Reload the freshly updated model into memory
                load_pretrained_model()
                # Invalidate any existing fine-tuned cache for this location
                _invalidate_cache(lat, lon)
            else:
                print(f"[retrain] train_city.py failed:\n{result.stderr[:2000]}")
        except subprocess.TimeoutExpired:
            print("[retrain] City retraining timed out after 1 hour.")
        except Exception as e:
            print(f"[retrain] Error during city retraining: {e}")


def _invalidate_cache(lat: float, lon: float) -> None:
    """Delete stale fine-tuned cache files for a coordinate."""
    paths = [
        _finetuned_path(lat, lon),
        os.path.join(FINETUNED_DIR, f"finetuned_{_coord_key(lat, lon)}.pth.gz"),
        _finetuned_meta_path(lat, lon),
        get_data_path(lat, lon) + ".pred"
    ]
    for path in paths:
        if os.path.exists(path):
            os.remove(path)


def trigger_new_city_retrain(lat: float, lon: float) -> None:
    """
    Spawn a background thread to retrain the global model for a new city.
    Returns immediately so the current request can still be served using
    the existing global model.
    """
    if os.environ.get("ML_SERVICE_ROLE", "active") == "background":
        print("[retrain] Skipping new-city retraining on read-only background pod.")
        return
    if _retrain_lock.locked():
        print("[retrain] Retraining already in progress — skipping duplicate trigger.")
        return
    t = threading.Thread(
        target=_run_full_retrain_for_new_city,
        args=(lat, lon),
        daemon=True,
        name="retrain-new-city",
    )
    t.start()
    print(f"[retrain] Background retraining started for lat={lat}, lon={lon}")


# ------------------------------------------------------------------ #
# Training stub (kept for API compatibility)
# ------------------------------------------------------------------ #


def train_model(lat: float, lon: float):
    """
    Skipped/Dummy local training since we use a global pre-trained LSTM model.
    For new cities, use trigger_new_city_retrain() instead.
    """
    print(
        f"Global model is already active. "
        f"Skipping local training for coordinates: lat={lat}, lon={lon}"
    )
    return 0.05, 0.95  # Dummy MSE and R2


# ------------------------------------------------------------------ #
# Data Fetching
# ------------------------------------------------------------------ #


def _parse_retry_after(header_value: str | None, max_wait: float = 60.0) -> float | None:
    if not header_value:
        return None
    try:
        return max(1.0, min(float(header_value), max_wait))
    except ValueError:
        try:
            dt = parsedate_to_datetime(header_value)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=datetime.timezone.utc)
            delta = (dt - _utcnow()).total_seconds()
            return max(1.0, min(delta, max_wait))
        except Exception:
            return None


def get_with_rate_limit(url: str, params: dict, timeout: float = 15) -> requests.Response:
    max_retries = 3
    base_backoff = 2.0
    max_wait = 60.0
    for attempt in range(max_retries):
        response = requests.get(url, params=params, timeout=timeout)
        if response.status_code == 429:
            retry_after = _parse_retry_after(response.headers.get("Retry-After"), max_wait=max_wait)
            sleep_time = retry_after if retry_after is not None else min(max_wait, base_backoff * (2 ** attempt))
            print(f"[RATE_LIMIT] 429 Error from API. Retrying in {sleep_time:.1f}s (attempt {attempt + 1}/{max_retries})...")
            time.sleep(sleep_time)
            continue
        return response
    raise requests.HTTPError("Failed after maximum retries due to rate limits (429)")


def scrape_last_30_days_daily_data(lat: float, lon: float):
    """
    Fetches daily weather data from the last 90 days using the Open-Meteo Archive API.
    Uses Forecast API past_days parameter as a robust fallback.
    If both fail, falls back to reading from local cached csv.
    """
    hist_path = get_data_path(lat, lon) + ".hist"
    if is_file_fresh(hist_path):
        print(f"[cache HIT] Fresh daily history exists at {hist_path}, loading directly.")
        df_hist = pd.read_csv(hist_path)
        df_hist["date"] = pd.to_datetime(df_hist["date"])
        return df_hist

    today = datetime.date.today()
    # Fetch past 95 days to ensure we have at least 90 clean daily records
    start_date = (today - datetime.timedelta(days=95)).strftime("%Y-%m-%d")
    end_date = (today - datetime.timedelta(days=1)).strftime("%Y-%m-%d")

    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start_date,
        "end_date": end_date,
        "daily": "temperature_2m_mean,temperature_2m_max,temperature_2m_min,relative_humidity_2m_mean,precipitation_sum,wind_speed_10m_max,shortwave_radiation_sum,dew_point_2m_mean,snowfall_sum,wind_gusts_10m_max,soil_temperature_0_to_7cm_mean,soil_moisture_0_to_7cm_mean",
        "timezone": "auto"
    }

    print(
        f"Fetching last 90 days of daily history for lat={lat}, lon={lon}...")
    
    try:
        response = get_with_rate_limit(url, params, timeout=15)
        if response.status_code != 200:
            raise requests.RequestException(f"Archive API failed with status {response.status_code}")
    except Exception as e:
        print(f"Warning: Archive API failed: {e}. Falling back to Forecast API (past_days)...")
        url = "https://api.open-meteo.com/v1/forecast"
        params = {
            "latitude": lat,
            "longitude": lon,
            "daily": "temperature_2m_mean,temperature_2m_max,temperature_2m_min,relative_humidity_2m_mean,precipitation_sum,wind_speed_10m_max,shortwave_radiation_sum,dew_point_2m_mean,snowfall_sum,wind_gusts_10m_max,soil_temperature_0_to_7cm_mean,soil_moisture_0_to_7cm_mean",
            "past_days": 90,
            "timezone": "auto"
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
                _atomic_to_csv(df_cache, hist_path)
                return df_cache
            else:
                raise e2

    daily = response.json().get("daily", {})
    df = pd.DataFrame({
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
        "soil_moisture": daily.get("soil_moisture_0_to_7cm_mean")
    })

    df = df.ffill().bfill().dropna()
    df = df.tail(90)  # Take exact last 90 days

    # Save the daily history for plotting (atomic write)
    _atomic_to_csv(df, hist_path)
    return df


def fetch_daily_forecast(lat: float, lon: float, df_hist: pd.DataFrame = None):
    """
    Fetches the 7-day daily forecast from Open-Meteo.
    If it fails, generates a fallback physical forecast from df_hist.
    """
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": lat,
        "longitude": lon,
        "daily": "temperature_2m_mean,temperature_2m_max,temperature_2m_min,relative_humidity_2m_mean,precipitation_sum,wind_speed_10m_max,shortwave_radiation_sum,dew_point_2m_mean,snowfall_sum,wind_gusts_10m_max,soil_temperature_0_to_7cm_mean,soil_moisture_0_to_7cm_mean",
        "timezone": "auto"
    }
    try:
        response = get_with_rate_limit(url, params, timeout=15)
        response.raise_for_status()
        daily = response.json().get("daily", {})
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
            "soil_moisture": daily.get("soil_moisture_0_to_7cm_mean")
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
            avg_dew_point = df_hist["dew_point"].tail(7).mean() if "dew_point" in df_hist.columns else avg_temp - ((100 - avg_hum)/5)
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
                "soil_moisture": [np.clip(avg_soil_moisture + np.random.uniform(-0.02, 0.02), 0, 1) for _ in range(7)]
            })
        else:
            raise e


_active_bg_updates = set()
_bg_update_lock = threading.Lock()

def trigger_background_prediction_update(lat: float, lon: float):
    coord_key = _coord_key(lat, lon)
    with _bg_update_lock:
        if coord_key in _active_bg_updates:
            print(f"[background-update] Update already in progress for {coord_key} — skipping trigger.")
            return
        _active_bg_updates.add(coord_key)
        
    def run_update():
        try:
            print(f"[background-update] Starting background prediction update for lat={lat}, lon={lon}...")
            make_predictions(lat, lon, background=True, force_refresh=True)
            print(f"[background-update] Background prediction update complete for lat={lat}, lon={lon}.")
        except Exception as e:
            print(f"[background-update] Error during background prediction update for lat={lat}, lon={lon}: {e}")
        finally:
            with _bg_update_lock:
                _active_bg_updates.discard(coord_key)

    t = threading.Thread(
        target=run_update,
        daemon=True,
        name=f"bg-update-{coord_key}"
    )
    t.start()
    print(f"[background-update] Spawned thread to update predictions for lat={lat}, lon={lon}")


def trigger_ai_insights(lat: float, lon: float, df_forecast=None):
    # Find closest city name
    city_name = "Unknown City"
    if _TRAINING_COORDS:
        min_dist = float("inf")
        for c in _TRAINING_COORDS:
            if "lat" in c and "lon" in c:
                dist = np.sqrt((c["lat"] - lat) ** 2 + (c["lon"] - lon) ** 2)
                if dist < min_dist:
                    min_dist = dist
                    city_name = c.get("name", "Unknown City")

    role = os.environ.get("ML_SERVICE_ROLE", "active")
    priority = "high" if role == "active" else "low"

    ai_host = os.environ.get("AI_HOST", "scalable-ai-service")
    ai_bg_host = os.environ.get("AI_BG_HOST", "scalable-ai-service-background")
    ai_port = os.environ.get("AI_PORT", "8010")
    target_host = ai_host if priority == "high" else ai_bg_host
    target_url = f"http://{target_host}:{ai_port}/api/ai/trigger"

    print(
        f"[trigger-ai] Forecasting finished for {city_name} ({lat}, {lon}). "
        f"Triggering {target_host}:{ai_port} with priority={priority}..."
    )

    insight_types = ["temperature", "humidity", "precipitation", "wind_radiation"]

    def get_forecast_signature(type_name: str, df) -> str:
        if df is None or not isinstance(df, pd.DataFrame):
            return ""
        normalized_type = type_name.replace("-", "_").lower().strip()
        keys_map = {
            "temperature": "ml_pred",
            "humidity": "ml_pred_humidity",
            "precipitation": "ml_pred_precipitation",
            "wind_radiation": "ml_pred_wind_speed",
        }
        col = keys_map.get(normalized_type, "ml_pred")
        if col not in df.columns:
            return ""
        vals = []
        for val in df[col]:
            if val is not None and not pd.isna(val):
                try:
                    vals.append(f"{round(float(val), 2)}")
                except (ValueError, TypeError):
                    pass
        return ",".join(vals)

    # Run in a background thread so inference response is never blocked
    def run_triggers():
        for insight_type in insight_types:
            sig = ""
            try:
                sig = get_forecast_signature(insight_type, df_forecast)
            except Exception as e:
                print(f"[trigger-ai] Failed to calculate signature for {insight_type}: {e}")

            try:
                resp = requests.post(
                    target_url,
                    json={
                        "city": city_name,
                        "latitude": lat,
                        "longitude": lon,
                        "priority": priority,
                        "insight_type": insight_type,
                        "forecast_signature": sig,
                    },
                    timeout=3.0,
                )
                print(
                    f"[trigger-ai] Triggered {target_host} ({insight_type}): HTTP {resp.status_code}"
                )
            except Exception as ex:
                print(
                    f"[trigger-ai] Failed to trigger {target_host} ({insight_type}) at {target_url}: {ex}"
                )

    t = threading.Thread(
        target=run_triggers, daemon=True, name=f"trigger-ai-{_coord_key(lat, lon)}"
    )
    t.start()


# ------------------------------------------------------------------ #
# Main Prediction Pipeline
# ------------------------------------------------------------------ #


def make_predictions(lat: float, lon: float, background: bool = False, force_refresh: bool = False):
    """
    Full prediction pipeline:

    1. Ensure global model is loaded.
    2. Check if (lat, lon) is a known training city:
       - Unknown → trigger background full retraining (non-blocking);
                   serve best-effort prediction with current global model.
    3. Check per-city fine-tuned cache:
       - Cache HIT  → load cached fine-tuned weights directly.
       - Cache MISS → fine-tune global model on last 30 days, save to cache.
    4. Run inference with the fine-tuned model → 7-day forecast.
    5. Merge with Open-Meteo physical forecast for chart support.

    Returns:
        DataFrame with columns: date, temp_mean, humidity_mean, precipitation,
        ml_pred, ml_pred_humidity, ml_pred_precipitation
    """
    if GLOBAL_MODEL is None or SCALER is None:
        load_pretrained_model()
        if GLOBAL_MODEL is None or SCALER is None:
            raise RuntimeError(
                "Pre-trained PyTorch model or scaler parameters not loaded."
            )

    pred_path = get_data_path(lat, lon) + ".pred"
    if os.path.exists(pred_path) and not force_refresh:
        is_fresh = is_file_fresh(pred_path, max_age_seconds=86400)
        if is_fresh:
            print(f"[cache HIT] Fresh forecast prediction exists at {pred_path}, loading directly.")
            df_pred = pd.read_csv(pred_path)
            df_pred["date"] = pd.to_datetime(df_pred["date"])
            return df_pred
        else:
            print(f"[cache STALE] Stale forecast prediction exists at {pred_path} (> 1 day old). Loading instantly and triggering background update...")
            trigger_background_prediction_update(lat, lon)
            df_pred = pd.read_csv(pred_path)
            df_pred["date"] = pd.to_datetime(df_pred["date"])
            return df_pred

    seq_len = MODEL_CONFIG.get("seq_len", 30)
    pred_len = MODEL_CONFIG.get("output_len", 7)

    # ---- 1. New-city detection ----------------------------------
    if not _is_known_city(lat, lon):
        print(
            f"[new-city] lat={lat}, lon={lon} not in training set. "
            f"Triggering background retraining..."
        )
        trigger_new_city_retrain(lat, lon)
        # Continue using current global model for this request

    # ---- 2. Fetch last 40 days of actual history ---------------
    df_hist = scrape_last_30_days_daily_data(lat, lon)
    if len(df_hist) < seq_len + pred_len:
        raise ValueError(
            f"Insufficient history fetched (expected {seq_len + pred_len} days, got {len(df_hist)})."
        )

    # ---- 3. Scale data ------------------------------------------
    arr = _scale_df(df_hist)  # [N, 17]

    # ---- 4. Get fine-tuned model (cache or fresh fine-tune) -----
    ft_model = None if force_refresh else _load_finetuned_cache(lat, lon)

    if ft_model is None:
        with fine_tune_lock:
            # Double check inside the lock (respecting force_refresh)
            ft_model = None if force_refresh else _load_finetuned_cache(lat, lon)
            if ft_model is None:
                print(
                    f"[cache MISS] Fine-tuning global model on last {len(df_hist)} days "
                    f"for lat={lat}, lon={lon}..."
                )
                ft_model = fine_tune_on_recent_data(
                    arr_scaled=arr,
                    seq_len=seq_len,
                    pred_len=pred_len,
                    epochs=10,
                    lr=5e-4,
                    background=background,
                )
                _save_finetuned_cache(ft_model, lat, lon)
            else:
                ft_model = ft_model.to(DEVICE)
    else:
        # Move cached model to inference device
        ft_model = ft_model.to(DEVICE)

    # ---- 5. Inference -------------------------------------------
    print("Running fine-tuned LSTM inference on 30-day sequence...")
    input_tensor = (
        torch.from_numpy(arr[-seq_len:])
        .unsqueeze(0)
        .to(DEVICE)
    )  # [1, seq_len, 17]

    with torch.no_grad():
        outputs = ft_model(input_tensor)     # [1, 7, 12]
        scaled_preds = outputs[0].cpu().numpy()  # [7, 12]

    # ---- 6. Inverse-scale predictions ---------------------------
    pred_temp = scaled_preds[:, 0] * SCALER["temp_std"] + SCALER["temp_mean"]
    pred_temp_max = scaled_preds[:, 1] * SCALER["temp_max_std"] + SCALER["temp_max"]
    pred_temp_min = scaled_preds[:, 2] * SCALER["temp_min_std"] + SCALER["temp_min"]
    pred_humidity = scaled_preds[:, 3] * SCALER["humidity_std"] + SCALER["humidity_mean"]
    pred_precipitation = np.clip(
        scaled_preds[:, 4] * SCALER["precipitation_std"] + SCALER["precipitation_mean"],
        0, None,
    )
    pred_wind_speed = np.clip(
        scaled_preds[:, 5] * SCALER["wind_speed_std"] + SCALER["wind_speed"],
        0, None,
    )
    pred_shortwave_radiation = np.clip(
        scaled_preds[:, 6] * SCALER["shortwave_radiation_std"] + SCALER["shortwave_radiation"],
        0, None,
    )
    pred_dew_point = scaled_preds[:, 7] * SCALER["dew_point_std"] + SCALER["dew_point"]
    pred_snowfall = np.clip(
        scaled_preds[:, 8] * SCALER["snowfall_std"] + SCALER["snowfall"],
        0, None,
    )
    pred_wind_gusts = np.clip(
        scaled_preds[:, 9] * SCALER["wind_gusts_std"] + SCALER["wind_gusts"],
        0, None,
    )
    pred_soil_temp = scaled_preds[:, 10] * SCALER["soil_temp_std"] + SCALER["soil_temp"]
    pred_soil_moisture = np.clip(
        scaled_preds[:, 11] * SCALER["soil_moisture_std"] + SCALER["soil_moisture"],
        0, 1.0,
    )

    # ---- 7. Fetch Open-Meteo physical forecast ------------------
    df_forecast = fetch_daily_forecast(lat, lon, df_hist)
    df_forecast = df_forecast.head(pred_len).reset_index(drop=True)

    df_forecast["ml_pred"] = pred_temp[: len(df_forecast)]
    df_forecast["ml_pred_max"] = pred_temp_max[: len(df_forecast)]
    df_forecast["ml_pred_min"] = pred_temp_min[: len(df_forecast)]
    df_forecast["ml_pred_humidity"] = pred_humidity[: len(df_forecast)]
    df_forecast["ml_pred_precipitation"] = pred_precipitation[: len(df_forecast)]
    df_forecast["ml_pred_wind_speed"] = pred_wind_speed[: len(df_forecast)]
    df_forecast["ml_pred_shortwave_radiation"] = pred_shortwave_radiation[: len(df_forecast)]
    df_forecast["ml_pred_dew_point"] = pred_dew_point[: len(df_forecast)]
    df_forecast["ml_pred_snowfall"] = pred_snowfall[: len(df_forecast)]
    df_forecast["ml_pred_wind_gusts"] = pred_wind_gusts[: len(df_forecast)]
    df_forecast["ml_pred_soil_temp"] = pred_soil_temp[: len(df_forecast)]
    df_forecast["ml_pred_soil_moisture"] = pred_soil_moisture[: len(df_forecast)]

    # Save the prediction result atomically for plotting and subsequent cache hits
    _atomic_to_csv(df_forecast, pred_path)

    # Trigger AI service cache refresh
    trigger_ai_insights(lat, lon, df_forecast)

    return df_forecast


# ------------------------------------------------------------------ #
# Chart Generation
# ------------------------------------------------------------------ #


plot_lock = threading.Lock()


def generate_forecast_chart(lat: float, lon: float, save_path: str, chart_type: str = "temperature"):
    """
    Generates a specific weather forecast plot (temperature, humidity, precipitation, or wind_radiation).
    """
    chart_type = chart_type.replace("-", "_").lower().strip()
    if chart_type not in ALLOWED_CHART_TYPES:
        raise ValueError(f"Unsupported chart_type '{chart_type}'. Expected one of {sorted(ALLOWED_CHART_TYPES)}")

    with plot_lock:
        # Load prediction data
        pred_path = get_data_path(lat, lon) + ".pred"
        if is_file_fresh(pred_path, max_age_seconds=86400):
            df_pred = pd.read_csv(pred_path)
            df_pred["date"] = pd.to_datetime(df_pred["date"])
        else:
            df_pred = make_predictions(lat, lon)

        # Load history data (last 14 days)
        hist_path = get_data_path(lat, lon) + ".hist"
        if is_file_fresh(hist_path, max_age_seconds=86400):
            df_hist = pd.read_csv(hist_path)
            df_hist["date"] = pd.to_datetime(df_hist["date"])
        else:
            df_hist = scrape_last_30_days_daily_data(lat, lon)

        df_hist_recent = df_hist.tail(14)

        fig, ax = plt.subplots(figsize=(10, 6))
        try:
            if chart_type == "temperature":
                ax.plot(df_hist_recent["date"], df_hist_recent["temp_mean"],
                         label="History Mean Temp", color="#3a86c8", linewidth=2, marker="o")
                ax.plot(df_pred["date"], df_pred["temp_mean"], label="Open-Meteo Mean Temp",
                         color="#06d6a0", linewidth=1.5, linestyle="--", marker="x")
                ax.plot(df_pred["date"], df_pred["ml_pred"],
                         label="ML Predicted Temp", color="#f15bb5", linewidth=2, marker="s")
                ax.set_ylabel("Temperature (°C)", color="#f15bb5")
                ax.tick_params(axis='y', labelcolor="#f15bb5")

                # Dew Point & Soil Temp (Twin Axis)
                ax2 = ax.twinx()
                if "dew_point" in df_hist_recent.columns:
                    ax2.plot(df_hist_recent["date"], df_hist_recent["dew_point"],
                             label="History Dew Point", color="#a2d2ff", linewidth=1.5, linestyle=":")
                if "ml_pred_dew_point" in df_pred.columns:
                    ax2.plot(df_pred["date"], df_pred["ml_pred_dew_point"],
                             label="ML Dew Point", color="#00f5d4", linewidth=1.5, linestyle=":")
                ax2.set_ylabel("Dew Point (°C)", color="#00f5d4")
                ax2.tick_params(axis='y', labelcolor="#00f5d4")
                ax2.grid(False)

                # Soil Temp
                if "soil_temp" in df_hist_recent.columns:
                    ax.plot(df_hist_recent["date"], df_hist_recent["soil_temp"],
                             label="History Soil Temp", color="#fee440", linewidth=1.5, linestyle="-.")
                if "ml_pred_soil_temp" in df_pred.columns:
                    ax.plot(df_pred["date"], df_pred["ml_pred_soil_temp"],
                             label="ML Soil Temp", color="#f15bb5", linewidth=1.5, linestyle="-.")
                ax.set_title("Temperature, Dew Point & Soil Temp (°C)", fontsize=11, fontweight="bold")
                # Merge legends
                lines, labels = ax.get_legend_handles_labels()
                lines2, labels2 = ax2.get_legend_handles_labels()
                ax.legend(lines + lines2, labels + labels2, frameon=True, facecolor="#2a2a35", edgecolor="#444455", fontsize=7, loc="upper left")
                ax.tick_params(axis='x', rotation=25)

            elif chart_type == "humidity":
                ax.plot(df_hist_recent["date"], df_hist_recent["humidity_mean"],
                         label="History Humidity", color="#3a86c8", linewidth=2, marker="o")
                ax.plot(df_pred["date"], df_pred["humidity_mean"], label="Open-Meteo Humidity",
                         color="#06d6a0", linewidth=1.5, linestyle="--", marker="x")
                ax.plot(df_pred["date"], df_pred["ml_pred_humidity"],
                         label="ML Predicted Humidity", color="#9b5de5", linewidth=2, marker="s")
                ax.set_ylabel("Relative Humidity (%)", color="#9b5de5")
                ax.tick_params(axis='y', labelcolor="#9b5de5")

                # Soil Moisture (Twin Axis)
                ax2 = ax.twinx()
                if "soil_moisture" in df_hist_recent.columns:
                    ax2.plot(df_hist_recent["date"], df_hist_recent["soil_moisture"],
                             label="History Soil Moisture", color="#fee440", linewidth=1.5, marker=".")
                if "ml_pred_soil_moisture" in df_pred.columns:
                    ax2.plot(df_pred["date"], df_pred["ml_pred_soil_moisture"],
                             label="ML Soil Moisture", color="#00f5d4", linewidth=2, marker="s")
                ax2.set_ylabel("Soil Moisture (m³/m³)", color="#00f5d4")
                ax2.tick_params(axis='y', labelcolor="#00f5d4")
                ax2.grid(False)

                ax.set_title("Humidity (%) & Soil Moisture (m³/m³)", fontsize=11, fontweight="bold")
                lines, labels = ax.get_legend_handles_labels()
                lines2, labels2 = ax2.get_legend_handles_labels()
                ax.legend(lines + lines2, labels + labels2, frameon=True, facecolor="#2a2a35", edgecolor="#444455", fontsize=7, loc="upper left")
                ax.tick_params(axis='x', rotation=25)

            elif chart_type == "precipitation":
                ax.plot(df_hist_recent["date"], df_hist_recent["precipitation"],
                         label="History Precipitation", color="#3a86c8", linewidth=2, marker="o")
                ax.plot(df_pred["date"], df_pred["precipitation"], label="Open-Meteo Precipitation",
                         color="#06d6a0", linewidth=1.5, linestyle="--", marker="x")
                ax.plot(df_pred["date"], df_pred["ml_pred_precipitation"],
                         label="ML Predicted Precipitation", color="#00f5d4", linewidth=2, marker="s")
                ax.set_ylabel("Precipitation (mm)", color="#00f5d4")
                ax.tick_params(axis='y', labelcolor="#00f5d4")

                # Snowfall (Twin Axis)
                ax2 = ax.twinx()
                if "snowfall" in df_hist_recent.columns:
                    ax2.plot(df_hist_recent["date"], df_hist_recent["snowfall"],
                             label="History Snowfall", color="#a2d2ff", linewidth=1.5, marker=".")
                if "ml_pred_snowfall" in df_pred.columns:
                    ax2.plot(df_pred["date"], df_pred["ml_pred_snowfall"],
                             label="ML Snowfall", color="#f15bb5", linewidth=2, marker="s")
                ax2.set_ylabel("Snowfall (cm)", color="#f15bb5")
                ax2.tick_params(axis='y', labelcolor="#f15bb5")
                ax2.grid(False)

                ax.set_title("Precipitation (mm) & Snowfall (cm)", fontsize=11, fontweight="bold")
                lines, labels = ax.get_legend_handles_labels()
                lines2, labels2 = ax2.get_legend_handles_labels()
                ax.legend(lines + lines2, labels + labels2, frameon=True, facecolor="#2a2a35", edgecolor="#444455", fontsize=7, loc="upper left")
                ax.tick_params(axis='x', rotation=25)

            elif chart_type == "wind_radiation":
                ax.plot(df_hist_recent["date"], df_hist_recent["wind_speed"] if "wind_speed" in df_hist_recent.columns else np.zeros(len(df_hist_recent)),
                         label="History Wind Speed", color="#3a86c8", linewidth=2, marker="o")
                ax.plot(df_pred["date"], df_pred["wind_speed"] if "wind_speed" in df_pred.columns else np.zeros(len(df_pred)),
                         label="Open-Meteo Wind Speed", color="#06d6a0", linewidth=1.5, linestyle="--", marker="x")
                ax.plot(df_pred["date"], df_pred["ml_pred_wind_speed"] if "ml_pred_wind_speed" in df_pred.columns else np.zeros(len(df_pred)),
                         label="ML Predicted Wind Speed", color="#fee440", linewidth=2, marker="s")
                # Wind Gusts
                if "wind_gusts" in df_hist_recent.columns:
                    ax.plot(df_hist_recent["date"], df_hist_recent["wind_gusts"],
                             label="History Wind Gusts", color="#ff006e", linewidth=1.5, linestyle=":")
                if "ml_pred_wind_gusts" in df_pred.columns:
                    ax.plot(df_pred["date"], df_pred["ml_pred_wind_gusts"],
                             label="ML Wind Gusts", color="#00f5d4", linewidth=1.5, linestyle=":")
                ax.set_ylabel("Wind / Gusts (km/h)", color="#fee440")
                ax.tick_params(axis='y', labelcolor="#fee440")
                
                # Solar Radiation (Twin Axis)
                ax2 = ax.twinx()
                ax2.plot(df_hist_recent["date"], df_hist_recent["shortwave_radiation"] if "shortwave_radiation" in df_hist_recent.columns else np.zeros(len(df_hist_recent)),
                         label="History Radiation", color="#a2d2ff", linewidth=1, marker=".", alpha=0.6)
                ax2.plot(df_pred["date"], df_pred["shortwave_radiation"] if "shortwave_radiation" in df_pred.columns else np.zeros(len(df_pred)),
                         label="Open-Meteo Radiation", color="#00bbf9", linewidth=1, linestyle=":", marker=".", alpha=0.6)
                ax2.plot(df_pred["date"], df_pred["ml_pred_shortwave_radiation"] if "ml_pred_shortwave_radiation" in df_pred.columns else np.zeros(len(df_pred)),
                         label="ML Predicted Radiation", color="#f15bb5", linewidth=1.5, marker="s", alpha=0.8)
                ax2.set_ylabel("Solar Radiation (MJ/m²)", color="#f15bb5")
                ax2.tick_params(axis='y', labelcolor="#f15bb5")
                ax2.grid(False) # avoid overlapping grid lines
                
                ax.set_title("Wind/Gusts (km/h) & Radiation (MJ/m²)", fontsize=11, fontweight="bold")
                
                # Merge legends for twin axis
                lines, labels = ax.get_legend_handles_labels()
                lines2, labels2 = ax2.get_legend_handles_labels()
                ax.legend(lines + lines2, labels + labels2, frameon=True, facecolor="#2a2a35", edgecolor="#444455", fontsize=7, loc="upper left")
                ax.tick_params(axis='x', rotation=25)

            plt.tight_layout()
            plt.savefig(save_path, facecolor="#1e1e24", edgecolor="none")
            print(f"Chart saved successfully to {save_path}")
        finally:
            plt.close(fig)

