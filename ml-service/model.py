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

import contextlib
import copy
import gc
import os
import json
import datetime
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
import requests
import pandas as pd
import numpy as np

import torch
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

from config import (
    BASE_DIR, PRETRAINED_DIR, FINETUNED_DIR,
    get_data_path, coord_key, haversine_km, is_file_fresh, POD_ID,
    resolve_pretrained_file, utc_now,
)
from data_utils import scale_dataframe, inverse_scale_predictions
from weather_api import (
    scrape_last_30_days_daily_data,
    fetch_daily_forecast,
)
from visualizer import generate_forecast_chart as generate_forecast_chart
import ml_lock

try:
    import gpu_scheduler
except ImportError:
    _shared_dir = os.path.abspath(os.path.join(BASE_DIR, "..", "shared"))
    if _shared_dir not in sys.path:
        sys.path.insert(0, _shared_dir)
    import gpu_scheduler

# Per-thread reusable HTTP session for AI trigger calls (requests.Session is not thread-safe)
_trigger_thread_local = threading.local()


def _get_trigger_session() -> requests.Session:
    sess = getattr(_trigger_thread_local, "session", None)
    if sess is None:
        sess = requests.Session()
        adapter = requests.adapters.HTTPAdapter(pool_connections=8, pool_maxsize=8)
        sess.mount("http://", adapter)
        sess.mount("https://", adapter)
        _trigger_thread_local.session = sess
    return sess


# Bounded thread pool for non-blocking AI insight trigger dispatch
_trigger_executor = ThreadPoolExecutor(
    max_workers=int(os.environ.get("AI_TRIGGER_WORKERS", "4")),
    thread_name_prefix="trigger-ai",
)

# Configure PyTorch CPU thread count dynamically based on TORCH_THREADS env var.
# Default to 2 for optimal CPU performance, or use env value.
_torch_threads = int(os.environ.get("TORCH_THREADS", "2"))
torch.set_num_threads(_torch_threads)
print(f"[config] PyTorch threads={_torch_threads}")

# ------------------------------------------------------------------ #
# Paths  (directories come from config.py; only file-level paths here)
# ------------------------------------------------------------------ #

MODEL_PATH = os.path.join(PRETRAINED_DIR, "global_weather_model.pth")
SCALER_PATH = os.path.join(PRETRAINED_DIR, "scaler_params.json")
CONFIG_PATH = os.path.join(PRETRAINED_DIR, "model_config.json")
CITIES_INDEX_PATH = os.path.join(PRETRAINED_DIR, "training_cities.json")

# Fine-tuned model cache TTL: refresh after this many days
CACHE_TTL_DAYS = int(os.environ.get("CACHE_TTL_DAYS", "7"))

# Distance threshold (decimal degrees ≈ ~15 km) to consider a
# coordinate "matched" to a known training city.
KNOWN_CITY_RADIUS = 0.15

# ------------------------------------------------------------------ #
# Default arch config (fallback if model_config.json absent).
# These MUST match train_local.py MODEL_CONFIG.
# ------------------------------------------------------------------ #

from model_arch import WeatherLSTM, _DEFAULT_CONFIG, WeightedMSELoss

# ------------------------------------------------------------------ #
# Global state
# ------------------------------------------------------------------ #

SCALER = None
GLOBAL_MODEL = None
MODEL_CONFIG = dict(_DEFAULT_CONFIG)

# Set of (lat, lon) tuples from training, for new-city detection
_TRAINING_COORDS: list = []

# Lock for new-city retraining (only one background job at a time)
_retrain_lock = threading.Lock()

# RLock for fine-tuning and cache operations (prevents concurrent CPU/OOM spikes)
# RLock allows safe nested acquisition; timeout fallback prevents deadlocks.
fine_tune_lock = threading.RLock()

# Lock protecting GLOBAL_MODEL reload to prevent races between
# concurrent retrain completion and inference threads.
_model_load_lock = threading.RLock()


# ------------------------------------------------------------------ #
# Model Loading
# ------------------------------------------------------------------ #


def load_pretrained_model() -> bool:
    """
    Load scaler, arch config, and model weights from pretrained/.
    Also loads the training cities index for new-city detection.
    Safe to call multiple times (reloads after retraining).
    Builds all artifacts into local variables before swapping globals
    atomically under _model_load_lock.
    """
    global SCALER, GLOBAL_MODEL, MODEL_CONFIG, _TRAINING_COORDS

    # 1. Scaler params
    new_scaler = None
    scaler_path = resolve_pretrained_file("scaler_params.json")
    if os.path.exists(scaler_path):
        with open(scaler_path, "r", encoding="utf-8") as f:
            new_scaler = json.load(f)
        print("Successfully loaded scaler parameters:", new_scaler)
    else:
        print(f"Warning: scaler parameters not found at {scaler_path}")

    # 2. Arch config (written by train_local.py)
    config_path = resolve_pretrained_file("model_config.json")
    if os.path.exists(config_path):
        with open(config_path, "r", encoding="utf-8") as f:
            new_config = json.load(f)
        print(f"Model config loaded: {new_config}")
    else:
        new_config = dict(_DEFAULT_CONFIG)
        print(
            f"Warning: model_config.json not found at {config_path}. "
            f"Using defaults: {new_config}"
        )

    # 3. Model weights (fully build, load_state_dict, and eval() before swapping globals)
    new_model = None
    model_load_failed = False
    model_path = resolve_pretrained_file("global_weather_model.pth")
    if os.path.exists(model_path):
        try:
            candidate = WeatherLSTM(
                input_dim=new_config["input_dim"],
                hidden_dim=new_config["hidden_dim"],
                num_layers=new_config["num_layers"],
                output_len=new_config["output_len"],
                output_dim=new_config["output_dim"],
                dropout=new_config["dropout"],
                bidirectional=new_config.get("bidirectional", True),
            )
            candidate.load_state_dict(
                torch.load(model_path, map_location="cpu", weights_only=True)
            )
            candidate.eval()
            new_model = candidate
            print(
                f"Successfully loaded pre-trained LSTM model weights "
                f"(hidden={new_config['hidden_dim']}, "
                f"layers={new_config['num_layers']}, "
                f"bidirectional={new_config.get('bidirectional', True)})"
            )
        except Exception as e:
            print(f"Error loading PyTorch LSTM weights: {e}")
            new_model = None
            model_load_failed = True
    else:
        print(f"Warning: PyTorch model weights not found at {model_path}")

    # 4. Training cities index (lat/lon pairs used during initial training)
    cities_index_path = resolve_pretrained_file("training_cities.json")
    if os.path.exists(cities_index_path):
        with open(cities_index_path, "r", encoding="utf-8") as f:
            new_coords = json.load(f)
        print(f"Training cities index loaded: {len(new_coords)} cities")
    else:
        new_coords = []
        print(
            "Warning: training_cities.json not found. "
            "New-city detection disabled until training is run."
        )

    # Atomically swap all globals together under _model_load_lock.
    # If reloading failed while a healthy model is already loaded, keep the existing model/scaler/config.
    with _model_load_lock:
        if (model_load_failed or new_model is None or new_scaler is None) and GLOBAL_MODEL is not None:
            print("Warning: Keeping previously loaded GLOBAL_MODEL after failed/incomplete reload.")
            return False
        SCALER = new_scaler
        MODEL_CONFIG = new_config
        GLOBAL_MODEL = new_model
        _TRAINING_COORDS = new_coords
    return not (model_load_failed or new_model is None or new_scaler is None)


def resolve_runtime_device(
    background: bool = False,
    model_config: dict | None = None,
    manager=None,
) -> torch.device:
    """Resolve runtime device via gpu_scheduler without eagerly touching torch.cuda."""
    mgr = gpu_scheduler.get_default_manager() if manager is None else manager
    if model_config is None:
        with _model_load_lock:
            cfg = dict(MODEL_CONFIG)
    else:
        cfg = model_config
    required_mb = gpu_scheduler.estimate_ml_vram_mb(model_config=cfg)
    role = os.environ.get("ML_SERVICE_ROLE", "active").strip().lower()
    workload = "ml_bg" if role == "background" else "ml_active"
    decision = mgr.acquire_persistent_slot(workload=workload, required_mb=required_mb)
    return torch.device(decision.device)


def get_gpu_status() -> dict:
    """Return JSON-serializable GPU scheduler status without touching torch.cuda."""
    return gpu_scheduler.get_default_manager().status_dict()


def _clone_global_model(device: torch.device | str | None = None) -> "WeatherLSTM":
    """Thread-safely deep-copy GLOBAL_MODEL onto `device` (default CPU) under _model_load_lock.
    GLOBAL_MODEL itself always remains strictly on CPU."""
    target_device = torch.device("cpu") if device is None else torch.device(device)
    with _model_load_lock:
        if GLOBAL_MODEL is None:
            raise RuntimeError("Global model not loaded — call load_pretrained_model() first.")
        cloned = copy.deepcopy(GLOBAL_MODEL)
    return cloned.to(target_device)


# get_cached_weather_data is imported from weather_api


# Load on import
load_pretrained_model()


# ------------------------------------------------------------------ #
# Utility helpers  (get_data_path, coord_key, is_file_fresh → config.py)
# ------------------------------------------------------------------ #


def _finetuned_path(lat: float, lon: float) -> str:
    return os.path.join(FINETUNED_DIR, f"finetuned_{coord_key(lat, lon)}.pth")


def _finetuned_meta_path(lat: float, lon: float) -> str:
    return os.path.join(FINETUNED_DIR, f"finetuned_{coord_key(lat, lon)}.meta.json")


def _is_known_city(lat: float, lon: float) -> bool:
    """
    Return True if (lat, lon) is within KNOWN_CITY_RADIUS decimal degrees
    of any city used during initial training.
    """
    with _model_load_lock:
        coords = list(_TRAINING_COORDS)
    if not coords:
        return True  # If no index exists, assume known (safe default)
    for c in coords:
        if abs(c["lat"] - lat) < KNOWN_CITY_RADIUS and abs(c["lon"] - lon) < KNOWN_CITY_RADIUS:
            return True
    return False


def _is_cache_fresh(
    lat: float,
    lon: float,
    min_updated_at: datetime.datetime | None = None,
) -> bool:
    """Return True if the per-city fine-tuned weights are within CACHE_TTL_DAYS (and newer than min_updated_at if set)."""
    meta_path = _finetuned_meta_path(lat, lon)
    pt_path = _finetuned_path(lat, lon)
    if not os.path.exists(meta_path):
        return False
    if not os.path.exists(pt_path):
        return False
    try:
        with open(meta_path, encoding="utf-8") as f:
            meta = json.load(f)
        # Prefer updated_at over created_at for freshness check (require updated_at when min_updated_at is set)
        ts_str = (
            meta.get("updated_at")
            if min_updated_at is not None
            else (meta.get("updated_at") or meta.get("created_at"))
        )
        if not ts_str:
            return False
        updated = datetime.datetime.fromisoformat(str(ts_str).strip().replace("Z", "+00:00"))
        if updated.tzinfo is not None:
            updated = updated.astimezone(datetime.timezone.utc).replace(tzinfo=None)
        if min_updated_at is not None and updated <= min_updated_at:
            return False
        age_days = (utc_now() - updated).total_seconds() / 86400.0
        return age_days < CACHE_TTL_DAYS
    except Exception:
        return False


def _save_finetuned_cache(model: "WeatherLSTM", lat: float, lon: float) -> None:
    """Persist finite fine-tuned weights (float16 when within safe bounds, else float32) + metadata atomically."""
    os.makedirs(FINETUNED_DIR, exist_ok=True)
    pt_path = _finetuned_path(lat, lon)

    fp16_max = 65504.0
    state_dict = model.state_dict()
    save_state_dict = {}
    for k, v in state_dict.items():
        cpu_v = v.detach().cpu()
        if cpu_v.is_floating_point():
            if not torch.isfinite(cpu_v).all():
                raise ValueError(f"Refusing to cache non-finite weight tensor '{k}' for ({lat}, {lon})")
            max_abs = float(cpu_v.abs().max().item()) if cpu_v.numel() > 0 else 0.0
            if max_abs <= fp16_max:
                half_v = cpu_v.half()
                save_state_dict[k] = half_v if torch.isfinite(half_v).all() else cpu_v.float()
            else:
                save_state_dict[k] = cpu_v.float()
        else:
            save_state_dict[k] = cpu_v

    fd, tmp_pt = tempfile.mkstemp(dir=FINETUNED_DIR, suffix=".pth.tmp", prefix="ft_")
    os.close(fd)
    try:
        torch.save(save_state_dict, tmp_pt)
        os.replace(tmp_pt, pt_path)
    except Exception:
        if os.path.exists(tmp_pt):
            try:
                os.remove(tmp_pt)
            except OSError:
                pass
        raise

    now_str = utc_now().isoformat()
    meta_path = _finetuned_meta_path(lat, lon)
    existing_meta = {}
    if os.path.exists(meta_path):
        try:
            with open(meta_path, encoding="utf-8") as f:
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
    fd_m, tmp_meta = tempfile.mkstemp(dir=FINETUNED_DIR, suffix=".json.tmp", prefix="meta_")
    try:
        with os.fdopen(fd_m, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
            f.write("\n")
        os.replace(tmp_meta, meta_path)
    except Exception:
        if os.path.exists(tmp_meta):
            try:
                os.remove(tmp_meta)
            except OSError:
                pass
        raise

    # Clean up legacy compressed file (.pth.gz) if it exists
    gz_path = os.path.join(FINETUNED_DIR, f"finetuned_{coord_key(lat, lon)}.pth.gz")
    if os.path.exists(gz_path):
        try:
            os.remove(gz_path)
            print(f"[cache] Removed legacy gzip compressed file: {gz_path}")
        except OSError:
            pass

    print(f"Fine-tuned weights cached: {pt_path}")


def _load_finetuned_cache(
    lat: float,
    lon: float,
    min_updated_at: datetime.datetime | None = None,
) -> "WeatherLSTM | None":
    """Load cached fine-tuned weights if they exist, are fresh, and contain only finite values."""
    if not _is_cache_fresh(lat, lon, min_updated_at=min_updated_at):
        return None
    pt_path = _finetuned_path(lat, lon)
    meta_path = _finetuned_meta_path(lat, lon)
    try:
        with _model_load_lock:
            cfg = dict(MODEL_CONFIG)
        ft = WeatherLSTM(
            input_dim=cfg["input_dim"],
            hidden_dim=cfg["hidden_dim"],
            num_layers=cfg["num_layers"],
            output_len=cfg["output_len"],
            output_dim=cfg["output_dim"],
            dropout=cfg["dropout"],
            bidirectional=cfg.get("bidirectional", True),
        )
        if os.path.exists(pt_path):
            state_dict = torch.load(pt_path, map_location="cpu", weights_only=True)
            if not isinstance(state_dict, dict):
                raise ValueError("Cached state_dict is not a dict")
            float_state_dict = {}
            for k, v in state_dict.items():
                if not isinstance(v, torch.Tensor):
                    raise ValueError(f"Cached weight '{k}' is not a Tensor")
                if v.is_floating_point():
                    fv = v.float()
                    if not torch.isfinite(fv).all():
                        raise ValueError(f"Cached weight tensor '{k}' contains NaN/Inf")
                    float_state_dict[k] = fv
                else:
                    float_state_dict[k] = v
            ft.load_state_dict(float_state_dict)
            ft.eval()
            print(f"[cache HIT] Loaded fine-tuned weights for lat={lat}, lon={lon}")
            return ft
        return None
    except Exception as e:
        print(f"[cache] Failed to load cached fine-tuned model for ({lat}, {lon}): {e}. Removing corrupt cache files.")
        for bad_path in (pt_path, meta_path):
            if os.path.exists(bad_path):
                try:
                    os.remove(bad_path)
                except OSError:
                    pass
        return None


# ------------------------------------------------------------------ #
# Fine-tuning on last 30 days
# ------------------------------------------------------------------ #


def _compute_dynamic_epochs(n_samples: int, background: bool) -> int:
    """Scale fine-tuning epochs based on available training samples.

    Fewer samples = fewer epochs to avoid overfitting on padded data.
    Background tasks get fewer epochs to yield CPU.
    """
    if n_samples <= 1:
        return 3
    elif n_samples <= 10:
        return 5
    elif n_samples <= 30:
        return 8
    else:
        base = 12
        return max(4, base // 2) if background else base


def _run_fine_tune_on_device(
    xs: list,
    ys: list,
    epochs: int,
    lr: float,
    background: bool,
    heartbeat_cb,
    run_device: torch.device,
) -> "WeatherLSTM":
    """Execute fine-tuning on `run_device` and return the finished model on CPU."""
    ft_model = _clone_global_model(device=run_device)
    succeeded = False
    try:
        ft_model.train()

        X_t = torch.from_numpy(np.array(xs)).to(run_device)
        Y_t = torch.from_numpy(np.array(ys)).to(run_device)

        loader = DataLoader(
            TensorDataset(X_t, Y_t),
            batch_size=min(16, len(xs)),
            shuffle=True,
        )

        optimizer = optim.AdamW(ft_model.parameters(), lr=lr, weight_decay=1e-3)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=1e-5)
        criterion = WeightedMSELoss()

        use_amp = run_device.type == "cuda"
        amp_dtype = gpu_scheduler.select_torch_cuda_dtype(torch) if use_amp else torch.float32
        use_scaler = use_amp and (amp_dtype == torch.float16)
        amp_scaler = torch.amp.GradScaler("cuda", enabled=use_scaler) if use_amp else None

        print(f"  [fine-tune] epochs={epochs} (samples={len(xs)}, bg={background}, device={run_device})")
        for ep in range(epochs):
            ep_loss = 0.0
            for bx, by in loader:
                optimizer.zero_grad(set_to_none=True)
                autocast_ctx = (
                    torch.amp.autocast("cuda", enabled=True, dtype=amp_dtype)
                    if use_amp
                    else contextlib.nullcontext()
                )
                with autocast_ctx:
                    pred = ft_model(bx)
                    loss = criterion(pred, by)
                if not torch.isfinite(loss):
                    raise ValueError(f"Non-finite fine-tuning loss encountered at epoch {ep + 1}: {loss.item()}")
                if amp_scaler is not None:
                    amp_scaler.scale(loss).backward()
                    amp_scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(ft_model.parameters(), max_norm=1.0)
                    amp_scaler.step(optimizer)
                    amp_scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(ft_model.parameters(), max_norm=1.0)
                    optimizer.step()
                ep_loss += loss.item()
                if background:
                    time.sleep(0.25)
            scheduler.step()
            if heartbeat_cb is not None:
                heartbeat_cb()
            if background:
                time.sleep(0.6)
            print(
                f"  [fine-tune] epoch {ep+1}/{epochs}  "
                f"loss={ep_loss/len(loader):.6f}"
            )

        for name, tensor in ft_model.state_dict().items():
            if tensor.is_floating_point() and not torch.isfinite(tensor).all():
                raise ValueError(f"Non-finite weight tensor '{name}' produced during fine-tuning.")

        ft_model.eval()
        succeeded = True
    finally:
        if run_device.type == "cuda":
            try:
                if torch.cuda.is_initialized():
                    torch.cuda.synchronize()
            except Exception:
                pass
            if succeeded:
                ft_model = ft_model.to("cpu")
            else:
                try:
                    ft_model = ft_model.to("cpu")
                except Exception:
                    pass
    return ft_model


def fine_tune_on_recent_data(
    arr_scaled: np.ndarray,
    seq_len: int = 30,
    pred_len: int = 7,
    epochs: int = None,
    lr: float = 2.5e-4,
    background: bool = False,
    heartbeat_cb=None,
    device: torch.device | str | None = None,
    manager=None,
) -> "WeatherLSTM":
    """
    Deep-copy the global model and fine-tune it on recent city data.
    The global model weights are NEVER mutated and returned weights are on CPU.
    Retries once on CPU outside the exception traceback if CUDA OOM occurs.
    """
    mgr = gpu_scheduler.get_default_manager() if manager is None else manager
    run_device = (
        resolve_runtime_device(background=background, manager=mgr)
        if device is None
        else torch.device(device)
    )

    # Build sliding-window samples from the recent array
    xs, ys = [], []
    for i in range(len(arr_scaled) - seq_len - pred_len + 1):
        xs.append(arr_scaled[i: i + seq_len])
        ys.append(arr_scaled[i + seq_len: i + seq_len + pred_len, :12])

    if not xs:
        print("[fine-tune] Insufficient rows; using padded single-sample mode.")
        input_dim = arr_scaled.shape[1]
        output_dim = int(MODEL_CONFIG.get("output_dim", 12))
        x_np = arr_scaled[-seq_len:] if len(arr_scaled) >= seq_len else arr_scaled
        if len(x_np) < seq_len:
            pad = np.zeros((seq_len - len(x_np), input_dim), dtype=np.float32)
            x_np = np.vstack([pad, x_np])
        y_np = arr_scaled[-pred_len:, :output_dim] if len(arr_scaled) >= pred_len else arr_scaled[:, :output_dim]
        if len(y_np) < pred_len:
            pad = np.zeros((pred_len - len(y_np), output_dim), dtype=np.float32)
            y_np = np.vstack([y_np, pad])
        xs, ys = [x_np], [y_np]

    if epochs is None:
        epochs = min(8, _compute_dynamic_epochs(len(xs), background))

    # Phase 1: run on requested device; exit `except` block before GPU cleanup/retry
    oom_triggered = False
    try:
        return _run_fine_tune_on_device(
            xs=xs,
            ys=ys,
            epochs=epochs,
            lr=lr,
            background=background,
            heartbeat_cb=heartbeat_cb,
            run_device=run_device,
        )
    except Exception as exc:
        if gpu_scheduler.is_cuda_oom_error(exc, torch_mod=torch, device_type=run_device.type):
            print(f"[fine-tune] CUDA OOM detected ({exc}); falling back to CPU.")
            oom_triggered = True
        else:
            raise

    # Phase 2 (outside `except`): traceback frames are cleared; reclaim GPU memory & retry on CPU
    if oom_triggered:
        gc.collect()
        mgr.mark_oom_fallback(reason="cuda_oom")
        return _run_fine_tune_on_device(
            xs=xs,
            ys=ys,
            epochs=epochs,
            lr=lr,
            background=background,
            heartbeat_cb=heartbeat_cb,
            run_device=torch.device("cpu"),
        )


def _run_inference_on_device(
    ft_model: "WeatherLSTM",
    seq_array: np.ndarray,
    run_device: torch.device,
) -> np.ndarray:
    """Run forward inference on `run_device` and return CPU numpy predictions [pred_len, 12]."""
    infer_model = None
    try:
        infer_model = ft_model.to(run_device)
        infer_model.eval()
        input_tensor = (
            torch.from_numpy(seq_array)
            .unsqueeze(0)
            .to(run_device)
        )  # [1, seq_len, 17]

        use_amp = run_device.type == "cuda"
        amp_dtype = gpu_scheduler.select_torch_cuda_dtype(torch) if use_amp else torch.float32
        autocast_ctx = (
            torch.amp.autocast("cuda", enabled=True, dtype=amp_dtype)
            if use_amp
            else contextlib.nullcontext()
        )

        with torch.inference_mode():
            with autocast_ctx:
                outputs = infer_model(input_tensor)     # [1, 7, 12]
            scaled_preds = outputs[0].float().cpu().numpy()  # [7, 12]
        return scaled_preds
    finally:
        if run_device.type == "cuda":
            try:
                if torch.cuda.is_initialized():
                    torch.cuda.synchronize()
            except Exception:
                pass
            target = infer_model if infer_model is not None else ft_model
            try:
                target.to("cpu")
            except Exception:
                pass


# ------------------------------------------------------------------ #
# New-city full retraining (runs in background thread inside container)
# ------------------------------------------------------------------ #


def _run_full_retrain_for_new_city(lat: float, lon: float) -> None:
    """
    Run train_city.py inside the container to update the global model
    with 365 days of data from the new city.

    Caller must hold _retrain_lock; this worker always releases it in finally.
    """
    try:
        print(
            f"\n[retrain] New city detected (lat={lat}, lon={lon}). "
            f"Starting city-specific retraining via train_city.py...\n"
        )
        train_script = os.path.join(BASE_DIR, "train_city.py")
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
    finally:
        _retrain_lock.release()


def _invalidate_cache(lat: float, lon: float) -> None:
    """Delete stale fine-tuned cache files for a coordinate."""
    paths = [
        _finetuned_path(lat, lon),
        os.path.join(FINETUNED_DIR, f"finetuned_{coord_key(lat, lon)}.pth.gz"),
        _finetuned_meta_path(lat, lon),
        get_data_path(lat, lon) + ".pred"
    ]
    for path in paths:
        if os.path.exists(path):
            try:
                os.remove(path)
            except OSError:
                pass


def trigger_new_city_retrain(lat: float, lon: float) -> bool:
    """
    Atomically acquire _retrain_lock and spawn a background thread to retrain
    the global model for a new city.
    Returns True if retraining started, False if skipped or already running.
    """
    if os.environ.get("ML_SERVICE_ROLE", "active") == "background":
        print("[retrain] Skipping new-city retraining on read-only background pod.")
        return False
    if not _retrain_lock.acquire(blocking=False):
        print("[retrain] Retraining already in progress — skipping duplicate trigger.")
        return False
    try:
        t = threading.Thread(
            target=_run_full_retrain_for_new_city,
            args=(lat, lon),
            daemon=True,
            name="retrain-new-city",
        )
        t.start()
    except Exception:
        _retrain_lock.release()
        raise
    print(f"[retrain] Background retraining started for lat={lat}, lon={lon}")
    return True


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


# scrape, rate limit, and forecast API helpers are imported from weather_api


_active_bg_updates = set()
_bg_update_lock = threading.Lock()

def trigger_background_prediction_update(lat: float, lon: float):
    ck = coord_key(lat, lon)
    with _bg_update_lock:
        if ck in _active_bg_updates:
            print(f"[background-update] Update already in progress for {ck} — skipping trigger.")
            return
        _active_bg_updates.add(ck)
        
    def run_update():
        try:
            print(f"[background-update] Starting background prediction update for lat={lat}, lon={lon}...")
            make_predictions(lat, lon, background=True, force_refresh=True)
            print(f"[background-update] Background prediction update complete for lat={lat}, lon={lon}.")
        except Exception as e:
            print(f"[background-update] Error during background prediction update for lat={lat}, lon={lon}: {e}")
        finally:
            with _bg_update_lock:
                _active_bg_updates.discard(ck)

    t = threading.Thread(
        target=run_update,
        daemon=True,
        name=f"bg-update-{ck}"
    )
    t.start()
    print(f"[background-update] Spawned thread to update predictions for lat={lat}, lon={lon}")


def trigger_ai_insights(lat: float, lon: float, df_forecast=None):
    # Find closest training city within 50 km, else fall back to coordinate label
    lat_r = round(float(lat), 2) + 0.0
    lon_r = round(float(lon), 2) + 0.0
    city_name = f"Location ({lat_r}, {lon_r})"
    with _model_load_lock:
        coords_snapshot = list(_TRAINING_COORDS)
    if coords_snapshot:
        min_dist_km = float("inf")
        best_name = None
        for c in coords_snapshot:
            if "lat" in c and "lon" in c:
                dist_km = haversine_km(lat, lon, float(c["lat"]), float(c["lon"]))
                if dist_km < min_dist_km:
                    min_dist_km = dist_km
                    best_name = c.get("name")
        if best_name and min_dist_km <= 50.0:
            city_name = str(best_name)
    city_name = city_name.strip()[:100] or f"Location ({lat_r}, {lon_r})"

    role = os.environ.get("ML_SERVICE_ROLE", "active")
    priority = "high" if role == "active" else "low"

    print(f"[trigger-ai] Forecasting finished for {city_name} ({lat}, {lon}). Triggering AI background and normal services with priority={priority}...")

    # 4 insight types (temperature, humidity, precipitation, wind_radiation)
    types = ["temperature", "humidity", "precipitation", "wind-radiation"]

    def _extract_sig_vals(df_obj, col_name: str):
        if col_name not in df_obj.columns:
            return []
        out = []
        for val in df_obj[col_name]:
            if val is not None and not isinstance(val, bool) and not pd.isna(val):
                try:
                    fval = float(val)
                    if np.isfinite(fval):
                        out.append(f"{round(fval, 2) + 0.0}")
                except (ValueError, TypeError):
                    pass
        return out

    def get_forecast_signature(type_name: str, df) -> str:
        if df is None:
            return ""
        if not isinstance(df, pd.DataFrame):
            return ""
        normalized_type = type_name.replace("-", "_").lower().strip()
        if normalized_type == "wind_radiation":
            wind_vals = _extract_sig_vals(df, "ml_pred_wind_speed")
            _rad_env = os.environ.get("AI_INCLUDE_RAD_SIGNATURE", "true").strip().lower()
            if _rad_env not in ("0", "false", "no", "off"):
                rad_vals = _extract_sig_vals(df, "ml_pred_shortwave_radiation")
                if not wind_vals and not rad_vals:
                    return ""
                if rad_vals:
                    return f"{','.join(wind_vals)}|rad:{','.join(rad_vals)}"
            return ",".join(wind_vals)
        keys_map = {
            "temperature": "ml_pred",
            "humidity": "ml_pred_humidity",
            "precipitation": "ml_pred_precipitation",
        }
        col = keys_map.get(normalized_type, "ml_pred")
        return ",".join(_extract_sig_vals(df, col))

    # Run on bounded ThreadPoolExecutor so triggers remain non-blocking and bounded
    def run_triggers():
        split_services = os.environ.get("AI_SPLIT_SERVICES", "false").lower() == "true"
        ai_port = os.environ.get("AI_PORT", "8010")
        ai_host = os.environ.get("AI_HOST", "scalable-ai-service")
        ai_bg_host = os.environ.get("AI_BG_HOST", "scalable-ai-service-background")
        sess = _get_trigger_session()

        for t in types:
            sig = ""
            try:
                sig = get_forecast_signature(t, df_forecast)
            except Exception as e:
                print(f"[trigger-ai] Failed to calculate signature for {t}: {e}")

            payload = {
                "city": city_name,
                "latitude": lat,
                "longitude": lon,
                "priority": priority,
                "forecast_signature": sig or None,
            }

            if split_services:
                bg_url = f"http://scalable-ai-service-background-{t}:{ai_port}/api/ai/trigger"
                normal_url = f"http://scalable-ai-service-{t}:{ai_port}/api/ai/trigger"
            else:
                payload["insight_type"] = t.replace("-", "_")
                bg_url = f"http://{ai_bg_host}:{ai_port}/api/ai/trigger"
                normal_url = f"http://{ai_host}:{ai_port}/api/ai/trigger"

            try:
                resp = sess.post(bg_url, json=payload, timeout=3.0)
                print(f"[trigger-ai] Triggered bg {t} service: HTTP {resp.status_code}")
            except Exception as ex:
                print(f"[trigger-ai] Failed to trigger bg {t} service at {bg_url}: {ex}")

            try:
                resp = sess.post(normal_url, json=payload, timeout=3.0)
                print(f"[trigger-ai] Triggered normal {t} service: HTTP {resp.status_code}")
            except Exception as ex:
                print(f"[trigger-ai] Failed to trigger normal {t} service at {normal_url}: {ex}")

    try:
        _trigger_executor.submit(run_triggers)
    except RuntimeError as ex:
        print(f"[trigger-ai] Could not schedule AI trigger for {coord_key(lat, lon)}: {ex}")


# ------------------------------------------------------------------ #
# Main Prediction Pipeline
# ------------------------------------------------------------------ #


def make_predictions(lat: float, lon: float, background: bool = False, force_refresh: bool = False, lock_held: bool = False):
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
    with _model_load_lock:
        if GLOBAL_MODEL is None or SCALER is None:
            load_pretrained_model()
        if GLOBAL_MODEL is None or SCALER is None:
            raise RuntimeError(
                "Pre-trained PyTorch model or scaler parameters not loaded."
            )
        active_scaler = copy.deepcopy(SCALER)
        active_config = dict(MODEL_CONFIG)

    pred_path = get_data_path(lat, lon) + ".pred"
    if os.path.exists(pred_path) and not force_refresh:
        is_fresh = is_file_fresh(pred_path, max_age_seconds=86400)
        try:
            df_pred = pd.read_csv(pred_path)
            if df_pred.empty or "date" not in df_pred.columns:
                raise ValueError("Cached prediction CSV is empty or missing 'date' column")
            df_pred["date"] = pd.to_datetime(df_pred["date"])
            if is_fresh:
                print(f"[cache HIT] Fresh forecast prediction exists at {pred_path}, loading directly.")
            else:
                print(
                    f"[cache STALE] Stale forecast prediction exists at {pred_path} (> 1 day old). "
                    f"Loading instantly and triggering background update..."
                )
                trigger_background_prediction_update(lat, lon)
            return df_pred
        except (OSError, pd.errors.EmptyDataError, ValueError, KeyError) as e:
            print(f"[cache WARN] Failed to read cached prediction {pred_path}: {e}. Recomputing...")

    seq_len = active_config.get("seq_len", 30)
    pred_len = active_config.get("output_len", 7)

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
    arr = scale_dataframe(df_hist, active_scaler)  # [N, 17]

    # ---- 4. Get fine-tuned model (cache or fresh fine-tune) -----
    ck = coord_key(lat, lon)
    ft_model = None if force_refresh else _load_finetuned_cache(lat, lon)
    used_global_fallback = False
    owns_lock = False

    try:
        if ft_model is None:
            # Try to claim the city lock for fine-tuning (unless caller already holds it)
            pre_claim_ts = utc_now()
            claimed = (
                True
                if lock_held
                else ml_lock.try_claim_city(ck, pod_id=POD_ID, force_reclaim=True)
            )

            if claimed:
                owns_lock = not lock_held
                # RLock with timeout to prevent indefinite blocking
                acquired = fine_tune_lock.acquire(timeout=300)
                if not acquired:
                    if lock_held:
                        raise TimeoutError(f"Timed out waiting for fine_tune_lock for {ck}")
                    print(f"[fine-tune] Timed out waiting for fine_tune_lock for {ck}. Using global model.")
                    if owns_lock:
                        ml_lock.release_city(ck, status="pending", pod_id=POD_ID)
                        owns_lock = False
                    used_global_fallback = True
                    ft_model = _clone_global_model()
                else:
                    try:
                        # Double check inside the lock
                        ft_model = None if force_refresh else _load_finetuned_cache(lat, lon)
                        if ft_model is None:
                            print(
                                f"[cache MISS] Fine-tuning global model on last {len(df_hist)} days "
                                f"for lat={lat}, lon={lon}..."
                            )
                            run_device = resolve_runtime_device(
                                background=background,
                                model_config=active_config,
                            )
                            ft_model = fine_tune_on_recent_data(
                                arr_scaled=arr,
                                seq_len=seq_len,
                                pred_len=pred_len,
                                background=background,
                                heartbeat_cb=lambda: ml_lock.heartbeat_city(ck, pod_id=POD_ID),
                                device=run_device,
                            )
                            _save_finetuned_cache(ft_model, lat, lon)
                    finally:
                        fine_tune_lock.release()
            else:
                # Another pod is fine-tuning this city — poll for cached result
                print(f"[city_lock] City {ck} is being fine-tuned by another pod. Polling for result...")
                min_ts = None
                if force_refresh:
                    peer_status = ml_lock.get_city_status(ck)
                    peer_started = None
                    if peer_status and peer_status.get("status") == "in_progress":
                        peer_started = ml_lock._parse_lock_ts(peer_status.get("started_at"))
                    elif peer_status and peer_status.get("status") == "completed":
                        peer_completed = ml_lock._parse_lock_ts(peer_status.get("completed_at"))
                        if peer_completed is not None and peer_completed >= pre_claim_ts.replace(microsecond=0):
                            peer_started = ml_lock._parse_lock_ts(peer_status.get("started_at"))
                    min_ts = peer_started if peer_started is not None else pre_claim_ts
                # Exponential backoff polling: 2s, 4s, 6s, 8s, 10s (capped)
                poll_wait = 2.0
                max_poll_time = 300  # 5 min
                elapsed = 0.0
                while elapsed < max_poll_time:
                    time.sleep(poll_wait)
                    elapsed += poll_wait
                    poll_wait = min(poll_wait + 2.0, 10.0)
                    ft_model = _load_finetuned_cache(lat, lon, min_updated_at=min_ts)
                    if ft_model is not None:
                        print(f"[city_lock] Got fine-tuned result from other pod for {ck} after {elapsed:.0f}s")
                        break
                    # Check if the lock was released
                    status_info = ml_lock.get_city_status(ck)
                    if status_info and status_info["status"] not in ("in_progress",):
                        ft_model = _load_finetuned_cache(lat, lon, min_updated_at=min_ts)
                        break

                if ft_model is None:
                    # Timed out or peer failed — attempt to reclaim distributed lock before local fine-tune
                    print(f"[city_lock] Timed out waiting for {ck}. Attempting fallback claim...")
                    if not lock_held:
                        try:
                            if ml_lock.try_claim_city(ck, pod_id=POD_ID, force_reclaim=force_refresh):
                                owns_lock = True
                            else:
                                # Another pod reclaimed it — reload cache or fall back to global model
                                ft_model = _load_finetuned_cache(lat, lon, min_updated_at=min_ts)
                                if ft_model is None:
                                    print(f"[city_lock] Peer holds lock for {ck}; using global model fallback.")
                                    used_global_fallback = True
                                    ft_model = _clone_global_model()
                        except Exception as ex:
                            print(f"[city_lock] Fallback claim failed for {ck}: {ex}")
                    if ft_model is None:
                        acquired = fine_tune_lock.acquire(timeout=300)
                        if acquired:
                            try:
                                ft_model = _load_finetuned_cache(lat, lon, min_updated_at=min_ts)
                                if ft_model is None:
                                    run_device = resolve_runtime_device(
                                        background=background,
                                        model_config=active_config,
                                    )
                                    ft_model = fine_tune_on_recent_data(
                                        arr_scaled=arr,
                                        seq_len=seq_len,
                                        pred_len=pred_len,
                                        background=background,
                                        heartbeat_cb=lambda: ml_lock.heartbeat_city(ck, pod_id=POD_ID) if owns_lock else None,
                                        device=run_device,
                                    )
                                    _save_finetuned_cache(ft_model, lat, lon)
                            finally:
                                fine_tune_lock.release()
                        else:
                            print(f"[fine-tune] Lock timeout during fallback for {ck}. Using global model.")
                            used_global_fallback = True
                            ft_model = _clone_global_model()

        # ---- 5. Inference -------------------------------------------
        print("Running fine-tuned LSTM inference on 30-day sequence...")
        infer_device = resolve_runtime_device(
            background=background,
            model_config=active_config,
        )
        seq_input = arr[-seq_len:]
        infer_oom_triggered = False
        try:
            scaled_preds = _run_inference_on_device(ft_model, seq_input, infer_device)
        except Exception as exc:
            if gpu_scheduler.is_cuda_oom_error(exc, torch_mod=torch, device_type=infer_device.type):
                print(f"[inference] CUDA OOM detected ({exc}); falling back to CPU.")
                infer_oom_triggered = True
            else:
                raise

        if infer_oom_triggered:
            # Outside `except`: traceback frames are cleared; move weights off GPU,
            # poison scheduler onto CPU, and retry inference locally so ml_lock completes.
            try:
                ft_model = ft_model.to("cpu")
            finally:
                gc.collect()
                gpu_scheduler.get_default_manager().mark_oom_fallback(reason="cuda_oom")
            scaled_preds = _run_inference_on_device(ft_model, seq_input, torch.device("cpu"))

        # ---- 6. Inverse-scale predictions ---------------------------
        preds = inverse_scale_predictions(scaled_preds, active_scaler)

        # ---- 7. Fetch Open-Meteo physical forecast ------------------
        df_forecast = fetch_daily_forecast(lat, lon, df_hist)
        df_forecast = df_forecast.head(pred_len).reset_index(drop=True)

        # Time-horizon progressive ensemble blending:
        # Day 1-2: 70% localized ML sequence memory
        # Day 3-5: 60% balanced blend
        # Day 6-7: 50% climatological physical NWP anchor
        horizon_len = len(df_forecast)
        blend_weights = np.linspace(0.70, 0.50, horizon_len)

        for col_name, col_values in preds.items():
            vals = col_values[:horizon_len]
            phys_col = None
            if col_name == "ml_pred" and "temp_mean" in df_forecast.columns:
                phys_col = "temp_mean"
            elif col_name == "ml_pred_max" and "temp_max" in df_forecast.columns:
                phys_col = "temp_max"
            elif col_name == "ml_pred_min" and "temp_min" in df_forecast.columns:
                phys_col = "temp_min"
            elif col_name == "ml_pred_precipitation" and "precipitation" in df_forecast.columns:
                phys_col = "precipitation"
            elif col_name == "ml_pred_wind_speed" and "wind_speed" in df_forecast.columns:
                phys_col = "wind_speed"

            if phys_col is not None and not df_forecast[phys_col].isna().all():
                phys_vals = pd.to_numeric(df_forecast[phys_col], errors="coerce").to_numpy(dtype=float)
                vals_finite = np.isfinite(vals)
                phys_finite = np.isfinite(phys_vals)
                blended = np.where(
                    vals_finite & phys_finite,
                    blend_weights * vals + (1.0 - blend_weights) * phys_vals,
                    np.where(phys_finite, phys_vals, vals),
                )
                df_forecast[col_name] = blended
            else:
                df_forecast[col_name] = vals

        # Final physical consistency enforcement on merged forecast
        if "ml_pred_max" in df_forecast.columns and "ml_pred_min" in df_forecast.columns:
            df_forecast["ml_pred_max"] = np.maximum(df_forecast["ml_pred_max"], df_forecast["ml_pred_min"] + 2.5)
            if "ml_pred" in df_forecast.columns:
                df_forecast["ml_pred"] = np.clip(
                    df_forecast["ml_pred"],
                    df_forecast["ml_pred_min"] + 0.8,
                    df_forecast["ml_pred_max"] - 0.8
                )
        if "ml_pred_dew_point" in df_forecast.columns and "ml_pred" in df_forecast.columns:
            df_forecast["ml_pred_dew_point"] = np.minimum(df_forecast["ml_pred_dew_point"], df_forecast["ml_pred"])
        if "ml_pred_wind_gusts" in df_forecast.columns and "ml_pred_wind_speed" in df_forecast.columns:
            df_forecast["ml_pred_wind_gusts"] = np.maximum(df_forecast["ml_pred_wind_gusts"], df_forecast["ml_pred_wind_speed"] * 1.05)

        if not used_global_fallback:
            # Save the prediction result atomically for plotting / caching
            pred_dir = os.path.dirname(os.path.abspath(pred_path))
            os.makedirs(pred_dir, exist_ok=True)
            fd_p, tmp_pred = tempfile.mkstemp(dir=pred_dir, suffix=".pred.tmp", prefix="pred_")
            os.close(fd_p)
            try:
                df_forecast.to_csv(tmp_pred, index=False)
                os.replace(tmp_pred, pred_path)
            except Exception:
                if os.path.exists(tmp_pred):
                    try:
                        os.remove(tmp_pred)
                    except OSError:
                        pass
                raise

            if owns_lock:
                ml_lock.release_city(ck, status="completed", pod_id=POD_ID)
                owns_lock = False
    except Exception:
        if owns_lock:
            ml_lock.release_city(ck, status="pending", pod_id=POD_ID)
            owns_lock = False
        raise

    if not used_global_fallback:
        # Trigger AI background pods only when a fine-tuned prediction was persisted
        trigger_ai_insights(lat, lon, df_forecast)

    return df_forecast


# ------------------------------------------------------------------ #
# generate_forecast_chart is imported from visualizer

