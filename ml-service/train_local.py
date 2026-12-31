import argparse
import glob
import json
import math
import os
import platform
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

# Prevent UTF-8 printing crash on Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

try:
    import numpy as np
    import pandas as pd
    import torch
    import torch.optim as optim
    from torch.utils.data import DataLoader, Dataset
except ImportError as exc:
    raise ImportError(
        f"Missing required training dependency: {exc}. "
        "Install dependencies first via: pip install -r requirements.txt"
    ) from exc

from config import (
    CACHE_DIR,
    MODEL_DIR,
    PRETRAINED_DIR,
    coord_key,
    get_legacy_weather_cache_paths,
    get_weather_cache_path,
    sanitize_city_name,
)
from data_utils import WEATHER_COLUMNS, compute_scaler_params, fill_missing_columns, scale_dataframe
from model_arch import WeatherLSTM, WeightedMSELoss, get_dynamic_model_config
from scrape_data import download_worldcities_dataset, load_top_cities, scrape_daily_data

# ============================================================
# Random Seeds
# ============================================================

torch.manual_seed(42)
np.random.seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)

os.makedirs(PRETRAINED_DIR, exist_ok=True)
os.makedirs(CACHE_DIR, exist_ok=True)

# ============================================================
# Lazy Sliding-Window PyTorch Dataset (Low-RAM)
# ============================================================


class WeatherDataset(Dataset):
    """
    Memory-efficient sliding-window dataset.

    Stores one contiguous float32 NumPy array per city and a compact
    int32 index table (array_idx, start_offset) instead of eagerly
    materialising hundreds of thousands of overlapping PyTorch tensors.
    """

    def __init__(self, scaled_arrays, seq_len=30, pred_len=7):
        self.arrays = []
        self.seq_len = seq_len
        self.pred_len = pred_len

        arr_indices = []
        offsets = []
        window_total = seq_len + pred_len

        for arr in scaled_arrays:
            n_windows = len(arr) - window_total + 1
            if n_windows <= 0:
                continue
            arr_idx = len(self.arrays)
            self.arrays.append(np.ascontiguousarray(arr, dtype=np.float32))
            arr_indices.append(np.full(n_windows, arr_idx, dtype=np.int32))
            offsets.append(np.arange(n_windows, dtype=np.int32))

        if arr_indices:
            self.arr_indices = np.concatenate(arr_indices)
            self.offsets = np.concatenate(offsets)
        else:
            self.arr_indices = np.empty(0, dtype=np.int32)
            self.offsets = np.empty(0, dtype=np.int32)

    def __len__(self):
        return len(self.offsets)

    def __getitem__(self, idx):
        arr = self.arrays[int(self.arr_indices[idx])]
        start = int(self.offsets[idx])
        mid = start + self.seq_len
        end = mid + self.pred_len
        x = torch.from_numpy(arr[start:mid].copy())
        y = torch.from_numpy(arr[mid:end, :12].copy())
        return x, y


def _atomic_torch_save(state_dict, target_path: str) -> None:
    target_dir = os.path.dirname(os.path.abspath(target_path))
    os.makedirs(target_dir, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=target_dir, suffix=".pth.tmp", prefix="weights_")
    os.close(fd)
    try:
        torch.save(state_dict, tmp_path)
        os.replace(tmp_path, target_path)
    except Exception:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise


def _atomic_json_dump(payload, target_path: str, indent=None) -> None:
    target_dir = os.path.dirname(os.path.abspath(target_path))
    os.makedirs(target_dir, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=target_dir, suffix=".json.tmp", prefix="cfg_")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=indent)
            f.write("\n")
        os.replace(tmp_path, target_path)
    except Exception:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise


def _clean_weather_df(df: pd.DataFrame) -> pd.DataFrame:
    """Clean a weather DataFrame: parse dates, coerce numerics, fill synthetic cols, drop NaN/NaT/Inf."""
    if df is None or df.empty or "date" not in df.columns:
        return pd.DataFrame()
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"])
    if df.empty:
        return pd.DataFrame()
    for col in WEATHER_COLUMNS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.replace([np.inf, -np.inf], np.nan)
    base_required = (
        "temp_mean",
        "temp_max",
        "temp_min",
        "humidity_mean",
        "precipitation",
        "wind_speed",
        "shortwave_radiation",
    )
    if not all(col in df.columns for col in base_required):
        return pd.DataFrame()
    df = fill_missing_columns(df)
    df = df.ffill().bfill().dropna(subset=WEATHER_COLUMNS)
    return df.reset_index(drop=True)


def _split_city_dataframes(city_dfs, seq_len: int, pred_len: int, val_ratio: float = 0.2):
    """
    Chronologically split each city DataFrame into train and validation segments.
    The validation segment retains a seq_len lookback context only from the boundary
    so validation targets are strictly in the future relative to all training targets.
    """
    train_dfs = []
    val_dfs = []
    min_window = seq_len + pred_len

    for df in city_dfs:
        df_sorted = df.sort_values("date").reset_index(drop=True)
        n = len(df_sorted)
        if n < min_window:
            continue

        val_target_days = max(pred_len, int(n * val_ratio))
        split_idx = n - val_target_days

        if split_idx < min_window:
            train_dfs.append(df_sorted)
            continue

        train_dfs.append(df_sorted.iloc[:split_idx].reset_index(drop=True))
        val_start = max(0, split_idx - seq_len)
        val_dfs.append(df_sorted.iloc[val_start:].reset_index(drop=True))

    return train_dfs, val_dfs


def _compute_batch_size(device, model_config) -> int:
    if device.type != "cuda":
        batch_size = 128
        print(f"  Batch size (CPU): {batch_size}")
        return batch_size

    free_vram, total_vram = torch.cuda.mem_get_info()
    print(f"Free VRAM : {free_vram / 1024**3:.2f} GB")
    print(f"Total VRAM: {total_vram / 1024**3:.2f} GB")

    hidden_dim = model_config["hidden_dim"]
    seq_len = model_config["seq_len"]
    num_layers = model_config["num_layers"]
    input_dim = model_config["input_dim"]
    output_dim = model_config["output_dim"]
    output_len = model_config["output_len"]
    bidirectional = model_config["bidirectional"]
    bi_mult = 2 if bidirectional else 1
    bytes_per_float = 4

    lstm_params = 0
    for layer in range(num_layers):
        layer_in = input_dim if layer == 0 else hidden_dim * bi_mult
        lstm_params += bi_mult * (4 * hidden_dim * layer_in + 4 * hidden_dim * hidden_dim + 8 * hidden_dim)

    lstm_out_dim = hidden_dim * bi_mult
    fc1_params = lstm_out_dim * 4 * hidden_dim + hidden_dim
    fc2_params = hidden_dim * output_len * output_dim + output_len * output_dim
    total_params = lstm_params + fc1_params + fc2_params

    cuda_context_mem = 800 * 1024**2
    fixed_model_mem = (total_params * bytes_per_float * 4) + cuda_context_mem

    input_mem = seq_len * input_dim * bytes_per_float
    output_mem = output_len * output_dim * bytes_per_float
    activation_mem = int(seq_len * num_layers * hidden_dim * bi_mult * 4.5 * bytes_per_float)
    bytes_per_sample = input_mem + output_mem + activation_mem

    usable_vram = int(free_vram * 0.9)
    available_for_batch = max(0, usable_vram - fixed_model_mem)
    batch_size = int(available_for_batch // bytes_per_sample)
    batch_size = max(128, min(batch_size, 8192))
    batch_size = 1 << (batch_size.bit_length() - 1) if batch_size < 1000 else batch_size - (batch_size % 256)

    print(f"Model Parameters    : {total_params:,}")
    print(f"Fixed Model Memory  : {fixed_model_mem / 1024**2:.2f} MB")
    print(f"Per Sample Memory   : {bytes_per_sample / 1024:.2f} KB")
    print(f"Available For Batch : {available_for_batch / 1024**3:.2f} GB")
    print(f"Auto Batch Size     : {batch_size:,}")

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    return batch_size


def main(city_limit: int = 50, epochs: int = 50, save_checkpoints: bool = False):
    model_config = get_dynamic_model_config(quiet=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)

    print(f"\n{'='*60}")
    print(f"  Training device : {device}")
    if device.type == "cuda":
        print(f"  GPU             : {torch.cuda.get_device_name(0)}")
        vram = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"  VRAM            : {vram:.1f} GB")
    print(f"{'='*60}\n")

    # --------------------------------------------------------
    # Load Cities & Historical Data from Cache
    # --------------------------------------------------------
    print("\nLoading cached weather datasets and history files...\n")

    all_dfs = []
    cities = []
    loaded_coords = set()

    try:
        csv_path = download_worldcities_dataset()
        world_df = pd.read_csv(csv_path, usecols=["city", "lat", "lng"]).dropna(
            subset=["city", "lat", "lng"]
        )
    except Exception:
        world_df = None

    def find_closest_city_name(lat, lon, max_distance_km: float = 50.0):
        if world_df is not None and not world_df.empty:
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
        return f"City_{coord_key(lat, lon)}"

    # Load top cities (deploy scripts parse load_top_cities(limit=...))
    top_cities_list = load_top_cities(limit=city_limit)
    used_legacy_names = set()
    city_legacy_allowed = {}
    for city in top_cities_list:
        ck = coord_key(city["lat"], city["lon"])
        if ck in loaded_coords:
            continue
        name_key = sanitize_city_name(city["name"]).lower()
        allow_legacy = name_key not in used_legacy_names
        used_legacy_names.add(name_key)
        city_legacy_allowed[ck] = allow_legacy

        candidates = [get_weather_cache_path(city["name"], city["lat"], city["lon"])]
        if allow_legacy:
            candidates.extend(get_legacy_weather_cache_paths(city["name"]))
        cache_file = next((p for p in candidates if os.path.exists(p)), None)
        if cache_file is not None:
            try:
                df = _clean_weather_df(pd.read_csv(cache_file))
                if not df.empty:
                    all_dfs.append(df)
                    loaded_coords.add(ck)
                    cities.append(city)
                    print(f"[CACHE] Loaded city {city['name']} from {os.path.basename(cache_file)}")
            except Exception as e:
                print(f"Error loading cached city {city['name']}: {e}")

    # Supplement with per-city history files in MODEL_DIR (prefer 365-day CSVs over 90-day .hist)
    model_history_files = (
        glob.glob(os.path.join(MODEL_DIR, "data_*_*_365.csv"))
        + glob.glob(os.path.join(MODEL_DIR, "*.hist"))
    )
    for hist_file in model_history_files:
        basename = os.path.basename(hist_file)
        try:
            if basename.endswith("_365.csv") and basename.startswith("data_"):
                raw_coords = basename[len("data_"):-len("_365.csv")]
            elif basename.endswith(".csv.hist") and basename.startswith("data_"):
                raw_coords = basename[len("data_"):-len(".csv.hist")]
            elif basename.endswith(".hist"):
                raw_coords = basename.replace("data_", "").replace(".csv.hist", "").replace(".hist", "")
            else:
                continue
            parts = raw_coords.split("_")
            if len(parts) < 2:
                continue
            lat_val = float(parts[0])
            lon_val = float(parts[1])
            ck = coord_key(lat_val, lon_val)
            if ck in loaded_coords:
                continue

            df = _clean_weather_df(pd.read_csv(hist_file))
            if not df.empty:
                all_dfs.append(df)
                loaded_coords.add(ck)
                city_name = find_closest_city_name(lat_val, lon_val)
                cities.append({"name": city_name, "lat": lat_val, "lon": lon_val})
                print(f"[HIST] Loaded history location {city_name} ({lat_val}, {lon_val}) from {basename}")
        except Exception as e:
            print(f"Error loading history file {basename}: {e}")

    # Download any missing cities
    missing_cities = [
        city for city in top_cities_list
        if coord_key(city["lat"], city["lon"]) not in loaded_coords
    ]

    if missing_cities:
        print(
            f"\n{len(missing_cities)} cities missing from cache "
            f"({len(all_dfs)} already loaded). Downloading from Open-Meteo...\n"
        )
        try:
            with ThreadPoolExecutor(max_workers=5) as executor:
                futures = {
                    executor.submit(
                        scrape_daily_data,
                        city,
                        city_legacy_allowed.get(coord_key(city["lat"], city["lon"]), False),
                    ): city
                    for city in missing_cities
                }
                for future in as_completed(futures):
                    city = futures[future]
                    try:
                        df = _clean_weather_df(future.result())
                        if not df.empty:
                            ck = coord_key(city["lat"], city["lon"])
                            if ck not in loaded_coords:
                                all_dfs.append(df)
                                loaded_coords.add(ck)
                                cities.append(city)
                    except Exception as e:
                        print(f"[WARN] Failed to download {city['name']}: {e}")
        except KeyboardInterrupt:
            print("\n[Ctrl+C] Stopping download execution and exiting...")
            sys.exit(1)

    if not all_dfs:
        print("[FAIL] Could not load or download any weather data. Check internet connectivity.")
        sys.exit(1)

    print(f"\nCollected data from {len(all_dfs)} locations.\n")

    # --------------------------------------------------------
    # Chronological Train / Validation Split (zero data leakage)
    # --------------------------------------------------------
    seq_len = model_config["seq_len"]
    pred_len = model_config["output_len"]
    train_dfs, val_dfs = _split_city_dataframes(all_dfs, seq_len=seq_len, pred_len=pred_len, val_ratio=0.2)

    if not train_dfs:
        print("[FAIL] Insufficient history rows to construct training windows.")
        sys.exit(1)

    # Fit scaler strictly on training split (no validation leakage).
    # Metadata JSONs are persisted ONLY AFTER a valid checkpoint is saved.
    train_full_df = pd.concat(train_dfs, ignore_index=True)
    scaler_params = compute_scaler_params(train_full_df)
    scaler_path = os.path.join(PRETRAINED_DIR, "scaler_params.json")
    config_path = os.path.join(PRETRAINED_DIR, "model_config.json")
    cities_index_path = os.path.join(PRETRAINED_DIR, "training_cities.json")
    cities_index = [{"name": c["name"], "lat": c["lat"], "lon": c["lon"]} for c in cities]

    # --------------------------------------------------------
    # Build Lazy Datasets & DataLoaders
    # --------------------------------------------------------
    train_arrays = [scale_dataframe(df, scaler_params) for df in train_dfs]
    val_arrays = [scale_dataframe(df, scaler_params) for df in val_dfs]

    train_dataset = WeatherDataset(train_arrays, seq_len=seq_len, pred_len=pred_len)
    val_dataset = WeatherDataset(val_arrays, seq_len=seq_len, pred_len=pred_len)
    print(f"Training sequences  : {len(train_dataset):,}")
    print(f"Validation sequences: {len(val_dataset):,}")

    if len(train_dataset) == 0:
        print("[FAIL] Zero training sequences generated.")
        sys.exit(1)

    print(f"\nTraining on device: {device}")
    num_workers = 0 if platform.system() == "Windows" else max(1, (os.cpu_count() or 4) // 4)
    batch_size = _compute_batch_size(device, model_config)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(num_workers > 0),
        prefetch_factor=(4 if num_workers > 0 else None),
    )

    val_loader = (
        DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=(device.type == "cuda"),
            persistent_workers=(num_workers > 0),
            prefetch_factor=(4 if num_workers > 0 else None),
        )
        if len(val_dataset) > 0
        else None
    )

    # --------------------------------------------------------
    # Model, Loss, Optimizer, Scheduler
    # --------------------------------------------------------
    model = WeatherLSTM(
        input_dim=model_config["input_dim"],
        hidden_dim=model_config["hidden_dim"],
        num_layers=model_config["num_layers"],
        output_len=model_config["output_len"],
        output_dim=model_config["output_dim"],
        dropout=model_config["dropout"],
        bidirectional=model_config["bidirectional"],
    ).to(device)

    criterion = WeightedMSELoss()
    optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-3)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        patience=5,
        factor=0.5,
    )

    use_amp = device.type == "cuda"
    amp_scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    early_stop_patience = 7
    min_improvement = 0.001
    epochs_without_improvement = 0
    best_val_loss = float("inf")
    best_state = None
    model_path = os.path.join(PRETRAINED_DIR, "global_weather_model.pth")

    print("\nStarting training...\n")

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        start_time = time.time()

        for batch_X, batch_y in train_loader:
            batch_X = batch_X.to(device, non_blocking=True)
            batch_y = batch_y.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                outputs = model(batch_X)
                loss = criterion(outputs, batch_y)

            if not torch.isfinite(loss):
                print(f"[FAIL] Non-finite training loss ({loss.item()}) at epoch {epoch + 1}.")
                sys.exit(1)

            amp_scaler.scale(loss).backward()
            amp_scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            amp_scaler.step(optimizer)
            amp_scaler.update()

            train_loss += loss.item() * batch_X.size(0)

        train_loss /= len(train_dataset)

        # Validation evaluation
        if val_loader is not None:
            model.eval()
            val_loss = 0.0
            with torch.inference_mode():
                for batch_X, batch_y in val_loader:
                    batch_X = batch_X.to(device, non_blocking=True)
                    batch_y = batch_y.to(device, non_blocking=True)
                    with torch.amp.autocast("cuda", enabled=use_amp):
                        outputs = model(batch_X)
                        loss = criterion(outputs, batch_y)
                    if not torch.isfinite(loss):
                        print(f"[FAIL] Non-finite validation loss ({loss.item()}) at epoch {epoch + 1}.")
                        sys.exit(1)
                    val_loss += loss.item() * batch_X.size(0)
            val_loss /= len(val_dataset)
        else:
            val_loss = train_loss

        if not math.isfinite(train_loss) or not math.isfinite(val_loss):
            print(
                f"[FAIL] Non-finite epoch loss "
                f"(train={train_loss}, val={val_loss}) at epoch {epoch + 1}."
            )
            sys.exit(1)

        elapsed = time.time() - start_time
        lr_now = optimizer.param_groups[0]["lr"]

        print(
            f"Epoch [{epoch + 1}/{epochs}] | "
            f"Train Loss: {train_loss:.6f} | "
            f"Val Loss: {val_loss:.6f} | "
            f"LR: {lr_now:.2e} | "
            f"Time: {elapsed:.2f}s",
            flush=True,
        )

        # Stage best model weights in memory based on validation loss
        if val_loss < best_val_loss - min_improvement:
            candidate_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if not all(torch.isfinite(v).all() for v in candidate_state.values() if v.is_floating_point()):
                print(f"[FAIL] Non-finite model weights detected at epoch {epoch + 1}.")
                sys.exit(1)
            best_val_loss = val_loss
            epochs_without_improvement = 0
            best_state = candidate_state
            print(f"  [OK] Best model staged (val_loss={best_val_loss:.6f})")
        else:
            if val_loss < best_val_loss:
                candidate_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                if not all(torch.isfinite(v).all() for v in candidate_state.values() if v.is_floating_point()):
                    print(f"[FAIL] Non-finite model weights detected at epoch {epoch + 1}.")
                    sys.exit(1)
                best_val_loss = val_loss
                best_state = candidate_state
            epochs_without_improvement += 1
            print(
                f"  * No meaningful val improvement "
                f"| patience {epochs_without_improvement}/{early_stop_patience}"
            )
            if epochs_without_improvement >= early_stop_patience:
                print("\n====================================")
                print("Early stopping triggered")
                print("====================================")
                break

        lr_before = optimizer.param_groups[0]["lr"]
        scheduler.step(val_loss)
        lr_after = optimizer.param_groups[0]["lr"]
        if lr_after < lr_before:
            print(f"  [LR] reduced: {lr_before:.2e} -> {lr_after:.2e}")

        if save_checkpoints and (epoch + 1) % 5 == 0:
            checkpoint_path = os.path.join(PRETRAINED_DIR, f"checkpoint_epoch_{epoch + 1}.pth")
            _atomic_torch_save({k: v.detach().cpu() for k, v in model.state_dict().items()}, checkpoint_path)
            print(f"Checkpoint saved: {checkpoint_path}")

    if best_state is None or not math.isfinite(best_val_loss):
        print("[FAIL] Training completed without producing a valid finite checkpoint.")
        sys.exit(1)

    # Persist model weights and metadata JSONs atomically only after training finishes cleanly
    _atomic_torch_save(best_state, model_path)
    print(f"Best model saved: {model_path}")

    _atomic_json_dump(scaler_params, scaler_path, indent=4)
    print(f"Scaler parameters saved: {scaler_path}")

    _atomic_json_dump(model_config, config_path, indent=4)
    print(f"Model config saved: {config_path}")

    _atomic_json_dump(cities_index, cities_index_path)
    print(f"Training cities index saved: {cities_index_path}")

    print("\n====================================")
    print("Training Complete")
    print("====================================")
    print(f"Best val loss : {best_val_loss:.6f}")
    print(f"Model         : {model_path}")
    print(f"Config        : {config_path}")
    print(f"Scaler        : {scaler_path}")


if __name__ == "__main__":
    import multiprocessing

    multiprocessing.freeze_support()

    parser = argparse.ArgumentParser(description="Pre-train the global WeatherLSTM model locally.")
    parser.add_argument("--limit", type=int, default=50, help="Number of top cities to train on")
    parser.add_argument("--epochs", type=int, default=50, help="Maximum training epochs")
    parser.add_argument(
        "--save-checkpoints",
        action="store_true",
        help="Persist intermediate checkpoint_epoch_*.pth files every 5 epochs",
    )
    cli_args = parser.parse_args()
    main(city_limit=cli_args.limit, epochs=cli_args.epochs, save_checkpoints=cli_args.save_checkpoints)
