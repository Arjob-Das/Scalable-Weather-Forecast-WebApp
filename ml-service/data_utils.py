"""
data_utils.py — Shared data processing for ml-service
=======================================================

Centralises weather DataFrame operations that were previously duplicated
across train_local.py (4 copies), model.py, and weather_api.py:

  - fill_missing_columns(df)         — synthetic column fill
  - compute_scaler_params(full_df)   — global scaler computation
  - scale_dataframe(df, scaler)      — normalise + add date features
  - inverse_scale_predictions(preds, scaler)  — undo normalisation
"""

import numpy as np
import pandas as pd

# The 12 core weather columns output by the LSTM (in order).
WEATHER_COLUMNS = [
    "temp_mean",
    "temp_max",
    "temp_min",
    "humidity_mean",
    "precipitation",
    "wind_speed",
    "shortwave_radiation",
    "dew_point",
    "snowfall",
    "wind_gusts",
    "soil_temp",
    "soil_moisture",
]


def _needs_fill(df: pd.DataFrame, col: str) -> bool:
    """Return True if column is absent or entirely NaN/None."""
    return col not in df.columns or bool(df[col].isna().all())


def fill_missing_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add any missing or all-NaN weather columns with sensible synthetic defaults.

    This replaces the identical 6-line block that was copy-pasted
    4 times across train_local.py and weather_api.py.
    """
    if _needs_fill(df, "dew_point"):
        temp = pd.to_numeric(df["temp_mean"], errors="coerce")
        hum = pd.to_numeric(df["humidity_mean"], errors="coerce")
        df["dew_point"] = temp - ((100.0 - hum) / 5.0)
    if _needs_fill(df, "snowfall"):
        df["snowfall"] = 0.0
    if _needs_fill(df, "wind_gusts"):
        wind = pd.to_numeric(df["wind_speed"], errors="coerce")
        df["wind_gusts"] = wind * 1.2
    if _needs_fill(df, "soil_temp"):
        temp = pd.to_numeric(df["temp_mean"], errors="coerce")
        df["soil_temp"] = temp - 1.0
    if _needs_fill(df, "soil_moisture"):
        df["soil_moisture"] = 0.25
    return df


def compute_scaler_params(full_df: pd.DataFrame) -> dict:
    """
    Compute global mean/std scaler parameters from a combined DataFrame.

    Returns a dictionary with keys like 'temp_mean', 'temp_std', etc.
    that is saved to pretrained/scaler_params.json and consumed by
    scale_dataframe() and inverse_scale_predictions().
    """
    def _safe_mean(series, default: float = 0.0) -> float:
        """Return finite mean, or default if NaN/Inf."""
        m = float(series.mean())
        return m if np.isfinite(m) else default

    def _safe_std(series) -> float:
        """Return std, but never 0 or NaN (use 1.0 as fallback)."""
        s = float(series.std())
        return s if np.isfinite(s) and s > 0 else 1.0

    return {
        "temp_mean": _safe_mean(full_df["temp_mean"]),
        "temp_std": _safe_std(full_df["temp_mean"]),
        "temp_max": _safe_mean(full_df["temp_max"]),
        "temp_max_std": _safe_std(full_df["temp_max"]),
        "temp_min": _safe_mean(full_df["temp_min"]),
        "temp_min_std": _safe_std(full_df["temp_min"]),
        "humidity_mean": _safe_mean(full_df["humidity_mean"]),
        "humidity_std": _safe_std(full_df["humidity_mean"]),
        "precipitation_mean": _safe_mean(full_df["precipitation"]),
        "precipitation_std": _safe_std(full_df["precipitation"]),
        "wind_speed": _safe_mean(full_df["wind_speed"]),
        "wind_speed_std": _safe_std(full_df["wind_speed"]),
        "shortwave_radiation": _safe_mean(full_df["shortwave_radiation"]),
        "shortwave_radiation_std": _safe_std(full_df["shortwave_radiation"]),
        "dew_point": _safe_mean(full_df["dew_point"]),
        "dew_point_std": _safe_std(full_df["dew_point"]),
        "snowfall": _safe_mean(full_df["snowfall"]),
        "snowfall_std": _safe_std(full_df["snowfall"]),
        "wind_gusts": _safe_mean(full_df["wind_gusts"]),
        "wind_gusts_std": _safe_std(full_df["wind_gusts"]),
        "soil_temp": _safe_mean(full_df["soil_temp"]),
        "soil_temp_std": _safe_std(full_df["soil_temp"]),
        "soil_moisture": _safe_mean(full_df["soil_moisture"]),
        "soil_moisture_std": _safe_std(full_df["soil_moisture"]),
    }


def scale_dataframe(df: pd.DataFrame, scaler: dict) -> np.ndarray:
    """
    Normalise a weather DataFrame and add seasonal date features.

    Returns a float32 ndarray of shape [N, 17] with columns:
        0-11: scaled weather variables (WEATHER_COLUMNS order)
        12:   year_scaled
        13:   month_scaled
        14:   day_scaled
        15:   sin_month
        16:   cos_month
    """
    def _nz(val: float) -> float:
        return val if val and np.isfinite(val) else 1.0

    def _nf(val: float) -> float:
        return val if np.isfinite(val) else 0.0

    temp = (df["temp_mean"].to_numpy(dtype=np.float64) - _nf(scaler["temp_mean"])) / _nz(scaler["temp_std"])
    temp_max = (df["temp_max"].to_numpy(dtype=np.float64) - _nf(scaler["temp_max"])) / _nz(scaler["temp_max_std"])
    temp_min = (df["temp_min"].to_numpy(dtype=np.float64) - _nf(scaler["temp_min"])) / _nz(scaler["temp_min_std"])
    hum = (df["humidity_mean"].to_numpy(dtype=np.float64) - _nf(scaler["humidity_mean"])) / _nz(scaler["humidity_std"])
    prec = (df["precipitation"].to_numpy(dtype=np.float64) - _nf(scaler["precipitation_mean"])) / _nz(scaler["precipitation_std"])
    wind = (df["wind_speed"].to_numpy(dtype=np.float64) - _nf(scaler["wind_speed"])) / _nz(scaler["wind_speed_std"])
    rad = (df["shortwave_radiation"].to_numpy(dtype=np.float64) - _nf(scaler["shortwave_radiation"])) / _nz(scaler["shortwave_radiation_std"])
    dew_point = (df["dew_point"].to_numpy(dtype=np.float64) - _nf(scaler["dew_point"])) / _nz(scaler["dew_point_std"])
    snowfall = (df["snowfall"].to_numpy(dtype=np.float64) - _nf(scaler["snowfall"])) / _nz(scaler["snowfall_std"])
    wind_gusts = (df["wind_gusts"].to_numpy(dtype=np.float64) - _nf(scaler["wind_gusts"])) / _nz(scaler["wind_gusts_std"])
    soil_temp = (df["soil_temp"].to_numpy(dtype=np.float64) - _nf(scaler["soil_temp"])) / _nz(scaler["soil_temp_std"])
    soil_moisture = (df["soil_moisture"].to_numpy(dtype=np.float64) - _nf(scaler["soil_moisture"])) / _nz(scaler["soil_moisture_std"])

    # Date features
    dates = pd.to_datetime(df["date"], errors="coerce")
    if dates.isna().any():
        raise ValueError("scale_dataframe encountered invalid or NaT date values.")
    year = dates.dt.year.to_numpy(dtype=np.float64)
    month = dates.dt.month.to_numpy(dtype=np.float64)
    day = dates.dt.day.to_numpy(dtype=np.float64)

    year_scaled = (year - 2021.0) / 10.0
    month_scaled = (month - 1.0) / 11.0
    day_scaled = (day - 1.0) / 30.0
    sin_month = np.sin(2 * np.pi * month / 12.0)
    cos_month = np.cos(2 * np.pi * month / 12.0)

    scaled = np.stack(
        [
            temp, temp_max, temp_min,
            hum, prec, wind, rad,
            dew_point, snowfall, wind_gusts,
            soil_temp, soil_moisture,
            year_scaled, month_scaled, day_scaled,
            sin_month, cos_month,
        ],
        axis=1,
    ).astype(np.float32)

    if not np.isfinite(scaled).all():
        raise ValueError("scale_dataframe produced non-finite (NaN/Inf) values.")

    return scaled


def inverse_scale_predictions(scaled_preds: np.ndarray, scaler: dict) -> dict:
    """
    Inverse-scale a [pred_len, 12] array of normalised predictions back
    to physical units.

    Returns a dict keyed by ML column name (e.g. 'ml_pred', 'ml_pred_humidity').
    Non-negative quantities are clipped to >= 0.
    """
    pred_temp = scaled_preds[:, 0] * scaler["temp_std"] + scaler["temp_mean"]
    pred_temp_max = scaled_preds[:, 1] * scaler["temp_max_std"] + scaler["temp_max"]
    pred_temp_min = scaled_preds[:, 2] * scaler["temp_min_std"] + scaler["temp_min"]

    # Enforce physical diurnal consistency: temp_max >= temp_mean >= temp_min
    # Realistic radiational cooling diurnal amplitude:
    pred_temp_max = np.maximum(pred_temp_max, pred_temp + 0.8)
    pred_temp_min = np.minimum(pred_temp_min, pred_temp - 1.2)
    pred_temp_max = np.maximum(pred_temp_max, pred_temp_min + 3.0)

    pred_humidity = np.clip(
        scaled_preds[:, 3] * scaler["humidity_std"] + scaler["humidity_mean"], 5.0, 100.0
    )
    pred_precipitation = np.clip(
        scaled_preds[:, 4] * scaler["precipitation_std"] + scaler["precipitation_mean"], 0, None
    )
    pred_wind_speed = np.clip(
        scaled_preds[:, 5] * scaler["wind_speed_std"] + scaler["wind_speed"], 0, None
    )
    pred_shortwave_radiation = np.clip(
        scaled_preds[:, 6] * scaler["shortwave_radiation_std"] + scaler["shortwave_radiation"], 0, None
    )
    pred_dew_point = scaled_preds[:, 7] * scaler["dew_point_std"] + scaler["dew_point"]
    # Physical consistency: dew point cannot exceed ambient temperature
    pred_dew_point = np.minimum(pred_dew_point, pred_temp)

    pred_snowfall = np.clip(
        scaled_preds[:, 8] * scaler["snowfall_std"] + scaler["snowfall"], 0, None
    )
    pred_wind_gusts = np.clip(
        scaled_preds[:, 9] * scaler["wind_gusts_std"] + scaler["wind_gusts"], 0, None
    )
    pred_wind_gusts = np.maximum(pred_wind_gusts, pred_wind_speed * 1.05)
    pred_soil_temp = scaled_preds[:, 10] * scaler["soil_temp_std"] + scaler["soil_temp"]
    pred_soil_moisture = np.clip(
        scaled_preds[:, 11] * scaler["soil_moisture_std"] + scaler["soil_moisture"], 0, 1.0
    )

    return {
        "ml_pred": pred_temp,
        "ml_pred_max": pred_temp_max,
        "ml_pred_min": pred_temp_min,
        "ml_pred_humidity": pred_humidity,
        "ml_pred_precipitation": pred_precipitation,
        "ml_pred_wind_speed": pred_wind_speed,
        "ml_pred_shortwave_radiation": pred_shortwave_radiation,
        "ml_pred_dew_point": pred_dew_point,
        "ml_pred_snowfall": pred_snowfall,
        "ml_pred_wind_gusts": pred_wind_gusts,
        "ml_pred_soil_temp": pred_soil_temp,
        "ml_pred_soil_moisture": pred_soil_moisture,
    }
