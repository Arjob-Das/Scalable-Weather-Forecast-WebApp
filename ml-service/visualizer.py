import io
import os
import tempfile
import threading
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from config import ALLOWED_CHART_TYPES, get_data_path, is_file_fresh
from weather_api import scrape_last_30_days_daily_data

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

plot_lock = threading.Lock()

def generate_forecast_chart(
    lat: float,
    lon: float,
    save_path: str | None = None,
    chart_type: str = "temperature",
) -> bytes:
    """
    Generates a specific weather forecast plot (temperature, humidity, precipitation, or wind_radiation).
    Renders into an in-memory PNG buffer and returns the PNG bytes; if save_path is provided,
    also writes the PNG atomically to disk.
    """
    if chart_type not in ALLOWED_CHART_TYPES:
        raise ValueError(f"Unsupported chart_type '{chart_type}'. Must be one of: {sorted(ALLOWED_CHART_TYPES)}")

    from model import make_predictions

    # Load prediction and history data outside plot_lock so network/training
    # latency does not block all chart rendering.
    pred_path = get_data_path(lat, lon) + ".pred"
    df_pred = None
    if is_file_fresh(pred_path, max_age_seconds=86400):
        try:
            df_pred = pd.read_csv(pred_path)
            if df_pred.empty or "date" not in df_pred.columns:
                df_pred = None
            else:
                df_pred["date"] = pd.to_datetime(df_pred["date"])
        except (OSError, pd.errors.EmptyDataError, ValueError, KeyError):
            df_pred = None
    if df_pred is None:
        df_pred = make_predictions(lat, lon)

    # Load history data (last 14 days)
    hist_path = get_data_path(lat, lon) + ".hist"
    df_hist = None
    if is_file_fresh(hist_path, max_age_seconds=86400):
        try:
            df_hist = pd.read_csv(hist_path)
            if df_hist.empty or "date" not in df_hist.columns:
                df_hist = None
            else:
                df_hist["date"] = pd.to_datetime(df_hist["date"])
        except (OSError, pd.errors.EmptyDataError, ValueError, KeyError):
            df_hist = None
    if df_hist is None:
        df_hist = scrape_last_30_days_daily_data(lat, lon)

    df_hist_recent = df_hist.tail(14)

    with plot_lock:
        fig, ax = plt.subplots(figsize=(10, 6))
        try:
            if chart_type == "temperature":
                if "temp_mean" in df_hist_recent.columns:
                    ax.plot(df_hist_recent["date"], df_hist_recent["temp_mean"],
                             label="History Mean Temp", color="#3a86c8", linewidth=2, marker="o")
                if "temp_mean" in df_pred.columns:
                    ax.plot(df_pred["date"], df_pred["temp_mean"], label="Open-Meteo Mean Temp",
                             color="#06d6a0", linewidth=1.5, linestyle="--", marker="x")
                if "ml_pred" in df_pred.columns:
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
                if "humidity_mean" in df_hist_recent.columns:
                    ax.plot(df_hist_recent["date"], df_hist_recent["humidity_mean"],
                             label="History Humidity", color="#3a86c8", linewidth=2, marker="o")
                if "humidity_mean" in df_pred.columns:
                    ax.plot(df_pred["date"], df_pred["humidity_mean"], label="Open-Meteo Humidity",
                             color="#06d6a0", linewidth=1.5, linestyle="--", marker="x")
                if "ml_pred_humidity" in df_pred.columns:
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
                if "precipitation" in df_hist_recent.columns:
                    ax.plot(df_hist_recent["date"], df_hist_recent["precipitation"],
                             label="History Precipitation", color="#3a86c8", linewidth=2, marker="o")
                if "precipitation" in df_pred.columns:
                    ax.plot(df_pred["date"], df_pred["precipitation"], label="Open-Meteo Precipitation",
                             color="#06d6a0", linewidth=1.5, linestyle="--", marker="x")
                if "ml_pred_precipitation" in df_pred.columns:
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
                if "wind_speed" in df_hist_recent.columns:
                    ax.plot(df_hist_recent["date"], df_hist_recent["wind_speed"],
                             label="History Wind Speed", color="#3a86c8", linewidth=2, marker="o")
                if "wind_speed" in df_pred.columns:
                    ax.plot(df_pred["date"], df_pred["wind_speed"],
                             label="Open-Meteo Wind Speed", color="#06d6a0", linewidth=1.5, linestyle="--", marker="x")
                if "ml_pred_wind_speed" in df_pred.columns:
                    ax.plot(df_pred["date"], df_pred["ml_pred_wind_speed"],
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
                if "shortwave_radiation" in df_hist_recent.columns:
                    ax2.plot(df_hist_recent["date"], df_hist_recent["shortwave_radiation"],
                             label="History Radiation", color="#a2d2ff", linewidth=1, marker=".", alpha=0.6)
                if "shortwave_radiation" in df_pred.columns:
                    ax2.plot(df_pred["date"], df_pred["shortwave_radiation"],
                             label="Open-Meteo Radiation", color="#00bbf9", linewidth=1, linestyle=":", marker=".", alpha=0.6)
                if "ml_pred_shortwave_radiation" in df_pred.columns:
                    ax2.plot(df_pred["date"], df_pred["ml_pred_shortwave_radiation"],
                             label="ML Predicted Radiation", color="#f15bb5", linewidth=1.5, marker="s", alpha=0.8)
                ax2.set_ylabel("Solar Radiation (MJ/m²)", color="#f15bb5")
                ax2.tick_params(axis='y', labelcolor="#f15bb5")
                ax2.grid(False)

                ax.set_title("Wind/Gusts (km/h) & Radiation (MJ/m²)", fontsize=11, fontweight="bold")

                # Merge legends for twin axis
                lines, labels = ax.get_legend_handles_labels()
                lines2, labels2 = ax2.get_legend_handles_labels()
                ax.legend(lines + lines2, labels + labels2, frameon=True, facecolor="#2a2a35", edgecolor="#444455", fontsize=7, loc="upper left")
                ax.tick_params(axis='x', rotation=25)

            fig.tight_layout()
            buf = io.BytesIO()
            fig.savefig(buf, format="png", facecolor="#1e1e24", edgecolor="none")
            png_bytes = buf.getvalue()
            if save_path is not None:
                target_dir = os.path.dirname(os.path.abspath(save_path))
                os.makedirs(target_dir, exist_ok=True)
                fd, tmp_path = tempfile.mkstemp(dir=target_dir, suffix=".png.tmp", prefix="chart_")
                try:
                    with os.fdopen(fd, "wb") as f:
                        f.write(png_bytes)
                    os.replace(tmp_path, save_path)
                except Exception:
                    if os.path.exists(tmp_path):
                        try:
                            os.remove(tmp_path)
                        except OSError:
                            pass
                    raise
                print(f"Chart saved successfully to {save_path}")
            return png_bytes
        finally:
            plt.close(fig)
