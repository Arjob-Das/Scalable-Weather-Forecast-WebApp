ARG TORCH_VARIANT=cpu
ARG REQUIRE_PRETRAINED=true

# ============================================================
# Stage 1: Builder — install compiled dependencies with gcc
# Inherits PyTorch (CPU or CUDA) and gpu_scheduler from torch-base:${TORCH_VARIANT}.
# ============================================================
FROM scalable-weather-app/torch-base:${TORCH_VARIANT} AS builder

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /build

COPY requirements.txt .
COPY pip_cache/ /build/pip_cache/

# Strip torch from requirements.txt so pip never downloads or shadows the
# CPU/CUDA PyTorch wheel provided by scalable-weather-app/torch-base into /install.
ENV PYTHONPATH=/install/lib/python3.12/site-packages
RUN grep -viE '^[[:space:]]*torch([<>=!~ ]|$)' requirements.txt > /build/requirements-notorch.txt && \
    (pip install --no-cache-dir --prefix=/install \
        --no-index --find-links /build/pip_cache -r /build/requirements-notorch.txt || \
     pip install --no-cache-dir --prefix=/install \
        -r /build/requirements-notorch.txt --find-links /build/pip_cache)

# ============================================================
# Stage 2: Runtime — slim image on shared CPU/CUDA torch-base, no gcc
# ============================================================
FROM scalable-weather-app/torch-base:${TORCH_VARIANT}

ARG REQUIRE_PRETRAINED=true

WORKDIR /app

COPY --from=builder /install /usr/local

# Static data assets
COPY worldcities.csv ./
COPY weather_cache/ ./weather_cache/

# Pretrained model artefacts produced locally by train_local.py.
# Intermediate training checkpoints (checkpoint_epoch_*.pth) are excluded via .dockerignore.
# Kept only in /app/pretrained_baked/ to avoid duplicating weights across image layers;
# K8s initContainers seed /app/pretrained/ from here, and standalone runs fall back to it.
COPY pretrained/ ./pretrained_baked/
RUN if [ "${REQUIRE_PRETRAINED}" = "true" ]; then \
        for f in global_weather_model.pth model_config.json scaler_params.json training_cities.json; do \
            if [ ! -s "./pretrained_baked/$f" ]; then \
                echo "ERROR: Missing or empty pretrained artefact: ./pretrained_baked/$f. Run 'python ml-service/train_local.py' before building the ml-service image." >&2; \
                exit 1; \
            fi; \
        done; \
    else \
        echo "INFO: REQUIRE_PRETRAINED=${REQUIRE_PRETRAINED}; building without baked pretrained artifacts (mount weights at /app/pretrained at runtime)." >&2; \
    fi && mkdir -p /app/pretrained /app/models/finetuned /app/charts

# Application source files (retains weather_http.py for shared Open-Meteo contracts & Retry-After parsing)
COPY app.py model.py train_city.py model_arch.py weather_http.py weather_api.py visualizer.py ml_lock.py purge_stale.py config.py data_utils.py ./

EXPOSE 8000

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
