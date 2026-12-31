ARG TORCH_VARIANT=cpu

# ============================================================
# Stage 1: Builder — compile dependencies and download HF model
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

# Pre-download Qwen/Qwen2.5-0.5B-Instruct weights into /app/cache (CPU-safe during build)
ENV HF_HOME=/app/cache
RUN CUDA_VISIBLE_DEVICES="" python -c "from transformers import AutoModelForCausalLM, AutoTokenizer; AutoModelForCausalLM.from_pretrained('Qwen/Qwen2.5-0.5B-Instruct'); AutoTokenizer.from_pretrained('Qwen/Qwen2.5-0.5B-Instruct')"

# ============================================================
# Stage 2: Runtime — clean slim image on shared CPU/CUDA torch-base, no gcc or pip_cache
# ============================================================
FROM scalable-weather-app/torch-base:${TORCH_VARIANT}

WORKDIR /app

COPY --from=builder /install /usr/local
COPY --from=builder /app/cache /app/cache

ENV HF_HOME=/app/cache \
    HF_HUB_OFFLINE=1

# Copy only application source files (excludes pip_cache and local caches;
# glob on training_cities.json allows standalone builds when it is absent)
COPY app.py db.py insights_generator.py recommendations.py trigger_queue.py training_cities.json* ./

EXPOSE 8010
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8010"]
