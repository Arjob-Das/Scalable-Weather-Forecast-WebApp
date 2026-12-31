# syntax=docker/dockerfile:1.4

# Stage 1: Build virtual environment with CPU-only PyTorch and ML dependencies.
# Build tools (build-essential) and pip caches never enter the final runtime image.
FROM python:3.12-slim AS builder

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY requirements.txt .
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --upgrade pip && \
    pip install --no-deps "torch>=2.5.0" --index-url https://download.pytorch.org/whl/cpu && \
    pip install -r requirements.txt

# Stage 2: Minimal runtime image
FROM python:3.12-slim

WORKDIR /app

COPY --from=builder /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1

# Copy application source files and city coordinate dataset
COPY app.py model.py weather_http.py train_city.py worldcities.csv ./
COPY weather_cache/ ./weather_cache/

# Bake pre-trained artefacts produced locally by train_local.py ONCE into
# /app/pretrained_baked/. At runtime:
#   - K8s mounts a writable volume at /app/pretrained/ and seeds it from
#     /app/pretrained_baked/ via an initContainer.
#   - Docker Compose mounts ./ml-service/pretrained at /app/pretrained/.
#   - Standalone runs fall back to /app/pretrained_baked/ automatically.
COPY pretrained/ ./pretrained_baked/
RUN mkdir -p /app/pretrained /app/models/finetuned /app/charts

EXPOSE 8000

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
