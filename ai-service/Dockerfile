# syntax=docker/dockerfile:1.4

# Stage 1: Build virtual environment with CPU-only PyTorch and Transformers.
# Build dependencies (build-essential) and pip caches never enter the runtime image.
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

# Stage 2: Minimal runtime image with pre-downloaded Qwen2.5-0.5B-Instruct weights
FROM python:3.12-slim

WORKDIR /app

COPY --from=builder /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/app/cache

# Pre-download Qwen/Qwen2.5-0.5B-Instruct into /app/cache inside the runtime layer
RUN python -c "from transformers import AutoModelForCausalLM, AutoTokenizer; \
    AutoModelForCausalLM.from_pretrained('Qwen/Qwen2.5-0.5B-Instruct'); \
    AutoTokenizer.from_pretrained('Qwen/Qwen2.5-0.5B-Instruct')"

# Copy application code (and optional training_cities.json if staged during deploy;
# combining into one COPY ensures BuildKit succeeds even if training_cities.json is absent)
COPY app.py training_cities.json* ./
RUN mkdir -p /app/shared_db/finetuned

EXPOSE 8010

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8010"]
