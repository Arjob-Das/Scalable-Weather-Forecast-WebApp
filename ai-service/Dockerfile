FROM python:3.10-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Install requirements (CPU-only torch from pip_cache or PyPI CPU index)
COPY requirements.txt .
COPY pip_cache/ /app/pip_cache/
RUN pip install --no-cache-dir --no-index --find-links /app/pip_cache -r requirements.txt || \
    (pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu --no-deps && \
     pip install --no-cache-dir -r requirements.txt --find-links /app/pip_cache)

# Remove pip cache and build dependencies to reduce image size
RUN rm -rf /app/pip_cache && \
    apt-get purge -y --auto-remove build-essential && \
    rm -rf /var/lib/apt/lists/* /tmp/* /root/.cache/pip

# Pre-download Qwen/Qwen2.5-0.5B-Instruct model to a local cache folder inside the image
ENV HF_HOME=/app/cache
RUN python -c "from transformers import AutoModelForCausalLM, AutoTokenizer; AutoModelForCausalLM.from_pretrained('Qwen/Qwen2.5-0.5B-Instruct'); AutoTokenizer.from_pretrained('Qwen/Qwen2.5-0.5B-Instruct')"

# Copy application code
COPY . .

# Expose port and start FastAPI
EXPOSE 8010
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8010"]
