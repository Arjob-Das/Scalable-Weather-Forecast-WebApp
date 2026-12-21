# Scalable Weather Forecast WebApp

An experimental local Kubernetes, PyTorch LSTM, and small-LLM (`Qwen2.5-0.5B-Instruct`) resource-optimization sandbox for 7-day weather forecasting and natural-language weather insights.

The stack combines a React/TypeScript/Plotly UI, a Spring Boot 3.3 / Java 21 API, a FastAPI PyTorch LSTM service, a FastAPI local LLM insights service, and PostgreSQL—split into user-facing and background-crawler deployments to study CPU/memory contention and caching on developer hardware.

---

## Engineering Highlights

- **Benchmarked CPU LLM Thread Scaling & Consolidation**: Benchmarking `Qwen/Qwen2.5-0.5B-Instruct` (`bfloat16`) on CPU identified 2 PyTorch threads as optimal (228 s, 0.67 tok/s, 100% valid JSON vs. 258 s / 50% at 1 thread, 288 s at 3 threads, 318 s / 50% at 4 threads). Consolidating the AI layer from 8 per-variable pods down to 2 pods (`scalable-ai-service` + `scalable-ai-service-background`) avoids 4× model RAM duplication while serving all four insight types (`temperature`, `humidity`, `precipitation`, `wind_radiation`).
- **Concurrency-Safe SQLite WAL + Atomic File Cache**: `ai-service` coordinates active and background pods via SQLite WAL mode (`PRAGMA journal_mode=WAL`, `BEGIN IMMEDIATE` key reservations) plus atomic (`tempfile` + `os.replace`) JSON fallback files validated by `forecast_signature`.
- **FP16 Per-City Fine-Tuned Weights**: Per-city LSTM weights are serialized in `float16` via atomic replace (halving checkpoint disk size) and upcast to `float32` on load.
- **Leakage-Free Lazy LSTM Training**: `ml-service/train_local.py` splits each city chronologically 80/20 (scaler fitted on training rows only), slices sliding windows lazily via `bisect` in `WeatherDataset.__getitem__`, uses validation-loss early stopping with atomic checkpoint saves, and applies bounded exponential backoff honoring `Retry-After` on HTTP 429.

---

## Architecture & Deployments

Kubernetes resources live in namespace `scalable-weather-app` and read credentials from Secret `weather-app-secrets` (7 Deployments, 9 base pods before HPA).

| Deployment (`Compose`) | Role | Replicas (HPA) | Ports (K8s / Compose) | Memory Limit | CPU Limit (`deploy.*`) |
| --- | --- | --- | --- | --- | --- |
| `scalable-frontend` (`frontend`) | React 19 + Vite + Plotly via Nginx | 2 (2–5) | `80` / NodePort `30000` (`3001:80`) | `128Mi` | `200m` |
| `scalable-backend` (`backend`) | Spring Boot 3.3.5 / Java 21 API | 2 (2–10) | `8080` / NodePort `30080` (`8080:8080`) | `512Mi` | `max(500m, 6% cores)` |
| `scalable-ml-service` (`ml-service`) | Active FastAPI + PyTorch LSTM | 1 | `8000` ClusterIP (`8000:8000`) | `4Gi` | `max(2000m, 25% cores)` |
| `scalable-ml-service-background` | Background ML crawler (`/app/pretrained` RO) | 1 | `8000` ClusterIP (internal) | `3Gi` | `max(1000m, 12% cores)` |
| `scalable-ai-service` | Active FastAPI + Qwen2.5-0.5B-Instruct | 1 | `8010` ClusterIP (`8010:8010`) | `1536Mi` | `max(1500m, 15% cores)` |
| `scalable-ai-service-background` | Idle background LLM crawler | 1 | `8010` ClusterIP (internal) | `1536Mi` | `max(1000m, 8% cores)` |
| `scalable-postgres` (`postgres`) | PostgreSQL 15 (`Recreate`, 1Gi `scalable-postgres-pvc`) | 1 | `5432` ClusterIP (`5432:5432`) | `1Gi` | `max(500m, 6% cores)` |

- **Pretrained Volume Handoff**: `scalable-ml-service` uses an `init-pretrained` initContainer with a POSIX `mkdir` lock (with 60 s stale-lock recovery) to atomically seed `/app/pretrained` from `/app/pretrained_baked` and write `.ready`; `scalable-ml-service-background` waits for `.ready` and mounts `/app/pretrained` read-only.
- **Multi-Stage Dockerfiles**: `ml-service`, `ai-service`, `backend`, and `frontend` use multi-stage builds so compilers (`build-essential`, Maven, Node) and caches never enter runtime images.

---

## ML Pipeline

- **`WeatherLSTM`**: `input_dim=17` (12 daily Open-Meteo features + 5 calendar features: scaled year/month/day, `sin`/`cos` month), `seq_len=30`, `output_len=7` × `output_dim=12`, `dropout=0.3`.
- **VRAM-Aware Sizing**: `>6 GB` free → `hidden_dim=512, num_layers=7`; `>3 GB` → `256 / 3`; CPU or ≤3 GB → `128 / 3` (persisted in `ml-service/pretrained/model_config.json`).
- **Local Pre-Training (`ml-service/train_local.py`)**: Reads `ml-service/worldcities.csv`, selects top `limit=50` cities by population, downloads daily Open-Meteo Archive records from `2022-01-01` to yesterday, and trains up to 50 epochs (`patience=5` on val loss, `ReduceLROnPlateau`). Writes `global_weather_model.pth`, `model_config.json`, `scaler_params.json`, and `training_cities.json` to `ml-service/pretrained/`.
- **Runtime Adaptation (`model.py`, `train_city.py`)**: Known cities (within `0.15°`) fine-tune a copy of the global weights on recent history (10 epochs, `lr=5e-4`, 7-day FP16 cache). Unknown cities serve immediately while spawning a background CPU `train_city.py` run (365 days, 20 epochs, `lr=1e-4`) on the active ML pod.

---

## Secrets & Quick Start

**Prerequisites**: Python 3.12+, Docker (BuildKit), Docker Compose v2, and for Kubernetes: Docker Desktop K8s, Minikube, or Kind with `kubectl`.

**Secrets** (never stored in tracked files; `OPENWEATHER_API_KEY` is optional—blank falls back to Open-Meteo):
```bash
cp .env.example .env                        # or: python manage_api_keys.py init-env
python manage_api_keys.py apply-k8s-secret  # applies K8s Secret via stdin (or: mvn -Papply-k8s-secret)
```

**1. Pre-train locally (required before first container build)**:
```bash
cd ml-service && pip install -r requirements.txt && python train_local.py   # or: mvn -Ptrain
```

**2. Run with Docker Compose**:
```bash
docker compose up --build
```
UI: `http://localhost:3001` | Backend: `http://localhost:8080` | ML: `:8000/health` | AI: `:8010/health`

**3. Deploy to Local Kubernetes**:
```powershell
# Windows (Docker Desktop Kubernetes)
.\deploy.ps1            # deploy (or: .\deploy.ps1 rebuild | .\deploy.ps1 uninstall)
```
```bash
# Linux / macOS (Minikube / Kind / Docker Desktop)
./deploy.sh             # deploy (or: ./deploy.sh rebuild | ./deploy.sh uninstall)
```
UI: `http://localhost:30000` | Backend: `http://localhost:30080` | Maven wrappers: `mvn -Pdeploy-windows`, `mvn -Pdeploy-linux`, `mvn -Pconfigure-env`, `mvn -Puninstall-windows`, `mvn -Puninstall-linux`.

---

## Key API Endpoints

- **Backend (`:8080` / `:30080`)**: `GET /api/weather/health`, `GET /api/weather/forecast`, `GET /api/weather/search`, `GET /api/weather/history` (PostgreSQL `DISTINCT ON`, top 50), `GET /api/weather/chart`, `POST|GET /api/weather/insights`, `GET /api/weather/insights/status`
- **ML (`:8000`)**: `GET /health`, `GET /api/ml/predict`, `GET /api/ml/chart`, `POST /api/ml/retrain-new-city`, `GET /api/ml/retrain-status`
- **AI (`:8010`)**: `GET /health`, `POST /api/ai/insights`, `GET /api/ai/insights/status`, `POST /api/ai/trigger`, `POST /api/ai/activity`
