# Scalable: Weather Forecasting System

This repository contains seven core services (fully optimized with split user-facing and background crawler instances):
- `frontend` — React + TypeScript + Vite application served by Nginx
- `backend` — Spring Boot API
- `ml-service` — FastAPI ML prediction service (user-facing, optimized for fast response times)
- `ml-service-background` — FastAPI ML prediction service (isolated background instance with lower resources to prevent contention)
- `ai-service` — FastAPI AI insights service (user-facing, utilizing Qwen2.5-0.5B-Instruct in bfloat16 format with reduced resource footprints)
- `ai-service-background` — FastAPI AI insights service (background crawler instance pre-generating and caching weekly weather predictions)
- `postgres` — PostgreSQL database

---
# Table of Contents

* [1. System Architecture & Flow](#1-system-architecture--flow)
* [2. File Layout](#2-file-layout)
* [3. System Requirements](#3-system-requirements)
* [4. Environment Setup](#4-environment-setup)

  * [Windows Installation](#windows-installation)
  * [Linux Installation (Ubuntu/Debian-based)](#linux-installation-ubuntudebian-based)
  * [Memory & Swap Optimization (Linux & WSL)](#memory--swap-optimization-linux--wsl)
* [5. Repository & Local Build Setup](#5-repository--local-build-setup)

  * [Clone Repository](#clone-repository)
  * [API Key Configuration](#api-key-configuration)
  * [Local Build & Execution Commands](#local-build--execution-commands)
  * [Summary of Maven Commands](#summary-of-maven-commands)
* [6. Machine Learning Pipeline: Training & API](#6-machine-learning-pipeline-training--api)

  * [Step 1: Local Training](#step-1-local-training-must-run-before-building-docker-images)
  * [Step 2: API & Prediction Services](#step-2-api--prediction-services)
* [7. Docker Compose Deployment](#7-docker-compose-deployment)
* [8. Kubernetes Deployment](#8-kubernetes-deployment)

  * [Automated Kubernetes Deployment](#automated-kubernetes-deployment)
  * [Windows Deployment (`deploy.ps1`)](#1-windows-deployment-deployps1)
  * [Linux & macOS Deployment (`deploy.sh`)](#2-linux--macos-deployment-deploysh)
* [9. Frontend Development Notes (React + Vite)](#9-frontend-development-notes-react--vite)
* [10. Dynamic Resource Allocation](#10-dynamic-resource-allocation)

---

## 1. System Architecture & Flow

The ML pipeline has two distinct training stages with a strict execution order:

```
Step 1 (Local, CUDA GPU)          Step 2 (Docker / K8s, CPU)
─────────────────────────         ────────────────────────────────────────
python train_local.py             Container starts
  │  1000 cities × 4 years            load_pretrained_model()
  │  50 epochs, CUDA                  ↓
  │  └─ produces pretrained/        GET /api/ml/predict?lat=X&lon=Y
  │       ├── global_weather_model.pth   ↓ known city?
  │       ├── model_config.json          ├── YES → fine-tune (10 epochs, cache 7d)
  │       ├── scaler_params.json         └── NO  → train_city.py (365 days, CPU)
  │       └── training_cities.json             → reload model, then fine-tune
  │                  ↓
  │          docker build ./ml-service
  │                  ↓
  │          docker compose up  OR  kubectl apply
```

### Prediction Flow (Inside ML Container)

| Request | Action |
|---------|--------|
| Known city (within 0.15°) | Fine-tune on last 30 days → cache for 7 days |
| Cache hit (< 7 days old) | Load cached fine-tuned weights → inference directly |
| **Unknown city** | Trigger `train_city.py --lat X --lon Y` in background thread |

#### New-City Retraining (`train_city.py`)
- Downloads 365 days of historical data for the new city only.
- Continues training from existing global weights (LR=1e-4, 20 epochs).
- Saves updated `global_weather_model.pth` and updates `training_cities.json`.
- Runs entirely on **CPU** inside the container (no GPU needed).
- Current request is still served with the pre-update model.

### 🚀 Optimization & Performance Highlights

To ensure minimal resource footprints and reliable persistence, the following optimizations are implemented:

#### 1. Concurrency-Safe, Indefinite Caching in `ai-service`
* **Multi-Layer Cache**: SQLite `cache.db` at `/app/shared_db/cache.db` (database layer) + Coordinate-based JSON files at `/app/shared_db/finetuned/` (file layer fallback) mounted via K8s `hostPath` volumes.
* **Atomic JSON Writes**: All file cache writes use temporary files and atomic `os.replace` to prevent race conditions from 8 parallel pods.
* **Indefinite Cache Lifetime with Signature Matching**: Cache entries no longer expire after 24h. Instead, they persist across deployments and are reused directly as long as the computed `forecast_signature` matches the fresh prediction payload, eliminating redundant LLM inference runs.

#### 2. Half-Precision (FP16) Model Serialization
* **FP16 Serialization**: Fine-tuned ML weights are serialized in half-precision (float16) to disk, cutting the uncompressed model file sizes directly in half from ~55MB to ~27.5MB (saving ~27.5MB per city in the fine-tuned cache directory).
* **Automatic Precision Casting**: The model loader automatically casts the loaded float16 weights back to float32 upon model initialization, ensuring complete CPU/GPU numerical consistency during inference.

#### 3. Dockerfootprint & Build Optimization
* **Docker Context Trimming**: Integrated `.dockerignore` for all python microservices, excluding temporary datasets, git logs, and local python caches.
* **Cached Pip Optimization**: Purged redundant CUDA-heavy PyTorch packages (saving ~174MB) from the local build wheel caches, forcing CPU-only wheels for build speed.
* **Layer Cleanup**: Dockerfiles purge intermediate compilation dependencies like `build-essential` and pip caches in the same RUN layer to keep the resulting images highly optimized.
* **Real-time Logs**: Both deployment scripts (`deploy.ps1` and `deploy.sh`) stream Docker parallel build logs to stdout in real-time.

---

## 2. File Layout

```
Scalable/
├── backend/                # Spring Boot API
├── frontend/               # React + TypeScript + Vite Application
│   └── README.md           # [Removed during consolidation]
├── k8s/                    # Kubernetes Manifests
├── ml-service/             # FastAPI ML Service
│   ├── train_local.py      # Run LOCALLY with CUDA (Step 1)
│   ├── train_city.py       # Runs INSIDE container for new cities
│   ├── model.py            # Service inference + fine-tuning engine
│   ├── app.py              # FastAPI application
│   ├── Dockerfile
│   ├── requirements.txt
│   ├── pretrained/         # Must be populated by train_local.py BEFORE docker build
│   │   ├── global_weather_model.pth
│   │   ├── model_config.json
│   │   ├── scaler_params.json
│   │   └── training_cities.json
│   ├── models/             # Runtime: fine-tuned cache + prediction data
│   │   └── finetuned/
│   │       ├── finetuned_28.61_77.21.pth
│   │       └── finetuned_28.61_77.21.meta.json
│   └── weather_cache/      # Cached historical data for train_local.py
│   └── README_TRAINING.md  # [Removed during consolidation]
├── deploy.ps1              # Deployment script for Kubernetes
└── docker-compose.yml      # Local multi-container deployment configuration
```

---

## 3. System Requirements

To build, train, and run this application successfully, your host system must meet the following hardware and resource specifications.

### Hardware Requirements

| Resource | Minimum Requirement | Recommended Specification | Details |
| :--- | :--- | :--- | :--- |
| **CPU** | 4 Cores | 8 Cores (or more) | Required to handle parallel Docker builds, Maven compilation, and running containerized ML and LLM services without thread contention. |
| **RAM** | 16 GB | 24 GB / 32 GB | Docker Desktop/WSL2, Kubernetes system pods, and multiple local Java/FastAPI services run simultaneously and consume substantial memory. |
| **GPU** | No GPU (CPU Fallback) | NVIDIA GPU (CUDA 12.1+, 4GB+ VRAM) | **Only required for Step 1 local training (`train_local.py`)**. If no CUDA GPU is found, training falls back to CPU (slower). |
| **Network** | Stable Internet | Broadband (High Speed) | Necessary for cloning the repository, downloading Maven packages, offline Pip cache wheel syncs (~1.5 GB), and calling the OpenWeather API. |

### Disk Storage Requirements

The drive/directory where you clone this repository requires a **minimum of 35 GB of free disk space**. This space is allocated across the following layers:

1. **Docker Images (~18 GB)**:
   - Building and storing local Docker images for the frontend, backend, ML prediction service (user-facing & background), AI insights service (user-facing & background), and PostgreSQL database.
2. **Local Training & Persistent Models (~15 GB)**:
   - Local training scripts fetch historical datasets for 1000 cities and cache them in `weather_cache/`.
   - The Kubernetes environment uses `hostPath` mappings, writing all runtime prediction models and fine-tuned weights directly to the host filesystem inside the repository workspace (`models/`).
3. **Local Dependency Caches (~2 GB)**:
   - The offline deploy processes download and synchronize pip wheels locally inside the `docker_pip_cache/` workspace folder for container builds.

> [!IMPORTANT]
> Because Kubernetes mounts model weights and configs directly onto the host workspace via `hostPath`, and Docker caches pip dependencies locally, all persistent data and build files directly consume the host drive's capacity. Ensure your cloned repository drive has at least **35 GB** of free capacity before running the deployment scripts.

---

## 4. Environment Setup

### Windows Installation

#### Install Git
Download and install: [Git for Windows](https://git-scm.com/download/win)
Verify installation:
```powershell
git --version
```

#### Install Docker Desktop
Download and install: [Docker Desktop](https://www.docker.com/products/docker-desktop/)
During installation:
- Enable WSL2 integration
- Restart the system if prompted
Verify installation:
```powershell
docker --version
docker compose version
```

#### Enable Kubernetes in Docker Desktop
Steps:
1. Open Docker Desktop Settings.
2. Go to **Settings → Kubernetes**.
3. Enable Kubernetes.
4. Click **Apply & Restart**.
Verify:
```powershell
kubectl version --client
kubectl get nodes
```

#### Install Node.js 22+
Download and install: [Node.js](https://nodejs.org/en/download)
Verify installation:
```powershell
node -v
npm -v
```

#### Install Java 21
Download and install [Oracle JDK 21](https://www.oracle.com/java/technologies/downloads/#java21) or [Eclipse Temurin OpenJDK 21](https://adoptium.net/temurin/releases/).
Verify installation:
```powershell
java -version
javac -version
```

#### Install Python 3.12+
Download and install: [Python](https://www.python.org/downloads/windows/)
During installation:
- Enable **Add Python to PATH**
Verify installation:
```powershell
python --version
pip --version
```

---

### Linux Installation (Ubuntu/Debian-based)

#### Update System Packages
```bash
sudo apt update
sudo apt upgrade -y
```

#### Install Git
```bash
sudo apt install -y git
git --version
```

#### Install Docker Engine
Official documentation: [Install Docker Engine on Ubuntu](https://docs.docker.com/engine/install/ubuntu/)
Quick setup:
```bash
sudo apt install -y ca-certificates curl gnupg
sudo install -m 0755 -d /etc/apt/keyrings
curl -fsSL https://download.docker.com/linux/ubuntu/gpg | sudo gpg --dearmor -o /etc/apt/keyrings/docker.gpg

echo \
  "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.gpg] https://download.docker.com/linux/ubuntu \
  $(. /etc/os-release && echo "$VERSION_CODENAME") stable" | sudo tee /etc/apt/sources.list.d/docker.list > /dev/null

sudo apt update
sudo apt install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin

# Add current user to docker group
sudo usermod -aG docker $USER
newgrp docker
```
Verify:
```bash
docker --version
docker compose version
```

#### Install kubectl
Official documentation: [Install and Set Up kubectl on Linux](https://kubernetes.io/docs/tasks/tools/install-kubectl-linux/)
```bash
curl -LO "https://dl.k8s.io/release/$(curl -L -s https://dl.k8s.io/release/stable.txt)/bin/linux/amd64/kubectl"
chmod +x kubectl
sudo mv kubectl /usr/local/bin/
kubectl version --client
```

#### Install Minikube
Official documentation: [Minikube Start Guide](https://minikube.sigs.k8s.io/docs/start/)
```bash
curl -LO https://storage.googleapis.com/minikube/releases/latest/minikube-linux-amd64
sudo install minikube-linux-amd64 /usr/local/bin/minikube
minikube start --driver=docker
kubectl get nodes
```

#### Install Node.js 22+
```bash
curl -fsSL https://deb.nodesource.com/setup_22.x | sudo -E bash -
sudo apt install -y nodejs
node -v
npm -v
```

#### Install Java 21
```bash
sudo apt install -y openjdk-21-jdk
java -version
javac -version
```

#### Install Maven
```bash
sudo apt install -y maven
mvn -version
```

#### Install Python 3.12+
```bash
sudo apt install -y python3 python3-pip python3-venv
python3 --version
pip3 --version
```

### Memory & Swap Optimization (Linux & WSL)

To prevent resource contention, memory leaks, and CPU thrashing during local execution and container training, apply the following kernel optimizations (to be run directly in Linux or inside the WSL terminal for Windows):

```bash
# 1. Disable swap immediately
sudo swapoff -a

# 2. Remove swap from fstab (comment out swap lines)
sudo sed -i '/swap/s/^/#/' /etc/fstab

# 3. Reserve 256MiB free memory permanently
echo "vm.min_free_kbytes=262144" | sudo tee -a /etc/sysctl.conf

# 4. Lower swappiness (optional)
echo "vm.swappiness=10" | sudo tee -a /etc/sysctl.conf

# 5. Create cron job to drop caches every 30 minutes (run as root)
echo "*/30 * * * * root sync; echo 3 | tee /proc/sys/vm/drop_caches" | sudo tee /etc/cron.d/drop_caches

# 6. Apply sysctl changes immediately
sudo sysctl -p
```

---

## 5. Repository & Local Build Setup

### Clone Repository
```powershell
git clone https://github.com/Arjob-Das/Scalable-Weather-Forecast-WebApp.git
cd "Scalable-Weather-Forecast-WebApp"
```

### API Key Configuration

The application requires an **OpenWeather API Key** to fetch geocoding information and current weather data.

> **Never hardcode the API key into any file.** The codebase uses the placeholder text
> `YOUR_OPENWEATHER_API_KEY` wherever the key belongs. The `manage_api_keys.py` utility
> handles injecting the real key and scrubbing it back out — no key is ever persisted.

#### Deployment scripts (recommended)

Both `deploy.ps1` (Windows) and `deploy.sh` (Linux/macOS) **automatically prompt** for the API key at startup, inject it into all config files, run the full deployment, and **scrub it back** to placeholders when finished — even if the deployment fails:

```powershell
# Windows
.\deploy.ps1
```
```bash
# Linux / macOS
./deploy.sh
```

#### Manual injection / scrubbing

Use `manage_api_keys.py` when you need to inject the key for a local run (e.g. `docker compose up`) and restore it afterward:

```bash
# Inject the real key (prompts if key not supplied)
python manage_api_keys.py inject <YOUR_KEY>

# Restore placeholder text when finished
python manage_api_keys.py scrub <YOUR_KEY>
```

Or via Maven:
```bash
# Inject key (will prompt interactively)
mvn -Pinject-key

# Scrub / restore placeholders
mvn -Pscrub-key
```

#### Files that contain the placeholder

| File | Variable / Property |
|------|---------------------|
| `backend/src/main/resources/application.properties` | `openweather.api.key` |
| `docker-compose.yml` | `OPENWEATHER_API_KEY` env var |
| `k8s/backend.yaml` | `OPENWEATHER_API_KEY` env var |

For running the backend locally without the deploy script, set the environment variable directly and start Spring Boot — the app reads it via `@Value("${openweather.api.key}")`:
```powershell
# Windows PowerShell
$env:OPENWEATHER_API_KEY = "your_api_key"
mvn -pl backend spring-boot:run
```
```bash
# Linux / macOS
OPENWEATHER_API_KEY=your_api_key mvn -pl backend spring-boot:run
```

### Local Build & Execution Commands

#### Complete Unified Build via Root Maven (Recommended)
A root `pom.xml` aggregates the backend and frontend modules. You can compile, build, and package both applications in a single command from the project root:
```bash
mvn clean package
```
This automatically:
1. Orchestrates the frontend build:
   - **Default Mode:** Runs `npm install` and `npm run build` using the system's globally installed Node/NPM for maximum speed and to avoid Windows Defender file locking/rename issues during compilation.
   - **Local Installation Mode:** If you do not have Node/NPM installed globally, or want to download a local isolated Node (`v22.11.0`) and NPM environment, you can run the build with the `download-node` profile:
     ```bash
     mvn clean package -Pdownload-node
     # or
     mvn clean package -DuseLocalNode=true
     ```
2. Compiles and packages the backend Java service (producing `backend/target/backend-0.0.1-SNAPSHOT.jar`).


---

#### Script Execution & Deployments via Maven
The root `pom.xml` defines Maven profiles that bind to the `exec-maven-plugin` to run training and deployments easily:

##### Local ML model training
```bash
mvn -Ptrain
```

##### Windows Kubernetes Deployment
* **Standard run:** `mvn -Pdeploy-windows`
* **Clean YOUR_OPENWEATHER_API_KEY:** `mvn -Pdeploy-windows-YOUR_OPENWEATHER_API_KEY`

##### Linux & macOS Kubernetes Deployment
* **Standard run:** `mvn -Pdeploy-linux`
* **Clean YOUR_OPENWEATHER_API_KEY:** `mvn -Pdeploy-linux-YOUR_OPENWEATHER_API_KEY`

##### Linux & macOS Kubernetes Deployment (Elevated Sudo/Root permissions)
* **Standard run:** `mvn -Pdeploy-linux-sudo`
* **Clean YOUR_OPENWEATHER_API_KEY:** `mvn -Pdeploy-linux-sudo-YOUR_OPENWEATHER_API_KEY`

##### API Key Management (Maven profiles)
```bash
# Inject real API key into config files (prompts interactively)
mvn -Pinject-key

# Scrub / restore placeholder after a local run
mvn -Pscrub-key
```

---

#### Individual Local Build Commands

##### Frontend Build
```bash
cd frontend
npm install
npm run build
# Optional lint check
npm run lint
cd ..
```

##### Backend Build
```bash
cd backend
mvn clean package -DskipTests
cd ..
```

##### ML Service Setup
```bash
cd ml-service
pip install -r requirements.txt
cd ..
```

#### Summary of Maven Commands

| Command                           | What It Does                                                                 |
| --------------------------------- | ---------------------------------------------------------------------------- |
| `mvn clean`                       | Deletes all `target/` build directories                                      |
| `mvn compile`                     | Compiles Java source code                                                    |
| `mvn test`                        | Runs unit tests                                                              |
| `mvn package`                     | Builds JAR/WAR artifacts                                                     |
| `mvn install`                     | Builds + installs artifacts into local Maven repo (`~/.m2`)                  |
| `mvn clean install`               | Clean + compile + test + package + install                                   |
| `mvn clean package`               | Clean + build packages only                                                  |
| `mvn -DskipTests package`         | Build without running tests                                                  |
| `mvn dependency:tree`             | Shows dependency tree                                                        |
| `mvn dependency:resolve`          | Downloads dependencies                                                       |
| `mvn spring-boot:run`             | Runs Spring Boot app directly                                                |
| `mvn -pl backend spring-boot:run` | Runs only backend module                                                     |
| `mvn -Ptrain`                     | Runs `ml-service/train_local.py` via exec plugin                             |
| `mvn -Pdeploy-windows`            | Runs `deploy.ps1` (includes API key injection + automatic scrubbing)         |
| `mvn -Pdeploy-windows-rebuild`    | Runs `deploy.ps1 rebuild` (includes deep cleaning + full redeployment)       |
| `mvn -Pdeploy-linux`              | Runs `deploy.sh` (includes API key injection + automatic scrubbing)          |
| `mvn -Pdeploy-linux-rebuild`      | Runs `deploy.sh rebuild` (includes deep cleaning + full redeployment)        |
| `mvn -Pdeploy-linux-sudo`         | Runs `sudo bash deploy.sh`                                                   |
| `mvn -Pdeploy-linux-sudo-rebuild` | Runs `sudo bash deploy.sh rebuild`                                           |
| `mvn -Puninstall-windows`         | Runs `deploy.ps1 uninstall` (completely purges project resources and files)  |
| `mvn -Puninstall-linux`           | Runs `deploy.sh uninstall` (completely purges project resources and files)    |
| `mvn -Puninstall-linux-sudo`      | Runs `sudo bash deploy.sh uninstall` (runs uninstall with root/sudo)          |
| `mvn -Pinject-key`                | Runs `manage_api_keys.py inject`                                             |
| `mvn -Pscrub-key`                 | Runs `manage_api_keys.py scrub`                                              |
| `mvn help:effective-pom`          | Shows merged effective POM                                                   |
| `mvn validate`                    | Validates project structure                                                  |
| `mvn verify`                      | Runs full verification after integration tests                               |
| `mvn site`                        | Generates project documentation site                                         |

---

## 6. Machine Learning Pipeline: Training & API

### Step 1: Local Training (Must run BEFORE building Docker images)
This stage builds the global model using GPU acceleration.

#### Requirements
- NVIDIA GPU with CUDA 12.1+ drivers (recommended; falls back to CPU if not present).
- At least 4 GB of VRAM.
- For host storage and system-level requirements, see [3. System Requirements](#3-system-requirements).

#### Execution
```bash
cd ml-service
python train_local.py
```
This script will:
1. Auto-install `torch` (CUDA 12.1 build) if not present.
2. Download `worldcities.csv` if not present.
3. Download 2021–2024 weather data for 1000 cities (cached in `weather_cache/`) covering 7 daily variables: mean temperature, max temperature, min temperature, average humidity, precipitation sum, wind speed max, and solar radiation sum.
4. Train the global LSTM (50 epochs, AMP mixed precision on CUDA) with 12 input features and 7 targets.
5. Save the global model artifacts to `pretrained/`:
   - `global_weather_model.pth` — Best model weights
   - `model_config.json` — Architecture hyperparameters (input_dim=12, output_dim=7)
   - `scaler_params.json` — Global normalization statistics
   - `training_cities.json` — Latitude/Longitude index of the 1000 cities

> **CRITICAL**: Verify all 4 files exist in `ml-service/pretrained/` before moving to container build or deployment.

---

### Step 2: API & Prediction Services

Once local training is complete, the API service can run inside Docker or Kubernetes.

#### ML Service API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/ml/predict` | GET | 7-day forecast with fine-tuned LSTM covering all 7 weather variables (e.g. `?latitude=28.61&longitude=77.21`) |
| `/api/ml/chart` | GET | 2x2 Dashboard forecast comparison chart (PNG) |
| `/api/ml/train` | POST | No-op stub (global model is pre-trained) |
| `/api/ml/retrain-new-city` | POST | Explicitly trigger new-city retraining |
| `/api/ml/retrain-status` | GET | Check if retraining is running |

#### API Call Examples
```bash
# Get prediction forecast for New Delhi
curl "http://localhost:8000/api/ml/predict?latitude=28.61&longitude=77.21"

# Retrain/fine-tune for a new city
curl -X POST http://localhost:8000/api/ml/retrain-new-city \
  -H "Content-Type: application/json" \
  -d '{"latitude": 12.97, "longitude": 77.59}'
```

---

## 7. Docker Compose Deployment

From the repository root:

```bash
# Build and run all services
docker compose up --build

# Run in background mode
docker compose up -d --build

# Stop all services
docker compose down

# Stop all services and remove postgres volume
docker compose down -v
```

### Accessing Services (Docker Compose)
| Service    | URL                   |
| ---------- | --------------------- |
| Frontend   | http://localhost:3001 |
| Backend    | http://localhost:8080 |
| ML Service | http://localhost:8000 |
| PostgreSQL | localhost:5432        |

---

## 8. Kubernetes Deployment

### Build Docker Images
```bash
docker build -t scalable-frontend:latest .\frontend
docker build -t scalable-backend:latest .\backend
docker build -t scalable-ml-service:latest .\ml-service
```
*(On Linux/Minikube, remember to load the images):*
```bash
minikube image load scalable-frontend:latest
minikube image load scalable-backend:latest
minikube image load scalable-ml-service:latest
```

### Apply Kubernetes Resources
Apply all manifests in the `k8s/` folder:
```bash
kubectl apply -f .\k8s\
```
Or apply them individually:
```bash
kubectl apply -f .\k8s\postgres.yaml
kubectl apply -f .\k8s\ml-service.yaml
kubectl apply -f .\k8s\backend.yaml
kubectl apply -f .\k8s\frontend.yaml
```

### Verify Status & Rollout
```bash
kubectl get pods
kubectl get services

kubectl rollout status deployment/scalable-postgres
kubectl rollout status deployment/scalable-ml-service
kubectl rollout status deployment/scalable-backend
kubectl rollout status deployment/scalable-frontend
```

### Accessing Kubernetes Services
| Service     | URL                    |
| ----------- | ---------------------- |
| Frontend UI | http://localhost:30000 |
| Backend API | http://localhost:30080 |

### Automated Kubernetes Deployment

To simplify building, training, and deploying on local Kubernetes clusters, two automated scripts are provided in the repository root:
- `deploy.ps1` (for Windows environments using PowerShell and Docker Desktop Kubernetes)
- `deploy.sh` (for Linux/macOS environments using Bash and Minikube/Docker)

Both scripts automate local model pre-training, Python package installation, Docker image generation, and service configuration/rollout to the `scalable-weather-app` namespace.

---

#### 1. Windows Deployment (`deploy.ps1`)

##### Standard Execution
Runs Python dependencies installation, model training (if needed), builds Docker images, and deploys everything to Kubernetes:
```powershell
.\deploy.ps1
```

##### Clean Rebuild Execution
Forces a deep clean before rebuilding and deploying:
```powershell
.\deploy.ps1 rebuild
# or
.\deploy.ps1 -Mode rebuild
```
This will:
- Clean local pre-trained artifacts from `ml-service/pretrained/`.
- Clear the persistent Kubernetes volume data using a temporary container.
- Delete the entire Kubernetes namespace (removing all pods, deployments, PVCs, and services).
- Stop and remove local Docker Compose containers (via `docker compose down -v`).
- Remove the project's custom Docker images (`scalable-weather-app/*`).
- Re-run all builds and creation steps completely fresh.

##### Uninstall Execution
Completely removes all Kubernetes deployments, services, pods, and PVCs from the namespace, drops compose containers/volumes, removes all built docker images (and containers) for the project, and deletes local cached resources (node packages, target folders, pip caches, model caches, pretrained artifacts, and weather cache data):
```powershell
.\deploy.ps1 uninstall
```

##### Script Source (`deploy.ps1`)
Save the following as `deploy.ps1` in the project root:
```powershell
# ============================================================
#  Scalable Weather App - Full Deploy Script
#  Target: Docker Desktop Kubernetes (Windows)
#
#  Usage:
#    .\deploy.ps1                              # prompts for API key
#    .\deploy.ps1 <API_KEY>                    # key passed as positional arg
#    .\deploy.ps1 -ApiKey <API_KEY>            # key passed as named param
#    .\deploy.ps1 YOUR_OPENWEATHER_API_KEY                      # prompts for key + YOUR_OPENWEATHER_API_KEY
#    .\deploy.ps1 <API_KEY> YOUR_OPENWEATHER_API_KEY            # key + YOUR_OPENWEATHER_API_KEY
#    .\deploy.ps1 YOUR_OPENWEATHER_API_KEY <API_KEY>            # YOUR_OPENWEATHER_API_KEY + key (order flexible)
#    .\deploy.ps1 uninstall                    # uninstalls all resources and files
#
#  Argument rules:
#    - Any argument matching 'YOUR_OPENWEATHER_API_KEY' (case-insensitive) sets YOUR_OPENWEATHER_API_KEY mode.
#    - Any other argument is treated as the OpenWeather API key.
#
#  What this script does (in order):
#    0. Resolve OpenWeather API key (arg > prompt), inject into config files
#    1. Install Python dependencies for training
#    2. Run train_local.py  (CUDA pre-training - skipped if artefacts already exist)
#    3. Build Docker images
#    4. Create K8s namespace
#    5. Deploy Postgres          + wait Ready
#    6. Deploy ML Service        + wait PVCs Bound + wait Ready
#    7. Deploy Backend           + wait Ready
#    8. Deploy Frontend          + wait Ready
#    9. Scrub API key from config files (always, even on failure)
# ============================================================
param(
    [string]$Mode = "",
    [string]$ApiKey = ""
)

$isRebuild = $false
$isUninstall = $false
if ($Mode -like "uninstall") {
    $isUninstall = $true
}
elseif ($Mode -like "YOUR_OPENWEATHER_API_KEY" -or $Mode -like "rebuild") {
    $isRebuild = $true
}
elseif (-not [string]::IsNullOrWhiteSpace($Mode)) {
    # Mode holds a non-rebuild positional arg — treat it as the API key
    if ([string]::IsNullOrWhiteSpace($ApiKey)) {
        $ApiKey = $Mode
    }
}
foreach ($arg in $args) {
    if ($arg -like "uninstall") {
        $isUninstall = $true
    }
    elseif ($arg -like "YOUR_OPENWEATHER_API_KEY" -or $arg -like "rebuild") {
        $isRebuild = $true
    }
    elseif (-not [string]::IsNullOrWhiteSpace($arg)) {
        # Any other positional arg is treated as the API key (first one wins)
        if ([string]::IsNullOrWhiteSpace($ApiKey)) {
            $ApiKey = $arg
        }
    }
}

$ErrorActionPreference = "Stop"
$NS = "scalable-weather-app"
$ROOT = $PSScriptRoot
$ML_DIR = "$ROOT\ml-service"
$TOTAL = 9

function Log-Step {
    param([int]$n, [string]$msg)
    Write-Host "`n[$(Get-Date -f 'HH:mm:ss')] >>> STEP $n/$TOTAL - $msg" -ForegroundColor Cyan
}

function Log-OK {
    param([string]$msg)
    Write-Host "    [OK]   $msg" -ForegroundColor Green
}

function Log-Warn {
    param([string]$msg)
    Write-Host "    [!!]   $msg" -ForegroundColor Yellow
}

function Log-Info {
    param([string]$msg)
    Write-Host "           $msg" -ForegroundColor DarkGray
}

function Log-Fail {
    param([string]$msg)
    Write-Host "`n    [FAIL] $msg" -ForegroundColor Red
    throw $msg
}

# ============================================================
# UNINSTALL CHECK
# ============================================================
if ($isUninstall) {
    Write-Host "`n============================================================" -ForegroundColor Cyan
    Write-Host "  Scalable Weather App - Uninstalling" -ForegroundColor Cyan
    Write-Host "============================================================" -ForegroundColor Cyan
    Write-Host ""

    # 1. Delete all Kubernetes resources in scalable-weather-app namespace
    Log-Warn "Deleting Kubernetes resources in namespace '$NS'..."
    kubectl delete namespace $NS --ignore-not-found
    Log-OK "Kubernetes namespace '$NS' deleted."

    # 2. Stop and remove docker compose containers
    Log-Warn "Stopping and removing local Docker Compose containers..."
    docker compose down -v --remove-orphans 2>$null | Out-Null
    Log-OK "Local Docker Compose containers and volumes stopped/removed."

    # 3. Delete all docker containers and images that are part of this project
    Log-Warn "Removing local project Docker images and containers..."
    $images = @(
        "scalable-weather-app/ml-service:latest",
        "scalable-weather-app/ai-service:latest",
        "scalable-weather-app/backend:latest",
        "scalable-weather-app/frontend:latest",
        "scalable-weather-app/postgres:15-alpine",
        "scalable-ml-service:latest",
        "scalable-backend:latest",
        "scalable-frontend:latest"
    )
    foreach ($img in $images) {
        $exists = docker images -q $img 2>$null
        if ($exists) {
            docker rmi -f $img 2>$null | Out-Null
            Log-OK "Docker image $img removed"
        }
    }
    docker ps -a --format "{{.ID}} {{.Names}}" |
        Select-String "scalable-" |
        ForEach-Object { docker rm -f ($_.Line.Split()[0]) 2>$null | Out-Null }

    docker images --format "{{.Repository}}:{{.Tag}}" |
        Select-String "scalable-" |
        ForEach-Object { docker rmi -f $_.Line 2>$null | Out-Null }
    Log-OK "All related docker images and containers removed."

    # 4. Remove all node packages, target folders, pip caches, models, pretrained data, weather_cache
    $pathsToDelete = @(
        "$ROOT\frontend\node_modules",
        "$ROOT\backend\target",
        "$ROOT\target",
        "$ROOT\docker_pip_cache",
        "$ROOT\ml-service\pip_cache",
        "$ROOT\ai-service\pip_cache",
        "$ROOT\models",
        "$ROOT\ml-service\pretrained",
        "$ROOT\ml-service\weather_cache"
    )
    foreach ($path in $pathsToDelete) {
        if (Test-Path $path) {
            Log-Warn "Removing workspace files at: $path..."
            Remove-Item -Path $path -Force -Recurse -ErrorAction SilentlyContinue
            Log-OK "$path removed."
        }
    }

    Write-Host "`nUninstall completed successfully." -ForegroundColor Green
    exit 0
}

# ============================================================
# STEP 0 - Resolve OpenWeather API Key and inject it
# ============================================================
Write-Host "`n============================================================" -ForegroundColor Cyan
Write-Host "  Scalable Weather App - Deployment" -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host ""

# Use the key passed as an argument, or prompt if not provided
if (-not [string]::IsNullOrWhiteSpace($ApiKey)) {
    $apiKey = $ApiKey
    Write-Host "  Using API key supplied via argument." -ForegroundColor DarkGray
}
else {
    $apiKeySecure = Read-Host "Enter your OpenWeather API Key" -AsSecureString
    $apiKey = [System.Net.NetworkCredential]::new("", $apiKeySecure).Password
}

if ([string]::IsNullOrWhiteSpace($apiKey)) {
    Write-Host "[FAIL] No API key provided. Aborting." -ForegroundColor Red
    exit 1
}

Write-Host "  Injecting API key into config files..." -ForegroundColor DarkGray
python "$ROOT\manage_api_keys.py" inject $apiKey
if ($LASTEXITCODE -ne 0) {
    Write-Host "[FAIL] API key injection failed. Aborting." -ForegroundColor Red
    exit 1
}
Write-Host "  [OK] API key injected." -ForegroundColor Green

# ============================================================
# Dynamic Resource Allocation — detect host CPU count & compute
# per-service allocations as fractions of total cores.
# ============================================================
function Get-DynamicResources {
    # Detect WSL/host CPU count (prefer WSL nproc, fall back to host logical cores)
    $totalCores = 0
    try {
        $wslResult = (wsl nproc 2>$null)
        if ($wslResult -match '^\d+$') { $totalCores = [int]$wslResult }
    } catch {}
    if ($totalCores -eq 0) {
        $totalCores = [int]$env:NUMBER_OF_PROCESSORS
    }
    if ($totalCores -lt 2) { $totalCores = 2 }

    Log-Info "Detected $totalCores logical CPU cores (WSL/Host)"

    # Compute allocations (millicores). Memory stays fixed (model-size driven).
    # Benchmark-derived optimal thread counts for Qwen2.5-0.5B:
    #   2 threads = best latency (228s) + quality (100% JSON valid)
    $alloc = @{
        ML_CPU_LIMIT        = [Math]::Max(2000, [Math]::Floor($totalCores * 0.25) * 1000)
        ML_BG_CPU_LIMIT     = [Math]::Max(1000, [Math]::Floor($totalCores * 0.12) * 1000)
        ML_TORCH_THREADS    = [Math]::Max(2, [Math]::Min(4, [Math]::Floor($totalCores / 4)))
        ML_BG_TORCH_THREADS = 1
        AI_CPU_LIMIT        = [Math]::Max(1500, [Math]::Floor($totalCores * 0.15) * 1000)
        AI_BG_CPU_LIMIT     = [Math]::Max(1000, [Math]::Floor($totalCores * 0.08) * 1000)
        AI_TORCH_THREADS    = [Math]::Max(1, [Math]::Min(3, [Math]::Floor($totalCores / 8)))
        AI_BG_TORCH_THREADS = 1
        BACKEND_CPU_LIMIT   = [Math]::Max(500, [Math]::Floor($totalCores * 0.06) * 1000)
        POSTGRES_CPU_LIMIT  = [Math]::Max(500, [Math]::Floor($totalCores * 0.06) * 1000)
        MVN_THREADS         = [Math]::Max(1, [Math]::Floor($totalCores / 4))
        AI_MEM_LIMIT        = "2048Mi"
        AI_BG_MEM_LIMIT     = "1280Mi"
    }
    # Ensure AI threads is at least 2 for user-facing (benchmark optimal)
    if ($alloc.AI_TORCH_THREADS -lt 2) { $alloc.AI_TORCH_THREADS = 2 }

    Log-Info "Resource allocation:"
    Log-Info "  ML Service:     $($alloc.ML_CPU_LIMIT)m CPU, $($alloc.ML_TORCH_THREADS) torch threads"
    Log-Info "  ML Background:  $($alloc.ML_BG_CPU_LIMIT)m CPU, $($alloc.ML_BG_TORCH_THREADS) torch thread"
    Log-Info "  AI Service:     $($alloc.AI_CPU_LIMIT)m CPU, $($alloc.AI_TORCH_THREADS) torch threads"
    Log-Info "  AI Background:  $($alloc.AI_BG_CPU_LIMIT)m CPU, $($alloc.AI_BG_TORCH_THREADS) torch thread"
    Log-Info "  Backend:        $($alloc.BACKEND_CPU_LIMIT)m CPU, $($alloc.MVN_THREADS) maven threads"
    Log-Info "  Postgres:       $($alloc.POSTGRES_CPU_LIMIT)m CPU"

    return $alloc
}

function Apply-TemplatedYaml {
    param([string]$YamlPath, [hashtable]$Alloc)
    $content = Get-Content $YamlPath -Raw
    $content = $content -replace '__ML_CPU_LIMIT__',        "$($Alloc.ML_CPU_LIMIT)m"
    $content = $content -replace '__ML_BG_CPU_LIMIT__',     "$($Alloc.ML_BG_CPU_LIMIT)m"
    $content = $content -replace '__ML_TORCH_THREADS__',    "$($Alloc.ML_TORCH_THREADS)"
    $content = $content -replace '__ML_BG_TORCH_THREADS__', "$($Alloc.ML_BG_TORCH_THREADS)"
    $content = $content -replace '__AI_CPU_LIMIT__',        "$($Alloc.AI_CPU_LIMIT)m"
    $content = $content -replace '__AI_BG_CPU_LIMIT__',     "$($Alloc.AI_BG_CPU_LIMIT)m"
    $content = $content -replace '__AI_MEM_LIMIT__',        $Alloc.AI_MEM_LIMIT
    $content = $content -replace '__AI_BG_MEM_LIMIT__',     $Alloc.AI_BG_MEM_LIMIT
    $content = $content -replace '__AI_TORCH_THREADS__',    "$($Alloc.AI_TORCH_THREADS)"
    $content = $content -replace '__AI_BG_TORCH_THREADS__', "$($Alloc.AI_BG_TORCH_THREADS)"
    $content = $content -replace '__BACKEND_CPU_LIMIT__',   "$($Alloc.BACKEND_CPU_LIMIT)m"
    $content = $content -replace '__POSTGRES_CPU_LIMIT__',  "$($Alloc.POSTGRES_CPU_LIMIT)m"
    $rootLinux = $ROOT.Replace('\', '/')
    if ($rootLinux -match "^([A-Za-z]):/(.*)") {
        $drive = $Matches[1].ToLower()
        $rest = $Matches[2]
        $rootLinux = "/mnt/host/$drive/$rest"
    }
    $content = $content -replace '__WORKSPACE_ROOT__',      $rootLinux
    $tempFile = "$ROOT\.temp_applied_$(Get-Random).yaml"
    $content | Out-File -FilePath $tempFile -Encoding utf8
    kubectl apply -f $tempFile
    Remove-Item $tempFile -ErrorAction SilentlyContinue
}

# Wrap the entire deployment in try/finally so the key is always scrubbed
try {

    # Compute dynamic resource allocations based on detected CPU count early
    $dynAlloc = Get-DynamicResources

    # Create local host directories for models/cache
    $modelsDir = "$ROOT\models"
    $mlModelsDir = "$modelsDir\ml-service\finetuned"
    $aiModelsDir = "$modelsDir\ai-service\finetuned"
    if (-not (Test-Path $modelsDir)) { New-Item -ItemType Directory -Force -Path $modelsDir | Out-Null }
    if (-not (Test-Path "$modelsDir\ml-service")) { New-Item -ItemType Directory -Force -Path "$modelsDir\ml-service" | Out-Null }
    if (-not (Test-Path $mlModelsDir)) { New-Item -ItemType Directory -Force -Path $mlModelsDir | Out-Null }
    if (-not (Test-Path "$modelsDir\ai-service")) { New-Item -ItemType Directory -Force -Path "$modelsDir\ai-service" | Out-Null }
    if (-not (Test-Path $aiModelsDir)) { New-Item -ItemType Directory -Force -Path $aiModelsDir | Out-Null }

    # Copy any existing models/history from ml-service/models to new location
    if (Test-Path "$ML_DIR\models") {
        Log-Info "Migrating existing models and predictions from ml-service\models to models\ml-service..."
        Copy-Item -Path "$ML_DIR\models\*" -Destination "$modelsDir\ml-service" -Recurse -Force -ErrorAction SilentlyContinue
        Remove-Item -Path "$ML_DIR\models" -Recurse -Force -ErrorAction SilentlyContinue
    }

    # ============================================================
    # STEP 1 - Install Python training dependencies
    # ============================================================
    Log-Step 1 "Installing Python training dependencies..."
    Set-Location $ML_DIR

    Log-Info "Installing packages from ml-service\requirements.txt..."
    pip install -r requirements.txt
    if ($LASTEXITCODE -ne 0) { Log-Fail "pip install -r requirements.txt failed" }
    Log-OK "Python packages installed"

    # Install CUDA-enabled PyTorch if CUDA is available and torch is not yet installed
    Log-Info "Checking PyTorch / CUDA..."
    $cudaAvailable = python -c "import torch; print(torch.cuda.is_available())" 2>$null
    if ($cudaAvailable -eq "True") {
        Log-OK "CUDA is available - PyTorch already set up correctly"
    }
    elseif ($null -eq $cudaAvailable -or $cudaAvailable -eq "") {
        Log-Warn "torch not found or broken - installing CUDA 12.1 build..."
        pip install torch --index-url https://download.pytorch.org/whl/cu121
        if ($LASTEXITCODE -ne 0) { Log-Fail "CUDA PyTorch install failed" }
        Log-OK "CUDA PyTorch installed"
    }
    else {
        Log-Warn "PyTorch installed but CUDA not available - will train on CPU (slower)"
    }

    # Install cron and set up drop_caches crontab in WSL
    Log-Info "Checking for WSL on Windows host..."
    $wslCheck = wsl whoami 2>$null
    if ($LASTEXITCODE -eq 0 -and $wslCheck) {
        Log-Info "WSL detected. Setting up drop_caches cron job..."
        
        # 1. Install cron in WSL if needed
        Log-Info "Verifying cron in WSL..."
        wsl -u root sh -c "if command -v apt-get >/dev/null; then apt-get update -qq && apt-get install -y -qq cron; elif command -v apk >/dev/null; then apk add --no-cache cronie; fi && (service cron start || systemctl start cron || /usr/sbin/cron || true)"
        if ($LASTEXITCODE -ne 0) { Log-Warn "WSL cron installation/start might have failed." }
        
        # 2. Write clear-cache.sh to /usr/local/bin/clear-cache.sh inside WSL
        Log-Info "Deploying /usr/local/bin/clear-cache.sh in WSL..."
        $scriptContent = Get-Content "$ROOT\clear-cache.sh" -Raw
        $scriptContent | wsl -u root sh -c "cat > /usr/local/bin/clear-cache.sh && chmod +x /usr/local/bin/clear-cache.sh"
        if ($LASTEXITCODE -ne 0) { Log-Fail "Failed to deploy cache clearing script in WSL" }
        
        # 3. Add cron job to root crontab in WSL
        Log-Info "Configuring root crontab in WSL..."
        wsl -u root sh -c "(crontab -l 2>/dev/null | grep -F '/usr/local/bin/clear-cache.sh' >/dev/null) || ( (crontab -l 2>/dev/null; echo '*/5 * * * * /usr/local/bin/clear-cache.sh') | crontab - )"
        
        # 4. Add cron job to default WSL user's crontab
        $wslUser = (wsl whoami).Trim()
        Log-Info "Configuring crontab for WSL user '$wslUser'..."
        wsl -u root sh -c "(crontab -u $wslUser -l 2>/dev/null | grep -F '/usr/local/bin/clear-cache.sh' >/dev/null) || ( (crontab -u $wslUser -l 2>/dev/null; echo '*/5 * * * * /usr/local/bin/clear-cache.sh') | crontab -u $wslUser - )"
        
        Log-OK "WSL cron setup completed."
    }
    else {
        Log-Warn "WSL not detected on Windows host. Skipping WSL cache-clearing cron setup."
    }

    # ============================================================
    # STEP 2 - Pre-train global model (train_local.py)
    #          Skipped automatically if all 4 artefacts already exist
    # ============================================================
    Log-Step 2 "Pre-training global LSTM model..."

    if ($isRebuild) {
        Log-Warn "Rebuild flag detected - performing deep clean before re-building..."
    
        # 1. Clean local pretrained folder
        if (Test-Path "$ML_DIR\pretrained") {
            Remove-Item -Path "$ML_DIR\pretrained\*" -Force -Recurse -ErrorAction SilentlyContinue
        }
        Log-OK "Pretrained folder cleaned."

        # 2. Clean persistent host volumes and deployments
        $existing = kubectl get namespace $NS --ignore-not-found 2>&1
        if ($existing -match $NS) {
            Log-Warn "Deleting K8s deployments to release volume locks..."
            kubectl delete deployment --all -n $NS --ignore-not-found 2>&1 | Out-Null
            Start-Sleep -Seconds 5
        }

        # 3. Clean local models folder
        if (Test-Path "$ROOT\models") {
            Remove-Item -Path "$ROOT\models\*" -Force -Recurse -ErrorAction SilentlyContinue
        }
        Log-OK "Local models folder cleaned."

        # 4. Clean persistent K8s volume folder for pretrained artefacts
        if ($existing -match $NS) {
            $cleanupYaml = @"
apiVersion: v1
kind: Pod
metadata:
  name: vol-cleanup-all
  namespace: $NS
spec:
  volumes:
    - name: v-pretrained
      hostPath:
        path: /data/scalable/pretrained
    - name: v-ai-cache
      hostPath:
        path: /data/scalable/ai-cache
  containers:
    - name: c
      image: alpine
      command: ["sh", "-c", "rm -rf /data-pretrained/* && rm -rf /data-ai-cache/*"]
      volumeMounts:
        - name: v-pretrained
          mountPath: /data-pretrained
        - name: v-ai-cache
          mountPath: /data-ai-cache
  restartPolicy: Never
"@
            $tempCleanup = [System.IO.Path]::GetTempFileName() + ".yaml"
            $cleanupYaml | Out-File -FilePath $tempCleanup -Encoding utf8
            kubectl apply -f $tempCleanup 2>$null | Out-Null
            kubectl wait --for=condition=complete pod/vol-cleanup-all -n $NS --timeout=30s 2>$null | Out-Null
            kubectl delete pod vol-cleanup-all -n $NS 2>$null | Out-Null
            Remove-Item $tempCleanup -ErrorAction SilentlyContinue
            Log-OK "Persistent K8s pretrained volume cleaned."
        }

        # 5. Delete the Kubernetes namespace to remove all pods, containers, PVCs, services, etc.
        Log-Warn "Deleting Kubernetes namespace '$NS' (removes all pods, deployments, services, PVCs)..."
        kubectl delete namespace $NS --ignore-not-found
        Log-OK "Kubernetes namespace '$NS' deleted."

        # 4. Stop and remove any local Docker Compose containers
        Log-Warn "Stopping and removing local Docker Compose containers..."
        docker compose down -v --remove-orphans 2>$null | Out-Null
        Log-OK "Local Docker containers cleaned."

        # 5. Remove local project Docker images
        Log-Warn "Removing local project Docker images..."
        $images = @(
            "scalable-weather-app/ml-service:latest",
            "scalable-weather-app/ai-service:latest",
            "scalable-weather-app/backend:latest",
            "scalable-weather-app/frontend:latest",
            "scalable-weather-app/postgres:15-alpine",
            "scalable-ml-service:latest",
            "scalable-backend:latest",
            "scalable-frontend:latest"
        )
        foreach ($img in $images) {
            $exists = docker images -q $img 2>$null
            if ($exists) {
                docker rmi -f $img 2>$null | Out-Null
                Log-OK "Docker image $img removed"
            }
        }
    }

    $pretrained = @(
        "$ML_DIR\pretrained\global_weather_model.pth",
        "$ML_DIR\pretrained\model_config.json",
        "$ML_DIR\pretrained\scaler_params.json",
        "$ML_DIR\pretrained\training_cities.json"
    )

    $allExist = $true
    foreach ($f in $pretrained) {
        if (-not (Test-Path $f)) { $allExist = $false; break }
    }

    if ($allExist) {
        Log-Warn "All pretrained artefacts already exist - skipping training."
        Log-Info "  Delete ml-service\pretrained\ and re-run to force a fresh train."
        foreach ($f in $pretrained) { Log-OK $f }
    }
    else {
        Log-Info "Starting train_local.py - this may take a long time on GPU..."
        Log-Info "  Training on: $(python -c "import torch; print('CUDA: ' + torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')" 2>$null)"
        Set-Location $ML_DIR
        python train_local.py

        # Verify artefacts were produced
        $allExist = $true
        foreach ($f in $pretrained) {
            if (Test-Path $f) {
                Log-OK $f
            }
            else {
                $allExist = $false
                Log-Warn "Missing pre-trained artefact: $f"
            }
        }
        if (-not $allExist) {
            Log-Fail "train_local.py finished but is missing one or more required artefacts. Check output above."
        }
        Log-OK "Pre-training complete - all artefacts saved to ml-service\pretrained\"
    }

    # ============================================================
    # STEP 3 - Build Docker images (Parallel + Local Caching)
    # ============================================================
    Log-Step 3 "Building Docker images..."
    Set-Location $ROOT

    # 1. Local Pip Package Caching Sync
    $pipCacheDir = "$ROOT\docker_pip_cache"
    if (-not (Test-Path $pipCacheDir)) {
        New-Item -ItemType Directory -Force -Path $pipCacheDir | Out-Null
    }
    $mlCacheDir = "$pipCacheDir\ml-service"
    $aiCacheDir = "$pipCacheDir\ai-service"
    if (-not (Test-Path $mlCacheDir)) { New-Item -ItemType Directory -Force -Path $mlCacheDir | Out-Null }  
    if (-not (Test-Path $aiCacheDir)) { New-Item -ItemType Directory -Force -Path $aiCacheDir | Out-Null }

    Log-Info "Syncing local pip package cache for ml-service inside python:3.12-slim container..."
    docker run --rm -v "${mlCacheDir}:/cache" -v "${ROOT}\ml-service:/app" python:3.12-slim sh -c "pip download -d /cache torch --index-url https://download.pytorch.org/whl/cpu --no-deps && pip download -d /cache --find-links /cache -r /app/requirements.txt"
    
    Log-Info "Syncing local pip package cache for ai-service inside python:3.10-slim container..."
    docker run --rm -v "${aiCacheDir}:/cache" -v "${ROOT}\ai-service:/app" python:3.10-slim sh -c "pip download -d /cache torch --index-url https://download.pytorch.org/whl/cpu --no-deps && pip download -d /cache --find-links /cache -r /app/requirements.txt"

    Log-Info "Preparing pip cache build contexts..."
    $mlContextCache = "$ROOT\ml-service\pip_cache"
    $aiContextCache = "$ROOT\ai-service\pip_cache"
    if (-not (Test-Path $mlContextCache)) { New-Item -ItemType Directory -Force -Path $mlContextCache | Out-Null }
    if (-not (Test-Path $aiContextCache)) { New-Item -ItemType Directory -Force -Path $aiContextCache | Out-Null }
    
    Remove-Item -Path "$mlContextCache\*" -Exclude ".gitkeep" -Force -ErrorAction SilentlyContinue
    Remove-Item -Path "$aiContextCache\*" -Exclude ".gitkeep" -Force -ErrorAction SilentlyContinue

    Copy-Item -Path "${mlCacheDir}\*" -Destination $mlContextCache -Force -ErrorAction SilentlyContinue
    Copy-Item -Path "${aiCacheDir}\*" -Destination $aiContextCache -Force -ErrorAction SilentlyContinue

    # 2. Copy training_cities.json (dependency for ai-service)
    Log-Info "Copying training_cities.json to ai-service..."
    Copy-Item -Path "$ML_DIR\pretrained\training_cities.json" -Destination "$ROOT\ai-service\training_cities.json" -Force

    # 3. Parallel Docker Builds
    Log-Info "Starting parallel Docker builds (Redirecting logs to local build files)..."
    $ml_out = "$ROOT\ml_build_out.log"
    $ml_err = "$ROOT\ml_build_err.log"
    $ai_out = "$ROOT\ai_build_out.log"
    $ai_err = "$ROOT\ai_build_err.log"
    $backend_out = "$ROOT\backend_build_out.log"
    $backend_err = "$ROOT\backend_build_err.log"
    $frontend_out = "$ROOT\frontend_build_out.log"
    $frontend_err = "$ROOT\frontend_build_err.log"

    $p1 = Start-Process -FilePath "docker" -ArgumentList "build -t scalable-weather-app/ml-service:latest ./ml-service" -NoNewWindow -RedirectStandardOutput $ml_out -RedirectStandardError $ml_err -PassThru
    $p2 = Start-Process -FilePath "docker" -ArgumentList "build -t scalable-weather-app/ai-service:latest ./ai-service" -NoNewWindow -RedirectStandardOutput $ai_out -RedirectStandardError $ai_err -PassThru
    $p3 = Start-Process -FilePath "docker" -ArgumentList "build --build-arg MVN_THREADS=$($dynAlloc.MVN_THREADS) -t scalable-weather-app/backend:latest ./backend" -NoNewWindow -RedirectStandardOutput $backend_out -RedirectStandardError $backend_err -PassThru
    $p4 = Start-Process -FilePath "docker" -ArgumentList "build -t scalable-weather-app/frontend:latest ./frontend" -NoNewWindow -RedirectStandardOutput $frontend_out -RedirectStandardError $frontend_err -PassThru

    Log-Info "Parallel builds running - streaming logs..."
    $buildTasks = @(
        @{ Process = $p1; Name = "ml-service"; Out = $ml_out; Err = $ml_err; Tag = "scalable-weather-app/ml-service:latest"; LastLineCount = 0 },
        @{ Process = $p2; Name = "ai-service"; Out = $ai_out; Err = $ai_err; Tag = "scalable-weather-app/ai-service:latest"; LastLineCount = 0 },
        @{ Process = $p3; Name = "backend"; Out = $backend_out; Err = $backend_err; Tag = "scalable-weather-app/backend:latest"; LastLineCount = 0 },
        @{ Process = $p4; Name = "frontend"; Out = $frontend_out; Err = $frontend_err; Tag = "scalable-weather-app/frontend:latest"; LastLineCount = 0 }
    )

    $timeoutSeconds = 1200
    $elapsed = 0
    $interval = 5
    $failed = $false

    while ($elapsed -lt $timeoutSeconds) {
        $allFinished = $true

        # Stream new build log lines for each task
        foreach ($task in $buildTasks) {
            foreach ($logPath in @($task.Err, $task.Out)) {
                if (Test-Path $logPath) {
                    $allLines = @(Get-Content $logPath -ErrorAction SilentlyContinue)
                    $currentCount = $allLines.Count
                    $prevCount = $task.LastLineCount
                    if ($currentCount -gt $prevCount) {
                        $newLines = $allLines[$prevCount..($currentCount - 1)]
                        foreach ($line in $newLines) {
                            if ($line.Trim().Length -gt 0) {
                                Write-Host "    [$($task.Name)] $line" -ForegroundColor DarkGray
                            }
                        }
                        $task.LastLineCount = $currentCount
                    }
                }
            }
        }

        foreach ($task in $buildTasks) {
            $p = $task.Process
            if (-not $p.HasExited) {
                # Check if it succeeded but is lingering
                $succeeded = $false
                $errPath = $task.Err
                $outPath = $task.Out
                
                # Look for naming success pattern in error or output log
                foreach ($path in @($errPath, $outPath)) {
                    if (Test-Path $path) {
                        $content = Get-Content $path -ErrorAction SilentlyContinue
                        if ($content) {
                            $lastLines = $content | Select-Object -Last 10
                            foreach ($line in $lastLines) {
                                if ($line -like "*naming to docker.io/$($task.Tag)*done*" -or $line -like "*naming to*$($task.Name)*done*") {
                                    $succeeded = $true
                                    break
                                }
                            }
                        }
                    }
                    if ($succeeded) { break }
                }

                if ($succeeded) {
                    Log-Warn "Docker build for $($task.Name) completed but process is lingering. Terminating process."
                    Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue
                    # Since we forced it to stop, set custom success flag so we don't treat it as failed
                    $task["LingeringSuccess"] = $true
                } else {
                    $allFinished = $false
                }
            }
        }
        if ($allFinished) { break }
        Start-Sleep -Seconds $interval
        $elapsed += $interval
    }

    foreach ($task in $buildTasks) {
        $p = $task.Process
        $name = $task.Name
        $isSuccess = $false
        
        # Check 1: clean exit or lingering-success flag
        if ($p.HasExited) {
            if ($p.ExitCode -eq 0 -or $task["LingeringSuccess"] -eq $true) {
                $isSuccess = $true
            }
        }
        
        # Check 2: even if exit code was non-zero, verify logs for actual success
        # Docker on Windows frequently returns non-zero despite a successful build
        if (-not $isSuccess) {
            foreach ($logPath in @($task.Err, $task.Out)) {
                if (Test-Path $logPath) {
                    $logContent = Get-Content $logPath -ErrorAction SilentlyContinue
                    if ($logContent) {
                        foreach ($line in ($logContent | Select-Object -Last 15)) {
                            if ($line -like "*naming to docker.io/$($task.Tag)*done*" -or $line -like "*naming to*$($task.Name)*done*") {
                                $isSuccess = $true
                                Log-Warn "$name build process exited with non-zero code but image was built successfully (verified from logs)."
                                break
                            }
                        }
                    }
                }
                if ($isSuccess) { break }
            }
        }

        # Check 3: last resort - verify the image exists in Docker
        if (-not $isSuccess) {
            $imgExists = docker images -q $task.Tag 2>$null
            if ($imgExists) {
                $isSuccess = $true
                Log-Warn "$name build process exited with non-zero code but image exists in Docker. Treating as success."
            }
        }
        
        if (-not $isSuccess) {
            Log-Warn "$name build failed. Logs:"
            if (Test-Path $task.Out) { Get-Content $task.Out }
            if (Test-Path $task.Err) { Get-Content $task.Err }
            $failed = $true
        }
    }

    if ($failed) {
        # Print log contents before cleanup so they're visible
        Log-Fail "Docker parallel build failed"
    }
    Log-OK "All Docker images built successfully in parallel"

    # Clean up build contexts and logs (after success check so logs are available for debugging)
    Remove-Item -Path "$mlContextCache\*" -Exclude ".gitkeep" -Force -ErrorAction SilentlyContinue
    Remove-Item -Path "$aiContextCache\*" -Exclude ".gitkeep" -Force -ErrorAction SilentlyContinue
    Remove-Item -Path $ml_out, $ml_err, $ai_out, $ai_err, $backend_out, $backend_err, $frontend_out, $frontend_err -ErrorAction SilentlyContinue

    Log-Info "Pulling and tagging postgres:15-alpine..."
    docker pull postgres:15-alpine
    if ($LASTEXITCODE -ne 0) { Log-Fail "docker pull postgres:15-alpine failed" }
    docker tag postgres:15-alpine scalable-weather-app/postgres:15-alpine
    if ($LASTEXITCODE -ne 0) { Log-Fail "docker tag postgres:15-alpine failed" }
    Log-OK "scalable-weather-app/postgres:15-alpine ready"

    Log-Info "Docker Desktop K8s shares the daemon - images immediately available to cluster"

    # ============================================================
    # STEP 4 - Kubernetes namespace
    # ============================================================
    Log-Step 4 "Kubernetes namespace..."

    $existing = kubectl get namespace $NS --ignore-not-found 2>&1
    if ($existing -match $NS) {
        Log-Warn "Namespace '$NS' already exists - skipping creation"
    }
    else {
        kubectl create namespace $NS
        Log-OK "Namespace '$NS' created"
    }

    # (Dynamic resources already computed at the start of try block)

    # ============================================================
    # STEP 5 - Deploy Postgres and wait until Ready
    # ============================================================
    Log-Step 5 "Deploying Postgres..."
    Set-Location $ROOT
    Apply-TemplatedYaml -YamlPath "$ROOT\k8s\postgres.yaml" -Alloc $dynAlloc

    Log-Info "Waiting for Postgres deployment to be Ready (timeout 120s)..."
    kubectl rollout status deployment/scalable-postgres -n $NS --timeout=120s
    if ($LASTEXITCODE -ne 0) { Log-Fail "Postgres did not become Ready within 120s" }
    Log-OK "Postgres is Ready"

    # ============================================================
    # STEP 6 - Deploy ML Service and wait until Ready
    # ============================================================
    Log-Step 6 "Deploying ML Service..."

    Log-Warn "Deleting stale deployments to ensure clean volume re-seeding..."
    kubectl delete deployment scalable-ml-service -n $NS --ignore-not-found
    kubectl delete deployment scalable-ml-service-background -n $NS --ignore-not-found

    Apply-TemplatedYaml -YamlPath "$ROOT\k8s\ml-service.yaml" -Alloc $dynAlloc

    Log-Info "Waiting for ML Service deployment to be Ready (timeout 180s)..."
    kubectl rollout status deployment/scalable-ml-service -n $NS --timeout=180s
    if ($LASTEXITCODE -ne 0) { Log-Fail "ML Service did not become Ready within 180s" }

    Log-Info "Waiting for Background ML Service deployment to be Ready (timeout 180s)..."
    kubectl rollout status deployment/scalable-ml-service-background -n $NS --timeout=180s
    if ($LASTEXITCODE -ne 0) { Log-Fail "Background ML Service did not become Ready within 180s" }
    Log-OK "ML Services are Ready"

    # ============================================================
    # STEP 7 - Deploy AI Service and wait until Ready
    # ============================================================
    Log-Step 7 "Deploying AI Services (Split User & Background)..."

    Log-Warn "Deleting stale monolithic AI user & background services if present..."
    kubectl delete deployment scalable-ai-service -n $NS --ignore-not-found
    kubectl delete deployment scalable-ai-service-background -n $NS --ignore-not-found

    Apply-TemplatedYaml -YamlPath "$ROOT\k8s\ai-service.yaml" -Alloc $dynAlloc
    
    $aiPods = @("temperature", "humidity", "precipitation", "wind-radiation")
    foreach ($pod in $aiPods) {
        kubectl rollout restart deployment/scalable-ai-service-$pod -n $NS
        kubectl rollout restart deployment/scalable-ai-service-background-$pod -n $NS
    }

    foreach ($pod in $aiPods) {
        Log-Info "Waiting for AI Service user $pod pod to be Ready (timeout 180s)..."
        kubectl rollout status deployment/scalable-ai-service-$pod -n $NS --timeout=180s
        if ($LASTEXITCODE -ne 0) { Log-Fail "AI Service user $pod pod did not become Ready within 180s" }
        
        Log-Info "Waiting for AI Service background $pod pod to be Ready (timeout 180s)..."
        kubectl rollout status deployment/scalable-ai-service-background-$pod -n $NS --timeout=180s
        if ($LASTEXITCODE -ne 0) { Log-Fail "AI Service background $pod pod did not become Ready within 180s" }
    }
    Log-OK "AI Services are Ready"


    # ============================================================
    # STEP 8 - Deploy Backend and wait until Ready
    # ============================================================
    Log-Step 8 "Deploying Backend..."
    Apply-TemplatedYaml -YamlPath "$ROOT\k8s\backend.yaml" -Alloc $dynAlloc

    $postgresIp = kubectl get svc scalable-postgres -n $NS -o jsonpath='{.spec.clusterIP}'
    $mlIp = kubectl get svc scalable-ml-service -n $NS -o jsonpath='{.spec.clusterIP}'
    $aiTempIp = kubectl get svc scalable-ai-service-temperature -n $NS -o jsonpath='{.spec.clusterIP}'
    $aiHumidIp = kubectl get svc scalable-ai-service-humidity -n $NS -o jsonpath='{.spec.clusterIP}'
    $aiPrecipIp = kubectl get svc scalable-ai-service-precipitation -n $NS -o jsonpath='{.spec.clusterIP}'
    $aiWindIp = kubectl get svc scalable-ai-service-wind-radiation -n $NS -o jsonpath='{.spec.clusterIP}'
    Log-Info "DNS Bypass: Injecting postgres ClusterIP ($postgresIp), ML service ClusterIP ($mlIp), and split AI ClusterIPs..."
    kubectl set env deployment/scalable-backend DB_HOST=$postgresIp ML_HOST=$mlIp AI_HOST=$aiTempIp AI_TEMP_HOST=$aiTempIp AI_HUMID_HOST=$aiHumidIp AI_PRECIP_HOST=$aiPrecipIp AI_WIND_HOST=$aiWindIp -n $NS
    kubectl rollout restart deployment/scalable-backend -n $NS

    Log-Info "Waiting for Backend deployment to be Ready (timeout 120s)..."
    kubectl rollout status deployment/scalable-backend -n $NS --timeout=120s
    if ($LASTEXITCODE -ne 0) { Log-Fail "Backend did not become Ready within 120s" }
    Log-OK "Backend is Ready"

    # ============================================================
    # STEP 9 - Deploy Frontend and wait until Ready
    # ============================================================
    Log-Step 9 "Deploying Frontend..."
    Apply-TemplatedYaml -YamlPath "$ROOT\k8s\frontend.yaml" -Alloc $dynAlloc
    kubectl rollout restart deployment/scalable-frontend -n $NS

    Log-Info "Waiting for Frontend deployment to be Ready (timeout 90s)..."
    kubectl rollout status deployment/scalable-frontend -n $NS --timeout=90s
    if ($LASTEXITCODE -ne 0) { Log-Fail "Frontend did not become Ready within 90s" }
    Log-OK "Frontend is Ready"

    # ============================================================
    # SUMMARY
    # ============================================================
    Write-Host "`n`n============================================================" -ForegroundColor Cyan
    Write-Host "  DEPLOYMENT COMPLETE  [$(Get-Date -f 'HH:mm:ss')]" -ForegroundColor Cyan
    Write-Host "============================================================" -ForegroundColor Cyan

    Write-Host "`n--- Pods ---" -ForegroundColor White
    kubectl get pods -n $NS

    Write-Host "`n--- Services ---" -ForegroundColor White
    kubectl get svc -n $NS

    Write-Host "`n--- PVCs ---" -ForegroundColor White
    kubectl get pvc -n $NS

    Write-Host "`n============================================================" -ForegroundColor Cyan
    Write-Host "  Frontend   : http://localhost:30000" -ForegroundColor Green
    Write-Host "  Backend    : http://localhost:30080" -ForegroundColor Green
    Write-Host "  ML Service : (cluster-internal - port-forward to test)" -ForegroundColor Yellow
    Write-Host "    kubectl port-forward -n $NS svc/scalable-ml-service 8000:8000" -ForegroundColor Yellow
    Write-Host "    then open: http://localhost:8000/docs" -ForegroundColor Yellow
    Write-Host "  AI Service : (cluster-internal - port-forward to test)" -ForegroundColor Yellow
    Write-Host "    kubectl port-forward -n $NS svc/scalable-ai-service 8010:8010" -ForegroundColor Yellow
    Write-Host "    then open: http://localhost:8010/docs" -ForegroundColor Yellow
    
    if ($wslCheck) {
        Write-Host "`n--- Cache Clearing Cron Job Setup ---" -ForegroundColor White
        Write-Host "  A cron job has been scheduled in WSL to drop caches every 5 minutes." -ForegroundColor Green
        Write-Host "  Script Location : /usr/local/bin/clear-cache.sh" -ForegroundColor DarkGray
        Write-Host "  Log Location    : /tmp/cache-clear.log" -ForegroundColor DarkGray
        Write-Host "  Error Log       : /tmp/cache-clear.err" -ForegroundColor DarkGray
        Write-Host "  How to remove it:" -ForegroundColor Yellow
        Write-Host "    1. Remove from root crontab:   wsl -u root sh -c `"crontab -l | grep -v 'clear-cache.sh' | crontab -`"" -ForegroundColor DarkGray
        Write-Host "    2. Remove from user crontab:   wsl sh -c `"crontab -l | grep -v 'clear-cache.sh' | crontab -`"" -ForegroundColor DarkGray
        Write-Host "    3. Delete the script file:     wsl -u root rm /usr/local/bin/clear-cache.sh" -ForegroundColor DarkGray
    }
    Write-Host "============================================================`n" -ForegroundColor Cyan

    Start-Process "http://localhost:30000"

}
finally {
    # ============================================================
    # STEP 9 - Scrub API key (always runs, even on error)
    # ============================================================
    Write-Host "`n  Scrubbing API key from config files..." -ForegroundColor DarkGray
    python "$ROOT\manage_api_keys.py" scrub $apiKey
    if ($LASTEXITCODE -eq 0) {
        Write-Host "  [OK] API key scrubbed. Config files restored to placeholders.`n" -ForegroundColor Green
    }
    else {
        Write-Host "  [!!] WARNING: API key scrub may have failed. Run manually:`n       python manage_api_keys.py scrub <your-key>`n" -ForegroundColor Yellow
    }
    # Clear the key from memory
    $apiKey = $null
    $apiKeySecure = $null
}
```

---


#### 2. Linux & macOS Deployment (`deploy.sh`)

The `deploy.sh` script is designed for Bash-supported environments (such as Ubuntu, Debian, or macOS) and supports automated dependency resolution and Minikube configuration out-of-the-box.

##### Automated Dependency Resolution
When executed, `deploy.sh` automatically checks for and attempts to install (using `apt-get` if on Debian/Ubuntu):
- **Python 3** (and packages in `ml-service/requirements.txt`)
- **Java 21 OpenJDK** & **Maven** (required for building the backend microservice)
- **Node.js 22.x & NPM** (required for building the React frontend)
- **Docker Engine** (enabling container building)
- **kubectl** (for cluster interaction)
- **Minikube** (installed and started automatically if no active Kubernetes context is detected)

##### Minikube & Docker Daemon Integration
If running on Minikube, the script:
- Configures your shell context to use Minikube's internal Docker daemon (`eval $(minikube docker-env)`). This allows `docker build` to write directly into Minikube's image registry, making local images immediately available without loading steps.
- Automatically detects your Minikube IP and outputs correct access URLs (e.g., `http://<minikube-ip>:30000`).

##### GPU / CUDA / cuDNN Detection
- The script automatically checks if your machine has an NVIDIA GPU via `nvidia-smi`.
- If a GPU is present, it installs CUDA-enabled PyTorch (`cu121` build) into the python virtual environment. This packages the necessary CUDA/cuDNN runtimes automatically.

##### Standard Execution
```bash
chmod +x deploy.sh
./deploy.sh
```

##### Clean Rebuild Execution
```bash
./deploy.sh rebuild
```

##### Uninstall Execution
Completely removes all Kubernetes deployments, services, pods, and PVCs from the namespace, drops compose containers/volumes, removes all built docker images (and containers) for the project, and deletes local cached resources (node packages, target folders, pip caches, model caches, pretrained artifacts, and weather cache data):
```bash
./deploy.sh uninstall
```

##### Script Source (`deploy.sh`)
Save the following as `deploy.sh` in the project root:
```bash
#!/usr/bin/env bash

# ============================================================
#  Scalable Weather App - Full Linux/macOS Deploy Script
#  Target: Kubernetes (Minikube / MicroK8s / Docker Desktop)
#
#  Usage:
#    ./deploy.sh                       # prompts for API key
#    ./deploy.sh <API_KEY>             # key passed as argument
#    ./deploy.sh YOUR_OPENWEATHER_API_KEY             # prompts for key + YOUR_OPENWEATHER_API_KEY
#    ./deploy.sh <API_KEY> YOUR_OPENWEATHER_API_KEY   # key + YOUR_OPENWEATHER_API_KEY
#    ./deploy.sh YOUR_OPENWEATHER_API_KEY <API_KEY>   # YOUR_OPENWEATHER_API_KEY + key (order flexible)
#    ./deploy.sh uninstall             # uninstalls all resources and files
#
#  Argument rules:
#    - Any argument matching 'YOUR_OPENWEATHER_API_KEY', '-r', or 'YOUR_OPENWEATHER_API_KEY' sets YOUR_OPENWEATHER_API_KEY mode.
#    - Any other argument is treated as the OpenWeather API key.
#
#  Flow:
#    0. Resolve OpenWeather API key (arg > prompt), inject into config files
#    1-8. Build & Deploy as usual
#    9. Scrub API key from config files (always, even on failure)
# ============================================================

set -eo pipefail

NS="scalable-weather-app"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ML_DIR="$ROOT/ml-service"
TOTAL_STEPS=9

# Argument parsing
isRebuild=false
isUninstall=false
OPENWEATHER_API_KEY_ARG=""
for arg in "$@"; do
    if [[ "$arg" == "uninstall" ]]; then
        isUninstall=true
    elif [[ "$arg" == "-r" || "$arg" == "YOUR_OPENWEATHER_API_KEY" || "$arg" == "rebuild" ]]; then
        isRebuild=true
    elif [[ -n "$arg" ]]; then
        # Any other argument is treated as the API key (first one wins)
        if [[ -z "$OPENWEATHER_API_KEY_ARG" ]]; then
            OPENWEATHER_API_KEY_ARG="$arg"
        fi
    fi
done

# Colors for output
CYAN='\033[0;36m'
GREEN='\033[0;32m'
YELLOW='\033[0;33m'
RED='\033[0;31m'
NC='\033[0m' # No Color

log_step() {
    local step=$1
    local msg=$2
    echo -e "\n${CYAN}[$(date +'%H:%M:%S')] >>> STEP ${step}/${TOTAL_STEPS} - ${msg}${NC}"
}

log_ok() {
    echo -e "    ${GREEN}[OK]   $1${NC}"
}

log_warn() {
    echo -e "    ${YELLOW}[!!]   $1${NC}"
}

log_info() {
    echo -e "           $1"
}

log_fail() {
    echo -e "\n    ${RED}[FAIL] $1${NC}"
    exit 1
}

# ============================================================
# UNINSTALL CHECK
# ============================================================
if [ "$isUninstall" = true ]; then
    echo -e "\n${CYAN}============================================================${NC}"
    echo -e "${CYAN}  Scalable Weather App - Uninstalling${NC}"
    echo -e "${CYAN}============================================================${NC}\n"

    # 1. Delete all Kubernetes resources in scalable-weather-app namespace
    log_warn "Deleting Kubernetes resources in namespace '$NS'..."
    kubectl delete namespace "$NS" --ignore-not-found
    log_ok "Kubernetes namespace '$NS' deleted."

    # 2. Stop and remove local Docker Compose containers
    log_warn "Stopping and removing local Docker Compose containers..."
    docker compose down -v --remove-orphans 2>/dev/null || true
    log_ok "Local Docker Compose containers and volumes stopped/removed."

    # 3. Delete all docker containers and images that are part of this project
    log_warn "Removing local project Docker images and containers..."
    images=(
        "scalable-weather-app/ml-service:latest"
        "scalable-weather-app/ai-service:latest"
        "scalable-weather-app/backend:latest"
        "scalable-weather-app/frontend:latest"
        "scalable-weather-app/postgres:15-alpine"
        "scalable-ml-service:latest"
        "scalable-backend:latest"
        "scalable-frontend:latest"
    )
    for img in "${images[@]}"; do
        if docker images -q "$img" >/dev/null 2>&1; then
            docker rmi -f "$img" 2>/dev/null || true
            log_ok "Docker image $img removed"
        fi
    done
    docker ps -a --format "{{.ID}} {{.Names}}" \
        | grep "scalable-" \
        | awk '{print $1}' \
        | xargs -r docker rm -f 2>/dev/null || true

    docker images --format "{{.Repository}}:{{.Tag}}" \
        | grep "scalable-" \
        | xargs -r docker rmi -f 2>/dev/null || true
    log_ok "All related docker images and containers removed."

    # 4. Remove all node packages, target folders, pip caches, models, pretrained data, weather_cache
    paths_to_delete=(
        "$ROOT/frontend/node_modules"
        "$ROOT/backend/target"
        "$ROOT/target"
        "$ROOT/docker_pip_cache"
        "$ROOT/ml-service/pip_cache"
        "$ROOT/ai-service/pip_cache"
        "$ROOT/models"
        "$ROOT/ml-service/pretrained"
        "$ROOT/ml-service/weather_cache"
    )
    for path in "${paths_to_delete[@]}"; do
        if [ -d "$path" ] || [ -f "$path" ]; then
            log_warn "Removing workspace files at: $path..."
            rm -rf "$path"
            log_ok "$path removed."
        fi
    done

    echo -e "\n${GREEN}Uninstall completed successfully.${NC}"
    exit 0
fi

# ============================================================
# STEP 0 - Resolve OpenWeather API Key and inject it
# ============================================================
echo -e "\n${CYAN}============================================================${NC}"
echo -e "${CYAN}  Scalable Weather App - Deployment${NC}"
echo -e "${CYAN}============================================================${NC}\n"

# Use the key passed as an argument, or prompt if not provided
if [[ -n "$OPENWEATHER_API_KEY_ARG" ]]; then
    OPENWEATHER_API_KEY="$OPENWEATHER_API_KEY_ARG"
    echo -e "  Using API key supplied via argument."
elif [ -t 0 ]; then
    # Running interactively — use silent read
    read -s -r -p "Enter your OpenWeather API Key: " OPENWEATHER_API_KEY
    echo
else
    # Running non-interactively (piped) — read normally
    echo -n "Enter your OpenWeather API Key: "
    read -r OPENWEATHER_API_KEY
fi

if [ -z "$OPENWEATHER_API_KEY" ]; then
    echo -e "${RED}[FAIL] No API key provided. Aborting.${NC}"
    exit 1
fi

# Scrub function — always called on exit via trap
scrub_api_key() {
    echo -e "\n  Scrubbing API key from config files..."
    if python3 "$ROOT/manage_api_keys.py" scrub "$OPENWEATHER_API_KEY" 2>/dev/null; then
        echo -e "  ${GREEN}[OK] API key scrubbed. Config files restored to placeholders.${NC}\n"
    else
        echo -e "  ${YELLOW}[!!] WARNING: API key scrub may have failed."
        echo -e "       Run manually: python3 manage_api_keys.py scrub <your-key>${NC}\n"
    fi
    unset OPENWEATHER_API_KEY
}

# Register the scrub to run on any exit (success or error)
trap scrub_api_key EXIT

echo "  Injecting API key into config files..."
python3 "$ROOT/manage_api_keys.py" inject "$OPENWEATHER_API_KEY"
echo -e "  ${GREEN}[OK] API key injected.${NC}\n"

# ============================================================
# STEP 1 - Check and Install Dependencies
# ============================================================
log_step 1 "Verifying and installing dependencies..."

# ---- Dynamic Resource Allocation ----
TOTAL_CORES=$(nproc 2>/dev/null || echo 4)
[ "$TOTAL_CORES" -lt 2 ] && TOTAL_CORES=2
log_info "Detected $TOTAL_CORES logical CPU cores"

# Compute allocations (millicores)
ML_CPU_LIMIT=$(( TOTAL_CORES * 250 ))
[ "$ML_CPU_LIMIT" -lt 2000 ] && ML_CPU_LIMIT=2000
ML_BG_CPU_LIMIT=$(( TOTAL_CORES * 120 ))
[ "$ML_BG_CPU_LIMIT" -lt 1000 ] && ML_BG_CPU_LIMIT=1000
AI_CPU_LIMIT=$(( TOTAL_CORES * 150 ))
[ "$AI_CPU_LIMIT" -lt 1500 ] && AI_CPU_LIMIT=1500
AI_BG_CPU_LIMIT=$(( TOTAL_CORES * 80 ))
[ "$AI_BG_CPU_LIMIT" -lt 1000 ] && AI_BG_CPU_LIMIT=1000

AI_TORCH_THREADS=$(( TOTAL_CORES / 8 ))
[ "$AI_TORCH_THREADS" -lt 2 ] && AI_TORCH_THREADS=2
[ "$AI_TORCH_THREADS" -gt 3 ] && AI_TORCH_THREADS=3
AI_BG_TORCH_THREADS=1
AI_MEM_LIMIT="2048Mi"
AI_BG_MEM_LIMIT="1280Mi"

ML_TORCH_THREADS=$(( TOTAL_CORES / 4 ))
[ "$ML_TORCH_THREADS" -lt 2 ] && ML_TORCH_THREADS=2
[ "$ML_TORCH_THREADS" -gt 4 ] && ML_TORCH_THREADS=4
ML_BG_TORCH_THREADS=1

BACKEND_CPU_LIMIT=$(( TOTAL_CORES * 60 ))
[ "$BACKEND_CPU_LIMIT" -lt 500 ] && BACKEND_CPU_LIMIT=500
POSTGRES_CPU_LIMIT=$(( TOTAL_CORES * 60 ))
[ "$POSTGRES_CPU_LIMIT" -lt 500 ] && POSTGRES_CPU_LIMIT=500

MVN_THREADS=$(( TOTAL_CORES / 4 ))
[ "$MVN_THREADS" -lt 1 ] && MVN_THREADS=1

log_info "Resource allocation:"
log_info "  ML Service:     ${ML_CPU_LIMIT}m CPU, ${ML_TORCH_THREADS} torch threads"
log_info "  ML Background:  ${ML_BG_CPU_LIMIT}m CPU, ${ML_BG_TORCH_THREADS} torch thread"
log_info "  AI Service:     ${AI_CPU_LIMIT}m CPU, ${AI_TORCH_THREADS} torch threads"
log_info "  AI Background:  ${AI_BG_CPU_LIMIT}m CPU, ${AI_BG_TORCH_THREADS} torch thread"
log_info "  Backend:        ${BACKEND_CPU_LIMIT}m CPU, ${MVN_THREADS} maven threads"
log_info "  Postgres:       ${POSTGRES_CPU_LIMIT}m CPU"

# Helper function to check command existence
has_cmd() {
    command -v "$1" > /dev/null 2>&1
}

# Helper function to install using apt-get if on Ubuntu/Debian
apt_install() {
    local pkg=$1
    echo "Installing $pkg via apt..."
    sudo apt-get update -qq
    sudo apt-get install -y "$pkg"
}

# 1. Check Python 3
if ! has_cmd python3; then
    if has_cmd apt-get; then
        apt_install "python3 python3-pip python3-venv"
    else
        log_fail "python3 is not installed. Please install Python 3.10+ and re-run."
    fi
fi
log_ok "Python 3 is available: $(python3 --version | head -n1)"

# 2. Check Java 21 - detect major version numerically
_java_major() {
    local v
    v=$(java -version 2>&1 | head -n1 | sed 's/.*version "//;s/\..*//;s/".*//')
    # Handle old 1.x style (e.g. "1.8" → 8)
    [[ "$v" == "1" ]] && v=$(java -version 2>&1 | head -n1 | sed 's/.*version "1\.//;s/\..*//')
    echo "$v"
}

_java_major_ver=0
if has_cmd java; then
    _java_major_ver=$(_java_major)
fi

if [[ "$_java_major_ver" -lt 21 ]]; then
    log_warn "Java $_java_major_ver detected — Java 21 required. Installing..."
    if has_cmd apt-get; then
        sudo apt-get update -qq
        sudo apt-get install -y openjdk-21-jdk
        # Locate the newly installed JDK and export JAVA_HOME so Maven uses it
        _jdk21_home=$(update-java-alternatives -l 2>/dev/null | grep 'java-1.21\|java-21' | awk '{print $3}' | head -n1)
        if [[ -z "$_jdk21_home" ]]; then
            # Fallback: find directly
            _jdk21_home=$(find /usr/lib/jvm -maxdepth 1 -name 'java-21*' -type d 2>/dev/null | head -n1)
        fi
        if [[ -n "$_jdk21_home" ]]; then
            export JAVA_HOME="$_jdk21_home"
            export PATH="$JAVA_HOME/bin:$PATH"
            log_ok "JAVA_HOME set to $JAVA_HOME"
        else
            log_warn "Could not auto-detect Java 21 home. Setting via update-alternatives..."
            sudo update-alternatives --set java /usr/lib/jvm/java-21-openjdk-amd64/bin/java 2>/dev/null || true
        fi
    else
        log_fail "Java 21 is required but not installed. Please install OpenJDK 21 and re-run."
    fi
else
    log_ok "Java $_java_major_ver detected — meets requirement (21+)"
fi

# Confirm active Java version for Maven
_active_java_ver=$(_java_major 2>/dev/null || echo 0)
if [[ "$_active_java_ver" -lt 21 ]]; then
    log_fail "Java 21+ is required but active java is version $_active_java_ver. Fix your JAVA_HOME/PATH and re-run."
fi
log_ok "Java is available: $(java -version 2>&1 | head -n1)"

# 3. Check Maven
if ! has_cmd mvn; then
    if has_cmd apt-get; then
        apt_install "maven"
    else
        log_fail "Maven is not installed. Please install Maven and re-run."
    fi
fi
log_ok "Maven is available: $(mvn --version | head -n1)"

# 4. Check Node.js and NPM
if ! has_cmd npm; then
    if has_cmd apt-get; then
        echo "Installing Node.js 22.x via Nodesource..."
        curl -fsSL https://deb.nodesource.com/setup_22.x | sudo -E bash -
        sudo apt-get install -y nodejs
    else
        log_fail "npm is not installed. Please install Node.js 22+ and re-run."
    fi
fi
log_ok "NPM is available: npm v$(npm -v)"

# 5. Check Docker
if ! has_cmd docker; then
    if has_cmd apt-get; then
        echo "Installing Docker CE..."
        curl -fsSL https://get.docker.com | sh
        sudo usermod -aG docker "$USER"
        log_warn "Docker installed. You may need to log out and log back in to run docker without sudo."
    else
        log_fail "Docker is not installed. Please install Docker and re-run."
    fi
fi
log_ok "Docker is available: $(docker --version)"

# 6. Check kubectl
if ! has_cmd kubectl; then
    if [[ "$OSTYPE" == "linux-gnu"* ]]; then
        echo "Installing kubectl..."
        curl -LO "https://dl.k8s.io/release/$(curl -L -s https://dl.k8s.io/release/stable.txt)/bin/linux/amd64/kubectl"
        chmod +x kubectl
        sudo mv kubectl /usr/local/bin/
    else
        log_fail "kubectl is not installed. Please install kubectl and re-run."
    fi
fi
log_ok "kubectl is available: $(kubectl version --client --short 2>/dev/null || kubectl version --client | head -n1)"

# 7. Check Kubernetes Cluster (Minikube fallback)
is_minikube=false
if ! kubectl cluster-info >/dev/null 2>&1; then
    log_warn "No active Kubernetes context detected. Searching for Minikube..."
    if ! has_cmd minikube; then
        if [[ "$OSTYPE" == "linux-gnu"* ]]; then
            echo "Installing Minikube..."
            curl -LO https://storage.googleapis.com/minikube/releases/latest/minikube-linux-amd64
            sudo install minikube-linux-amd64 /usr/local/bin/minikube
            rm minikube-linux-amd64
        else
            log_fail "Minikube is not installed. Please start your Kubernetes cluster or install minikube."
        fi
    fi
    log_ok "Minikube binary found."
    
    # Start minikube if not running
    if ! minikube status >/dev/null 2>&1; then
        echo "Starting Minikube cluster..."
        minikube start --driver=docker
    fi
    is_minikube=true
    log_ok "Minikube cluster is running."
else
    # Check if existing context is minikube
    if kubectl config current-context 2>/dev/null | grep -q "minikube"; then
        is_minikube=true
    fi
fi

# Configure docker environment to build inside Minikube daemon if minikube is used
if [ "$is_minikube" = true ]; then
    log_info "Configuring shell to use Minikube's Docker daemon..."
    eval "$(minikube docker-env)"
    log_ok "Docker daemon pointed to Minikube cluster context."
fi

# 8. Setup drop_caches cron job (Linux only)
if [[ "$OSTYPE" == "linux-gnu"* ]]; then
    log_info "Setting up drop_caches cron job on Linux host..."
    if ! has_cmd cron && ! has_cmd crond; then
        log_info "cron not found. Installing..."
        if has_cmd apt-get; then
            sudo apt-get update -qq && sudo apt-get install -y -qq cron
        elif has_cmd yum; then
            sudo yum install -y cronie
        fi
    fi

    # Write script to /usr/local/bin/clear-cache.sh
    log_info "Deploying /usr/local/bin/clear-cache.sh..."
    sudo cp "$ROOT/clear-cache.sh" /usr/local/bin/clear-cache.sh
    sudo chmod +x /usr/local/bin/clear-cache.sh

    # Enable and start cron
    if has_cmd systemctl; then
        sudo systemctl enable cron || sudo systemctl enable crond || true
        sudo systemctl start cron || sudo systemctl start crond || true
    else
        sudo service cron start || sudo service crond start || true
    fi

    # Add to root crontab
    (sudo crontab -l 2>/dev/null | grep -F '/usr/local/bin/clear-cache.sh' >/dev/null) || ( (sudo crontab -l 2>/dev/null; echo '*/5 * * * * /usr/local/bin/clear-cache.sh') | sudo crontab - )

    # Add to normal user crontab (running user)
    NORMAL_USER="${SUDO_USER:-$(whoami)}"
    log_info "Configuring crontab for user '$NORMAL_USER'..."
    (sudo crontab -u "$NORMAL_USER" -l 2>/dev/null | grep -F '/usr/local/bin/clear-cache.sh' >/dev/null) || ( (sudo crontab -u "$NORMAL_USER" -l 2>/dev/null; echo '*/5 * * * * /usr/local/bin/clear-cache.sh') | sudo crontab -u "$NORMAL_USER" - )

    log_ok "Linux drop_caches cron setup completed."
else
    log_warn "Non-Linux OS detected for deploy.sh. Skipping cache-clearing cron setup."
fi

# ============================================================
# STEP 2 - Setup Python dependencies
# ============================================================
log_step 2 "Setting up Python virtual environment & training packages..."
cd "$ML_DIR"

if [ ! -d "venv" ]; then
    python3 -m venv venv
    log_ok "Created python3 virtual environment 'venv'"
fi

source "$ML_DIR/venv/bin/activate"
PYTHON="$ML_DIR/venv/bin/python3"

log_info "Installing requirements.txt in virtual environment..."
pip install -q --upgrade pip
pip install -q -r requirements.txt
log_ok "Base requirements installed."

# GPU / CUDA / cuDNN Detection
log_info "Checking NVIDIA GPU / CUDA support..."
gpu_info=$("$PYTHON" -c "import torch; print(torch.cuda.is_available())" 2>/dev/null || echo "False")

if [ "$gpu_info" = "True" ]; then
    log_ok "CUDA GPU is supported and configured in PyTorch."
else
    # Check if nvidia-smi is present (meaning hardware exists but drivers/torch cuDNN might not be mapped)
    if has_cmd nvidia-smi; then
        log_warn "NVIDIA GPU found but current PyTorch installation has no CUDA support. Installing CUDA 12.1 PyTorch..."
        pip install -q torch --index-url https://download.pytorch.org/whl/cu121
        log_ok "CUDA-enabled PyTorch installed."
    else
        log_info "No NVIDIA GPU detected. Training will run on CPU (slower)."
    fi
fi

# ============================================================
# STEP 3 - Clean / Rebuild Cleanup
# ============================================================
log_step 3 "Checking for Rebuild / Cleaning flag..."

if [ "$isRebuild" = true ]; then
    log_warn "Rebuild flag detected - performing deep clean before re-building..."
    
    # 1. Clean local pretrained folder
    if [ -d "$ML_DIR/pretrained" ]; then
        rm -rf "$ML_DIR"/pretrained/*
    fi
    log_ok "Pretrained folder cleaned."

    # 1b. Clean local models folder
    if [ -d "$ROOT/models" ]; then
        rm -rf "$ROOT/models"/*
    fi
    log_ok "Local models folder cleaned."

    # 2. Clean persistent host volume folder on the K8s cluster before deleting the namespace
    log_warn "Cleaning persistent K8s volume for pretrained artefacts..."
    if kubectl get namespace "$NS" >/dev/null 2>&1; then
        # Delete deployment first to release volume lock on PVC
        log_warn "Deleting ML deployment to release volume lock..."
        kubectl delete deployment scalable-ml-service -n "$NS" --ignore-not-found
        # Run temporary cleanup pod
        cat <<EOF > "$ROOT/vol-cleanup-all.yaml"
apiVersion: v1
kind: Pod
metadata:
  name: vol-cleanup-all
  namespace: $NS
spec:
  volumes:
    - name: v-pretrained
      hostPath:
        path: /data/scalable/pretrained
    - name: v-ai-cache
      hostPath:
        path: /data/scalable/ai-cache
  containers:
    - name: c
      image: alpine
      command: ["sh", "-c", "rm -rf /data-pretrained/* && rm -rf /data-ai-cache/*"]
      volumeMounts:
        - name: v-pretrained
          mountPath: /data-pretrained
        - name: v-ai-cache
          mountPath: /data-ai-cache
  restartPolicy: Never
EOF
        kubectl apply -f "$ROOT/vol-cleanup-all.yaml" >/dev/null 2>&1 || true
        kubectl wait --for=condition=complete pod/vol-cleanup-all -n "$NS" --timeout=30s >/dev/null 2>&1 || true
        kubectl delete pod vol-cleanup-all -n "$NS" >/dev/null 2>&1 || true
        rm -f "$ROOT/vol-cleanup-all.yaml"
        log_ok "Persistent K8s volumes cleaned."
    fi

    # 3. Delete the Kubernetes namespace to remove all pods, containers, PVCs, services, etc.
    log_warn "Deleting Kubernetes namespace '$NS' (removes all pods, deployments, services, PVCs)..."
    kubectl delete namespace "$NS" --ignore-not-found
    log_ok "Kubernetes namespace '$NS' deleted."

    # 4. Stop and remove any local Docker Compose containers
    log_warn "Stopping and removing local Docker Compose containers..."
    cd "$ROOT"
    docker compose down -v --remove-orphans 2>/dev/null || true
    log_ok "Local Docker containers cleaned."

    # 5. Remove local project Docker images
    log_warn "Removing local project Docker images..."
    images=(
        "scalable-weather-app/ml-service:latest",
        "scalable-weather-app/ai-service:latest",
        "scalable-weather-app/backend:latest",
        "scalable-weather-app/frontend:latest",
        "scalable-weather-app/postgres:15-alpine",
        "scalable-ml-service:latest",
        "scalable-backend:latest",
        "scalable-frontend:latest"
    )
    for img in "${images[@]}"; do
        if docker images -q "$img" >/dev/null 2>&1; then
            docker rmi -f "$img" 2>/dev/null || true
            log_ok "Docker image $img removed"
        fi
    done
fi

# ============================================================
# STEP 4 - Pre-train global model (train_local.py)
# ============================================================
log_step 4 "Pre-training global LSTM model..."
cd "$ML_DIR"

# Ensure venv is active and PYTHON points to venv interpreter
if [[ -z "$VIRTUAL_ENV" || "$VIRTUAL_ENV" != "$ML_DIR/venv" ]]; then
    log_info "Re-activating virtual environment..."
    source "$ML_DIR/venv/bin/activate"
fi
PYTHON="$ML_DIR/venv/bin/python3"

pretrained=(
    "$ML_DIR/pretrained/global_weather_model.pth"
    "$ML_DIR/pretrained/model_config.json"
    "$ML_DIR/pretrained/scaler_params.json"
    "$ML_DIR/pretrained/training_cities.json"
)

allExist=true
for f in "${pretrained[@]}"; do
    if [ ! -f "$f" ]; then
        allExist=false
        break
    fi
done

if [ "$allExist" = true ]; then
    log_warn "All pretrained artefacts already exist - skipping training."
    log_info "  Delete ml-service/pretrained/ and re-run to force a fresh train."
    for f in "${pretrained[@]}"; do log_ok "$(basename "$f") exists"; done
else
    log_info "Starting train_local.py - this may take a long time..."
    log_info "  Training device: $("$PYTHON" -c "import torch; print('CUDA GPU: ' + torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')" 2>/dev/null)"
    "$PYTHON" train_local.py
    
    # Verify artefacts were produced
    for f in "${pretrained[@]}"; do
        if [ -f "$f" ]; then
            log_ok "$(basename "$f") created"
        else
            log_fail "train_local.py finished but missing: $f"
        fi
    done
    log_ok "Pre-training complete - all artefacts saved to ml-service/pretrained/"
fi

# ============================================================
# STEP 5 - Build Docker images (Parallel + Local Caching)
# ============================================================
log_step 5 "Building Docker images..."
cd "$ROOT"

# 1. Local Pip Package Caching Sync
pipCacheDir="$ROOT/docker_pip_cache"
mkdir -p "$pipCacheDir/ml-service"
mkdir -p "$pipCacheDir/ai-service"

# Create a temporary requirements staging directory that Docker can bind-mount
# reliably in all environments (Codespaces, containers-in-containers, etc.).
# Bind-mounting the full workspace path can silently fail in some Docker setups.
pipReqStage="$(mktemp -d)"
cp "$ROOT/ml-service/requirements.txt" "$pipReqStage/ml-requirements.txt" 2>/dev/null || true
cp "$ROOT/ai-service/requirements.txt" "$pipReqStage/ai-requirements.txt" 2>/dev/null || true

log_info "ROOT      = $ROOT"
log_info "pipCacheDir = $pipCacheDir"
log_info "pipReqStage = $pipReqStage"

log_info "Syncing local pip package cache for ml-service inside python:3.12-slim container..."
docker run --rm \
    -v "${pipCacheDir}/ml-service:/cache" \
    -v "${pipReqStage}:/req" \
    python:3.12-slim sh -c "pip download -d /cache torch --index-url https://download.pytorch.org/whl/cpu --no-deps && pip download -d /cache --find-links /cache -r /req/ml-requirements.txt" \
    || log_warn "ml-service pip cache sync failed (non-fatal — packages will be downloaded during build)."

log_info "Syncing local pip package cache for ai-service inside python:3.10-slim container..."
docker run --rm \
    -v "${pipCacheDir}/ai-service:/cache" \
    -v "${pipReqStage}:/req" \
    python:3.10-slim sh -c "pip download -d /cache torch --index-url https://download.pytorch.org/whl/cpu --no-deps && pip download -d /cache --find-links /cache -r /req/ai-requirements.txt" \
    || log_warn "ai-service pip cache sync failed (non-fatal — packages will be downloaded during build)."

rm -rf "$pipReqStage"

log_info "Preparing pip cache build contexts..."
mlContextCache="$ROOT/ml-service/pip_cache"
aiContextCache="$ROOT/ai-service/pip_cache"
mkdir -p "$mlContextCache"
mkdir -p "$aiContextCache"

find "$mlContextCache" -mindepth 1 ! -name ".gitkeep" -delete 2>/dev/null || true
find "$aiContextCache" -mindepth 1 ! -name ".gitkeep" -delete 2>/dev/null || true

cp -f "$pipCacheDir/ml-service"/* "$mlContextCache/" 2>/dev/null || true
cp -f "$pipCacheDir/ai-service"/* "$aiContextCache/" 2>/dev/null || true

# 2. Copy training_cities.json (dependency for ai-service)
log_info "Copying training_cities.json to ai-service..."
cp "$ML_DIR/pretrained/training_cities.json" "$ROOT/ai-service/training_cities.json"

# 3. Parallel Docker Builds
log_info "Starting parallel Docker builds - streaming logs..."
ml_log="$ROOT/ml_build.log"
ai_log="$ROOT/ai_build.log"
backend_log="$ROOT/backend_build.log"
frontend_log="$ROOT/frontend_build.log"

docker build -t scalable-weather-app/ml-service:latest ./ml-service > "$ml_log" 2>&1 &
p1=$!
docker build -t scalable-weather-app/ai-service:latest ./ai-service > "$ai_log" 2>&1 &
p2=$!
docker build --build-arg MVN_THREADS=${MVN_THREADS} -t scalable-weather-app/backend:latest ./backend > "$backend_log" 2>&1 &
p3=$!
docker build -t scalable-weather-app/frontend:latest ./frontend > "$frontend_log" 2>&1 &
p4=$!

# Stream build logs in real-time
log_info "Tailing build logs (Ctrl+C to stop tailing, builds continue in background)..."
tail -f "$ml_log" "$ai_log" "$backend_log" "$frontend_log" 2>/dev/null &
tail_pid=$!

wait $p1; status1=$?
wait $p2; status2=$?
wait $p3; status3=$?
wait $p4; status4=$?

# Stop the tail process
kill $tail_pid 2>/dev/null || true
wait $tail_pid 2>/dev/null || true

failed=false
if [ $status1 -ne 0 ]; then
    log_warn "ml-service build failed. Logs:"
    cat "$ml_log"
    failed=true
fi
if [ $status2 -ne 0 ]; then
    log_warn "ai-service build failed. Logs:"
    cat "$ai_log"
    failed=true
fi
if [ $status3 -ne 0 ]; then
    log_warn "backend build failed. Logs:"
    cat "$backend_log"
    failed=true
fi
if [ $status4 -ne 0 ]; then
    log_warn "frontend build failed. Logs:"
    cat "$frontend_log"
    failed=true
fi

# Clean up contexts and logs
find "$mlContextCache" -mindepth 1 ! -name ".gitkeep" -delete 2>/dev/null || true
find "$aiContextCache" -mindepth 1 ! -name ".gitkeep" -delete 2>/dev/null || true
rm -f "$ml_log" "$ai_log" "$backend_log" "$frontend_log"

if [ "$failed" = true ]; then
    log_fail "Docker parallel build failed"
fi
log_ok "All Docker images built successfully in parallel"

log_info "Pulling and tagging postgres:15-alpine..."
docker pull postgres:15-alpine
docker tag postgres:15-alpine scalable-weather-app/postgres:15-alpine
log_ok "scalable-weather-app/postgres:15-alpine ready"

# ============================================================
# STEP 6 - Kubernetes Namespace
# ============================================================
log_step 6 "Creating Kubernetes namespace..."

if kubectl get namespace "$NS" >/dev/null 2>&1; then
    log_warn "Namespace '$NS' already exists - skipping creation"
else
    kubectl create namespace "$NS"
    log_ok "Namespace '$NS' created"
fi

# (Dynamic resource allocation calculated at startup)

apply_templated_yaml() {
    local yaml_path="$1"
    sed \
        -e "s/__ML_CPU_LIMIT__/${ML_CPU_LIMIT}m/g" \
        -e "s/__ML_BG_CPU_LIMIT__/${ML_BG_CPU_LIMIT}m/g" \
        -e "s/__ML_TORCH_THREADS__/${ML_TORCH_THREADS}/g" \
        -e "s/__ML_BG_TORCH_THREADS__/${ML_BG_TORCH_THREADS}/g" \
        -e "s/__AI_CPU_LIMIT__/${AI_CPU_LIMIT}m/g" \
        -e "s/__AI_BG_CPU_LIMIT__/${AI_BG_CPU_LIMIT}m/g" \
        -e "s/__AI_MEM_LIMIT__/${AI_MEM_LIMIT}/g" \
        -e "s/__AI_BG_MEM_LIMIT__/${AI_BG_MEM_LIMIT}/g" \
        -e "s/__AI_TORCH_THREADS__/${AI_TORCH_THREADS}/g" \
        -e "s/__AI_BG_TORCH_THREADS__/${AI_BG_TORCH_THREADS}/g" \
        -e "s/__BACKEND_CPU_LIMIT__/${BACKEND_CPU_LIMIT}m/g" \
        -e "s/__POSTGRES_CPU_LIMIT__/${POSTGRES_CPU_LIMIT}m/g" \
        -e "s|__WORKSPACE_ROOT__|${ROOT}|g" \
        "$yaml_path" | kubectl apply -f -
}

# ============================================================
# STEP 7 - Deploy services to Kubernetes and wait Ready
# ============================================================
log_step 7 "Deploying Postgres and services..."
cd "$ROOT"

# Deploy Postgres
apply_templated_yaml k8s/postgres.yaml
log_info "Waiting for Postgres deployment to be Ready..."
kubectl rollout status deployment/scalable-postgres -n "$NS" --timeout=120s
log_ok "Postgres is Ready"

# Deploy ML Service
kubectl delete deployment scalable-ml-service -n "$NS" --ignore-not-found 2>/dev/null || true
kubectl delete deployment scalable-ml-service-background -n "$NS" --ignore-not-found 2>/dev/null || true
apply_templated_yaml k8s/ml-service.yaml
log_info "Waiting for ML Service deployment to be Ready..."
kubectl rollout status deployment/scalable-ml-service -n "$NS" --timeout=180s
kubectl rollout status deployment/scalable-ml-service-background -n "$NS" --timeout=180s
log_ok "ML Services are Ready"

# Deploy AI Service
log_info "Deploying AI Services (Split User & Background)..."

log_warn "Deleting stale monolithic AI user & background services if present..."
kubectl delete deployment scalable-ai-service -n "$NS" --ignore-not-found 2>/dev/null || true
kubectl delete deployment scalable-ai-service-background -n "$NS" --ignore-not-found 2>/dev/null || true

apply_templated_yaml k8s/ai-service.yaml

for pod in temperature humidity precipitation wind-radiation; do
    kubectl rollout restart deployment/scalable-ai-service-$pod -n "$NS"
    kubectl rollout restart deployment/scalable-ai-service-background-$pod -n "$NS"
done

for pod in temperature humidity precipitation wind-radiation; do
    log_info "Waiting for AI Service user $pod pod to be Ready..."
    kubectl rollout status deployment/scalable-ai-service-$pod -n "$NS" --timeout=180s
    
    log_info "Waiting for AI Service background $pod pod to be Ready..."
    kubectl rollout status deployment/scalable-ai-service-background-$pod -n "$NS" --timeout=180s
done
log_ok "AI Services are Ready"


# Deploy Backend
apply_templated_yaml k8s/backend.yaml
postgresIp=$(kubectl get svc scalable-postgres -n "$NS" -o jsonpath='{.spec.clusterIP}')
mlIp=$(kubectl get svc scalable-ml-service -n "$NS" -o jsonpath='{.spec.clusterIP}')
aiTempIp=$(kubectl get svc scalable-ai-service-temperature -n "$NS" -o jsonpath='{.spec.clusterIP}')
aiHumidIp=$(kubectl get svc scalable-ai-service-humidity -n "$NS" -o jsonpath='{.spec.clusterIP}')
aiPrecipIp=$(kubectl get svc scalable-ai-service-precipitation -n "$NS" -o jsonpath='{.spec.clusterIP}')
aiWindIp=$(kubectl get svc scalable-ai-service-wind-radiation -n "$NS" -o jsonpath='{.spec.clusterIP}')
log_info "DNS Bypass: Injecting postgres ClusterIP ($postgresIp), ML ClusterIP ($mlIp), and split AI ClusterIPs..."
kubectl set env deployment/scalable-backend DB_HOST="$postgresIp" ML_HOST="$mlIp" AI_HOST="$aiTempIp" AI_TEMP_HOST="$aiTempIp" AI_HUMID_HOST="$aiHumidIp" AI_PRECIP_HOST="$aiPrecipIp" AI_WIND_HOST="$aiWindIp" -n "$NS"
kubectl rollout restart deployment/scalable-backend -n "$NS"

log_info "Waiting for Backend deployment to be Ready..."
kubectl rollout status deployment/scalable-backend -n "$NS" --timeout=120s
log_ok "Backend is Ready"

# Deploy Frontend
apply_templated_yaml k8s/frontend.yaml
kubectl rollout restart deployment/scalable-frontend -n "$NS"
log_info "Waiting for Frontend deployment to be Ready..."
kubectl rollout status deployment/scalable-frontend -n "$NS" --timeout=90s
log_ok "Frontend is Ready"

# ============================================================
# STEP 8 - Final summary & access links
# ============================================================
log_step 8 "Deployment summary"

# Determine IP address based on cluster
if [ "$is_minikube" = true ]; then
    cluster_ip=$(minikube ip)
else
    cluster_ip="localhost"
fi

echo -e "\n============================================================"
echo -e "  DEPLOYMENT COMPLETE  [$(date +'%H:%M:%S')]"
echo -e "============================================================"

echo -e "\n--- Pods ---"
kubectl get pods -n "$NS"

echo -e "\n--- Services ---"
kubectl get svc -n "$NS"

echo -e "\n============================================================"
echo -e "  Frontend UI : http://${cluster_ip}:30000"
echo -e "  Backend API : http://${cluster_ip}:30080"
echo -e "  ML Service  : (cluster-internal - port-forward to test)"
echo -e "    kubectl port-forward -n $NS svc/scalable-ml-service 8000:8000"
echo -e "    then open: http://localhost:8000/docs"
echo -e "  AI Service  : (cluster-internal - port-forward to test)"
echo -e "    kubectl port-forward -n $NS svc/scalable-ai-service 8010:8010"
echo -e "    then open: http://localhost:8010/docs"
echo -e ""
echo -e "  Cache Clearing Cron Job Setup:"
echo -e "    A cron job has been scheduled to drop caches every 5 minutes."
echo -e "    Script Location : /usr/local/bin/clear-cache.sh"
echo -e "    Log Location    : /tmp/cache-clear.log"
echo -e "    Error Log       : /tmp/cache-clear.err"
echo -e "    How to remove it:"
echo -e "      1. Remove from root crontab:   sudo crontab -l | grep -v 'clear-cache.sh' | sudo crontab -"
echo -e "      2. Remove from user crontab:   crontab -l | grep -v 'clear-cache.sh' | crontab -"
echo -e "      3. Delete the script file:     sudo rm /usr/local/bin/clear-cache.sh"
echo -e "============================================================\n"

# Open services in browser if on a system with open/xdg-open
if has_cmd xdg-open; then
    xdg-open "http://${cluster_ip}:30000" &
elif has_cmd open; then
    open "http://${cluster_ip}:30000" &
fi

# The trap registered in STEP 0 will handle scrubbing automatically on exit.
```


### Memory/Cache Management (Automated Cron Job)

To prevent memory bloat and keep OS/page cache sizes optimized, the deployment scripts automatically configure a local cache clearing cron job on the host system (WSL for Windows, or native Linux).

#### Script Details
The cache-clearing script is installed at `/usr/local/bin/clear-cache.sh` and contains the following operations:
```bash
#!/bin/bash
echo "$(date) - START" >> /tmp/cache-clear.log
free -h >> /tmp/cache-clear.log
whoami >> /tmp/cache-clear.log
id >> /tmp/cache-clear.log
sync
echo 3 > /proc/sys/vm/drop_caches 2>> /tmp/cache-clear.err
echo "Exit code: $?" >> /tmp/cache-clear.log
echo "After running command" >> /tmp/cache-clear.log
free -h >> /tmp/cache-clear.log
echo "-------------------" >> /tmp/cache-clear.log
```

The script is scheduled to run every 5 minutes (`*/5 * * * *`) inside both the running user's crontab and the root (`sudo`) crontab.

#### How to Remove the Cron Job
If you need to uninstall the cron job, execute the following commands:

##### On Windows (WSL)
```powershell
# Remove from root crontab
wsl -u root sh -c "crontab -l | grep -v 'clear-cache.sh' | crontab -"

# Remove from default user crontab
wsl sh -c "crontab -l | grep -v 'clear-cache.sh' | crontab -"

# Delete the script file
wsl -u root rm /usr/local/bin/clear-cache.sh
```

##### On Linux
```bash
# Remove from root crontab
sudo crontab -l | grep -v 'clear-cache.sh' | sudo crontab -

# Remove from user crontab
crontab -l | grep -v 'clear-cache.sh' | crontab -

# Delete the script file
sudo rm /usr/local/bin/clear-cache.sh
```


### Kubernetes Infrastructure Notes
- Kubernetes manifests are located in the `k8s/` directory.
- Docker images use local image references.
- `imagePullPolicy: IfNotPresent` is used in Kubernetes manifests.
- PostgreSQL currently uses `emptyDir`, meaning database data is not persistent across pod restarts.
- Local Kubernetes clusters such as Docker Desktop Kubernetes, Minikube, or Kind are recommended for development/testing.

---

## 9. Frontend Development Notes (React + Vite)

This project uses a React + TypeScript template setup using Vite.

### ESLint Configuration

To enable type-aware lint rules in production, configure `eslint.config.js`:

```js
export default defineConfig([
  globalIgnores(['dist']),
  {
    files: ['**/*.{ts,tsx}'],
    extends: [
      tseslint.configs.recommendedTypeChecked,
      // Alternatively, use this for stricter rules:
      // tseslint.configs.strictTypeChecked,
      // Optionally, add this for stylistic rules:
      // tseslint.configs.stylisticTypeChecked,
    ],
    languageOptions: {
      parserOptions: {
        project: ['./tsconfig.node.json', './tsconfig.app.json'],
        tsconfigRootDir: import.meta.dirname,
      },
    },
  },
])
```

#### React-Specific Linting
To add rules for React and React DOM, install `eslint-plugin-react-x` and `eslint-plugin-react-dom`:

```js
import reactX from 'eslint-plugin-react-x'
import reactDom from 'eslint-plugin-react-dom'

export default defineConfig([
  globalIgnores(['dist']),
  {
    files: ['**/*.{ts,tsx}'],
    extends: [
      reactX.configs['recommended-typescript'],
      reactDom.configs.recommended,
    ],
    languageOptions: {
      parserOptions: {
        project: ['./tsconfig.node.json', './tsconfig.app.json'],
        tsconfigRootDir: import.meta.dirname,
      },
    },
  },
])
```

### React Compiler
The React Compiler is not enabled on this template because of its impact on dev & build performance. To add it, refer to the [React Compiler Installation Guide](https://react.dev/learn/react-compiler/installation).

---

## 10. Dynamic Resource Allocation

This system dynamically detects the number of logical CPU cores on the host machine (preferring WSL/Linux `nproc`) during deployment and runtime, allocating resource budgets to optimize latency, throughput, and prevent thread contention:

### Allocation Formulas & Configuration

| Service / Stage | CPU Limit (millicores) | Memory Limit | Thread / Worker Configuration |
|-----------------|----------------------|--------------|------------------------------|
| **ml-service** (user-facing) | `max(2000, TOTAL_CORES * 250)m` | `4Gi` (fixed) | PyTorch `TORCH_THREADS` = `max(2, min(4, TOTAL_CORES / 4))` |
| **ml-service-background** (crawler) | `max(1000, TOTAL_CORES * 120)m` | `3Gi` (fixed) | PyTorch `TORCH_THREADS` = `1` |
| **ai-service** (user-facing) | `max(1500, TOTAL_CORES * 150)m` | `1524Mi` (fixed) | PyTorch `TORCH_THREADS` = `max(2, min(3, TOTAL_CORES / 8))` |
| **ai-service-background** (crawler) | `max(1000, TOTAL_CORES * 80)m` | `1524Mi` (fixed) | PyTorch `TORCH_THREADS` = `1` |
| **backend** (Maven compile) | N/A (compile time) | N/A | Maven parallel execution `-T max(1, TOTAL_CORES / 4)` |
| **backend** (run-time) | `max(500, TOTAL_CORES * 60)m` | `512Mi` (fixed) | JVM default thread pool management |
| **postgres** | `max(500, TOTAL_CORES * 60)m` | `1Gi` (fixed) | PostgreSQL dynamic background worker pools |
| **frontend** | `200m` (static) | `128Mi` (fixed) | Nginx event-driven workers |

### Offline Training Workers (`train_local.py`)
To prevent Python multiprocessing deadlocks due to the `spawn` start method on Windows, `num_workers` is set to `0` when run locally on Windows. When run on Linux or WSL environments, it scales dynamically to `max(1, os.cpu_count() // 4)`.
