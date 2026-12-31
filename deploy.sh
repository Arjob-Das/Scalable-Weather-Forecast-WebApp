#!/usr/bin/env bash

# ============================================================
#  Scalable Weather App - Local Kubernetes Deploy Script
#  Target: Kubernetes (Minikube / Kind / Docker Desktop) on Linux/macOS
#
#  Usage:
#    ./deploy.sh                # deploy (reads .env / env vars or prompts)
#    ./deploy.sh rebuild        # deep-clean project state, retrain & redeploy
#    ./deploy.sh -r             # shorthand for rebuild
#    ./deploy.sh uninstall      # remove K8s namespace, project images & caches
#
#  Secrets:
#    Set OPENWEATHER_API_KEY (optional; Open-Meteo fallback used if blank)
#    and POSTGRES_PASSWORD via environment variables or a local `.env` file
#    (see `.env.example`). Secrets are applied directly as a Kubernetes Secret
#    over stdin — tracked Git files are never modified.
# ============================================================

set -eo pipefail

NS="scalable-weather-app"
SECRET_NAME="weather-app-secrets"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ML_DIR="$ROOT/ml-service"
TOTAL_STEPS=8

isRebuild=false
isUninstall=false
for arg in "$@"; do
    case "$arg" in
        uninstall)
            isUninstall=true
            ;;
        rebuild|-r)
            isRebuild=true
            ;;
        "")
            ;;
        *)
            echo "[!!] Ignoring unrecognized argument '$arg'. Pass secrets via OPENWEATHER_API_KEY env var or .env (never CLI args)." >&2
            ;;
    esac
done

CYAN='\033[0;36m'
GREEN='\033[0;32m'
YELLOW='\033[0;33m'
RED='\033[0;31m'
NC='\033[0m'

log_step() {
    echo -e "\n${CYAN}[$(date +'%H:%M:%S')] >>> STEP ${1}/${TOTAL_STEPS} - ${2}${NC}"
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
    echo -e "\n    ${RED}[FAIL] $1${NC}" >&2
    exit 1
}

has_cmd() {
    command -v "$1" >/dev/null 2>&1
}

remove_project_docker_artifacts() {
    log_warn "Removing project Docker containers and images..."
    local images=(
        "scalable-weather-app/ml-service:latest"
        "scalable-weather-app/ai-service:latest"
        "scalable-weather-app/backend:latest"
        "scalable-weather-app/frontend:latest"
        "scalable-weather-app/postgres:15-alpine"
        "scalable-ml-service:latest"
        "scalable-ai-service:latest"
        "scalable-backend:latest"
        "scalable-frontend:latest"
    )

    docker ps -a --format "{{.ID}} {{.Names}}" 2>/dev/null \
        | grep -E "weather_|scalable-" \
        | awk '{print $1}' \
        | xargs -r docker rm -f >/dev/null 2>&1 || true

    for img in "${images[@]}"; do
        if [ -n "$(docker images -q "$img" 2>/dev/null)" ]; then
            docker rmi -f "$img" >/dev/null 2>&1 || true
            log_ok "Removed Docker image $img"
        fi
    done
}

clean_dir_preserving_gitkeep() {
    local dir_path="$1"
    if [ -d "$dir_path" ]; then
        find "$dir_path" -mindepth 1 ! -name ".gitkeep" -delete 2>/dev/null || true
    fi
}

load_dotenv_key() {
    local key="$1"
    local env_file="$ROOT/.env"
    if [ ! -f "$env_file" ]; then
        return 0
    fi
    (grep -E "^[[:space:]]*${key}=" "$env_file" || true) | tail -n1 | cut -d'=' -f2- | sed -e 's/\r$//' -e 's/^[[:space:]]*//' -e 's/[[:space:]]*$//' -e 's/^["'\'']//' -e 's/["'\'']$//'
}

# ============================================================
# UNINSTALL MODE
# ============================================================
if [ "$isUninstall" = true ]; then
    echo -e "\n${CYAN}============================================================${NC}"
    echo -e "${CYAN}  Scalable Weather App - Uninstalling${NC}"
    echo -e "${CYAN}============================================================${NC}\n"

    log_warn "Deleting Kubernetes namespace '$NS'..."
    kubectl delete namespace "$NS" --ignore-not-found
    log_ok "Kubernetes namespace '$NS' deleted."

    log_warn "Stopping local Docker Compose stack..."
    (cd "$ROOT" && docker compose down -v --remove-orphans >/dev/null 2>&1) || true
    log_ok "Docker Compose stack stopped."

    remove_project_docker_artifacts

    paths_to_delete=(
        "$ROOT/frontend/node_modules"
        "$ROOT/backend/target"
        "$ROOT/target"
        "$ROOT/docker_pip_cache"
        "$ROOT/ml-service/pip_cache"
        "$ROOT/ai-service/pip_cache"
        "$ROOT/ai-service/training_cities.json"
        "$ROOT/models"
    )
    for path in "${paths_to_delete[@]}"; do
        if [ -e "$path" ]; then
            log_warn "Removing workspace artifacts at: $path..."
            if rm -rf "$path"; then
                log_ok "$path removed."
            else
                log_warn "Could not fully remove $path (may contain root-owned files — remove manually with sudo rm -rf \"$path\")."
            fi
        fi
    done
    clean_dir_preserving_gitkeep "$ML_DIR/pretrained"
    clean_dir_preserving_gitkeep "$ML_DIR/weather_cache"
    log_ok "Cleaned ml-service/pretrained and ml-service/weather_cache."

    echo -e "\n${GREEN}Uninstall completed successfully.${NC}"
    exit 0
fi

# ============================================================
# STEP 1 - Verify prerequisites & compute dynamic resource limits
# ============================================================
echo -e "\n${CYAN}============================================================${NC}"
echo -e "${CYAN}  Scalable Weather App - Local Kubernetes Deployment${NC}"
echo -e "${CYAN}============================================================${NC}\n"

log_step 1 "Verifying prerequisites and computing resource allocations..."

for cmd in python3 docker kubectl; do
    if ! has_cmd "$cmd"; then
        log_fail "Required tool '$cmd' is not installed. Please install it via your OS package manager or official installer and re-run."
    fi
done
log_ok "Prerequisites verified: python3, docker, kubectl"

# Detect Minikube context so images build inside its Docker daemon
is_minikube=false
if ! kubectl cluster-info >/dev/null 2>&1; then
    log_fail "No active Kubernetes cluster reachable by kubectl. Start Docker Desktop K8s, Minikube, or Kind and re-run."
fi
if kubectl config current-context 2>/dev/null | grep -q "minikube"; then
    is_minikube=true
    log_info "Configuring shell to use Minikube's Docker daemon..."
    eval "$(minikube docker-env)"
    log_ok "Docker daemon pointed to Minikube."
fi

TOTAL_CORES=$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)
if [ "$TOTAL_CORES" -lt 2 ]; then TOTAL_CORES=2; fi
log_info "Detected $TOTAL_CORES logical CPU cores"

ML_CPU_LIMIT=$(( TOTAL_CORES * 250 ))
if [ "$ML_CPU_LIMIT" -lt 2000 ]; then ML_CPU_LIMIT=2000; fi
ML_BG_CPU_LIMIT=$(( TOTAL_CORES * 120 ))
if [ "$ML_BG_CPU_LIMIT" -lt 1000 ]; then ML_BG_CPU_LIMIT=1000; fi
AI_CPU_LIMIT=$(( TOTAL_CORES * 150 ))
if [ "$AI_CPU_LIMIT" -lt 1500 ]; then AI_CPU_LIMIT=1500; fi
AI_BG_CPU_LIMIT=$(( TOTAL_CORES * 80 ))
if [ "$AI_BG_CPU_LIMIT" -lt 1000 ]; then AI_BG_CPU_LIMIT=1000; fi

AI_TORCH_THREADS=$(( TOTAL_CORES / 8 ))
if [ "$AI_TORCH_THREADS" -lt 2 ]; then AI_TORCH_THREADS=2; fi
if [ "$AI_TORCH_THREADS" -gt 3 ]; then AI_TORCH_THREADS=3; fi
AI_BG_TORCH_THREADS=1
AI_MEM_LIMIT="1536Mi"
AI_BG_MEM_LIMIT="1536Mi"

ML_TORCH_THREADS=$(( TOTAL_CORES / 4 ))
if [ "$ML_TORCH_THREADS" -lt 2 ]; then ML_TORCH_THREADS=2; fi
if [ "$ML_TORCH_THREADS" -gt 4 ]; then ML_TORCH_THREADS=4; fi
ML_BG_TORCH_THREADS=1

BACKEND_CPU_LIMIT=$(( TOTAL_CORES * 60 ))
if [ "$BACKEND_CPU_LIMIT" -lt 500 ]; then BACKEND_CPU_LIMIT=500; fi
POSTGRES_CPU_LIMIT=$(( TOTAL_CORES * 60 ))
if [ "$POSTGRES_CPU_LIMIT" -lt 500 ]; then POSTGRES_CPU_LIMIT=500; fi

MVN_THREADS=$(( TOTAL_CORES / 4 ))
if [ "$MVN_THREADS" -lt 1 ]; then MVN_THREADS=1; fi

log_info "Resource allocation:"
log_info "  ML Service:     ${ML_CPU_LIMIT}m CPU, 4Gi RAM, ${ML_TORCH_THREADS} torch threads"
log_info "  ML Background:  ${ML_BG_CPU_LIMIT}m CPU, 3Gi RAM, ${ML_BG_TORCH_THREADS} torch thread"
log_info "  AI Service:     ${AI_CPU_LIMIT}m CPU, ${AI_MEM_LIMIT} RAM, ${AI_TORCH_THREADS} torch threads"
log_info "  AI Background:  ${AI_BG_CPU_LIMIT}m CPU, ${AI_BG_MEM_LIMIT} RAM, ${AI_BG_TORCH_THREADS} torch thread"
log_info "  Backend:        ${BACKEND_CPU_LIMIT}m CPU, 512Mi RAM, ${MVN_THREADS} maven threads"
log_info "  Postgres:       ${POSTGRES_CPU_LIMIT}m CPU, 1Gi RAM"

# Resolve secrets from env -> .env -> interactive prompt (never modifies tracked files)
if [ -z "${OPENWEATHER_API_KEY:-}" ]; then
    OPENWEATHER_API_KEY="$(load_dotenv_key OPENWEATHER_API_KEY || true)"
fi
if [ -z "${OPENWEATHER_API_KEY:-}" ] && [ -t 0 ]; then
    read -s -r -p "Enter your OpenWeather API Key (or press Enter for Open-Meteo fallback): " OPENWEATHER_API_KEY
    echo
fi
OPENWEATHER_API_KEY="${OPENWEATHER_API_KEY:-}"

DB_USER="${POSTGRES_USER:-$(load_dotenv_key POSTGRES_USER || true)}"
DB_USER="${DB_USER:-postgres}"

DB_PASS="${POSTGRES_PASSWORD:-$(load_dotenv_key POSTGRES_PASSWORD || true)}"
if [ "$DB_PASS" = "change_me_local_dev_only" ]; then
    DB_PASS=""
fi

mkdir -p \
    "$ROOT/models/ml-service/finetuned" \
    "$ROOT/models/ml-pretrained" \
    "$ROOT/models/ai-service/finetuned" \
    "$ML_DIR/weather_cache" \
    "$ML_DIR/pretrained"

# ============================================================
# STEP 2 - Setup Python virtual environment for local training
# ============================================================
log_step 2 "Setting up Python virtual environment & training packages..."
cd "$ML_DIR"

if [ ! -d "venv" ]; then
    python3 -m venv venv
    log_ok "Created virtual environment 'ml-service/venv'"
fi

# shellcheck disable=SC1091
source "$ML_DIR/venv/bin/activate"
PYTHON="$ML_DIR/venv/bin/python3"

pip install -q --upgrade pip
pip install -q -r requirements.txt
log_ok "Training dependencies installed."

gpu_info=$("$PYTHON" -c "import torch; print(torch.cuda.is_available())" 2>/dev/null || echo "False")
if [ "$gpu_info" = "True" ]; then
    log_ok "CUDA GPU detected in PyTorch."
else
    log_info "CUDA not detected; local training will run on CPU."
fi

# ============================================================
# STEP 3 - Optional Rebuild Cleanup (project-scoped only)
# ============================================================
log_step 3 "Checking rebuild mode..."

if [ "$isRebuild" = true ]; then
    log_warn "Rebuild mode enabled — cleaning project state before rebuilding..."
    clean_dir_preserving_gitkeep "$ML_DIR/pretrained"
    log_ok "Cleaned ml-service/pretrained."

    if kubectl get namespace "$NS" >/dev/null 2>&1; then
        log_warn "Deleting Kubernetes namespace '$NS'..."
        kubectl delete namespace "$NS" --ignore-not-found
        log_ok "Kubernetes namespace '$NS' deleted."
    fi

    rm -rf "$ROOT/models"
    mkdir -p "$ROOT/models/ml-service/finetuned" "$ROOT/models/ml-pretrained" "$ROOT/models/ai-service/finetuned"
    log_ok "Local models directory cleaned."

    (cd "$ROOT" && docker compose down -v --remove-orphans >/dev/null 2>&1) || true
    remove_project_docker_artifacts
else
    log_info "Incremental deploy mode (pass 'rebuild' to perform a clean rebuild)."
fi

# ============================================================
# STEP 4 - Pre-train global model (train_local.py)
# ============================================================
log_step 4 "Pre-training global LSTM model..."
cd "$ML_DIR"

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
    log_warn "All pretrained artefacts already exist — skipping training."
    log_info "  Run './deploy.sh rebuild' or delete ml-service/pretrained/ to retrain."
    for f in "${pretrained[@]}"; do log_ok "$(basename "$f") exists"; done
else
    log_info "Running train_local.py..."
    "$PYTHON" train_local.py
    for f in "${pretrained[@]}"; do
        if [ ! -f "$f" ]; then
            log_fail "train_local.py finished but missing required artefact: $f"
        fi
        log_ok "$(basename "$f") created"
    done
    log_ok "Pre-training complete."
fi

# ============================================================
# STEP 5 - Build Docker images in parallel (BuildKit multi-stage)
# ============================================================
log_step 5 "Building Docker images in parallel..."
cd "$ROOT"
export DOCKER_BUILDKIT=1

# Stage training_cities.json for ai-service background crawler
cp "$ML_DIR/pretrained/training_cities.json" "$ROOT/ai-service/training_cities.json"

# Build shared CPU torch-base image required by ml-service/Dockerfile
docker build -f "$ROOT/docker/torch-base/Dockerfile" \
    --build-arg USE_CUDA=false \
    --build-arg TORCH_VARIANT=cpu \
    -t scalable-weather-app/torch-base:cpu "$ROOT"

ml_log="$ROOT/ml_build.log"
ai_log="$ROOT/ai_build.log"
backend_log="$ROOT/backend_build.log"
frontend_log="$ROOT/frontend_build.log"

docker build -t scalable-weather-app/ml-service:latest ./ml-service > "$ml_log" 2>&1 &
p1=$!
docker build -t scalable-weather-app/ai-service:latest ./ai-service > "$ai_log" 2>&1 &
p2=$!
docker build --build-arg MVN_THREADS="${MVN_THREADS}" -t scalable-weather-app/backend:latest ./backend > "$backend_log" 2>&1 &
p3=$!
docker build -t scalable-weather-app/frontend:latest ./frontend > "$frontend_log" 2>&1 &
p4=$!

set +e
wait "$p1"; status1=$?
wait "$p2"; status2=$?
wait "$p3"; status3=$?
wait "$p4"; status4=$?
set -e

failed=false
if [ "$status1" -ne 0 ]; then log_warn "ml-service build failed:"; cat "$ml_log"; failed=true; else log_ok "Built scalable-weather-app/ml-service:latest"; fi
if [ "$status2" -ne 0 ]; then log_warn "ai-service build failed:"; cat "$ai_log"; failed=true; else log_ok "Built scalable-weather-app/ai-service:latest"; fi
if [ "$status3" -ne 0 ]; then log_warn "backend build failed:"; cat "$backend_log"; failed=true; else log_ok "Built scalable-weather-app/backend:latest"; fi
if [ "$status4" -ne 0 ]; then log_warn "frontend build failed:"; cat "$frontend_log"; failed=true; else log_ok "Built scalable-weather-app/frontend:latest"; fi

rm -f "$ml_log" "$ai_log" "$backend_log" "$frontend_log"
if [ "$failed" = true ]; then
    log_fail "One or more Docker builds failed"
fi

log_info "Ensuring postgres:15-alpine image is available..."
docker pull postgres:15-alpine >/dev/null
log_ok "postgres:15-alpine ready"

# ============================================================
# STEP 6 - Kubernetes Namespace & Secret
# ============================================================
log_step 6 "Creating Kubernetes namespace and applying Secret..."

if kubectl get namespace "$NS" >/dev/null 2>&1; then
    log_warn "Namespace '$NS' already exists"
else
    kubectl create namespace "$NS"
    log_ok "Namespace '$NS' created"
fi

# Reuse existing cluster Secret password on re-deploy unless explicitly provided
if [ -z "$DB_PASS" ]; then
    existing_b64=""
    if ! existing_b64="$(kubectl get secret "$SECRET_NAME" -n "$NS" --ignore-not-found -o jsonpath='{.data.POSTGRES_PASSWORD}')"; then
        log_fail "Failed to query existing Kubernetes Secret '$SECRET_NAME' (refusing to overwrite credentials)."
    fi
    if [ -n "$existing_b64" ]; then
        DB_PASS="$(printf '%s' "$existing_b64" | base64 --decode 2>/dev/null || printf '%s' "$existing_b64" | base64 -D)"
        log_info "Reusing existing POSTGRES_PASSWORD from cluster Secret '$SECRET_NAME'"
    else
        existing_pvc=""
        if ! existing_pvc="$(kubectl get pvc scalable-postgres-pvc -n "$NS" --ignore-not-found -o name)"; then
            log_fail "Failed to query existing PVC 'scalable-postgres-pvc'."
        fi
        if [ -n "$existing_pvc" ]; then
            log_warn "PVC 'scalable-postgres-pvc' already exists, but Secret '$SECRET_NAME' is missing — generating a new password may break Postgres auth. Delete the PVC or set POSTGRES_PASSWORD in .env if auth fails."
        fi
        DB_PASS="$("$PYTHON" -c "import secrets; print(secrets.token_urlsafe(18))")"
        log_info "Generated random POSTGRES_PASSWORD for cluster Secret '$SECRET_NAME'"
    fi
fi

# Apply Kubernetes Secret via stdin (never passed on CLI argv or written to disk)
SECRET_NAME="$SECRET_NAME" \
NS="$NS" \
OPENWEATHER_API_KEY="$OPENWEATHER_API_KEY" \
DB_USER="$DB_USER" \
DB_PASS="$DB_PASS" \
"$PYTHON" -c '
import json, os, sys
manifest = {
    "apiVersion": "v1",
    "kind": "Secret",
    "metadata": {"name": os.environ["SECRET_NAME"], "namespace": os.environ["NS"]},
    "type": "Opaque",
    "stringData": {
        "OPENWEATHER_API_KEY": os.environ.get("OPENWEATHER_API_KEY", ""),
        "POSTGRES_USER": os.environ["DB_USER"],
        "POSTGRES_PASSWORD": os.environ["DB_PASS"],
    },
}
json.dump(manifest, sys.stdout)
' | kubectl apply -f - >/dev/null
unset OPENWEATHER_API_KEY DB_PASS
log_ok "Kubernetes Secret '$SECRET_NAME' applied (no tracked files modified)"

CORS_ALLOWED_ORIGINS_VAL="${CORS_ALLOWED_ORIGINS:-$(load_dotenv_key CORS_ALLOWED_ORIGINS || true)}"
_cors_explicit=true
if [ -z "$CORS_ALLOWED_ORIGINS_VAL" ]; then
    _cors_explicit=false
    CORS_ALLOWED_ORIGINS_VAL="http://localhost:*,http://127.0.0.1:*"
fi
if [ "$is_minikube" = true ] && [ "$_cors_explicit" = false ]; then
    _mk_ip="$(minikube ip 2>/dev/null || true)"
    _mk_ip="${_mk_ip%$'\r'}"
    if [ -n "$_mk_ip" ]; then
        CORS_ALLOWED_ORIGINS_VAL="${CORS_ALLOWED_ORIGINS_VAL},http://${_mk_ip}:*"
    fi
fi

apply_templated_yaml() {
    local yaml_path="$1"
    YAML_PATH="$yaml_path" \
    ML_CPU_LIMIT="${ML_CPU_LIMIT}m" \
    ML_BG_CPU_LIMIT="${ML_BG_CPU_LIMIT}m" \
    ML_TORCH_THREADS="${ML_TORCH_THREADS}" \
    ML_BG_TORCH_THREADS="${ML_BG_TORCH_THREADS}" \
    AI_CPU_LIMIT="${AI_CPU_LIMIT}m" \
    AI_BG_CPU_LIMIT="${AI_BG_CPU_LIMIT}m" \
    AI_MEM_LIMIT="${AI_MEM_LIMIT}" \
    AI_BG_MEM_LIMIT="${AI_BG_MEM_LIMIT}" \
    AI_TORCH_THREADS="${AI_TORCH_THREADS}" \
    AI_BG_TORCH_THREADS="${AI_BG_TORCH_THREADS}" \
    BACKEND_CPU_LIMIT="${BACKEND_CPU_LIMIT}m" \
    POSTGRES_CPU_LIMIT="${POSTGRES_CPU_LIMIT}m" \
    CORS_ALLOWED_ORIGINS_VAL="${CORS_ALLOWED_ORIGINS_VAL}" \
    WORKSPACE_ROOT="${ROOT}" \
    "$PYTHON" -c '
import os, sys
with open(os.environ["YAML_PATH"], "r", encoding="utf-8") as fh:
    text = fh.read()
for token, key in [
    ("__ML_CPU_LIMIT__", "ML_CPU_LIMIT"),
    ("__ML_BG_CPU_LIMIT__", "ML_BG_CPU_LIMIT"),
    ("__ML_TORCH_THREADS__", "ML_TORCH_THREADS"),
    ("__ML_BG_TORCH_THREADS__", "ML_BG_TORCH_THREADS"),
    ("__AI_CPU_LIMIT__", "AI_CPU_LIMIT"),
    ("__AI_BG_CPU_LIMIT__", "AI_BG_CPU_LIMIT"),
    ("__AI_MEM_LIMIT__", "AI_MEM_LIMIT"),
    ("__AI_BG_MEM_LIMIT__", "AI_BG_MEM_LIMIT"),
    ("__AI_TORCH_THREADS__", "AI_TORCH_THREADS"),
    ("__AI_BG_TORCH_THREADS__", "AI_BG_TORCH_THREADS"),
    ("__BACKEND_CPU_LIMIT__", "BACKEND_CPU_LIMIT"),
    ("__POSTGRES_CPU_LIMIT__", "POSTGRES_CPU_LIMIT"),
    ("__CORS_ALLOWED_ORIGINS__", "CORS_ALLOWED_ORIGINS_VAL"),
    ("__WORKSPACE_ROOT__", "WORKSPACE_ROOT"),
]:
    text = text.replace(token, os.environ[key])
sys.stdout.write(text)
' | kubectl apply -f -
}

# ============================================================
# STEP 7 - Deploy services to Kubernetes and wait Ready
# ============================================================
log_step 7 "Deploying services to Kubernetes..."
cd "$ROOT"

# Postgres (PVC-backed)
apply_templated_yaml k8s/postgres.yaml
log_info "Waiting for Postgres deployment to be Ready..."
kubectl rollout status deployment/scalable-postgres -n "$NS" --timeout=120s
log_ok "Postgres is Ready"

# ML Services (delete stale .ready marker, wait for active seed before restarting background)
kubectl delete hpa scalable-ml-service-background-hpa -n "$NS" --ignore-not-found >/dev/null 2>&1 || true
if [ "$is_minikube" = true ]; then
    minikube ssh -- rm -f "$ROOT/models/ml-pretrained/.ready" >/dev/null 2>&1 || true
else
    rm -f "$ROOT/models/ml-pretrained/.ready" 2>/dev/null || log_warn "Could not remove $ROOT/models/ml-pretrained/.ready (check ownership)."
fi
apply_templated_yaml k8s/ml-service.yaml
kubectl rollout restart deployment/scalable-ml-service -n "$NS" >/dev/null
log_info "Waiting for active ML Service to finish seeding and become Ready..."
kubectl rollout status deployment/scalable-ml-service -n "$NS" --timeout=180s
kubectl rollout restart deployment/scalable-ml-service-background -n "$NS" >/dev/null
log_info "Waiting for background ML Service to be Ready..."
kubectl rollout status deployment/scalable-ml-service-background -n "$NS" --timeout=180s
log_ok "ML Services are Ready"

# Consolidated AI Services (2 pods instead of 8; remove any legacy split deployments and HPAs)
for legacy in temperature humidity precipitation wind-radiation; do
    kubectl delete hpa "scalable-ai-service-background-${legacy}-hpa" -n "$NS" --ignore-not-found >/dev/null 2>&1 || true
    kubectl delete deployment "scalable-ai-service-${legacy}" -n "$NS" --ignore-not-found >/dev/null 2>&1 || true
    kubectl delete service "scalable-ai-service-${legacy}" -n "$NS" --ignore-not-found >/dev/null 2>&1 || true
    kubectl delete deployment "scalable-ai-service-background-${legacy}" -n "$NS" --ignore-not-found >/dev/null 2>&1 || true
    kubectl delete service "scalable-ai-service-background-${legacy}" -n "$NS" --ignore-not-found >/dev/null 2>&1 || true
done

apply_templated_yaml k8s/ai-service.yaml
kubectl rollout restart deployment/scalable-ai-service -n "$NS" >/dev/null
kubectl rollout restart deployment/scalable-ai-service-background -n "$NS" >/dev/null
log_info "Waiting for AI Services to be Ready..."
kubectl rollout status deployment/scalable-ai-service -n "$NS" --timeout=240s
kubectl rollout status deployment/scalable-ai-service-background -n "$NS" --timeout=240s
log_ok "AI Services are Ready"

# Backend (standard Kubernetes DNS + Secret refs)
apply_templated_yaml k8s/backend.yaml
kubectl rollout restart deployment/scalable-backend -n "$NS" >/dev/null
log_info "Waiting for Backend deployment to be Ready..."
kubectl rollout status deployment/scalable-backend -n "$NS" --timeout=120s
log_ok "Backend is Ready"

# Frontend
apply_templated_yaml k8s/frontend.yaml
kubectl rollout restart deployment/scalable-frontend -n "$NS" >/dev/null
log_info "Waiting for Frontend deployment to be Ready..."
kubectl rollout status deployment/scalable-frontend -n "$NS" --timeout=90s
log_ok "Frontend is Ready"

# ============================================================
# STEP 8 - Summary
# ============================================================
log_step 8 "Deployment summary"

if [ "$is_minikube" = true ]; then
    cluster_ip="$(minikube ip)"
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
echo -e "\n--- PVCs ---"
kubectl get pvc -n "$NS"
echo -e "\n============================================================"
echo -e "  Frontend UI : http://${cluster_ip}:30000"
echo -e "  Backend API : http://${cluster_ip}:30080"
echo -e "  ML Service  : kubectl port-forward -n $NS svc/scalable-ml-service 8000:8000"
echo -e "  AI Service  : kubectl port-forward -n $NS svc/scalable-ai-service 8010:8010"
echo -e "============================================================\n"
