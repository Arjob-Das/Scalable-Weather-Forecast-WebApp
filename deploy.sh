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
    log_warn "Remove all docker images and containers (if exists)"
    docker system prune -af && docker image prune -af
    log_ok "All docker images and containers cleaned."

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
    docker ps -a --format "{{.ID}} {{.Names}}" \
        | grep "scalable-" \
        | awk '{print $1}' \
        | xargs -r docker rm -f

    docker images --format "{{.Repository}}:{{.Tag}}" \
        | grep "scalable-" \
        | xargs -r docker rmi -f
    log_ok "All related docker images and containers cleaned."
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

echo -e "Waiting for 20 seconds before opening frontend..."
sleep 20
# Open services in browser if on a system with open/xdg-open
if has_cmd xdg-open; then
    xdg-open "http://${cluster_ip}:30000" &
elif has_cmd open; then
    open "http://${cluster_ip}:30000" &
fi

# The trap registered in STEP 0 will handle scrubbing automatically on exit.
