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
        AI_MEM_LIMIT        = "1024Mi"
        AI_BG_MEM_LIMIT     = "756Mi"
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
        docker ps -a --format "{{.ID}} {{.Names}}" |
            Select-String "scalable-" |
            ForEach-Object { docker rm -f ($_.Line.Split()[0]) }

        docker images --format "{{.Repository}}:{{.Tag}}" |
            Select-String "scalable-" |
            ForEach-Object { docker rmi -f $_.Line }
        Log-OK "All related docker images and containers cleaned."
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
    Write-Host "`nWaiting for 20 seconds before opening frontend...`n" -ForegroundColor Yellow
    Start-Sleep -Seconds 20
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
