# ============================================================
#  Scalable Weather App - Local Kubernetes Deploy Script
#  Target: Docker Desktop Kubernetes (Windows)
#
#  Usage:
#    .\deploy.ps1                # deploy (reads .env / env vars or prompts)
#    .\deploy.ps1 rebuild        # deep-clean project state, retrain & redeploy
#    .\deploy.ps1 uninstall      # remove K8s namespace, project images & caches
#
#  Secrets:
#    Set OPENWEATHER_API_KEY (optional; Open-Meteo fallback used if blank)
#    and POSTGRES_PASSWORD via environment variables or a local `.env` file
#    (see `.env.example`). Secrets are applied directly as a Kubernetes Secret
#    over stdin — tracked Git files are never modified.
#
#  Steps:
#    1. Verify prerequisites & install local Python training dependencies
#    2. Pre-train global LSTM model locally (train_local.py — skipped if present)
#    3. Build Docker images in parallel with BuildKit layer caching
#    4. Create K8s namespace & apply Kubernetes Secret (weather-app-secrets)
#    5. Deploy Postgres (PVC-backed) + wait Ready
#    6. Deploy ML Services (active + read-only background) + wait Ready
#    7. Deploy AI Services (consolidated active + background) + wait Ready
#    8. Deploy Backend (standard K8s DNS + Secret refs) + wait Ready
#    9. Deploy Frontend + wait Ready
# ============================================================
param(
    [string]$Mode = ""
)

$isRebuild = $false
$isUninstall = $false

$allArgs = @()
if (-not [string]::IsNullOrWhiteSpace($Mode)) { $allArgs += $Mode }
if ($args) { $allArgs += $args }

foreach ($arg in $allArgs) {
    $norm = $arg.Trim().ToLowerInvariant()
    if ($norm -eq "uninstall") {
        $isUninstall = $true
    }
    elseif ($norm -eq "rebuild" -or $norm -eq "-r") {
        $isRebuild = $true
    }
    elseif (-not [string]::IsNullOrWhiteSpace($norm)) {
        Write-Host "[!!] Ignoring unrecognized argument '$arg'. Pass secrets via OPENWEATHER_API_KEY env var or .env (never CLI args)." -ForegroundColor Yellow
    }
}

$ErrorActionPreference = "Stop"
$NS = "scalable-weather-app"
$SECRET_NAME = "weather-app-secrets"
$ROOT = $PSScriptRoot
$ML_DIR = Join-Path $ROOT "ml-service"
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

function Load-DotEnv {
    param([string]$Path)
    $map = @{}
    if (Test-Path $Path) {
        foreach ($line in (Get-Content $Path -Encoding UTF8 -ErrorAction SilentlyContinue)) {
            $trimmed = $line.Trim()
            if (-not $trimmed -or $trimmed.StartsWith("#") -or -not $trimmed.Contains("=")) { continue }
            $parts = $trimmed.Split("=", 2)
            $k = $parts[0].Trim()
            $v = $parts[1].Trim().Trim('"').Trim("'")
            if ($k) { $map[$k] = $v }
        }
    }
    return $map
}

function Remove-ProjectDockerArtifacts {
    Log-Warn "Removing project Docker containers and images..."
    $projectImages = @(
        "scalable-weather-app/ml-service:latest",
        "scalable-weather-app/ai-service:latest",
        "scalable-weather-app/backend:latest",
        "scalable-weather-app/frontend:latest",
        "scalable-weather-app/postgres:15-alpine",
        "scalable-ml-service:latest",
        "scalable-ai-service:latest",
        "scalable-backend:latest",
        "scalable-frontend:latest"
    )

    $matchingContainers = @(docker ps -a --format "{{.ID}} {{.Names}}" 2>$null | Where-Object { $_ -match "weather_|scalable-" })
    foreach ($entry in $matchingContainers) {
        $cid = ($entry -split "\s+")[0]
        if ($cid) {
            docker rm -f $cid 2>$null | Out-Null
        }
    }

    foreach ($img in $projectImages) {
        $exists = docker images -q $img 2>$null
        if ($exists) {
            docker rmi -f $img 2>$null | Out-Null
            Log-OK "Removed Docker image $img"
        }
    }
}

function Clean-DirectoryPreservingGitkeep {
    param([string]$DirPath)
    if (Test-Path $DirPath) {
        Get-ChildItem -Path $DirPath -Force -ErrorAction SilentlyContinue |
            Where-Object { $_.Name -ne ".gitkeep" } |
            Remove-Item -Force -Recurse -ErrorAction SilentlyContinue
    }
}

function Get-DynamicResources {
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

    # Benchmark-derived optimal thread counts for Qwen2.5-0.5B bfloat16:
    #   2 threads = best latency (228s) + quality (100% JSON valid)
    $alloc = @{
        ML_CPU_LIMIT        = [Math]::Max(2000, [Math]::Floor($totalCores * 0.25) * 1000)
        ML_BG_CPU_LIMIT     = [Math]::Max(1000, [Math]::Floor($totalCores * 0.12) * 1000)
        ML_TORCH_THREADS    = [Math]::Max(2, [Math]::Min(4, [Math]::Floor($totalCores / 4)))
        ML_BG_TORCH_THREADS = 1
        AI_CPU_LIMIT        = [Math]::Max(1500, [Math]::Floor($totalCores * 0.15) * 1000)
        AI_BG_CPU_LIMIT     = [Math]::Max(1000, [Math]::Floor($totalCores * 0.08) * 1000)
        AI_TORCH_THREADS    = [Math]::Max(2, [Math]::Min(3, [Math]::Floor($totalCores / 8)))
        AI_BG_TORCH_THREADS = 1
        AI_MEM_LIMIT        = "1536Mi"
        AI_BG_MEM_LIMIT     = "1536Mi"
        BACKEND_CPU_LIMIT   = [Math]::Max(500, [Math]::Floor($totalCores * 0.06) * 1000)
        POSTGRES_CPU_LIMIT  = [Math]::Max(500, [Math]::Floor($totalCores * 0.06) * 1000)
        MVN_THREADS         = [Math]::Max(1, [Math]::Floor($totalCores / 4))
    }

    Log-Info "Resource allocation:"
    Log-Info "  ML Service:     $($alloc.ML_CPU_LIMIT)m CPU, 4Gi RAM, $($alloc.ML_TORCH_THREADS) torch threads"
    Log-Info "  ML Background:  $($alloc.ML_BG_CPU_LIMIT)m CPU, 3Gi RAM, $($alloc.ML_BG_TORCH_THREADS) torch thread"
    Log-Info "  AI Service:     $($alloc.AI_CPU_LIMIT)m CPU, $($alloc.AI_MEM_LIMIT) RAM, $($alloc.AI_TORCH_THREADS) torch threads"
    Log-Info "  AI Background:  $($alloc.AI_BG_CPU_LIMIT)m CPU, $($alloc.AI_BG_MEM_LIMIT) RAM, $($alloc.AI_BG_TORCH_THREADS) torch thread"
    Log-Info "  Backend:        $($alloc.BACKEND_CPU_LIMIT)m CPU, 512Mi RAM, $($alloc.MVN_THREADS) maven threads"
    Log-Info "  Postgres:       $($alloc.POSTGRES_CPU_LIMIT)m CPU, 1Gi RAM"

    return $alloc
}

function Apply-TemplatedYaml {
    param([string]$YamlPath, [hashtable]$Alloc)
    $content = Get-Content $YamlPath -Raw -Encoding UTF8
    $content = $content.Replace('__ML_CPU_LIMIT__',        "$($Alloc.ML_CPU_LIMIT)m")
    $content = $content.Replace('__ML_BG_CPU_LIMIT__',     "$($Alloc.ML_BG_CPU_LIMIT)m")
    $content = $content.Replace('__ML_TORCH_THREADS__',    "$($Alloc.ML_TORCH_THREADS)")
    $content = $content.Replace('__ML_BG_TORCH_THREADS__', "$($Alloc.ML_BG_TORCH_THREADS)")
    $content = $content.Replace('__AI_CPU_LIMIT__',        "$($Alloc.AI_CPU_LIMIT)m")
    $content = $content.Replace('__AI_BG_CPU_LIMIT__',     "$($Alloc.AI_BG_CPU_LIMIT)m")
    $content = $content.Replace('__AI_MEM_LIMIT__',        $Alloc.AI_MEM_LIMIT)
    $content = $content.Replace('__AI_BG_MEM_LIMIT__',     $Alloc.AI_BG_MEM_LIMIT)
    $content = $content.Replace('__AI_TORCH_THREADS__',    "$($Alloc.AI_TORCH_THREADS)")
    $content = $content.Replace('__AI_BG_TORCH_THREADS__', "$($Alloc.AI_BG_TORCH_THREADS)")
    $content = $content.Replace('__BACKEND_CPU_LIMIT__',   "$($Alloc.BACKEND_CPU_LIMIT)m")
    $content = $content.Replace('__POSTGRES_CPU_LIMIT__',  "$($Alloc.POSTGRES_CPU_LIMIT)m")
    $content = $content.Replace('__CORS_ALLOWED_ORIGINS__', $corsOrigins)

    $rootLinux = $ROOT.Replace('\', '/')
    if ($rootLinux -match "^([A-Za-z]):/(.*)") {
        $drive = $Matches[1].ToLower()
        $rest = $Matches[2]
        $rootLinux = "/mnt/host/$drive/$rest"
    }
    $content = $content.Replace('__WORKSPACE_ROOT__', $rootLinux)

    $tempFile = Join-Path ([System.IO.Path]::GetTempPath()) ("weather-apply-" + [Guid]::NewGuid().ToString("N") + ".yaml")
    try {
        [System.IO.File]::WriteAllText($tempFile, $content, [System.Text.UTF8Encoding]::new($false))
        kubectl apply -f $tempFile
        if ($LASTEXITCODE -ne 0) {
            Log-Fail "kubectl apply failed for $YamlPath"
        }
    }
    finally {
        Remove-Item -Path $tempFile -Force -ErrorAction SilentlyContinue
    }
}

function Apply-K8sSecret {
    param(
        [string]$Namespace,
        [string]$OpenWeatherKey,
        [string]$DbUser,
        [string]$DbPassword
    )
    $secretObj = @{
        apiVersion = "v1"
        kind       = "Secret"
        metadata   = @{
            name      = $SECRET_NAME
            namespace = $Namespace
        }
        type       = "Opaque"
        stringData = @{
            OPENWEATHER_API_KEY = $OpenWeatherKey
            POSTGRES_USER       = $DbUser
            POSTGRES_PASSWORD   = $DbPassword
        }
    }
    # Pipe UTF-8 (no BOM) secret JSON directly via stdin (never passed on argv or written to disk)
    $kubectlCmd = Get-Command kubectl -CommandType Application -ErrorAction SilentlyContinue
    if (-not $kubectlCmd) { Log-Fail "kubectl executable not found in PATH." }
    $secretJson = $secretObj | ConvertTo-Json -Depth 4
    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = $kubectlCmd.Source
    $psi.Arguments = "apply -f -"
    $psi.UseShellExecute = $false
    $psi.RedirectStandardInput = $true
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    $proc = [System.Diagnostics.Process]::Start($psi)
    try {
        $outTask = $proc.StandardOutput.ReadToEndAsync()
        $errTask = $proc.StandardError.ReadToEndAsync()
        $utf8NoBom = [System.Text.UTF8Encoding]::new($false)
        $writer = New-Object System.IO.StreamWriter($proc.StandardInput.BaseStream, $utf8NoBom)
        try {
            $writer.Write($secretJson)
            $writer.Flush()
        }
        catch [System.IO.IOException] {
            # kubectl may exit early on invalid input; inspect ExitCode and stderr below
        }
        finally {
            try { $writer.Close() } catch {}
        }
        $proc.WaitForExit()
        $null = $outTask.GetAwaiter().GetResult()
        $secretErr = $errTask.GetAwaiter().GetResult()
        if ($proc.ExitCode -ne 0) {
            Log-Fail "Failed to apply Kubernetes Secret '$SECRET_NAME': $secretErr"
        }
    }
    finally {
        $secretJson = $null
        if ($proc) { $proc.Dispose() }
    }
}

# ============================================================
# UNINSTALL MODE
# ============================================================
if ($isUninstall) {
    Write-Host "`n============================================================" -ForegroundColor Cyan
    Write-Host "  Scalable Weather App - Uninstalling" -ForegroundColor Cyan
    Write-Host "============================================================`n" -ForegroundColor Cyan

    Log-Warn "Deleting Kubernetes namespace '$NS'..."
    kubectl delete namespace $NS --ignore-not-found
    Log-OK "Kubernetes namespace '$NS' deleted."

    Log-Warn "Stopping local Docker Compose stack..."
    docker compose down -v --remove-orphans 2>$null | Out-Null
    Log-OK "Docker Compose stack stopped."

    Remove-ProjectDockerArtifacts

    $pathsToDelete = @(
        "$ROOT\frontend\node_modules",
        "$ROOT\backend\target",
        "$ROOT\target",
        "$ROOT\docker_pip_cache",
        "$ROOT\ml-service\pip_cache",
        "$ROOT\ai-service\pip_cache",
        "$ROOT\ai-service\training_cities.json",
        "$ROOT\models"
    )
    foreach ($path in $pathsToDelete) {
        if (Test-Path $path) {
            Log-Warn "Removing workspace artifacts at: $path..."
            Remove-Item -Path $path -Force -Recurse -ErrorAction SilentlyContinue
            Log-OK "$path removed."
        }
    }
    Clean-DirectoryPreservingGitkeep "$ML_DIR\pretrained"
    Clean-DirectoryPreservingGitkeep "$ML_DIR\weather_cache"
    Log-OK "Cleaned ml-service/pretrained and ml-service/weather_cache."

    Write-Host "`nUninstall completed successfully." -ForegroundColor Green
    exit 0
}

# ============================================================
# DEPLOYMENT START
# ============================================================
Write-Host "`n============================================================" -ForegroundColor Cyan
Write-Host "  Scalable Weather App - Local Kubernetes Deployment" -ForegroundColor Cyan
Write-Host "============================================================`n" -ForegroundColor Cyan

# Verify required CLI tools
foreach ($tool in @("python", "docker", "kubectl")) {
    if (-not (Get-Command $tool -ErrorAction SilentlyContinue)) {
        Log-Fail "Required tool '$tool' was not found in PATH. Please install it and re-run."
    }
}

# Resolve secrets from environment -> .env -> interactive prompt (never mutates tracked files)
$dotenv = Load-DotEnv (Join-Path $ROOT ".env")

$apiKey = $env:OPENWEATHER_API_KEY
if ([string]::IsNullOrWhiteSpace($apiKey) -and $dotenv.ContainsKey("OPENWEATHER_API_KEY")) {
    $apiKey = $dotenv["OPENWEATHER_API_KEY"]
}
if ([string]::IsNullOrWhiteSpace($apiKey)) {
    $apiKeySecure = Read-Host "Enter your OpenWeather API Key (or press Enter to use Open-Meteo fallback)" -AsSecureString
    $apiKey = [System.Net.NetworkCredential]::new("", $apiKeySecure).Password
    $apiKeySecure = $null
}
if ($null -eq $apiKey) { $apiKey = "" }

$dbUser = if (-not [string]::IsNullOrWhiteSpace($env:POSTGRES_USER)) { $env:POSTGRES_USER }
          elseif ($dotenv.ContainsKey("POSTGRES_USER") -and $dotenv["POSTGRES_USER"]) { $dotenv["POSTGRES_USER"] }
          else { "postgres" }

$dbPass = if (-not [string]::IsNullOrWhiteSpace($env:POSTGRES_PASSWORD)) { $env:POSTGRES_PASSWORD }
          elseif ($dotenv.ContainsKey("POSTGRES_PASSWORD") -and $dotenv["POSTGRES_PASSWORD"]) { $dotenv["POSTGRES_PASSWORD"] }
          else { "" }
if ($dbPass -eq "change_me_local_dev_only") { $dbPass = "" }

$corsOrigins = if (-not [string]::IsNullOrWhiteSpace($env:CORS_ALLOWED_ORIGINS)) { $env:CORS_ALLOWED_ORIGINS }
               elseif ($dotenv.ContainsKey("CORS_ALLOWED_ORIGINS") -and -not [string]::IsNullOrWhiteSpace($dotenv["CORS_ALLOWED_ORIGINS"])) { $dotenv["CORS_ALLOWED_ORIGINS"] }
               else { "http://localhost:*,http://127.0.0.1:*" }

$dynAlloc = Get-DynamicResources

# Ensure host mount directories exist under <repo>/models/
foreach ($dir in @(
    "$ROOT\models\ml-service\finetuned",
    "$ROOT\models\ml-pretrained",
    "$ROOT\models\ai-service\finetuned",
    "$ML_DIR\weather_cache",
    "$ML_DIR\pretrained"
)) {
    if (-not (Test-Path $dir)) {
        New-Item -ItemType Directory -Force -Path $dir | Out-Null
    }
}

# ============================================================
# STEP 1 - Install Python training dependencies
# ============================================================
Log-Step 1 "Installing Python training dependencies..."
Set-Location $ML_DIR

Log-Info "Installing packages from ml-service\requirements.txt..."
python -m pip install -r requirements.txt
if ($LASTEXITCODE -ne 0) { Log-Fail "pip install -r requirements.txt failed" }
Log-OK "Python packages installed"

Log-Info "Checking PyTorch / CUDA..."
$cudaAvailable = python -c "import torch; print(torch.cuda.is_available())" 2>$null
if ($cudaAvailable -eq "True") {
    Log-OK "CUDA is available in PyTorch"
}
else {
    Log-Warn "CUDA not available — training will run on CPU (slower)"
}

# ============================================================
# STEP 2 - Pre-train global model (train_local.py)
# ============================================================
Log-Step 2 "Pre-training global LSTM model..."

if ($isRebuild) {
    Log-Warn "Rebuild mode enabled — cleaning project state before rebuilding..."
    Clean-DirectoryPreservingGitkeep "$ML_DIR\pretrained"
    Log-OK "Cleaned ml-service/pretrained."

    $existingNs = kubectl get namespace $NS --ignore-not-found 2>&1
    if ($existingNs -match $NS) {
        Log-Warn "Deleting Kubernetes namespace '$NS'..."
        kubectl delete namespace $NS --ignore-not-found
        Log-OK "Kubernetes namespace '$NS' deleted."
    }

    if (Test-Path "$ROOT\models") {
        Remove-Item -Path "$ROOT\models\*" -Force -Recurse -ErrorAction SilentlyContinue
        foreach ($dir in @("$ROOT\models\ml-service\finetuned", "$ROOT\models\ml-pretrained", "$ROOT\models\ai-service\finetuned")) {
            New-Item -ItemType Directory -Force -Path $dir | Out-Null
        }
    }
    Log-OK "Local models directory cleaned."

    docker compose down -v --remove-orphans 2>$null | Out-Null
    Remove-ProjectDockerArtifacts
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
    Log-Warn "All pretrained artefacts already exist — skipping training."
    Log-Info "  Run '.\deploy.ps1 rebuild' or delete ml-service\pretrained\ to retrain."
    foreach ($f in $pretrained) { Log-OK (Split-Path $f -Leaf) }
}
else {
    Log-Info "Starting train_local.py..."
    Set-Location $ML_DIR
    python train_local.py
    if ($LASTEXITCODE -ne 0) { Log-Fail "train_local.py failed" }

    foreach ($f in $pretrained) {
        if (-not (Test-Path $f)) {
            Log-Fail "train_local.py finished but missing required artefact: $f"
        }
        Log-OK (Split-Path $f -Leaf)
    }
    Log-OK "Pre-training complete"
}

# ============================================================
# STEP 3 - Build Docker images in parallel (BuildKit multi-stage)
# ============================================================
Log-Step 3 "Building Docker images in parallel..."
Set-Location $ROOT
$env:DOCKER_BUILDKIT = "1"

# Stage training_cities.json for ai-service background crawler
Copy-Item -Path "$ML_DIR\pretrained\training_cities.json" -Destination "$ROOT\ai-service\training_cities.json" -Force

# Build shared CPU torch-base image required by ml-service/Dockerfile
& docker build -f "$ROOT\docker\torch-base\Dockerfile" --build-arg USE_CUDA=false --build-arg TORCH_VARIANT=cpu -t scalable-weather-app/torch-base:cpu "$ROOT"
if ($LASTEXITCODE -ne 0) { throw "torch-base build failed (exit $LASTEXITCODE)" }

$ml_out = "$ROOT\ml_build_out.log";       $ml_err = "$ROOT\ml_build_err.log"
$ai_out = "$ROOT\ai_build_out.log";       $ai_err = "$ROOT\ai_build_err.log"
$backend_out = "$ROOT\backend_build_out.log"; $backend_err = "$ROOT\backend_build_err.log"
$frontend_out = "$ROOT\frontend_build_out.log"; $frontend_err = "$ROOT\frontend_build_err.log"

$p1 = Start-Process -FilePath "docker" -ArgumentList "build -t scalable-weather-app/ml-service:latest ./ml-service" -NoNewWindow -RedirectStandardOutput $ml_out -RedirectStandardError $ml_err -PassThru
$p2 = Start-Process -FilePath "docker" -ArgumentList "build -t scalable-weather-app/ai-service:latest ./ai-service" -NoNewWindow -RedirectStandardOutput $ai_out -RedirectStandardError $ai_err -PassThru
$p3 = Start-Process -FilePath "docker" -ArgumentList "build --build-arg MVN_THREADS=$($dynAlloc.MVN_THREADS) -t scalable-weather-app/backend:latest ./backend" -NoNewWindow -RedirectStandardOutput $backend_out -RedirectStandardError $backend_err -PassThru
$p4 = Start-Process -FilePath "docker" -ArgumentList "build -t scalable-weather-app/frontend:latest ./frontend" -NoNewWindow -RedirectStandardOutput $frontend_out -RedirectStandardError $frontend_err -PassThru

$buildTasks = @(
    @{ Process = $p1; Name = "ml-service"; Out = $ml_out; Err = $ml_err; Tag = "scalable-weather-app/ml-service:latest" },
    @{ Process = $p2; Name = "ai-service"; Out = $ai_out; Err = $ai_err; Tag = "scalable-weather-app/ai-service:latest" },
    @{ Process = $p3; Name = "backend";    Out = $backend_out; Err = $backend_err; Tag = "scalable-weather-app/backend:latest" },
    @{ Process = $p4; Name = "frontend";   Out = $frontend_out; Err = $frontend_err; Tag = "scalable-weather-app/frontend:latest" }
)

foreach ($task in $buildTasks) {
    $task.Process.WaitForExit()
}

$failed = $false
foreach ($task in $buildTasks) {
    if ($task.Process.ExitCode -ne 0) {
        Log-Warn "$($task.Name) build failed (exit $($task.Process.ExitCode)). Logs:"
        if (Test-Path $task.Out) { Get-Content $task.Out }
        if (Test-Path $task.Err) { Get-Content $task.Err }
        $failed = $true
    }
    else {
        Log-OK "Built $($task.Tag)"
    }
}

Remove-Item -Path $ml_out, $ml_err, $ai_out, $ai_err, $backend_out, $backend_err, $frontend_out, $frontend_err -ErrorAction SilentlyContinue
if ($failed) { Log-Fail "One or more Docker builds failed" }

Log-Info "Ensuring postgres:15-alpine image is available..."
docker pull postgres:15-alpine | Out-Null
if ($LASTEXITCODE -ne 0) { Log-Fail "docker pull postgres:15-alpine failed" }
Log-OK "postgres:15-alpine ready"

# ============================================================
# STEP 4 - Kubernetes Namespace & Secret
# ============================================================
Log-Step 4 "Creating Kubernetes namespace and applying Secret..."

$existingNs = kubectl get namespace $NS --ignore-not-found 2>&1
if ($existingNs -match $NS) {
    Log-Warn "Namespace '$NS' already exists"
}
else {
    kubectl create namespace $NS
    Log-OK "Namespace '$NS' created"
}

# Preserve existing Postgres password in cluster Secret on re-deploy unless explicitly provided
if ([string]::IsNullOrWhiteSpace($dbPass)) {
    $existingB64 = & {
        $ErrorActionPreference = "Continue"
        kubectl get secret $SECRET_NAME -n $NS --ignore-not-found -o jsonpath="{.data.POSTGRES_PASSWORD}"
    }
    if ($LASTEXITCODE -ne 0) {
        Log-Fail "Failed to query existing Kubernetes Secret '$SECRET_NAME' (refusing to overwrite credentials)."
    }
    if (-not [string]::IsNullOrWhiteSpace($existingB64)) {
        $dbPass = [System.Text.Encoding]::UTF8.GetString([System.Convert]::FromBase64String($existingB64))
        Log-Info "Reusing existing POSTGRES_PASSWORD from cluster Secret '$SECRET_NAME'"
    }
    else {
        $existingPvc = & {
            $ErrorActionPreference = "Continue"
            kubectl get pvc scalable-postgres-pvc -n $NS --ignore-not-found -o name
        }
        if ($LASTEXITCODE -ne 0) {
            Log-Fail "Failed to query existing PVC 'scalable-postgres-pvc'."
        }
        if (-not [string]::IsNullOrWhiteSpace($existingPvc)) {
            Log-Warn "PVC 'scalable-postgres-pvc' already exists, but Secret '$SECRET_NAME' is missing — generating a new password may break Postgres auth. Delete the PVC or set POSTGRES_PASSWORD in .env if auth fails."
        }
        $bytes = New-Object byte[] 18
        $rng = [System.Security.Cryptography.RandomNumberGenerator]::Create()
        try { $rng.GetBytes($bytes) } finally { $rng.Dispose() }
        $dbPass = [Convert]::ToBase64String($bytes).Replace("+", "-").Replace("/", "_").TrimEnd("=")
        Log-Info "Generated random POSTGRES_PASSWORD for cluster Secret '$SECRET_NAME'"
    }
}

try {
    Apply-K8sSecret -Namespace $NS -OpenWeatherKey $apiKey -DbUser $dbUser -DbPassword $dbPass
}
finally {
    $apiKey = $null
    $dbPass = $null
}
Log-OK "Kubernetes Secret '$SECRET_NAME' applied (no tracked files modified)"

# ============================================================
# STEP 5 - Deploy Postgres (PVC-backed)
# ============================================================
Log-Step 5 "Deploying Postgres..."
Set-Location $ROOT
Apply-TemplatedYaml -YamlPath "$ROOT\k8s\postgres.yaml" -Alloc $dynAlloc
Log-Info "Waiting for Postgres deployment to be Ready (timeout 120s)..."
kubectl rollout status deployment/scalable-postgres -n $NS --timeout=120s
if ($LASTEXITCODE -ne 0) { Log-Fail "Postgres did not become Ready within 120s" }
Log-OK "Postgres is Ready"

# ============================================================
# STEP 6 - Deploy ML Services (active seeds pretrained, background mounts RO)
# ============================================================
Log-Step 6 "Deploying ML Services..."
& {
    $ErrorActionPreference = "Continue"
    kubectl delete hpa scalable-ml-service-background-hpa -n $NS --ignore-not-found 2>$null | Out-Null
}
Remove-Item -Path "$ROOT\models\ml-pretrained\.ready" -Force -ErrorAction SilentlyContinue
Apply-TemplatedYaml -YamlPath "$ROOT\k8s\ml-service.yaml" -Alloc $dynAlloc
kubectl rollout restart deployment/scalable-ml-service -n $NS | Out-Null
if ($LASTEXITCODE -ne 0) { Log-Fail "Failed to restart deployment/scalable-ml-service" }

Log-Info "Waiting for active ML Service to finish seeding and become Ready (timeout 180s)..."
kubectl rollout status deployment/scalable-ml-service -n $NS --timeout=180s
if ($LASTEXITCODE -ne 0) { Log-Fail "Active ML Service did not become Ready within 180s" }

kubectl rollout restart deployment/scalable-ml-service-background -n $NS | Out-Null
if ($LASTEXITCODE -ne 0) { Log-Fail "Failed to restart deployment/scalable-ml-service-background" }
Log-Info "Waiting for background ML Service to be Ready (timeout 180s)..."
kubectl rollout status deployment/scalable-ml-service-background -n $NS --timeout=180s
if ($LASTEXITCODE -ne 0) { Log-Fail "Background ML Service did not become Ready within 180s" }
Log-OK "ML Services are Ready"

# ============================================================
# STEP 7 - Deploy Consolidated AI Services (2 pods instead of 8)
# ============================================================
Log-Step 7 "Deploying consolidated AI Services..."

# Clean up any legacy per-variable split AI resources from older deployments
& {
    $ErrorActionPreference = "Continue"
    foreach ($legacy in @("temperature", "humidity", "precipitation", "wind-radiation")) {
        kubectl delete hpa "scalable-ai-service-background-$legacy-hpa" -n $NS --ignore-not-found 2>$null | Out-Null
        kubectl delete deployment "scalable-ai-service-$legacy" -n $NS --ignore-not-found 2>$null | Out-Null
        kubectl delete service "scalable-ai-service-$legacy" -n $NS --ignore-not-found 2>$null | Out-Null
        kubectl delete deployment "scalable-ai-service-background-$legacy" -n $NS --ignore-not-found 2>$null | Out-Null
        kubectl delete service "scalable-ai-service-background-$legacy" -n $NS --ignore-not-found 2>$null | Out-Null
    }
}

Apply-TemplatedYaml -YamlPath "$ROOT\k8s\ai-service.yaml" -Alloc $dynAlloc
kubectl rollout restart deployment/scalable-ai-service -n $NS | Out-Null
kubectl rollout restart deployment/scalable-ai-service-background -n $NS | Out-Null

Log-Info "Waiting for active AI Service to be Ready (timeout 240s)..."
kubectl rollout status deployment/scalable-ai-service -n $NS --timeout=240s
if ($LASTEXITCODE -ne 0) { Log-Fail "Active AI Service did not become Ready within 240s" }

Log-Info "Waiting for background AI Service to be Ready (timeout 240s)..."
kubectl rollout status deployment/scalable-ai-service-background -n $NS --timeout=240s
if ($LASTEXITCODE -ne 0) { Log-Fail "Background AI Service did not become Ready within 240s" }
Log-OK "AI Services are Ready"

# ============================================================
# STEP 8 - Deploy Backend (standard K8s DNS + Secret refs)
# ============================================================
Log-Step 8 "Deploying Backend..."
Apply-TemplatedYaml -YamlPath "$ROOT\k8s\backend.yaml" -Alloc $dynAlloc
kubectl rollout restart deployment/scalable-backend -n $NS | Out-Null

Log-Info "Waiting for Backend deployment to be Ready (timeout 120s)..."
kubectl rollout status deployment/scalable-backend -n $NS --timeout=120s
if ($LASTEXITCODE -ne 0) { Log-Fail "Backend did not become Ready within 120s" }
Log-OK "Backend is Ready"

# ============================================================
# STEP 9 - Deploy Frontend
# ============================================================
Log-Step 9 "Deploying Frontend..."
Apply-TemplatedYaml -YamlPath "$ROOT\k8s\frontend.yaml" -Alloc $dynAlloc
kubectl rollout restart deployment/scalable-frontend -n $NS | Out-Null

Log-Info "Waiting for Frontend deployment to be Ready (timeout 90s)..."
kubectl rollout status deployment/scalable-frontend -n $NS --timeout=90s
if ($LASTEXITCODE -ne 0) { Log-Fail "Frontend did not become Ready within 90s" }
Log-OK "Frontend is Ready"

# ============================================================
# SUMMARY
# ============================================================
Write-Host "`n============================================================" -ForegroundColor Cyan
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
Write-Host "  ML Service : kubectl port-forward -n $NS svc/scalable-ml-service 8000:8000" -ForegroundColor Yellow
Write-Host "  AI Service : kubectl port-forward -n $NS svc/scalable-ai-service 8010:8010" -ForegroundColor Yellow
Write-Host "============================================================`n" -ForegroundColor Cyan
