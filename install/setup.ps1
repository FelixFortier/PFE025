<#
setup.ps1 - installs everything PFE025 needs, once. Run from PFE025:

    powershell -ExecutionPolicy Bypass -File install\setup.ps1

Each step is skipped when its result is already there, so it is safe to run again (an interrupted
download resumes). What it installs is listed in install\manifest.json; everything goes in
PFE025\external\ (not in git) except the app's .venv and the VGGT weights. Ends with check_install.py.

Options:
    -SkipTmiv      do not build TMIV (20-40 min, needs Visual Studio 2022)
    -SkipWeights   do not download the model weights (12 GB)
    -SkipModels    no model code, environments or weights (app + TMIV only)
    -UpdateEnvironments  also re-align model environments that already existed with the pinned packages
#>
param([switch]$SkipTmiv, [switch]$SkipWeights, [switch]$SkipModels, [switch]$UpdateEnvironments)

$ErrorActionPreference = "Stop"
# Each environment must hold all its packages itself: without this, pip counts packages in the user's
# personal folder (AppData\Roaming\Python\PythonXY, shared by every env of that Python version) as
# installed, and may even remove them there when another env pins a different version.
$env:PYTHONNOUSERSITE = "1"
$Project = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$Manifest = Get-Content (Join-Path $Project "install\manifest.json") -Raw | ConvertFrom-Json
Set-Location $Project

function Write-Step($text) { Write-Host "`n== $text" -ForegroundColor Cyan }
function Fail($text) { Write-Host "STOPPED: $text" -ForegroundColor Red; exit 1 }
function Test-Command($name) { return [bool](Get-Command $name -ErrorAction SilentlyContinue) }
function Invoke-Checked($exe, [string[]]$arguments, $what) {
    & $exe @arguments
    if ($LASTEXITCODE -ne 0) { Fail "$what failed (exit $LASTEXITCODE)" }
}
function Full($relative) { return Join-Path $Project $relative }

Write-Step "Programs this needs"
if (-not (Test-Command git)) { Fail "Git is missing: install it from https://git-scm.com/download/win, then rerun" }
if (-not (Test-Command py)) { Fail "Python launcher missing: install Python $($Manifest.app.python) from https://www.python.org/downloads/windows/" }
& py "-$($Manifest.app.python)" --version
if ($LASTEXITCODE -ne 0) { Fail "Python $($Manifest.app.python) missing: install it from https://www.python.org/downloads/windows/" }
if (-not $SkipModels -and -not (Test-Command conda)) {
    Fail "Miniconda is missing (or not on PATH): install it from https://docs.anaconda.com/miniconda/ and open a new terminal"
}
if (-not (Test-Command nvidia-smi)) { Write-Host "WARNING: no NVIDIA driver found: the models will not run (https://www.nvidia.com/drivers)" -ForegroundColor Yellow }

Write-Step "App environment ($($Manifest.app.venv))"
$AppPython = Full "$($Manifest.app.venv)\Scripts\python.exe"
if (-not (Test-Path $AppPython)) { Invoke-Checked py @("-$($Manifest.app.python)", "-m", "venv", (Full $Manifest.app.venv)) "creating the app venv" }
Invoke-Checked $AppPython @("-m", "pip", "install", "--disable-pip-version-check", "--no-warn-script-location", "-q", "-r", (Full $Manifest.app.requirements)) "installing the app packages"
Write-Host "app packages installed"

New-Item -ItemType Directory -Force (Full "external") | Out-Null
$Repositories = $Manifest.repositories | Where-Object { -not $SkipModels -or $_.name -eq "TMIV" }
foreach ($repository in $Repositories) {
    if ($repository.name -eq "TMIV" -and $SkipTmiv) { continue }
    Write-Step "Code: $($repository.name)"
    $folder = Full $repository.folder
    if (Test-Path $folder) {
        Write-Host "already there: $($repository.folder)"
    } else {
        Invoke-Checked git @("init", "-q", $folder) "git init"
        Invoke-Checked git @("-C", $folder, "remote", "add", "origin", $repository.url) "git remote"
        Invoke-Checked git @("-C", $folder, "fetch", "-q", "--depth", "1", "origin", $repository.commit) "downloading $($repository.name)"
        Invoke-Checked git @("-C", $folder, "checkout", "-q", "FETCH_HEAD") "git checkout"
        if ($repository.patch) { Invoke-Checked git @("-C", $folder, "apply", (Full $repository.patch)) "applying $($repository.patch)" }
        Write-Host "downloaded $($repository.name) at $($repository.commit.Substring(0, 7))"
    }
    if ($repository.overlay) {
        Copy-Item -Recurse -Force (Full $repository.overlay.from) (Join-Path $folder $repository.overlay.to)
        Write-Host "copied $($repository.overlay.from) into it"
    }
}

if (-not $SkipModels) {
    foreach ($environment in $Manifest.environments) {
        Write-Step "Model environment: $($environment.name) (Python $($environment.python))"
        $folder = Full $environment.folder
        $python = Join-Path $folder "python.exe"
        $requirements = Full $environment.requirements
        if (-not (Test-Path $python)) {
            Invoke-Checked conda @("create", "-y", "-q", "-p", $folder, "python=$($environment.python)") "creating the $($environment.name) environment"
            Invoke-Checked $python @("-m", "pip", "install", "--disable-pip-version-check", "--no-warn-script-location", "-r", $requirements) "installing the $($environment.name) packages"
            Write-Host "$($environment.name) packages installed"
        } elseif ($UpdateEnvironments) {
            Invoke-Checked $python @("-m", "pip", "install", "--disable-pip-version-check", "--no-warn-script-location", "-r", $requirements) "updating the $($environment.name) packages"
        } else {
            # An environment that was already there (maybe shared with other work) is never changed unasked: compare only.
            $plan = & $python -m pip install --dry-run --disable-pip-version-check -r $requirements 2>&1 | Select-String "Would install"
            if ($plan) { Write-Host "WARNING: differs from $($environment.requirements): $($plan.Line). Left as is; -UpdateEnvironments aligns it." -ForegroundColor Yellow }
            else { Write-Host "already there, matches $($environment.requirements)" }
        }
        & $python -m pip check
        if ($LASTEXITCODE -ne 0) { Fail "the $($environment.name) environment has missing packages (above): rerun with -UpdateEnvironments" }
    }
}

if (-not $SkipModels -and -not $SkipWeights) {
    foreach ($weight in $Manifest.weights) {
        Write-Step "Weights: $($weight.name) ($([math]::Round($weight.bytes / 1e9, 1)) GB)"
        $file = Full $weight.file
        if ((Test-Path $file) -and (Get-Item $file).Length -eq $weight.bytes) { Write-Host "already there"; continue }
        New-Item -ItemType Directory -Force (Split-Path $file) | Out-Null
        Invoke-Checked curl.exe @("-L", "-C", "-", "--retry", "3", "-o", $file, $weight.url) "downloading $($weight.name)"
        if ((Get-Item $file).Length -ne $weight.bytes) { Fail "$($weight.name): size $((Get-Item $file).Length), expected $($weight.bytes): rerun to resume" }
    }
}

if (-not $SkipTmiv) {
    Write-Step "TMIV programs"
    if (Test-Path (Full $Manifest.tmiv_build.check_file)) {
        Write-Host "already built"
    } else {
        $buildPython = Full "$($Manifest.tmiv_build.build_venv)\Scripts\python.exe"
        if (-not (Test-Path $buildPython)) { Invoke-Checked py @("-$($Manifest.app.python)", "-m", "venv", (Full $Manifest.tmiv_build.build_venv)) "creating the TMIV build venv" }
        Invoke-Checked $buildPython (@("-m", "pip", "install", "--disable-pip-version-check", "--no-warn-script-location", "-q") + $Manifest.tmiv_build.build_requirements) "installing CMake and Ninja"
        Write-Host "building TMIV (20-40 min, log: external\build_tmiv.log)..."
        Invoke-Checked cmd.exe @("/c", (Full "install\build_tmiv.bat")) "building TMIV"
    }
}

Write-Step "Check"
& $AppPython (Full "install\check_install.py")
exit $LASTEXITCODE
