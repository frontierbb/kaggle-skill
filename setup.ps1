<#
.SYNOPSIS
  Thin Windows bootstrap shim for `kaggle-guard` (`uv tool install` + `kaggle-guard setup`).
#>
[CmdletBinding()]
param(
    [string]$KaggleUsername = "",
    [double]$ReserveHours = 2.0,
    [switch]$SkipTokenPrompt
)

$ErrorActionPreference = "Stop"

$PluginRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$EnvFile    = Join-Path $PluginRoot ".env"
$VenvDir    = Join-Path $env:USERPROFILE ".kaggle\antigravity-venv"
$VenvPy     = Join-Path $VenvDir "Scripts\python.exe"
$GuardShim  = Join-Path $PluginRoot "skills\kaggle-t4-worker\scripts\kaggle_guard.py"

Write-Host "=== kaggle-guard setup (Windows) ===" -ForegroundColor Cyan

$uvCmd = Get-Command uv -ErrorAction SilentlyContinue
if (-not $uvCmd -and (Test-Path (Join-Path $env:USERPROFILE ".local\bin\uv.exe"))) {
    $uvCmd = Join-Path $env:USERPROFILE ".local\bin\uv.exe"
}

$UseUvTool = $false
$UvBin = ""
if ($uvCmd) {
    $UvBin = if ($uvCmd -is [string]) { $uvCmd } else { $uvCmd.Source }
    Write-Host "[1/3] Installing kaggle-guard via uv tool install..."
    & $UvBin tool install --force $PluginRoot
    if ($LASTEXITCODE -ne 0) { throw "uv tool install failed." }
    $UseUvTool = $true
} else {
    $pyCmd = Get-Command python -ErrorAction SilentlyContinue
    if (-not $pyCmd) {
        throw "Neither 'uv' nor 'python' was found on PATH. Install uv (recommended) or Python 3.12+."
    }
    Write-Host "[1/3] Installing kaggle-guard into fallback venv -> $VenvDir"
    if (-not (Test-Path $VenvPy)) {
        & $pyCmd.Source -m venv $VenvDir
        if ($LASTEXITCODE -ne 0) { throw "python -m venv failed." }
    }
    & $VenvPy -m pip install --upgrade pip
    & $VenvPy -m pip install $PluginRoot
    if ($LASTEXITCODE -ne 0) { throw "pip install failed." }
}

$GuardBin = ""
if ($UseUvTool) {
    $kgCmd = Get-Command kaggle-guard -ErrorAction SilentlyContinue
    $localKg = Join-Path $env:USERPROFILE ".local\bin\kaggle-guard.exe"
    if ($kgCmd) {
        $GuardBin = $kgCmd.Source
    } elseif (Test-Path $localKg) {
        $GuardBin = $localKg
    }
}

function Invoke-Guard([string[]]$GuardArgs) {
    if ($UseUvTool) {
        if ($GuardBin) {
            & $GuardBin @GuardArgs
        } else {
            & $UvBin tool run --from $PluginRoot kaggle-guard @GuardArgs
        }
    } else {
        & $VenvPy $GuardShim @GuardArgs
    }
}

$setupArgs = @("setup", "--env-file", $EnvFile, "--reserve-hours", "$ReserveHours")
if ($KaggleUsername) { $setupArgs += @("--username", $KaggleUsername) }
if ($SkipTokenPrompt) { $setupArgs += "--skip-token" }

Write-Host "[2/3] Configuring .env and ACL-locked token via kaggle-guard setup..."
Invoke-Guard $setupArgs
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "[3/3] Profiling host & verifying quota..."
Invoke-Guard @("doctor")
if (-not $SkipTokenPrompt) {
    Invoke-Guard @("quota")
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

Write-Host "`n[DONE] kaggle-guard is ready!" -ForegroundColor Green
