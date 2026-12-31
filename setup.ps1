<#
.SYNOPSIS
  One-command bootstrap for the `kaggle-t4-worker` Antigravity plugin on Windows.
.DESCRIPTION
  1. Creates an isolated Python venv at %USERPROFILE%\.kaggle\antigravity-venv (uses `uv` if installed, else `python -m venv`).
  2. Installs pinned dependencies from requirements.txt (kaggle==2.2.5, six==1.17.0, pyyaml).
  3. Prompts for your Kaggle username (if not passed via -KaggleUsername) and writes a non-secret local .env.
  4. If %USERPROFILE%\.kaggle\access_token does not exist yet, securely prompts for your KGAT_ token
     (never echoed, never committed) and locks its ACL strictly to the current Windows user.
  5. Runs `kaggle_guard.py doctor` to profile this machine's CPU/GPU/RAM/Python and verifies `quota`.
#>
[CmdletBinding()]
param(
    [string]$KaggleUsername = "",
    [double]$ReserveHours = 2.0,
    [switch]$SkipTokenPrompt
)

$ErrorActionPreference = "Stop"

$PluginRoot  = Split-Path -Parent $MyInvocation.MyCommand.Path
$KaggleDir   = Join-Path $env:USERPROFILE ".kaggle"
$VenvDir     = Join-Path $KaggleDir "antigravity-venv"
$VenvPy      = Join-Path $VenvDir "Scripts\python.exe"
$TokenFile   = Join-Path $KaggleDir "access_token"
$IndexFile   = Join-Path $KaggleDir "antigravity_collections.yaml"
$ProfileFile = Join-Path $KaggleDir "antigravity_host_profile.json"
$EnvFile     = Join-Path $PluginRoot ".env"
$ReqFile     = Join-Path $PluginRoot "requirements.txt"
$GuardPy     = Join-Path $PluginRoot "skills\kaggle-t4-worker\scripts\kaggle_guard.py"

Write-Host "=== kaggle-t4-worker setup (Windows) ===" -ForegroundColor Cyan
New-Item -ItemType Directory -Force -Path $KaggleDir | Out-Null

# 1. Install `kaggle-guard` & `kaggle-guard-mcp` via `uv tool install` (fallback: venv)
$uvCmd = Get-Command uv -ErrorAction SilentlyContinue
if (-not $uvCmd -and (Test-Path (Join-Path $env:USERPROFILE ".local\bin\uv.exe"))) {
    $uvCmd = Join-Path $env:USERPROFILE ".local\bin\uv.exe"
}

$UseUvTool = $false
if ($uvCmd) {
    $uvPath = if ($uvCmd -is [string]) { $uvCmd } else { $uvCmd.Source }
    Write-Host "[1/5] Installing kaggle-t4-worker via uv tool install -> kaggle-guard / kaggle-guard-mcp"
    & $uvPath tool install --force $PluginRoot
    if ($LASTEXITCODE -ne 0) { throw "uv tool install failed." }
    $UseUvTool = $true
} else {
    $pyCmd = Get-Command python -ErrorAction SilentlyContinue
    if (-not $pyCmd) {
        throw "Neither 'uv' nor 'python' was found on PATH. Install uv (recommended) or Python 3.11+."
    }
    Write-Host "[1/5] Creating/updating fallback venv via python -> $VenvDir"
    if (-not (Test-Path $VenvPy)) {
        & $pyCmd.Source -m venv $VenvDir
        if ($LASTEXITCODE -ne 0) { throw "python -m venv failed." }
    }
    & $VenvPy -m pip install --upgrade pip
    & $VenvPy -m pip install --no-deps -e $PluginRoot
    & $VenvPy -m pip install -r $ReqFile
    if ($LASTEXITCODE -ne 0) { throw "pip install failed." }
}

# 2. Generate non-secret local .env pointing to ~/.kaggle/access_token
if (-not (Test-Path $EnvFile)) {
    if (-not $KaggleUsername) {
        $KaggleUsername = (Read-Host "Enter your Kaggle username (exact lowercase handle from kaggle.com/<username>)").Trim()
    }
    if (-not $KaggleUsername) {
        throw "Kaggle username is required to create .env."
    }
    Write-Host "[2/5] Writing local non-secret .env -> $EnvFile"
    @(
        "# Local config for kaggle-t4-worker (gitignored, zero plaintext secrets)."
        "KAGGLE_USERNAME=$KaggleUsername"
        "KAGGLE_ACCESS_TOKEN_FILE=$TokenFile"
        "KAGGLE_GPU_RESERVE_HOURS=$ReserveHours"
        "KAGGLE_COLLECTIONS_INDEX=$IndexFile"
        "KAGGLE_HOST_PROFILE=$ProfileFile"
        "KAGGLE_GUARD_VENV=$VenvDir"
        "# Optional direct override (leave blank to keep plugin folder 0-secret):"
        "# KAGGLE_API_TOKEN="
    ) | Set-Content -Path $EnvFile -Encoding UTF8
} else {
    Write-Host "[2/5] Keeping existing .env at $EnvFile"
}

# 3. Ensure Kaggle access_token exists (never stored in git!)
if (-not (Test-Path $TokenFile)) {
    if ($SkipTokenPrompt) {
        Write-Warning "[3/5] Missing $TokenFile (skipped prompt). Save your KGAT_ token there before running."
    } else {
        Write-Host "[3/5] Paste your Kaggle API token (KGAT_...) from https://www.kaggle.com/settings (input hidden):" -ForegroundColor Yellow
        $sec = Read-Host -AsSecureString "KGAT token"
        $bstr = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($sec)
        try {
            $plain = ([Runtime.InteropServices.Marshal]::PtrToStringAuto($bstr)).Trim()
        } finally {
            [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($bstr)
        }
        if (-not $plain) {
            throw "Empty token entered. Aborting."
        }
        $utf8NoBom = New-Object System.Text.UTF8Encoding($false)
        [IO.File]::WriteAllText($TokenFile, $plain, $utf8NoBom)
        $plain = $null
        & icacls $TokenFile /inheritance:r /grant:r "${env:USERDOMAIN}\${env:USERNAME}:(R,W)" | Out-Null
        Write-Host "      Saved & ACL-locked token at $TokenFile" -ForegroundColor Green
    }
} else {
    Write-Host "[3/5] Found existing token file at $TokenFile"
}

# 4. Profile host CPU/GPU/RAM/Python & save compatibility profile
Write-Host "[4/5] Profiling local host hardware & compatibility..."
if ($UseUvTool) {
    & kaggle-guard doctor
} else {
    & $VenvPy $GuardPy doctor
}

# 5. Verify quota & plugin location
$expectedPluginDir = Join-Path $env:USERPROFILE ".gemini\config\plugins\kaggle-t4-worker"
if ($PluginRoot.TrimEnd('\').ToLower() -ne $expectedPluginDir.ToLower()) {
    Write-Warning "Plugin is at '$PluginRoot'. Antigravity loads global plugins from '$expectedPluginDir'."
}

if (Test-Path $TokenFile) {
    Write-Host "[5/5] Verifying Kaggle connectivity..."
    if ($UseUvTool) {
        & kaggle-guard quota
    } else {
        & $VenvPy $GuardPy quota
    }
    if ($LASTEXITCODE -ne 0) {
        Write-Warning "Quota check failed — verify your KGAT_ token at https://www.kaggle.com/settings."
        exit $LASTEXITCODE
    }
}

Write-Host "`n[DONE] kaggle-t4-worker is ready! Antigravity will auto-load it on the next turn." -ForegroundColor Green
