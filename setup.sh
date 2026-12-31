#!/usr/bin/env bash
# One-command bootstrap for the `kaggle-t4-worker` Antigravity plugin on Linux / macOS.
set -euo pipefail

PLUGIN_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
KAGGLE_DIR="${HOME}/.kaggle"
VENV_DIR="${KAGGLE_DIR}/antigravity-venv"
VENV_PY="${VENV_DIR}/bin/python"
TOKEN_FILE="${KAGGLE_DIR}/access_token"
INDEX_FILE="${KAGGLE_DIR}/antigravity_collections.yaml"
PROFILE_FILE="${KAGGLE_DIR}/antigravity_host_profile.json"
ENV_FILE="${PLUGIN_ROOT}/.env"
REQ_FILE="${PLUGIN_ROOT}/requirements.txt"
GUARD_PY="${PLUGIN_ROOT}/skills/kaggle-t4-worker/scripts/kaggle_guard.py"

KAGGLE_USERNAME_ARG="${KAGGLE_USERNAME:-}"
RESERVE_HOURS="${KAGGLE_GPU_RESERVE_HOURS:-2.0}"

echo "=== kaggle-t4-worker setup (Linux/macOS) ==="
mkdir -p "${KAGGLE_DIR}"

# 1. Install `kaggle-guard` & `kaggle-guard-mcp` via `uv tool install` (fallback: venv)
USE_UV_TOOL=0
if command -v uv >/dev/null 2>&1; then
  echo "[1/5] Installing kaggle-t4-worker via uv tool install -> kaggle-guard / kaggle-guard-mcp"
  uv tool install --force "${PLUGIN_ROOT}"
  USE_UV_TOOL=1
elif command -v python3 >/dev/null 2>&1; then
  echo "[1/5] Creating/updating fallback venv via python3 -> ${VENV_DIR}"
  if [[ ! -x "${VENV_PY}" ]]; then
    python3 -m venv "${VENV_DIR}"
  fi
  "${VENV_PY}" -m pip install --upgrade pip
  "${VENV_PY}" -m pip install -r "${REQ_FILE}"
  "${VENV_PY}" -m pip install --no-deps -e "${PLUGIN_ROOT}"
else
  echo "ERROR: Neither 'uv' nor 'python3' was found on PATH." >&2
  exit 1
fi

# 2. Generate non-secret local .env
if [[ ! -f "${ENV_FILE}" ]]; then
  if [[ -z "${KAGGLE_USERNAME_ARG}" ]]; then
    read -r -p "Enter your Kaggle username (exact handle from kaggle.com/<username>): " KAGGLE_USERNAME_ARG
  fi
  if [[ -z "${KAGGLE_USERNAME_ARG}" ]]; then
    echo "ERROR: Kaggle username is required to create .env." >&2
    exit 1
  fi
  echo "[2/5] Writing local non-secret .env -> ${ENV_FILE}"
  cat > "${ENV_FILE}" <<EOF
# Local config for kaggle-t4-worker (gitignored, zero plaintext secrets).
KAGGLE_USERNAME=${KAGGLE_USERNAME_ARG}
KAGGLE_ACCESS_TOKEN_FILE=${TOKEN_FILE}
KAGGLE_GPU_RESERVE_HOURS=${RESERVE_HOURS}
KAGGLE_COLLECTIONS_INDEX=${INDEX_FILE}
KAGGLE_HOST_PROFILE=${PROFILE_FILE}
KAGGLE_GUARD_VENV=${VENV_DIR}
# Optional direct override (leave blank to keep plugin folder 0-secret):
# KAGGLE_API_TOKEN=
EOF
else
  echo "[2/5] Keeping existing .env at ${ENV_FILE}"
fi

# 3. Ensure Kaggle access_token exists (chmod 600, never stored in git)
if [[ ! -f "${TOKEN_FILE}" ]]; then
  read -r -s -p "[3/5] Paste your Kaggle API token (KGAT_...) from https://www.kaggle.com/settings: " KGAT_TOKEN
  echo
  if [[ -z "${KGAT_TOKEN}" ]]; then
    echo "ERROR: Empty token entered. Aborting." >&2
    exit 1
  fi
  printf '%s' "${KGAT_TOKEN}" > "${TOKEN_FILE}"
  chmod 600 "${TOKEN_FILE}"
  unset KGAT_TOKEN
  echo "      Saved & chmod-600 locked token at ${TOKEN_FILE}"
else
  echo "[3/5] Found existing token file at ${TOKEN_FILE}"
fi

# 4. Profile host CPU/GPU/RAM/Python & save compatibility profile
echo "[4/5] Profiling local host hardware & compatibility..."
if [[ "${USE_UV_TOOL}" -eq 1 ]]; then
  kaggle-guard doctor
else
  "${VENV_PY}" "${GUARD_PY}" doctor
fi

# 5. Verify quota
echo "[5/5] Verifying Kaggle connectivity..."
if [[ "${USE_UV_TOOL}" -eq 1 ]]; then
  kaggle-guard quota
else
  "${VENV_PY}" "${GUARD_PY}" quota
fi

echo "[DONE] kaggle-t4-worker is ready! Antigravity will auto-load it on the next turn."
