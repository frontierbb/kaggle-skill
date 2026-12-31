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

# 1. Create isolated venv & install dependencies
if command -v uv >/dev/null 2>&1; then
  echo "[1/5] Creating/updating venv via uv -> ${VENV_DIR}"
  if [[ ! -x "${VENV_PY}" ]]; then
    uv venv "${VENV_DIR}" --python 3.12 || uv venv "${VENV_DIR}"
  fi
  uv pip install --python "${VENV_PY}" -r "${REQ_FILE}" --link-mode=copy
elif command -v python3 >/dev/null 2>&1; then
  echo "[1/5] Creating/updating venv via python3 -> ${VENV_DIR}"
  if [[ ! -x "${VENV_PY}" ]]; then
    python3 -m venv "${VENV_DIR}"
  fi
  "${VENV_PY}" -m pip install --upgrade pip
  "${VENV_PY}" -m pip install -r "${REQ_FILE}"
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
"${VENV_PY}" "${GUARD_PY}" doctor

# 5. Verify quota
echo "[5/5] Verifying Kaggle connectivity..."
"${VENV_PY}" "${GUARD_PY}" quota

echo "[DONE] kaggle-t4-worker is ready! Antigravity will auto-load it on the next turn."
