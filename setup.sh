#!/usr/bin/env bash
# Thin Linux/macOS bootstrap shim for `kaggle-guard` (`uv tool install` + `kaggle-guard setup`).
set -euo pipefail

PLUGIN_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_FILE="${PLUGIN_ROOT}/.env"
VENV_DIR="${HOME}/.kaggle/antigravity-venv"
VENV_PY="${VENV_DIR}/bin/python"
GUARD_SHIM="${PLUGIN_ROOT}/skills/kaggle-t4-worker/scripts/kaggle_guard.py"

RESERVE_HOURS="${KAGGLE_GPU_RESERVE_HOURS:-2.0}"

echo "=== kaggle-guard setup (Linux/macOS) ==="

USE_UV_TOOL=0
if command -v uv >/dev/null 2>&1; then
  echo "[1/3] Installing kaggle-guard via uv tool install..."
  uv tool install --force "${PLUGIN_ROOT}"
  USE_UV_TOOL=1
elif command -v python3 >/dev/null 2>&1; then
  echo "[1/3] Installing kaggle-guard into fallback venv -> ${VENV_DIR}"
  if [[ ! -x "${VENV_PY}" ]]; then
    python3 -m venv "${VENV_DIR}"
  fi
  "${VENV_PY}" -m pip install --upgrade pip
  "${VENV_PY}" -m pip install "${PLUGIN_ROOT}"
else
  echo "ERROR: Neither 'uv' nor 'python3' was found on PATH." >&2
  exit 1
fi

run_guard() {
  if [[ "${USE_UV_TOOL}" -eq 1 ]]; then
    kaggle-guard "$@"
  else
    "${VENV_PY}" "${GUARD_SHIM}" "$@"
  fi
}

SETUP_ARGS=(setup --env-file "${ENV_FILE}" --reserve-hours "${RESERVE_HOURS}")
if [[ -n "${KAGGLE_USERNAME:-}" ]]; then
  SETUP_ARGS+=(--username "${KAGGLE_USERNAME}")
fi

echo "[2/3] Configuring .env and chmod-600 token via kaggle-guard setup..."
run_guard "${SETUP_ARGS[@]}"

echo "[3/3] Profiling host & verifying quota..."
run_guard doctor
run_guard quota

echo "[DONE] kaggle-guard is ready!"
