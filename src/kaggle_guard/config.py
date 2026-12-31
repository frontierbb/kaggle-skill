"""Configuration, governance constants, template loading, and exception types."""

from __future__ import annotations

import importlib.resources
import math
import os
import re
from pathlib import Path
from typing import Any

# Exit codes
EXIT_OK = 0
EXIT_ERR = 1
EXIT_BLOCKED = 2
EXIT_KERNEL_FAILED = 3

# Compute, quota, and naming invariants
ALLOWED_MACHINE_SHAPE = "NvidiaTeslaT4"
MIN_GPU_RESERVE_HOURS = 2.0
MAX_SLUG_LEN = 50
MAX_KAGGLE_TIMEOUT_SEC = 43200
MAX_BUNDLE_COMPRESSED_BYTES = 512 * 1024
MAX_BUNDLE_SCRIPT_BYTES = 1024 * 1024
SECRET_SCAN_CHUNK_BYTES = 1024 * 1024
SECRET_SCAN_OVERLAP_BYTES = 256
BINARY_SNIFF_BYTES = 8192

RECEIPT_FILENAME = "_run_result.json"
MANIFEST_FILENAME = "run-manifest.json"
HOST_PROFILE_FILENAME = "antigravity_host_profile.json"
STATE_DB_FILENAME = "antigravity_state.db"

DEFAULT_PROFILE_MAX_AGE_HOURS = 168.0
DEFAULT_SMOKE_MAX_VRAM_PCT = 85.0
DEFAULT_FULL_TIMEOUT_BUFFER = 1.35
DEFAULT_MIN_FULL_TIMEOUT_SEC = 300
DEFAULT_DIAGNOSE_TAIL_LINES = 25
EARLY_CHECK_MIN_SEC = 180
EARLY_CHECK_LONG_SEC = 240
FOLLOWUP_BACKOFF_SEC = 300

SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9-]*$")
RESERVED_PROJECTS = {
    "",
    "workspace",
    "tmp",
    "temp",
    "users",
    "admin",
    "root",
    "default",
}
PLACEHOLDER_USERNAMES = {
    "",
    "<your-kaggle-username>",
    "your-kaggle-username",
    "changeme",
}
PROTECTED_TORCH_PACKAGES = {
    "torch",
    "torchvision",
    "torchaudio",
    "triton",
    "xformers",
}
PINNED_PACKAGES_MARKER = "PINNED_PACKAGES: list[str] = []  # __PINNED_PACKAGES__"

BUNDLE_EXCLUDED_DIRS = {
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    ".mypy_cache",
    "node_modules",
    "antigravity_workspace",
}
BUNDLE_EXCLUDED_EXTS = {".pyc", ".pyo"}
BUNDLE_FIXED_DT = (2020, 1, 1, 0, 0, 0)

# Resolve repository / plugin root when running from a source checkout.
_PKG_DIR = Path(__file__).resolve().parent
PLUGIN_ROOT = _PKG_DIR.parents[1] if _PKG_DIR.parent.name == "src" else _PKG_DIR.parent
ENV_FILE = PLUGIN_ROOT / ".env"
USER_ENV_FILE = Path.home() / ".kaggle" / "antigravity.env"


class GuardBlocked(Exception):
    """Raised when a hard governance invariant is violated."""


def load_template_text(template_filename: str) -> str:
    """Read a starter template from `kaggle_guard.templates` via importlib.resources."""
    res = importlib.resources.files("kaggle_guard.templates").joinpath(
        template_filename
    )
    if not res.is_file():
        raise GuardBlocked(
            f"Starter template missing from package: {template_filename}"
        )
    return res.read_text(encoding="utf-8")


def _load_dotenv(path: Path) -> dict[str, str]:
    vals: dict[str, str] = {}
    if not path.is_file():
        return vals
    for raw_line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip()
        if len(v) >= 2 and v[0] == v[-1] and v[0] in ("'", '"'):
            v = v[1:-1]
        vals[k] = v
    return vals


def _parse_reserve_hours(raw: str, source_label: str) -> float:
    try:
        val = float(raw)
    except ValueError as exc:
        raise GuardBlocked(
            f"Invalid KAGGLE_GPU_RESERVE_HOURS in {source_label}: {raw!r}."
        ) from exc
    if not math.isfinite(val) or val < MIN_GPU_RESERVE_HOURS:
        raise GuardBlocked(
            f"KAGGLE_GPU_RESERVE_HOURS from {source_label} ({val}) cannot be "
            f"non-finite or lowered below the hard minimum of "
            f"{MIN_GPU_RESERVE_HOURS:.2f}h."
        )
    return val


def resolve_env_file() -> Path:
    """Resolve active `.env` path (override -> plugin `.env` -> `~/.kaggle/`)."""
    override = os.environ.get("KAGGLE_GUARD_ENV_FILE", "").strip()
    if override:
        return Path(override).expanduser()
    if ENV_FILE.is_file():
        return ENV_FILE
    if USER_ENV_FILE.is_file():
        return USER_ENV_FILE
    return ENV_FILE


def load_config() -> dict[str, Any]:
    """Load guard configuration with tamper-proof policy floors."""
    active_env_file = resolve_env_file()
    file_env = _load_dotenv(active_env_file)

    def get(key: str, default: str) -> str:
        val = os.environ.get(key)
        if val is not None and val != "":
            return val
        val = file_env.get(key)
        if val is not None and val != "":
            return val
        return default

    home = Path.home()
    file_reserve_raw = file_env.get("KAGGLE_GPU_RESERVE_HOURS", "").strip()
    file_reserve_h = (
        _parse_reserve_hours(file_reserve_raw, ".env")
        if file_reserve_raw
        else MIN_GPU_RESERVE_HOURS
    )
    env_reserve_raw = os.environ.get("KAGGLE_GPU_RESERVE_HOURS")
    if env_reserve_raw is not None and env_reserve_raw.strip() != "":
        env_reserve_h = _parse_reserve_hours(env_reserve_raw.strip(), "environment")
        reserve_h = max(file_reserve_h, env_reserve_h)
    else:
        reserve_h = file_reserve_h

    # Read configured username from .env so env vars cannot impersonate another owner.
    username = file_env.get("KAGGLE_USERNAME", "").strip()

    return {
        "username": username,
        "env_file": active_env_file,
        "token_file": Path(
            get("KAGGLE_ACCESS_TOKEN_FILE", str(home / ".kaggle" / "access_token"))
        ).expanduser(),
        "token_direct": get("KAGGLE_API_TOKEN", "").strip(),
        "reserve_hours": reserve_h,
        "index_file": Path(
            get(
                "KAGGLE_COLLECTIONS_INDEX",
                str(home / ".kaggle" / "antigravity_collections.yaml"),
            )
        ).expanduser(),
        "state_db": Path(
            get(
                "KAGGLE_STATE_DB",
                str(home / ".kaggle" / STATE_DB_FILENAME),
            )
        ).expanduser(),
        "venv_dir": Path(
            get("KAGGLE_GUARD_VENV", str(home / ".kaggle" / "antigravity-venv"))
        ).expanduser(),
        "profile_file": Path(
            get(
                "KAGGLE_HOST_PROFILE",
                str(home / ".kaggle" / HOST_PROFILE_FILENAME),
            )
        ).expanduser(),
        "backend": get("KAGGLE_GUARD_BACKEND", "cli").strip().lower(),
    }


def require_username(cfg: dict[str, Any]) -> str:
    """Return configured Kaggle username or block if missing/placeholder."""
    username = str(cfg.get("username", "")).strip()
    if username.lower() in PLACEHOLDER_USERNAMES:
        raise GuardBlocked(
            "KAGGLE_USERNAME is not configured in .env. "
            "Run `kaggle-guard setup` (or setup.ps1 / setup.sh), then verify "
            "with `kaggle-guard doctor`."
        )
    return username


def read_active_token(cfg: dict[str, Any]) -> str:
    """Read active Kaggle API token from direct env or locked token file."""
    if cfg.get("token_direct"):
        return str(cfg["token_direct"])
    tf: Path = cfg["token_file"]
    if tf.is_file():
        tok = tf.read_text(encoding="utf-8", errors="replace").strip()
        if tok:
            return tok
    return ""
