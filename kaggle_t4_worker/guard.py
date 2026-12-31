#!/usr/bin/env python3
"""Hard-enforced, private cross-project wrapper around the official Kaggle CLI.

Enforces personal Kaggle governance rules in code so no agent or script can bypass:
  * Auth      : Reads token from KAGGLE_ACCESS_TOKEN_FILE (~/.kaggle/access_token)
                or KAGGLE_API_TOKEN. NEVER prints, logs, or embeds secrets.
  * Compute   : Dual T4 ONLY (machine_shape="NvidiaTeslaT4", enable_gpu=True,
                enable_tpu=False). TPU is strictly forbidden. Use --cpu-only
                explicitly when no GPU is needed.
  * Privacy   : is_private=True for all kernels; datasets are always created private
                (no -u/--public).
  * Isolation : Strict allowlist — ONLY `antigravity-*` slugs are touched. Personal
                notebooks are untouchable. New pushes require
                `antigravity-<project-lowercase>-<job>` (<= 50 chars, title == slug,
                `<project>` != "workspace"). Legacy `antigravity-workspace-*` slugs
                are read-only (status/output/files/logs/list/register).
  * Quota     : Warns and blocks GPU push when remaining weekly GPU quota is below
                KAGGLE_GPU_RESERVE_HOURS (default 2.0h) unless --allow-below-reserve
                is passed after explicit user approval.
  * Timeout   : Always passes --timeout <sec> (60..43200, default 1200) on push.
  * Index     : Maintains a Virtual Collection registry at
                ~/.kaggle/antigravity_collections.yaml (Kaggle API has no Collections
                endpoint).
  * Secrets   : Scans code_file / dataset upload directory and refuses to push if
                credential files or token patterns (KGAT_, AIzaSy, hf_, ghp_, sk-,
                PRIVATE KEY) are detected.
"""

from __future__ import annotations

import argparse
import ast
import base64
import csv
import ctypes
import datetime as dt
import fnmatch
import hashlib
import io
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path
from typing import Any

import yaml

# Use isinstance instead of hasattr so Pyright narrows TextIO to TextIOWrapper.
if isinstance(sys.stdout, io.TextIOWrapper):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if isinstance(sys.stderr, io.TextIOWrapper):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

SCRIPT_PATH = Path(__file__).resolve()
_PKG_DIR = SCRIPT_PATH.parent
_PACKAGED_ASSETS = _PKG_DIR / "_assets"
_REPO_ROOT = _PKG_DIR.parent
PLUGIN_ROOT = _REPO_ROOT
ASSETS_DIR = (
    _PACKAGED_ASSETS
    if _PACKAGED_ASSETS.is_dir()
    else (_REPO_ROOT / "skills" / "kaggle-t4-worker" / "assets")
)
ENV_FILE = PLUGIN_ROOT / ".env"
USER_ENV_FILE = Path.home() / ".kaggle" / "antigravity.env"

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
RECEIPT_FILENAME = "_run_result.json"
MANIFEST_FILENAME = "run-manifest.json"
HOST_PROFILE_FILENAME = "antigravity_host_profile.json"
DEFAULT_PROFILE_MAX_AGE_HOURS = 168.0
DEFAULT_SMOKE_MAX_VRAM_PCT = 85.0
DEFAULT_FULL_TIMEOUT_BUFFER = 1.35
DEFAULT_MIN_FULL_TIMEOUT_SEC = 300
MAX_KAGGLE_TIMEOUT_SEC = 43200
DEFAULT_DIAGNOSE_TAIL_LINES = 25
EARLY_CHECK_MIN_SEC = 180
EARLY_CHECK_LONG_SEC = 240
FOLLOWUP_BACKOFF_SEC = 300

# Static heuristics indicating a script intentionally uses multiple GPUs on Dual T4.
MULTI_GPU_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bdevice_map\s*="),
    re.compile(r"\bDistributedDataParallel\b"),
    re.compile(r"\bDataParallel\b"),
    re.compile(r"\btorch\.distributed\b"),
    re.compile(r"\binit_process_group\b"),
    re.compile(r"\btorchrun\b"),
    re.compile(r"\b(?:from|import)\s+accelerate\b"),
    re.compile(r"\baccelerate\s+launch\b"),
    re.compile(r"\bAccelerator\s*\("),
    re.compile(r"\b(?:from|import)\s+deepspeed\b"),
    re.compile(r"\bFullyShardedDataParallel\b"),
    re.compile(r"cuda:1\b"),
    re.compile(r"\btorch\.multiprocessing\b"),
    re.compile(r"\bmp\.spawn\b"),
    re.compile(r"\btensor_parallel_size\b"),
    re.compile(r"\b(?:from|import)\s+vllm\b"),
)

# Structured diagnostic rules ordered by root-cause specificity.
DIAGNOSE_RULES: list[dict[str, Any]] = [
    {
        "code": "CUDA_OOM",
        "category": "gpu_memory",
        "summary": "GPU out of memory on Kaggle Dual T4 (15 GB per GPU).",
        "retryable_after_fix": True,
        "early_fatal": True,
        "patterns": [
            re.compile(r"torch\.(?:cuda\.)?OutOfMemoryError", re.IGNORECASE),
            re.compile(r"CUDA out of memory", re.IGNORECASE),
            re.compile(r"CUBLAS_STATUS_ALLOC_FAILED", re.IGNORECASE),
            re.compile(r"CUDA error:\s*out of memory", re.IGNORECASE),
        ],
        "suggestions": [
            (
                "Reduce batch_size / per_device_train_batch_size and increase "
                "gradient_accumulation_steps."
            ),
            (
                "Enable gradient_checkpointing and/or 4-bit/8-bit quantization "
                "(bitsandbytes)."
            ),
            (
                "Shard large models across both T4 GPUs with device_map='auto' "
                "(2 x 15 GB VRAM) and call torch.cuda.empty_cache()."
            ),
            (
                "Run a short SMOKE_MODE=True check first to verify "
                "peak_vram_pct < 85% via `preflight --from-smoke`."
            ),
        ],
    },
    {
        "code": "SM75_DTYPE_UNSUPPORTED",
        "category": "gpu_compatibility",
        "summary": (
            "Unsupported dtype or kernel for Kaggle Dual T4 Turing architecture "
            "(sm_75)."
        ),
        "retryable_after_fix": True,
        "early_fatal": True,
        "patterns": [
            re.compile(
                r"BFloat16 is only supported on GPUs with compute capability",
                re.IGNORECASE,
            ),
            re.compile(
                r"(?:bfloat16|bf16).{0,40}not supported|"
                r"unsupported.{0,40}(?:bfloat16|bf16)",
                re.IGNORECASE,
            ),
            re.compile(
                r"FlashAttention only supports Ampere GPUs or newer",
                re.IGNORECASE,
            ),
            re.compile(
                r"(?:flash_attn|flash-attn|flash_attention_2).{0,50}"
                r"(?:sm_75|compute capability|not supported|No module named)",
                re.IGNORECASE,
            ),
            re.compile(
                r"No module named ['\"]flash_attn['\"]",
                re.IGNORECASE,
            ),
            re.compile(
                r"(?:sm_75|compute capability\s*7\.5).{0,40}not supported",
                re.IGNORECASE,
            ),
        ],
        "suggestions": [
            (
                "Replace bfloat16 / bf16=True with torch.float16 / fp16=True "
                "(T4 sm_75 lacks native bf16)."
            ),
            (
                "Use capability-aware dtype: torch.bfloat16 if "
                "torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16."
            ),
            (
                "Replace flash_attention_2 / flash_attn with "
                "attn_implementation='sdpa' or 'eager'."
            ),
        ],
    },
    {
        "code": "DISK_LIMIT_20GB",
        "category": "storage",
        "summary": "Exceeded Kaggle /kaggle/working (~20 GB) or container disk quota.",
        "retryable_after_fix": True,
        "early_fatal": True,
        "patterns": [
            re.compile(r"No space left on device", re.IGNORECASE),
            re.compile(r"Disk quota exceeded", re.IGNORECASE),
            re.compile(r"Insufficient disk space", re.IGNORECASE),
            re.compile(r"Errno 28\b", re.IGNORECASE),
        ],
        "suggestions": [
            (
                "Redirect caches and temp files to /tmp (HF_HOME=/tmp/hf_cache, "
                "TMPDIR=/tmp) instead of /kaggle/working."
            ),
            (
                "Limit saved checkpoints (save_total_limit=1 or 2) and delete "
                "intermediate files before final save."
            ),
            (
                "Filter unnecessary model shards/weights when downloading from "
                "HuggingFace (allow_patterns / ignore_patterns)."
            ),
        ],
    },
    {
        "code": "DEP_CONFLICT",
        "category": "environment",
        "summary": (
            "Python package dependency conflict, missing module, or ABI mismatch."
        ),
        "retryable_after_fix": True,
        "early_fatal": False,
        "patterns": [
            re.compile(r"ResolutionImpossible", re.IGNORECASE),
            re.compile(
                r"Cannot install .+ because these package versions have "
                r"conflicting dependencies",
                re.IGNORECASE,
            ),
            re.compile(
                r"pip's dependency resolver does not currently take into account",
                re.IGNORECASE,
            ),
            re.compile(r"ModuleNotFoundError:\s*No module named", re.IGNORECASE),
            re.compile(
                r"ImportError:\s*(?:cannot import name|.+undefined symbol)",
                re.IGNORECASE,
            ),
            re.compile(r"No matching distribution found for", re.IGNORECASE),
            re.compile(
                r"AttributeError:\s*module 'torch' has no attribute",
                re.IGNORECASE,
            ),
        ],
        "suggestions": [
            (
                "Keep Kaggle's preinstalled PyTorch+CUDA; omit "
                "torch/torchvision/torchaudio from --requirements."
            ),
            (
                "Pin compatible upper-level packages via "
                "`init/bundle --requirements <file>` (Tier 1)."
            ),
            (
                "If dependencies still conflict with Kaggle's Python/packages, "
                "isolate them in a /tmp uv venv (Tier 2 in kernel_conventions.md)."
            ),
            (
                "If ModuleNotFoundError refers to a local project module, "
                "package all files with `kaggle_guard.py bundle --src <dir> "
                "--entry <entry>`."
            ),
        ],
    },
    {
        "code": "HARDWARE_GUARD_ABORT",
        "category": "hardware",
        "summary": (
            "Kernel aborted because expected NVIDIA Dual T4 GPU was not attached."
        ),
        "retryable_after_fix": True,
        "early_fatal": True,
        "patterns": [
            re.compile(r"\[ABORT\]\s*No CUDA GPU detected", re.IGNORECASE),
            re.compile(r"\[ABORT\]\s*Expected NVIDIA Tesla T4", re.IGNORECASE),
        ],
        "suggestions": [
            (
                "Verify kernel-metadata.json has enable_gpu=true, "
                "enable_tpu=false, machine_shape='NvidiaTeslaT4'."
            ),
            "Re-push without --cpu-only via `kaggle_guard.py push`.",
        ],
    },
    {
        "code": "SYNTAX_OR_NAME_ERROR",
        "category": "code",
        "summary": "Python syntax, indentation, or undefined name error in job script.",
        "retryable_after_fix": True,
        "early_fatal": True,
        "patterns": [
            re.compile(r"\b(?:SyntaxError|IndentationError|TabError|NameError):"),
        ],
        "suggestions": [
            (
                "Fix the reported line locally and run `python -m py_compile "
                "<script>` plus `kaggle_guard.py validate` before re-pushing."
            ),
        ],
    },
    {
        "code": "AUTH_OR_NETWORK_ERROR",
        "category": "network",
        "summary": (
            "Failed to access remote model/data repository "
            "(auth, gated repo, or network)."
        ),
        "retryable_after_fix": True,
        "early_fatal": False,
        "patterns": [
            re.compile(r"GatedRepoError|RepositoryNotFoundError", re.IGNORECASE),
            re.compile(r"\b(?:401|403)\s+Client Error\b", re.IGNORECASE),
            re.compile(
                r"Temporary failure in name resolution|MaxRetryError|ReadTimeoutError",
                re.IGNORECASE,
            ),
        ],
        "suggestions": [
            (
                "Verify kernel-metadata.json has enable_internet=true "
                "(do not pass --no-internet for HF/GitHub downloads)."
            ),
            (
                "Confirm the HuggingFace/GitHub repo and pinned revision are "
                "public and non-gated."
            ),
        ],
    },
    {
        "code": "CPU_RAM_OOM",
        "category": "system_memory",
        "summary": (
            "Container ran out of host CPU RAM (MemoryError or Linux OOM killer)."
        ),
        "retryable_after_fix": True,
        "early_fatal": True,
        "patterns": [
            re.compile(r"\bMemoryError\b"),
            re.compile(r"Cannot allocate memory", re.IGNORECASE),
            re.compile(r"exit code 137|SIGKILL|Killed\s*$"),
        ],
        "suggestions": [
            (
                "Stream large datasets (`datasets.load_dataset(..., "
                "streaming=True)`) instead of loading all into RAM."
            ),
            (
                "Lower DataLoader num_workers (e.g., 0 or 2) and free unused "
                "objects with `gc.collect()`."
            ),
        ],
    },
    {
        "code": "TIMEOUT_OR_CANCELLED",
        "category": "timeout",
        "summary": "Kernel execution timed out or was cancelled before completion.",
        "retryable_after_fix": True,
        "early_fatal": False,
        "patterns": [
            re.compile(r"Execution timed out|killed due to timeout", re.IGNORECASE),
            re.compile(r"\bTimeoutError\b"),
        ],
        "suggestions": [
            (
                "Run a short SMOKE_MODE=True pass and use "
                "`preflight --from-smoke <receipt>` to auto-compute a buffered "
                "--timeout."
            ),
            (
                "Increase --timeout (up to 43200s / 12h) while keeping "
                "remaining GPU quota >= 2.0h reserve."
            ),
        ],
    },
]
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

ALLOWED_MACHINE_SHAPE = "NvidiaTeslaT4"
MIN_GPU_RESERVE_HOURS = 2.0
MAX_SLUG_LEN = 50
MAX_BUNDLE_COMPRESSED_BYTES = 512 * 1024
MAX_BUNDLE_SCRIPT_BYTES = 1024 * 1024
SECRET_SCAN_CHUNK_BYTES = 1024 * 1024
SECRET_SCAN_OVERLAP_BYTES = 256
BINARY_SNIFF_BYTES = 8192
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

FORBIDDEN_DATASET_FILENAMES = {
    ".env",
    "access_token",
    "kaggle.json",
    "id_rsa",
    "id_ed25519",
    "credentials.json",
    "token.json",
}
FORBIDDEN_DATASET_EXTS = {".pem", ".key", ".p12", ".pfx", ".jks"}
TAR_ARCHIVE_SUFFIXES = (".tar", ".tar.gz", ".tgz", ".tar.bz2", ".tar.xz")

SECRET_PATTERNS = [
    ("Kaggle API token (KGAT_)", re.compile(r"KGAT_[A-Za-z0-9_-]{10,}")),
    ("Google API key (AIzaSy)", re.compile(r"AIzaSy[A-Za-z0-9_-]{20,}")),
    (
        "GitHub token (ghp_/gho_/github_pat_)",
        re.compile(r"(?:ghp_|gho_|github_pat_)[A-Za-z0-9_]{20,}"),
    ),
    ("HuggingFace token (hf_)", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")),
    ("OpenAI/API secret key (sk-)", re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b")),
    ("Anthropic API key (sk-ant-)", re.compile(r"\bsk-ant-[A-Za-z0-9_-]{20,}\b")),
    ("AWS access key (AKIA)", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("Slack token (xox*)", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b")),
    ("Private key block", re.compile(r"BEGIN (?:RSA |EC |DSA |OPENSSH |)PRIVATE KEY")),
]

# High-entropy secret assignment detection (config/code files).
SECRET_ASSIGN_RE = re.compile(
    r"""(?:^|[\s,{])['"]?"""
    r"""([A-Za-z0-9_.-]*(?:api[_-]?key|apikey|secret|token|password|passwd|pwd|"""
    r"""access[_-]?key|private[_-]?key|client[_-]?secret|auth[_-]?key|bearer)"""
    r"""[A-Za-z0-9_.-]*)"""
    r"""['"]?\s*[:=]\s*['"]?([A-Za-z0-9+/=._-]{20,128})['"]?""",
    re.IGNORECASE,
)
HEX_ONLY_RE = re.compile(r"^[0-9a-fA-F]{24,}$")
ENTROPY_PLACEHOLDER_SUBSTRS = (
    "example",
    "placeholder",
    "changeme",
    "your_",
    "your-",
    "dummy",
    "sample",
    "xxxx",
    "000000",
    "12345678",
    "abcdef",
    "localhost",
    "http://",
    "https://",
)
MIN_HEX_ENTROPY_BITS = 3.5
MIN_GENERAL_ENTROPY_BITS = 4.0

EXIT_OK = 0
EXIT_ERR = 1
EXIT_BLOCKED = 2
EXIT_KERNEL_FAILED = 3


class GuardBlocked(Exception):
    """Raised when a hard governance invariant is violated."""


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
        if k:
            vals[k] = v
    return vals


def _parse_reserve_hours(raw: str, source_label: str) -> float:
    try:
        val = float(raw)
    except ValueError as exc:
        raise GuardBlocked(
            f"Invalid KAGGLE_GPU_RESERVE_HOURS from {source_label}: {raw!r}."
        ) from exc
    if not math.isfinite(val):
        raise GuardBlocked(
            f"KAGGLE_GPU_RESERVE_HOURS from {source_label} must be finite "
            f"(got {raw!r})."
        )
    if val < MIN_GPU_RESERVE_HOURS:
        raise GuardBlocked(
            f"KAGGLE_GPU_RESERVE_HOURS from {source_label} ({val:.2f}h) cannot be "
            f"lowered below the hard minimum of {MIN_GPU_RESERVE_HOURS:.2f}h."
        )
    return val


def _resolve_env_file() -> Path:
    """Resolve active `.env` file (override -> repo/plugin `.env` -> user `.kaggle`)."""
    override = os.environ.get("KAGGLE_GUARD_ENV_FILE", "").strip()
    if override:
        return Path(override).expanduser()
    if ENV_FILE.is_file():
        return ENV_FILE
    if USER_ENV_FILE.is_file():
        return USER_ENV_FILE
    return ENV_FILE


def load_config() -> dict[str, Any]:
    """Load guard configuration from plugin `.env` with tamper-proof policy floors."""
    active_env_file = _resolve_env_file()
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
    # Read policy reserve from .env first and only allow env to raise it, never lower.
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
        "venv_dir": Path(
            get("KAGGLE_GUARD_VENV", str(home / ".kaggle" / "antigravity-venv"))
        ).expanduser(),
        "profile_file": Path(
            get(
                "KAGGLE_HOST_PROFILE",
                str(home / ".kaggle" / HOST_PROFILE_FILENAME),
            )
        ).expanduser(),
    }


def _require_username(cfg: dict[str, Any]) -> str:
    username = str(cfg.get("username", "")).strip()
    if username.lower() in PLACEHOLDER_USERNAMES:
        raise GuardBlocked(
            "KAGGLE_USERNAME is not configured in plugin .env. "
            "Run setup.ps1 (Windows) or setup.sh (Linux/macOS), then verify "
            "with `kaggle_guard.py doctor`."
        )
    return username


def _read_active_token(cfg: dict[str, Any]) -> str:
    if cfg["token_direct"]:
        return cfg["token_direct"]
    tf: Path = cfg["token_file"]
    if tf.is_file():
        tok = tf.read_text(encoding="utf-8", errors="replace").strip()
        if tok:
            return tok
    return ""


def _resolve_kaggle_exe(cfg: dict[str, Any]) -> str:
    py_bin_dir = Path(sys.executable).resolve().parent
    candidates = [
        py_bin_dir / ("kaggle.exe" if os.name == "nt" else "kaggle"),
        cfg["venv_dir"] / "Scripts" / "kaggle.exe",
        cfg["venv_dir"] / "bin" / "kaggle",
        PLUGIN_ROOT / ".venv" / "Scripts" / "kaggle.exe",
        PLUGIN_ROOT / ".venv" / "bin" / "kaggle",
    ]
    for c in candidates:
        if c.is_file():
            return str(c)
    found = shutil.which("kaggle")
    if found:
        return found
    raise GuardBlocked(
        f"kaggle CLI not found alongside {sys.executable}, in {cfg['venv_dir']}, "
        "or on PATH. Install via `uv tool install .` (or run setup.ps1 / setup.sh)."
    )


def _child_env(cfg: dict[str, Any]) -> tuple[dict[str, str], str]:
    tok = _read_active_token(cfg)
    if not tok:
        raise GuardBlocked(
            "Kaggle auth token missing. Place your KGAT_ token (UTF-8, no BOM) in "
            f"{cfg['token_file']} or set KAGGLE_API_TOKEN in environment."
        )
    env = os.environ.copy()
    # Provide token directly to child process so custom KAGGLE_ACCESS_TOKEN_FILE
    # always works, while never writing it to disk or stdout.
    env["KAGGLE_API_TOKEN"] = tok
    env.setdefault("PYTHONUTF8", "1")
    return env, tok


def _mask(text: str, token: str) -> str:
    if not text:
        return text
    if token and token in text:
        text = text.replace(token, "[REDACTED_KAGGLE_TOKEN]")
    text = re.sub(r"KGAT_[A-Za-z0-9_-]{8,}", "[REDACTED_KGAT_TOKEN]", text)
    return text


def run_kaggle(
    cfg: dict[str, Any], args: list[str], capture: bool = False
) -> subprocess.CompletedProcess[str]:
    """Run the Kaggle CLI with the active token injected and masked from output."""
    kg = _resolve_kaggle_exe(cfg)
    env, tok = _child_env(cfg)
    # Never allow raw output to leak the token: always capture if masking is requested,
    # and for streaming commands capture+reprint cleanly (most CLI calls are short).
    res = subprocess.run(
        [kg, *args],
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    res.stdout = _mask(res.stdout or "", tok)
    res.stderr = _mask(res.stderr or "", tok)
    if not capture:
        if res.stdout:
            print(res.stdout, end="" if res.stdout.endswith("\n") else "\n")
        if res.stderr:
            print(
                res.stderr,
                end="" if res.stderr.endswith("\n") else "\n",
                file=sys.stderr,
            )
    return res


def sanitize_name(raw: str) -> str:
    """Normalize a raw label into lowercase ASCII kebab-case."""
    s = re.sub(r"[^a-z0-9-]+", "-", raw.lower()).strip("-")
    s = re.sub(r"-{2,}", "-", s)
    return s


def resolve_project(raw: str | None) -> str:
    """Resolve and validate an explicit project slug segment."""
    if not raw or not raw.strip():
        raise GuardBlocked(
            "Explicit --project <project-name> is required "
            "(silent cwd fallback is disabled to prevent cross-project overwrites)."
        )
    proj = sanitize_name(raw)
    if proj in RESERVED_PROJECTS:
        raise GuardBlocked(
            f"Invalid/reserved project name '{proj}' from --project. "
            "Pass a concrete project name (e.g., --project yt-education; "
            "'workspace' is reserved/legacy)."
        )
    return proj


def build_kernel_slug(project: str, job: str) -> str:
    """Build and length-check an `antigravity-<project>-<job>` kernel slug."""
    j = sanitize_name(job)
    if not j:
        raise GuardBlocked("Job name must contain at least one ASCII letter or digit.")
    prefix = f"antigravity-{project}-"
    if j.startswith(prefix):
        slug = j
    elif j.startswith("antigravity-"):
        raise GuardBlocked(
            f"Job slug '{j}' starts with 'antigravity-' for a different project; "
            f"expected prefix '{prefix}'."
        )
    else:
        slug = prefix + j
    if len(slug) > MAX_SLUG_LEN:
        over = len(slug) - MAX_SLUG_LEN
        raise GuardBlocked(
            f"Slug '{slug}' is {len(slug)} chars (max {MAX_SLUG_LEN}). "
            f"Shorten job name by {over} char(s)."
        )
    return slug


def build_dataset_slug(project: str, name: str) -> str:
    """Build and length-check an `antigravity-<project>-data-<name>` dataset slug."""
    n = sanitize_name(name)
    if not n:
        raise GuardBlocked(
            "Dataset name must contain at least one ASCII letter or digit."
        )
    prefix = f"antigravity-{project}-data-"
    slug = n if n.startswith(prefix) else prefix + n
    if len(slug) > MAX_SLUG_LEN:
        over = len(slug) - MAX_SLUG_LEN
        raise GuardBlocked(
            f"Dataset slug '{slug}' is {len(slug)} chars (max {MAX_SLUG_LEN}). "
            f"Shorten name by {over} char(s)."
        )
    return slug


def normalize_read_slug(raw: str, username: str) -> tuple[str, str]:
    """Validate and normalize a read-only kernel reference to `(owner/slug, slug)`."""
    raw = raw.strip()
    if "/" in raw:
        parts = raw.split("/")
        if len(parts) not in (2, 3):
            raise GuardBlocked(
                f"Invalid kernel ref '{raw}'. Expected <owner>/<slug> or <slug>."
            )
        owner, slug = parts[0], parts[1]
        if owner != username:
            raise GuardBlocked(
                f"Refusing to access kernel owned by '{owner}' "
                f"(configured user: '{username}')."
            )
    else:
        slug = raw
    if not slug.startswith("antigravity-"):
        raise GuardBlocked(
            f"Refusing to access personal notebook '{username}/{slug}'. "
            "kaggle_guard ONLY permits slugs starting with 'antigravity-'."
        )
    if not SLUG_RE.match(slug):
        raise GuardBlocked(f"Malformed kernel slug '{slug}'.")
    return f"{username}/{slug}", slug


def _is_forbidden_filename(name: str) -> str | None:
    low = Path(name).name.lower()
    if low in FORBIDDEN_DATASET_FILENAMES or (
        low.startswith(".env.") and low != ".env.example"
    ):
        return "sensitive filename"
    if low.startswith("client_secret") and low.endswith(".json"):
        return "OAuth client secret file"
    if Path(low).suffix in FORBIDDEN_DATASET_EXTS:
        return "key/certificate file"
    return None


def _shannon_entropy(value: str) -> float:
    """Compute Shannon entropy in bits per character for `value`."""
    if not value:
        return 0.0
    counts: dict[str, int] = {}
    for ch in value:
        counts[ch] = counts.get(ch, 0) + 1
    length = float(len(value))
    return -sum((c / length) * math.log2(c / length) for c in counts.values())


def _is_high_entropy_secret_value(value: str) -> tuple[bool, float]:
    """Return `(is_suspicious, entropy)` for a candidate secret assignment value."""
    low = value.lower()
    if any(sub in low for sub in ENTROPY_PLACEHOLDER_SUBSTRS):
        return False, 0.0
    if value.startswith(("/", "./", "../", "~")) or "://" in value:
        return False, 0.0
    entropy = _shannon_entropy(value)
    if HEX_ONLY_RE.match(value):
        return entropy >= MIN_HEX_ENTROPY_BITS, entropy
    has_lower = any(c.islower() for c in value)
    has_upper = any(c.isupper() for c in value)
    has_digit = any(c.isdigit() for c in value)
    has_symbol = any(c in "+/=-_" for c in value)
    alnum_classes = int(has_lower) + int(has_upper) + int(has_digit)
    if alnum_classes < 2 and not (
        alnum_classes >= 1 and has_symbol and len(value) >= 28
    ):
        return False, entropy
    return entropy >= MIN_GENERAL_ENTROPY_BITS, entropy


def _scan_text_chunk(text: str, label_prefix: str, active_token: str) -> None:
    if active_token and active_token in text:
        raise GuardBlocked(
            f"Secret detected in '{label_prefix}': "
            "active Kaggle API token MUST NOT be uploaded!"
        )
    for label, pat in SECRET_PATTERNS:
        if pat.search(text):
            raise GuardBlocked(
                f"Potential secret detected in '{label_prefix}' ({label}). "
                "Remove it before uploading."
            )
    for m in SECRET_ASSIGN_RE.finditer(text):
        key_name, val = m.group(1), m.group(2)
        suspicious, entropy = _is_high_entropy_secret_value(val)
        if suspicious:
            raise GuardBlocked(
                f"High-entropy secret detected in '{label_prefix}' for key "
                f"'{key_name}' (Shannon entropy {entropy:.2f} bits/char). "
                "Move secrets out of code/config before uploading."
            )


def _scan_stream_for_secrets(
    stream: io.BufferedIOBase | Any, label_prefix: str, active_token: str
) -> None:
    """Stream a file/member in overlapping chunks to catch secrets at any size."""
    head = stream.read(BINARY_SNIFF_BYTES)
    if not head:
        return
    # Skip obvious binary payloads (weights/images) while scanning all text formats.
    if b"\x00" in head:
        return
    tail = b""
    chunk = head
    while chunk:
        buf = tail + chunk
        text = buf.decode("utf-8", errors="ignore")
        _scan_text_chunk(text, label_prefix, active_token)
        # Keep trailing overlap bytes so tokens crossing chunk boundaries are caught.
        overlap = max(SECRET_SCAN_OVERLAP_BYTES, len(active_token) + 16)
        tail = buf[-overlap:] if len(buf) > overlap else buf
        chunk = stream.read(SECRET_SCAN_CHUNK_BYTES)


def _is_archive_path(path: Path) -> bool:
    low = path.name.lower()
    return low.endswith(".zip") or low.endswith(TAR_ARCHIVE_SUFFIXES)


def _check_archive_member_name(archive_label: str, member_name: str) -> None:
    norm = member_name.replace("\\", "/")
    parts = [p for p in norm.split("/") if p]
    if norm.startswith("/") or ".." in parts:
        raise GuardBlocked(
            f"Archive path traversal detected in '{archive_label}': {member_name!r}"
        )
    reason = _is_forbidden_filename(member_name)
    if reason:
        raise GuardBlocked(
            f"Forbidden {reason} inside archive '{archive_label}': {member_name}"
        )


def _scan_archive_for_secrets(path: Path, display_name: str, active_token: str) -> None:
    low = path.name.lower()
    try:
        if low.endswith(".zip"):
            with zipfile.ZipFile(path, "r") as zf:
                for info in zf.infolist():
                    if info.is_dir():
                        continue
                    _check_archive_member_name(display_name, info.filename)
                    with zf.open(info, "r") as member:
                        _scan_stream_for_secrets(
                            member,
                            f"{display_name}:{info.filename}",
                            active_token,
                        )
        elif low.endswith(TAR_ARCHIVE_SUFFIXES):
            with tarfile.open(path, "r:*") as tf:
                for info in tf.getmembers():
                    if info.isdir():
                        continue
                    _check_archive_member_name(display_name, info.name)
                    if not info.isfile():
                        raise GuardBlocked(
                            f"Forbidden non-regular member (symlink/device) in "
                            f"archive '{display_name}': {info.name}"
                        )
                    member = tf.extractfile(info)
                    if member is not None:
                        with member:
                            _scan_stream_for_secrets(
                                member,
                                f"{display_name}:{info.name}",
                                active_token,
                            )
    except (zipfile.BadZipFile, tarfile.TarError, OSError) as exc:
        raise GuardBlocked(
            f"Cannot inspect archive '{display_name}' for secrets: {exc}"
        ) from exc


def _scan_file_for_secrets(
    path: Path, active_token: str, display_name: str | None = None
) -> None:
    label = display_name or path.name
    if not path.is_file():
        return
    if _is_archive_path(path):
        _scan_archive_for_secrets(path, label, active_token)
        return
    try:
        with path.open("rb") as fh:
            _scan_stream_for_secrets(fh, label, active_token)
    except OSError as exc:
        # Never skip unreadable files silently; they could contain secrets.
        raise GuardBlocked(f"Cannot read '{label}' for secret scanning: {exc}") from exc


def _assert_no_symlinks_in_path(root: Path, target: Path, label: str) -> None:
    if root.is_symlink():
        raise GuardBlocked(f"Symlink directory is forbidden: {root}")
    cur = root
    try:
        rel_parts = target.relative_to(root).parts
    except ValueError as exc:
        raise GuardBlocked(f"{label} '{target}' escapes '{root}'.") from exc
    for part in rel_parts:
        cur = cur / part
        if cur.is_symlink():
            raise GuardBlocked(f"Symlink is forbidden inside {label}: {cur}")


def _assert_no_symlinks_in_tree(root: Path, skip_dirs: set[str] | None = None) -> None:
    if root.is_symlink():
        raise GuardBlocked(f"Symlink directory is forbidden: {root}")
    skipped = skip_dirs or set()
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dp = Path(dirpath)
        kept_dirs: list[str] = []
        for d in dirnames:
            if d in skipped:
                continue
            cand = dp / d
            if cand.is_symlink():
                raise GuardBlocked(
                    f"Symlink directory is forbidden: {cand.relative_to(root)}"
                )
            kept_dirs.append(d)
        dirnames[:] = kept_dirs
        for f in filenames:
            cand = dp / f
            if cand.is_symlink():
                raise GuardBlocked(
                    f"Symlink file is forbidden: {cand.relative_to(root)}"
                )


def _validate_sources(meta: dict[str, Any], username: str) -> None:
    """Block mounting personal own-account sources outside the `antigravity-` prefix."""
    self_id = str(meta.get("id", "")).strip().lower()
    for kind in ("kernel_sources", "dataset_sources", "model_sources"):
        raw_list = meta.get(kind, [])
        if raw_list is None:
            raw_list = []
        if not isinstance(raw_list, list):
            raise GuardBlocked(f"kernel-metadata.json '{kind}' must be a list.")
        for entry in raw_list:
            if not isinstance(entry, str) or not entry.strip() or "/" not in entry:
                raise GuardBlocked(
                    f"Invalid entry in '{kind}': {entry!r} (expected '<owner>/<slug>')."
                )
            norm_entry = entry.strip()
            owner, slug = norm_entry.split("/", 2)[:2]
            if owner.lower() == username.lower() and (
                not slug.startswith("antigravity-") or not SLUG_RE.match(slug)
            ):
                raise GuardBlocked(
                    f"Refusing to mount personal {kind} '{entry}': "
                    "own-account sources must use the 'antigravity-' prefix."
                )
            if kind == "kernel_sources" and self_id and norm_entry.lower() == self_id:
                raise GuardBlocked(
                    f"Kernel '{meta.get('id')}' cannot mount itself in kernel_sources "
                    "(circular dependency on Kaggle). Create a new stage slug "
                    "(e.g. '<job>-s2') with --resume-from <prev-slug>."
                )
    comp = meta.get("competition_sources", [])
    if comp is not None and (
        not isinstance(comp, list) or not all(isinstance(x, str) for x in comp)
    ):
        raise GuardBlocked(
            "kernel-metadata.json 'competition_sources' must be a list of strings."
        )


def _resolve_resume_source(
    resume_from: str, username: str, target_id: str
) -> tuple[str, str]:
    """Validate `--resume-from <prev-slug>` for mounting prior kernel outputs."""
    prev_ref, prev_slug = normalize_read_slug(resume_from, username)
    if prev_ref.lower() == target_id.lower():
        raise GuardBlocked(
            f"--resume-from '{prev_ref}' cannot match target kernel '{target_id}' "
            "(Kaggle rejects circular kernel_sources). Use a new stage slug "
            "(e.g. '<job>-s2')."
        )
    return prev_ref, prev_slug


def _extract_searchable_code(code_path: Path) -> str:
    """Return combined Python source from a script, bundled ZIP, or notebook."""
    suffix = code_path.suffix.lower()
    if suffix == ".ipynb":
        try:
            nb = json.loads(code_path.read_text(encoding="utf-8", errors="ignore"))
        except (OSError, json.JSONDecodeError):
            return ""
        cells = nb.get("cells") if isinstance(nb, dict) else []
        if not isinstance(cells, list):
            return ""
        parts: list[str] = []
        for cell in cells:
            if isinstance(cell, dict) and cell.get("cell_type") == "code":
                src = cell.get("source", "")
                parts.append("".join(src) if isinstance(src, list) else str(src))
        return "\n".join(parts)

    if suffix != ".py":
        return ""
    try:
        text = code_path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return ""

    # If this is a bundled runner, inspect only the bundled user .py sources
    # inside BUNDLE_B64 so outer wrapper boilerplate cannot mask single-GPU code.
    m = re.search(r"BUNDLE_B64\s*=\s*\((.*?)\)", text, re.DOTALL)
    if not m:
        return text
    b64_chunks = re.findall(r'"([A-Za-z0-9+/=]+)"', m.group(1))
    if not b64_chunks:
        return text
    bundled_sources: list[str] = []
    try:
        raw_zip = base64.b64decode("".join(b64_chunks).encode("ascii"))
        with zipfile.ZipFile(io.BytesIO(raw_zip), "r") as zf:
            for info in zf.infolist():
                if not info.is_dir() and info.filename.lower().endswith(".py"):
                    bundled_sources.append(
                        zf.read(info).decode("utf-8", errors="ignore")
                    )
    except (ValueError, zipfile.BadZipFile, OSError):
        return text
    return "\n".join(bundled_sources) if bundled_sources else text


def _check_dual_t4_utilization(meta: dict[str, Any], code_path: Path) -> str | None:
    """Return a non-blocking warning if Dual T4 is enabled without multi-GPU usage."""
    if not meta.get("enable_gpu") or meta.get("machine_shape") != ALLOWED_MACHINE_SHAPE:
        return None
    source = _extract_searchable_code(code_path)
    if not source:
        return None
    if any(pat.search(source) for pat in MULTI_GPU_PATTERNS):
        return None
    return (
        f"Dual T4 (2x15GB) is enabled, but '{code_path.name}' shows no multi-GPU "
        "usage (torchrun/accelerate/DDP/device_map='balanced'). 50% of GPU "
        "capacity may sit idle; consider `init --template dual-t4` or sharding."
    )


def _check_no_sibling_imports(job_dir: Path, code_path: Path) -> None:
    """Ensure a Python kernel `code_file` is self-contained (no sibling imports)."""
    if code_path.suffix.lower() != ".py":
        return
    try:
        src = code_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise GuardBlocked(f"Cannot read code_file '{code_path.name}': {exc}") from exc
    try:
        tree = ast.parse(src, filename=str(code_path))
    except SyntaxError as exc:
        raise GuardBlocked(
            f"Syntax error in '{code_path.name}' at line {exc.lineno}: {exc.msg}"
        ) from exc

    siblings: set[str] = set()
    for p in job_dir.iterdir():
        if p == code_path:
            continue
        if p.is_file() and p.suffix == ".py":
            siblings.add(p.stem)
        elif p.is_dir() and (p / "__init__.py").is_file():
            siblings.add(p.name)

    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            if node.level > 0:
                raise GuardBlocked(
                    f"'{code_path.name}' line {node.lineno} uses a relative import; "
                    "Kaggle only uploads code_file, so use `bundle` for multi-file "
                    "projects."
                )
            if node.module:
                top = node.module.split(".", 1)[0]
                if top in siblings:
                    raise GuardBlocked(
                        f"'{code_path.name}' line {node.lineno} imports sibling "
                        f"module '{top}'; Kaggle only uploads code_file. "
                        "Use `bundle` for multi-file projects."
                    )
        elif isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".", 1)[0]
                if top in siblings:
                    raise GuardBlocked(
                        f"'{code_path.name}' line {node.lineno} imports sibling "
                        f"module '{top}'; Kaggle only uploads code_file. "
                        "Use `bundle` for multi-file projects."
                    )


def _check_no_cross_project_collision(
    cfg: dict[str, Any], project: str, slug: str, kind: str
) -> None:
    """Block reusing a slug already registered under a different project collection."""
    data = _load_index(cfg)
    colls = data.get("collections") or {}
    key = "notebooks" if kind == "notebook" else "datasets"
    for cname, cinfo in colls.items():
        if not isinstance(cinfo, dict):
            continue
        owner_project = cinfo.get("project")
        if owner_project == project:
            continue
        for item in cinfo.get(key) or []:
            if isinstance(item, dict) and item.get("slug") == slug:
                raise GuardBlocked(
                    f"Cross-project collision: {kind} slug '{slug}' is already "
                    f"registered under collection '{cname}' "
                    f"(project '{owner_project}'), not '{project}'."
                )


def validate_kernel_dir(
    job_dir: Path,
    cfg: dict[str, Any],
    project: str,
    cpu_only: bool = False,
) -> dict[str, Any]:
    """Validate kernel metadata invariants, imports, symlinks, and secrets."""
    raw_job_dir = job_dir
    if raw_job_dir.is_symlink():
        raise GuardBlocked(f"Job directory must not be a symlink: {raw_job_dir}")
    job_dir = raw_job_dir.resolve()
    if not job_dir.is_dir():
        raise GuardBlocked(f"Job directory does not exist: {job_dir}")
    meta_path = job_dir / "kernel-metadata.json"
    _assert_no_symlinks_in_path(job_dir, meta_path, "kernel-metadata.json")
    if not meta_path.is_file():
        raise GuardBlocked(f"Missing kernel-metadata.json in {job_dir}")
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise GuardBlocked(f"Invalid JSON in {meta_path}: {exc}") from exc
    if not isinstance(meta, dict):
        raise GuardBlocked("kernel-metadata.json must be a JSON object.")

    username = _require_username(cfg)
    kid = meta.get("id", "")
    if not isinstance(kid, str) or "/" not in kid:
        raise GuardBlocked("kernel-metadata.json 'id' must be '<username>/<slug>'.")
    owner, slug = kid.split("/", 1)
    if owner != username:
        raise GuardBlocked(
            f"Owner mismatch: id owner is '{owner}', expected '{username}'."
        )
    if not SLUG_RE.match(slug):
        raise GuardBlocked(
            f"Slug '{slug}' must be lowercase ASCII kebab-case ([a-z0-9-])."
        )
    if len(slug) > MAX_SLUG_LEN:
        raise GuardBlocked(f"Slug '{slug}' is {len(slug)} chars (max {MAX_SLUG_LEN}).")
    if not slug.startswith("antigravity-"):
        raise GuardBlocked(
            f"Refusing to push '{kid}': slug must start with 'antigravity-' "
            "to protect personal notebooks."
        )
    if slug.startswith("antigravity-workspace-"):
        raise GuardBlocked(
            f"Refusing to push to legacy slug '{kid}'. "
            "Use per-project naming: antigravity-<project>-<job>."
        )
    proj = resolve_project(project)
    expected_prefix = f"antigravity-{proj}-"
    if not slug.startswith(expected_prefix) or len(slug) <= len(expected_prefix):
        raise GuardBlocked(
            f"Slug '{slug}' does not match project prefix '{expected_prefix}<job>'."
        )
    _check_no_cross_project_collision(cfg, proj, slug, "notebook")

    title = meta.get("title")
    if title != slug:
        raise GuardBlocked(
            f"kernel-metadata.json 'title' ({title!r}) MUST equal slug ({slug!r}); "
            "otherwise Kaggle returns HTTP 400."
        )

    if meta.get("is_private") is not True:
        raise GuardBlocked("kernel-metadata.json 'is_private' MUST be boolean true.")
    if meta.get("enable_tpu") is not False:
        raise GuardBlocked(
            "TPU is strictly forbidden: 'enable_tpu' MUST be explicitly boolean false."
        )

    _validate_sources(meta, username)

    if cpu_only:
        if meta.get("enable_gpu") is not False:
            raise GuardBlocked("--cpu-only requires 'enable_gpu' to be boolean false.")
        if meta.get("machine_shape") not in (None, ""):
            raise GuardBlocked(
                "--cpu-only forbids setting 'machine_shape' "
                f"(got {meta.get('machine_shape')!r})."
            )
    else:
        if meta.get("enable_gpu") is not True:
            raise GuardBlocked(
                "GPU runs require 'enable_gpu': true "
                "(or pass --cpu-only explicitly for CPU jobs)."
            )
        shape = meta.get("machine_shape")
        if shape != ALLOWED_MACHINE_SHAPE:
            raise GuardBlocked(
                f"Invalid machine_shape {shape!r}. "
                f"ONLY '{ALLOWED_MACHINE_SHAPE}' (Dual T4) is allowed."
            )

    code_file = meta.get("code_file", "")
    if not isinstance(code_file, str) or not code_file.strip():
        raise GuardBlocked("kernel-metadata.json missing 'code_file'.")
    raw_code_path = job_dir / code_file
    _assert_no_symlinks_in_path(job_dir, raw_code_path, "code_file")
    code_path = raw_code_path.resolve()
    try:
        code_path.relative_to(job_dir)
    except ValueError as exc:
        raise GuardBlocked(f"code_file '{code_file}' escapes job directory.") from exc
    if not code_path.is_file():
        raise GuardBlocked(f"code_file not found: {code_path}")

    _check_no_sibling_imports(job_dir, code_path)

    active_tok = _read_active_token(cfg)
    _scan_file_for_secrets(meta_path, active_tok, display_name="kernel-metadata.json")
    _scan_file_for_secrets(code_path, active_tok, display_name=code_file)

    return meta


def _parse_duration_hours(token: str) -> float | None:
    t = token.strip().lower()
    m = re.match(r"^([0-9]+(?:\.[0-9]+)?)\s*([hms])$", t)
    if not m:
        return None
    val = float(m.group(1))
    unit = m.group(2)
    if unit == "h":
        return val
    if unit == "m":
        return val / 60.0
    if unit == "s":
        return val / 3600.0
    return None


def fetch_quota(cfg: dict[str, Any]) -> dict[str, Any]:
    """Fetch and parse weekly Kaggle GPU/TPU quota against the reserve buffer."""
    res = run_kaggle(cfg, ["quota"], capture=True)
    if res.returncode != 0:
        detail = res.stderr.strip() or res.stdout.strip()
        raise RuntimeError(f"kaggle quota failed (exit {res.returncode}): {detail}")
    info: dict[str, Any] = {
        "gpu_used_h": None,
        "gpu_remaining_h": None,
        "gpu_total_h": None,
        "tpu_used_h": None,
        "tpu_remaining_h": None,
        "tpu_total_h": None,
        "refresh_at": None,
        "reserve_hours": cfg["reserve_hours"],
        "below_reserve": False,
        "raw": res.stdout.strip(),
    }
    for line in res.stdout.splitlines():
        parts = line.split()
        if len(parts) >= 5 and parts[0].upper() in ("GPU", "TPU"):
            kind = parts[0].lower()
            info[f"{kind}_used_h"] = _parse_duration_hours(parts[1])
            info[f"{kind}_remaining_h"] = _parse_duration_hours(parts[2])
            info[f"{kind}_total_h"] = _parse_duration_hours(parts[3])
            info["refresh_at"] = parts[4]
    if info["gpu_remaining_h"] is not None:
        info["below_reserve"] = info["gpu_remaining_h"] < cfg["reserve_hours"]
    return info


def _load_index(cfg: dict[str, Any]) -> dict[str, Any]:
    idx_path: Path = cfg["index_file"]
    if idx_path.is_file():
        data = yaml.safe_load(idx_path.read_text(encoding="utf-8")) or {}
        if isinstance(data, dict):
            data.setdefault("schema_version", 1)
            data.setdefault("username", cfg["username"])
            data.setdefault("collections", {})
            return data
    return {
        "schema_version": 1,
        "username": cfg["username"],
        "note": (
            "Virtual Collections index for Antigravity "
            "(Kaggle API has no Collections/Lists endpoint)."
        ),
        "collections": {},
    }


def _save_index(cfg: dict[str, Any], data: dict[str, Any]) -> None:
    idx_path: Path = cfg["index_file"]
    idx_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = idx_path.with_suffix(".yaml.tmp")
    tmp.write_text(
        yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
    os.replace(tmp, idx_path)


def _ensure_collection(
    data: dict[str, Any], project: str, workspace_path: str | None = None
) -> dict[str, Any]:
    coll_name = f"antigravity-{project}"
    colls = data.setdefault("collections", {})
    entry = colls.setdefault(
        coll_name,
        {
            "project": project,
            "slug_prefix": f"antigravity-{project}-",
            "workspace_path": workspace_path or "",
            "kaggle_search_url": f"https://www.kaggle.com/work/code?search=antigravity-{project}-",
            "kaggle_collections_url": "https://www.kaggle.com/work/collections",
            "notebooks": [],
            "datasets": [],
        },
    )
    if workspace_path and not entry.get("workspace_path"):
        entry["workspace_path"] = workspace_path
    return entry


def record_notebook(
    cfg: dict[str, Any],
    project: str,
    slug: str,
    local_dir: str = "",
    machine_shape: str = ALLOWED_MACHINE_SHAPE,
    sources: list[str] | None = None,
    purpose: str = "",
    legacy: bool = False,
    repro: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Add or update a notebook entry inside the Virtual Collections index."""
    data = _load_index(cfg)
    coll = _ensure_collection(data, project, workspace_path=str(Path.cwd()))
    nbs: list[dict[str, Any]] = coll.setdefault("notebooks", [])
    now = dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    rec: dict[str, Any] = {
        "slug": slug,
        "id": f"{cfg['username']}/{slug}",
        "url": f"https://www.kaggle.com/code/{cfg['username']}/{slug}",
        "machine_shape": machine_shape,
        "local_dir": local_dir,
        "purpose": purpose,
        "sources": sources or [],
        "legacy": legacy,
        "last_updated_utc": now,
    }
    if repro:
        for k, v in repro.items():
            if v is not None and v != "":
                rec[k] = v
    for i, existing in enumerate(nbs):
        if existing.get("slug") == slug:
            if not purpose and existing.get("purpose"):
                rec["purpose"] = existing["purpose"]
            if not sources and existing.get("sources"):
                rec["sources"] = existing["sources"]
            if not local_dir and existing.get("local_dir"):
                rec["local_dir"] = existing["local_dir"]
            nbs[i] = rec
            break
    else:
        nbs.append(rec)
    _save_index(cfg, data)
    return coll


def record_dataset(
    cfg: dict[str, Any],
    project: str,
    slug: str,
    local_dir: str = "",
    purpose: str = "",
) -> dict[str, Any]:
    """Add or update a private dataset entry inside the Virtual Collections index."""
    data = _load_index(cfg)
    coll = _ensure_collection(data, project, workspace_path=str(Path.cwd()))
    dss: list[dict[str, Any]] = coll.setdefault("datasets", [])
    now = dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    rec = {
        "slug": slug,
        "id": f"{cfg['username']}/{slug}",
        "url": f"https://www.kaggle.com/datasets/{cfg['username']}/{slug}",
        "local_dir": local_dir,
        "purpose": purpose,
        "last_updated_utc": now,
    }
    for i, existing in enumerate(dss):
        if existing.get("slug") == slug:
            dss[i] = rec
            break
    else:
        dss.append(rec)
    _save_index(cfg, data)
    return coll


def _parse_requirements_file(
    req_path: Path, allow_torch_override: bool, active_token: str
) -> list[str]:
    """Parse and validate a pinned requirements file for Kaggle jobs."""
    if req_path.is_symlink():
        raise GuardBlocked(f"Requirements file must not be a symlink: {req_path}")
    rp = req_path.resolve()
    if not rp.is_file():
        raise GuardBlocked(f"Requirements file not found: {rp}")
    _scan_file_for_secrets(rp, active_token, display_name=rp.name)

    specs: list[str] = []
    for lineno, raw in enumerate(rp.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        if line.startswith("-"):
            raise GuardBlocked(
                f"Requirements line {lineno} ('{line}') uses pip flags; list only "
                "explicit package specs (e.g. 'transformers==4.49.0')."
            )
        pkg_match = re.match(r"^([A-Za-z0-9_.-]+)", line)
        if not pkg_match:
            raise GuardBlocked(
                f"Malformed package spec at {rp.name}:{lineno}: {line!r}"
            )
        pkg_norm = pkg_match.group(1).lower().replace("_", "-")
        if pkg_norm in PROTECTED_TORCH_PACKAGES and not allow_torch_override:
            raise GuardBlocked(
                f"Refusing to override Kaggle CUDA package '{pkg_norm}' "
                f"({rp.name}:{lineno}). Keep Kaggle's preinstalled PyTorch+CUDA, "
                "or pass --allow-torch-override explicitly."
            )
        specs.append(line)
    return specs


def _load_starter_template(
    slug: str,
    cpu_only: bool,
    pinned_packages: list[str] | None = None,
    template: str = "gpu-t4",
    resume_slug: str = "",
) -> str:
    if cpu_only:
        tpl_name = "job_cpu.py"
    elif template == "dual-t4":
        tpl_name = "job_gpu_dual_t4_ddp.py"
    else:
        tpl_name = "job_gpu_t4.py"
    tpl_path = ASSETS_DIR / tpl_name
    if not tpl_path.is_file():
        raise GuardBlocked(f"Starter template missing: {tpl_path}")
    content = (
        tpl_path.read_text(encoding="utf-8")
        .replace("__JOB_SLUG__", slug)
        .replace("__RESUME_KERNEL_SLUG__", resume_slug)
    )
    pkgs = pinned_packages or []
    replacement = f"PINNED_PACKAGES: list[str] = {json.dumps(pkgs)}"
    return content.replace(PINNED_PACKAGES_MARKER, replacement)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(SECRET_SCAN_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def _extract_bundle_sha256(code_path: Path) -> str | None:
    if code_path.suffix.lower() != ".py":
        return None
    text = code_path.read_text(encoding="utf-8", errors="ignore")
    m = re.search(r'^BUNDLE_SHA256\s*=\s*"([0-9a-f]{64})"', text, re.MULTILINE)
    return m.group(1) if m else None


def _collect_git_context(cwd: Path) -> dict[str, Any]:
    git_exe = shutil.which("git")
    if not git_exe:
        return {}
    try:
        top = subprocess.run(
            [git_exe, "rev-parse", "--show-toplevel"],
            cwd=cwd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if top.returncode != 0:
            return {}
        commit = subprocess.run(
            [git_exe, "rev-parse", "HEAD"],
            cwd=cwd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        status = subprocess.run(
            [git_exe, "status", "--porcelain"],
            cwd=cwd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        remote = subprocess.run(
            [git_exe, "remote", "get-url", "origin"],
            cwd=cwd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        remote_url = remote.stdout.strip() if remote.returncode == 0 else None
        # Strip embedded credentials from remote URLs before displaying.
        if remote_url and "@" in remote_url and "://" in remote_url:
            scheme, rest = remote_url.split("://", 1)
            if "@" in rest.split("/", 1)[0]:
                remote_url = f"{scheme}://{rest.split('@', 1)[1]}"
        return {
            "repo_root": top.stdout.strip(),
            "git_commit": commit.stdout.strip() if commit.returncode == 0 else None,
            "git_dirty": bool(status.stdout.strip())
            if status.returncode == 0
            else None,
            "git_remote": remote_url,
        }
    except OSError:
        return {}


def _parse_kernel_status(raw: str) -> dict[str, str]:
    text = (raw or "").strip()
    upper = text.upper()
    if "ERROR" in upper or "FAILED" in upper:
        state = "ERROR"
    elif "CANCEL" in upper:
        state = "CANCELLED"
    elif "COMPLETE" in upper:
        state = "COMPLETE"
    elif "RUNNING" in upper:
        state = "RUNNING"
    elif "QUEUED" in upper or "PENDING" in upper:
        state = "QUEUED"
    else:
        state = "UNKNOWN"
    return {"state": state, "raw": text}


def _verify_run_receipt(out_dir: Path, allow_failed: bool) -> int:
    receipt_path = out_dir / RECEIPT_FILENAME
    if not receipt_path.is_file():
        print(
            f"[WARN] No {RECEIPT_FILENAME} receipt found in outputs; "
            "output integrity not verified."
        )
        return EXIT_OK
    try:
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        msg = f"[FAILED] Invalid {RECEIPT_FILENAME}: {exc}"
        print(msg, file=sys.stderr)
        return EXIT_OK if allow_failed else EXIT_KERNEL_FAILED
    if not isinstance(receipt, dict):
        print(f"[FAILED] {RECEIPT_FILENAME} must be a JSON object.", file=sys.stderr)
        return EXIT_OK if allow_failed else EXIT_KERNEL_FAILED

    if receipt.get("status") != "ok":
        err_type = receipt.get("error_type", "UnknownError")
        err_msg = receipt.get("error_message", "(no error message)")
        print(
            f"[FAILED] Job receipt status={receipt.get('status')!r}: "
            f"{err_type}: {err_msg}",
            file=sys.stderr,
        )
        return EXIT_OK if allow_failed else EXIT_KERNEL_FAILED

    outputs = receipt.get("outputs")
    if not isinstance(outputs, list):
        print(
            f"[FAILED] {RECEIPT_FILENAME} 'outputs' must be a list.",
            file=sys.stderr,
        )
        return EXIT_OK if allow_failed else EXIT_KERNEL_FAILED

    root = out_dir.resolve()
    errors: list[str] = []
    for item in outputs:
        if not isinstance(item, dict) or not isinstance(item.get("path"), str):
            errors.append(f"Malformed output entry: {item!r}")
            continue
        rel = item["path"]
        target = (root / rel).resolve()
        try:
            target.relative_to(root)
        except ValueError:
            errors.append(f"Output path escapes download dir: {rel!r}")
            continue
        if not target.is_file():
            errors.append(f"Missing output file listed in receipt: {rel}")
            continue
        expected_size = item.get("size_bytes")
        actual_size = target.stat().st_size
        if expected_size is not None and actual_size != expected_size:
            errors.append(
                f"Size mismatch for {rel}: expected {expected_size}, got {actual_size}"
            )
            continue
        expected_sha = item.get("sha256")
        if expected_sha is not None:
            actual_sha = _sha256_file(target)
            if actual_sha != expected_sha:
                errors.append(
                    f"SHA-256 mismatch for {rel}: "
                    f"expected {expected_sha}, got {actual_sha}"
                )

    if errors:
        for err in errors:
            print(f"[FAILED] {err}", file=sys.stderr)
        return EXIT_OK if allow_failed else EXIT_KERNEL_FAILED

    print(
        f"[VERIFIED] Receipt {RECEIPT_FILENAME}: status=ok, "
        f"{len(outputs)} output file(s) matched size & SHA-256."
    )
    return EXIT_OK


def _parse_gitignore_file(
    gitignore_path: Path, base_rel: str
) -> list[tuple[str, bool, bool, bool, str]]:
    """Parse a `.gitignore` file into `(base_rel, negated, dir_only, anchored, pat)`."""
    rules: list[tuple[str, bool, bool, bool, str]] = []
    if not gitignore_path.is_file():
        return rules
    for raw in gitignore_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        negated = line.startswith("!")
        if negated:
            line = line[1:].strip()
            if not line:
                continue
        dir_only = line.endswith("/")
        if dir_only:
            line = line.rstrip("/")
        anchored = line.startswith("/") or ("/" in line)
        pattern = line.lstrip("/")
        if pattern:
            rules.append((base_rel, negated, dir_only, anchored, pattern))
    return rules


def _match_gitignore_pattern(
    sub_rel: str, is_dir: bool, dir_only: bool, anchored: bool, pattern: str
) -> bool:
    if dir_only and not is_dir:
        return False
    if anchored:
        if "**/" in pattern:
            suffix_pat = pattern.split("**/", 1)[1]
            if fnmatch.fnmatch(sub_rel, suffix_pat):
                return True
        return fnmatch.fnmatch(sub_rel, pattern)
    return fnmatch.fnmatch(Path(sub_rel).name, pattern)


def _is_gitignored(
    rel_posix: str,
    is_dir: bool,
    rules: list[tuple[str, bool, bool, bool, str]],
) -> bool:
    """Evaluate ordered `.gitignore` rules (last matching rule wins)."""
    ignored = False
    for base_rel, negated, dir_only, anchored, pattern in rules:
        if base_rel:
            if rel_posix == base_rel or not rel_posix.startswith(base_rel + "/"):
                continue
            sub_rel = rel_posix[len(base_rel) + 1 :]
        else:
            sub_rel = rel_posix
        if _match_gitignore_pattern(sub_rel, is_dir, dir_only, anchored, pattern):
            ignored = not negated
    return ignored


def _build_versioned_dataset_slug(project: str, job: str, hash8: str) -> str:
    """Build a <= 50-char private dataset slug with an 8-char bundle hash."""
    prefix = f"antigravity-{project}-data-"
    suffix = f"-{hash8}"
    max_job_len = MAX_SLUG_LEN - len(prefix) - len(suffix)
    if max_job_len < 1:
        raise GuardBlocked(
            f"Project '{project}' is too long to construct a versioned dataset slug "
            f"(max {MAX_SLUG_LEN} chars)."
        )
    job_clean = sanitize_name(job)
    if job_clean.startswith(f"antigravity-{project}-"):
        job_clean = job_clean[len(f"antigravity-{project}-") :]
    job_part = (job_clean[:max_job_len].rstrip("-")) or "src"
    return build_dataset_slug(project, f"{job_part}{suffix}")


def _build_bundle_zip(
    src_dir: Path,
    active_token: str,
    *,
    respect_gitignore: bool = True,
    allow_oversized: bool = False,
    project: str = "",
    job: str = "",
) -> tuple[bytes, list[str], list[tuple[str, int]]]:
    """Build a deterministic ZIP of `src_dir` after ignore, symlink & secret checks."""
    if src_dir.is_symlink():
        raise GuardBlocked(f"Bundle source directory must not be a symlink: {src_dir}")
    src_root = src_dir.resolve()
    if not src_root.is_dir():
        raise GuardBlocked(f"Bundle source directory does not exist: {src_root}")

    rules: list[tuple[str, bool, bool, bool, str]] = []
    if respect_gitignore:
        rules.extend(_parse_gitignore_file(src_root / ".gitignore", ""))

    collected: list[tuple[str, Path, int]] = []
    for dirpath, dirnames, filenames in os.walk(src_root, followlinks=False):
        dp = Path(dirpath)
        rel_dir = "" if dp == src_root else dp.relative_to(src_root).as_posix()
        if respect_gitignore and rel_dir:
            rules.extend(_parse_gitignore_file(dp / ".gitignore", rel_dir))

        kept_dirs: list[str] = []
        for d in sorted(dirnames):
            if d in BUNDLE_EXCLUDED_DIRS:
                continue
            cand_dir = dp / d
            cand_rel = f"{rel_dir}/{d}" if rel_dir else d
            if respect_gitignore and _is_gitignored(cand_rel, True, rules):
                continue
            if cand_dir.is_symlink():
                raise GuardBlocked(f"Symlink directory is forbidden: {cand_rel}")
            kept_dirs.append(d)
        dirnames[:] = kept_dirs

        for fname in sorted(filenames):
            if fname == ".gitignore":
                continue
            fpath = dp / fname
            if fpath.suffix.lower() in BUNDLE_EXCLUDED_EXTS:
                continue
            rel = fpath.relative_to(src_root).as_posix()
            if respect_gitignore and _is_gitignored(rel, False, rules):
                continue
            if fpath.is_symlink():
                raise GuardBlocked(f"Symlink file is forbidden: {rel}")
            reason = _is_forbidden_filename(fname)
            if reason:
                raise GuardBlocked(
                    f"Forbidden {reason} inside bundle source dir: {rel}"
                )
            _scan_file_for_secrets(fpath, active_token, display_name=rel)
            collected.append((rel, fpath, fpath.stat().st_size))

    if not collected:
        raise GuardBlocked(f"No files found to bundle inside {src_root}.")

    collected.sort(key=lambda item: item[0])
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel, fpath, _ in collected:
            zi = zipfile.ZipInfo(filename=rel, date_time=BUNDLE_FIXED_DT)
            zi.compress_type = zipfile.ZIP_DEFLATED
            zi.external_attr = 0o644 << 16
            zf.writestr(zi, fpath.read_bytes())
    payload = buf.getvalue()
    largest = sorted(
        ((rel, sz) for rel, _, sz in collected), key=lambda p: p[1], reverse=True
    )

    if len(payload) > MAX_BUNDLE_COMPRESSED_BYTES and not allow_oversized:
        hash8 = hashlib.sha256(payload).hexdigest()[:8]
        top_str = ", ".join(f"{rel} ({sz / 1024:.1f} KB)" for rel, sz in largest[:5])
        ds_hint = (
            _build_versioned_dataset_slug(project, job or "bundle", hash8)
            if project
            else f"antigravity-<project>-data-src-{hash8}"
        )
        git_ctx = _collect_git_context(src_root)
        if git_ctx.get("git_commit"):
            remote_str = git_ctx.get("git_remote") or "<public-repo-url>"
            git_hint = (
                f"Option 2 (public repo): git clone {remote_str} /tmp/repo && "
                f"git -C /tmp/repo checkout {git_ctx['git_commit']}"
            )
        else:
            git_hint = (
                "Option 2 (public repo): git clone <repo-url> /tmp/repo && "
                "git -C /tmp/repo checkout <pinned-commit-sha>"
            )
        raise GuardBlocked(
            f"Compressed bundle is {len(payload)} bytes "
            f"(max {MAX_BUNDLE_COMPRESSED_BYTES} bytes / 512 KB). "
            f"Largest files: {top_str}. "
            f"Option 1 (private versioned dataset '{ds_hint}'): re-run `bundle` "
            "with `--overflow-dataset-dir <ds_dir>` to stage the versioned private "
            "dataset + lightweight run.py (then ask approval & run `dataset-create`). "
            f"{git_hint}"
        )
    return payload, [rel for rel, _, _ in collected], largest


def _validate_bundle_entry(entry: str, included_files: list[str]) -> str:
    entry = entry.strip()
    if not entry:
        raise GuardBlocked("--entry must be a relative .py path or 'pkg.mod:func'.")
    if ":" in entry:
        mod_name, func_name = entry.split(":", 1)
        if not mod_name or not func_name:
            raise GuardBlocked(
                f"Invalid callable entry '{entry}' (expected 'pkg.mod:func')."
            )
        rel_mod = mod_name.replace(".", "/")
        if (
            f"{rel_mod}.py" not in included_files
            and f"{rel_mod}/__init__.py" not in included_files
        ):
            raise GuardBlocked(
                f"Entry module '{mod_name}' not found among bundled files."
            )
        return "callable"
    norm = entry.replace("\\", "/").lstrip("./")
    if norm not in included_files or not norm.endswith(".py"):
        raise GuardBlocked(f"Entry script '{entry}' not found among bundled .py files.")
    return "script"


def _render_bundle_runner(
    slug: str,
    entry: str,
    entry_kind: str,
    bundle_sha256: str,
    payload_b64: str,
    cpu_only: bool,
    pinned_packages: list[str] | None = None,
    resume_slug: str = "",
    dataset_bundle: tuple[str, str] | None = None,
) -> str:
    norm_entry = entry.replace("\\", "/").lstrip("./")
    pkgs_json = json.dumps(pinned_packages or [])
    if dataset_bundle is not None:
        ds_slug, ds_zip_name = dataset_bundle
        payload_const = (
            f'BUNDLE_DATASET_SLUG = "{ds_slug}"\n'
            f'BUNDLE_ZIP_NAME = "{ds_zip_name}"\n'
            'BUNDLE_B64 = ""'
        )
        load_raw_block = """
def _load_bundle_bytes() -> bytes:
    base = Path(
        os.environ.get("AG_BUNDLE_DATASET_DIR", f"/kaggle/input/{BUNDLE_DATASET_SLUG}")
    )
    zpath = base / BUNDLE_ZIP_NAME
    if not zpath.is_file():
        raise FileNotFoundError(
            f"Mounted bundle archive not found: {zpath}. "
            "Verify dataset_sources includes the private versioned bundle dataset."
        )
    return zpath.read_bytes()
"""
    else:
        b64_lines = "\n".join(
            f'    "{payload_b64[i : i + 76]}"' for i in range(0, len(payload_b64), 76)
        )
        payload_const = (
            'BUNDLE_DATASET_SLUG = ""\n'
            'BUNDLE_ZIP_NAME = ""\n'
            f"BUNDLE_B64 = (\n{b64_lines}\n)"
        )
        load_raw_block = """
def _load_bundle_bytes() -> bytes:
    return base64.b64decode(BUNDLE_B64.encode("ascii"))
"""
    gpu_block = (
        """
def _check_hardware() -> dict[str, Any]:
    return {
        "kind": "CPU",
        "platform": platform.platform(),
        "python": platform.python_version(),
    }
"""
        if cpu_only
        else """
def _check_hardware() -> dict[str, Any]:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError(
            "[ABORT] No CUDA GPU detected! Rules require NVIDIA Dual T4."
        )
    count = torch.cuda.device_count()
    devices = [
        {
            "index": i,
            "name": torch.cuda.get_device_name(i),
            "capability": (
                f"sm_{torch.cuda.get_device_capability(i)[0]}"
                f"{torch.cuda.get_device_capability(i)[1]}"
            ),
            "vram_gb": round(
                torch.cuda.get_device_properties(i).total_memory / (1024**3), 2
            ),
        }
        for i in range(count)
    ]
    if not any("T4" in d["name"] for d in devices):
        raise RuntimeError(f"[ABORT] Expected NVIDIA Tesla T4, got: {devices}")
    return {
        "kind": "NvidiaTeslaT4",
        "devices": devices,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "python": platform.python_version(),
    }
"""
    )
    script = f'''"""{slug} — Self-contained bundled Antigravity Kaggle job."""

from __future__ import annotations

import base64
import datetime as dt
import hashlib
import importlib
import importlib.metadata
import io
import json
import os
import platform
import runpy
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
import zipfile
from pathlib import Path
from typing import Any

JOB_SLUG = "{slug}"
BUNDLE_SHA256 = "{bundle_sha256}"
ENTRY = "{norm_entry}"
ENTRY_KIND = "{entry_kind}"
RESUME_KERNEL_SLUG = "{resume_slug}"
PINNED_PACKAGES: list[str] = {pkgs_json}
SNAPSHOT_PACKAGES = (
    "torch",
    "torchvision",
    "torchaudio",
    "transformers",
    "accelerate",
    "datasets",
    "peft",
    "safetensors",
    "huggingface-hub",
    "tokenizers",
    "numpy",
    "scipy",
    "pandas",
    "pyyaml",
)
OUTPUT_DIR = Path(os.environ.get("AG_OUTPUT_DIR", "/kaggle/working"))
RECEIPT_PATH = OUTPUT_DIR / "{RECEIPT_FILENAME}"
{payload_const}


def _utc_now() -> str:
    return dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _install_pinned_packages(specs: list[str]) -> None:
    if not specs:
        return
    to_install: list[str] = []
    for spec in specs:
        if "==" in spec:
            name, ver = spec.split("==", 1)
            try:
                if importlib.metadata.version(name.strip()) == ver.strip():
                    continue
            except importlib.metadata.PackageNotFoundError:
                pass
        to_install.append(spec)
    if to_install:
        print(f"[ENV] Installing pinned packages: {{to_install}}", flush=True)
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "-q", *to_install]
        )


def _collect_packages_snapshot(extra_specs: list[str]) -> dict[str, str]:
    names = list(SNAPSHOT_PACKAGES)
    for spec in extra_specs:
        pkg = spec.split("==", 1)[0].split(">=", 1)[0].split("<=", 1)[0].strip()
        if pkg and pkg not in names:
            names.append(pkg)
    versions: dict[str, str] = {{}}
    for name in names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            continue
    return versions


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def _snapshot_files(root: Path) -> dict[str, tuple[int, int]]:
    snap: dict[str, tuple[int, int]] = {{}}
    for p in root.rglob("*"):
        if p.is_file() and p.name != RECEIPT_PATH.name:
            st = p.stat()
            snap[p.relative_to(root).as_posix()] = (st.st_size, st.st_mtime_ns)
    return snap


def _collect_outputs(
    root: Path, before: dict[str, tuple[int, int]]
) -> list[dict[str, Any]]:
    after = _snapshot_files(root)
    records: list[dict[str, Any]] = []
    for rel, meta in sorted(after.items()):
        if before.get(rel) == meta:
            continue
        fp = root / rel
        records.append(
            {{
                "path": rel,
                "size_bytes": meta[0],
                "sha256": _sha256_file(fp),
            }}
        )
    return records


{load_raw_block}

def _extract_bundle() -> Path:
    raw = _load_bundle_bytes()
    actual = hashlib.sha256(raw).hexdigest()
    if actual != BUNDLE_SHA256:
        raise RuntimeError(
            f"Bundle SHA-256 mismatch: expected {{BUNDLE_SHA256}}, got {{actual}}"
        )
    dest = Path(tempfile.gettempdir()) / f"ag_bundle_{{BUNDLE_SHA256[:12]}}"
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(raw), "r") as zf:
        for info in zf.infolist():
            norm = info.filename.replace("\\\\", "/")
            parts = [p for p in norm.split("/") if p]
            if norm.startswith("/") or ".." in parts:
                raise RuntimeError(f"Unsafe path in bundle: {{info.filename!r}}")
        zf.extractall(dest)
    return dest
{gpu_block}

def main() -> int:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    started_at = _utc_now()
    t0 = time.monotonic()
    before = _snapshot_files(OUTPUT_DIR.resolve())
    receipt: dict[str, Any] = {{
        "schema_version": 1,
        "job_slug": JOB_SLUG,
        "bundle_sha256": BUNDLE_SHA256,
        "entry": ENTRY,
        "resume_kernel_slug": RESUME_KERNEL_SLUG or None,
        "pinned_packages": PINNED_PACKAGES,
        "status": "error",
        "started_at_utc": started_at,
        "hardware": {{"python": platform.python_version()}},
        "packages": {{}},
        "outputs": [],
    }}
    try:
        receipt["hardware"] = _check_hardware()
        _install_pinned_packages(PINNED_PACKAGES)
        receipt["packages"] = _collect_packages_snapshot(PINNED_PACKAGES)
        extract_dir = _extract_bundle()
        if RESUME_KERNEL_SLUG:
            os.environ["AG_RESUME_KERNEL_SLUG"] = RESUME_KERNEL_SLUG
        sys.path.insert(0, str(extract_dir))
        if ENTRY_KIND == "callable":
            mod_name, func_name = ENTRY.split(":", 1)
            mod = importlib.import_module(mod_name)
            getattr(mod, func_name)()
        else:
            runpy.run_path(str(extract_dir / ENTRY), run_name="__main__")
        receipt["outputs"] = _collect_outputs(OUTPUT_DIR.resolve(), before)
        receipt["status"] = "ok"
        return 0
    except SystemExit as exc:
        code = exc.code
        if code in (None, 0):
            receipt["outputs"] = _collect_outputs(OUTPUT_DIR.resolve(), before)
            receipt["status"] = "ok"
            return 0
        receipt["status"] = "error"
        receipt["error_type"] = "SystemExit"
        receipt["error_message"] = str(code)
        receipt["traceback"] = traceback.format_exc()
        print(receipt["traceback"], file=sys.stderr, flush=True)
        return code if isinstance(code, int) else 1
    except BaseException as exc:
        receipt["status"] = "error"
        receipt["error_type"] = type(exc).__name__
        receipt["error_message"] = str(exc)
        receipt["traceback"] = traceback.format_exc()
        print(receipt["traceback"], file=sys.stderr, flush=True)
        return 1
    finally:
        receipt["finished_at_utc"] = _utc_now()
        receipt["duration_sec"] = round(time.monotonic() - t0, 3)
        RECEIPT_PATH.write_text(json.dumps(receipt, indent=2) + "\\n", encoding="utf-8")
        print(
            f"[RECEIPT] status={{receipt['status']}} -> {{RECEIPT_PATH}}",
            flush=True,
        )


if __name__ == "__main__":
    sys.exit(main())
'''
    if len(script.encode("utf-8")) > MAX_BUNDLE_SCRIPT_BYTES:
        raise GuardBlocked(
            f"Generated bundle runner exceeds {MAX_BUNDLE_SCRIPT_BYTES} bytes."
        )
    return script


# ---------------------------------------------------------------------------
# Subcommand handlers
# ---------------------------------------------------------------------------


def _detect_ram_gb() -> float | None:
    """Detect total physical RAM in GiB across Windows, Linux, and macOS."""
    system = platform.system()
    try:
        if system == "Windows":

            class _MemoryStatusEx(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MemoryStatusEx()
            stat.dwLength = ctypes.sizeof(_MemoryStatusEx)
            windll = getattr(ctypes, "windll", None)
            if windll and windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return round(stat.ullTotalPhys / (1024**3), 2)
        elif system == "Linux":
            sysconf_fn = getattr(os, "sysconf", None)
            if sysconf_fn is not None:
                pages = int(sysconf_fn("SC_PHYS_PAGES"))
                page_size = int(sysconf_fn("SC_PAGE_SIZE"))
                if pages > 0 and page_size > 0:
                    return round((pages * page_size) / (1024**3), 2)
        elif system == "Darwin":
            res = subprocess.run(
                ["sysctl", "-n", "hw.memsize"],
                capture_output=True,
                text=True,
                check=False,
            )
            if res.returncode == 0 and res.stdout.strip().isdigit():
                return round(int(res.stdout.strip()) / (1024**3), 2)
    except OSError:
        return None
    return None


def _detect_local_gpus() -> list[dict[str, Any]]:
    """Probe local NVIDIA GPUs via nvidia-smi or detect Apple Silicon MPS."""
    nvsmi = shutil.which("nvidia-smi")
    if nvsmi:
        res = subprocess.run(
            [
                nvsmi,
                "--query-gpu=name,memory.total,compute_cap,driver_version",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if res.returncode == 0 and res.stdout.strip():
            gpus: list[dict[str, Any]] = []
            for raw_line in res.stdout.splitlines():
                parts = [p.strip() for p in raw_line.split(",")]
                if len(parts) < 4:
                    continue
                try:
                    vram_gb = round(float(parts[1]) / 1024.0, 2)
                except ValueError:
                    vram_gb = None
                try:
                    cc = float(parts[2])
                except ValueError:
                    cc = None
                gpus.append(
                    {
                        "vendor": "nvidia",
                        "name": parts[0],
                        "vram_gb": vram_gb,
                        "compute_cap": cc,
                        "driver": parts[3],
                    }
                )
            if gpus:
                return gpus
    if platform.system() == "Darwin" and platform.machine().lower() in (
        "arm64",
        "aarch64",
    ):
        return [{"vendor": "apple", "name": "Apple Silicon (MPS)", "vram_gb": None}]
    return []


def build_host_profile(cfg: dict[str, Any]) -> dict[str, Any]:
    """Inspect local machine specs and compute Kaggle Dual T4 compatibility advice."""
    system = platform.system()
    arch = platform.machine()
    py_ver = platform.python_version()
    py_minor = f"{sys.version_info.major}.{sys.version_info.minor}"
    ram_gb = _detect_ram_gb()
    gpus = _detect_local_gpus()

    nvidia_gpus = [g for g in gpus if g.get("vendor") == "nvidia"]
    apple_gpus = [g for g in gpus if g.get("vendor") == "apple"]
    max_vram_gb = max(
        (g["vram_gb"] for g in nvidia_gpus if isinstance(g.get("vram_gb"), float)),
        default=0.0,
    )
    max_cc = max(
        (
            g["compute_cap"]
            for g in nvidia_gpus
            if isinstance(g.get("compute_cap"), float)
        ),
        default=0.0,
    )

    if nvidia_gpus:
        local_tier = "nvidia-high-vram" if max_vram_gb >= 12.0 else "nvidia-low-vram"
        local_can_smoke_gpu = max_vram_gb >= 4.0
        dtype_drift_risk = max_cc >= 8.0
    elif apple_gpus:
        local_tier = "apple-mps"
        local_can_smoke_gpu = True
        dtype_drift_risk = True
    else:
        local_tier = "cpu-only"
        local_can_smoke_gpu = False
        dtype_drift_risk = False

    venv_py_candidates = [
        cfg["venv_dir"] / "Scripts" / "python.exe",
        cfg["venv_dir"] / "bin" / "python",
        Path(sys.executable).resolve().parent
        / ("kaggle.exe" if os.name == "nt" else "kaggle"),
    ]
    venv_ready = any(p.is_file() for p in venv_py_candidates)
    username = str(cfg.get("username", "")).strip()
    username_ready = username.lower() not in PLACEHOLDER_USERNAMES
    # Check token existence only; NEVER read or print the token here.
    token_ready = bool(cfg.get("token_direct")) or cfg["token_file"].is_file()

    next_actions: list[str] = []
    if not username_ready:
        next_actions.append(
            "Configure KAGGLE_USERNAME in plugin .env (run setup.ps1 or setup.sh)."
        )
    if not venv_ready:
        next_actions.append(
            f"Create isolated venv at {cfg['venv_dir']} (run setup.ps1 or setup.sh)."
        )
    if not token_ready:
        next_actions.append(
            f"Save Kaggle KGAT_ token to {cfg['token_file']} (ACL/chmod 600 locked)."
        )

    notes: list[str] = []
    if dtype_drift_risk:
        notes.append(
            "Local GPU supports bfloat16/Ampere+ or MPS, whereas Kaggle Dual T4 "
            "(sm_75) has NO native bfloat16 or flash-attn. Always select dtype by "
            "compute capability (float16 + sdpa on T4)."
        )
    else:
        notes.append(
            "Local host has no Ampere+ CUDA GPU; use float16 + sdpa for Kaggle Dual T4 "
            "(sm_75) and offload GPU smoke/full jobs to Kaggle."
        )
    if system == "Windows":
        notes.append(
            "Local OS is Windows while Kaggle runs Linux; use POSIX paths in kernel "
            "code and UV_LINK_MODE=copy when using uv inside /tmp on Kaggle."
        )
    notes.append(
        f"Local Python is {py_minor}; Kaggle may run a newer Python (e.g. 3.13). "
        "Keep Kaggle's preinstalled PyTorch+CUDA via --requirements (Tier 1), or "
        f"create an isolated /tmp uv venv with --python {py_minor} (Tier 2) if "
        "strict version parity is needed."
    )

    return {
        "schema_version": 1,
        "detected_at_utc": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "host": {
            "os": system,
            "os_release": platform.release(),
            "arch": arch,
            "cpu_count": os.cpu_count(),
            "ram_gb": ram_gb,
            "python": py_ver,
            "python_minor": py_minor,
            "uv_available": bool(shutil.which("uv")),
            "gpus": gpus,
        },
        "setup": {
            "env_file_exists": _resolve_env_file().is_file(),
            "username_configured": username_ready,
            "venv_ready": venv_ready,
            "token_configured": token_ready,
            "ready": username_ready and venv_ready and token_ready,
            "next_actions": next_actions,
        },
        "compatibility": {
            "local_tier": local_tier,
            "local_can_smoke_gpu": local_can_smoke_gpu,
            "recommended_smoke_location": (
                "local-or-kaggle" if local_can_smoke_gpu else "kaggle-short-timeout"
            ),
            "dtype_drift_risk": dtype_drift_risk,
            "kaggle_target_shape": ALLOWED_MACHINE_SHAPE,
            "kaggle_recommended_dtype": "float16",
            "kaggle_recommended_attn": "sdpa",
            "kaggle_uv_python": py_minor,
            "notes": notes,
        },
    }


def cmd_doctor(args: argparse.Namespace, cfg: dict[str, Any]) -> int:
    """Profile local host hardware/setup and save compatibility recommendations."""
    profile = build_host_profile(cfg)
    profile_path: Path = cfg["profile_file"]
    if not args.no_save:
        profile_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = profile_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(profile, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, profile_path)

    if args.json:
        print(json.dumps(profile, indent=2))
        return EXIT_OK

    host = profile["host"]
    setup = profile["setup"]
    compat = profile["compatibility"]
    gpu_desc = (
        ", ".join(
            f"{g['name']} ({g['vram_gb']} GB)"
            if g.get("vram_gb") is not None
            else str(g["name"])
            for g in host["gpus"]
        )
        or "None (CPU-only)"
    )
    print(
        f"[HOST]   {host['os']} {host['os_release']} ({host['arch']}) | "
        f"CPU={host['cpu_count']} | RAM={host['ram_gb']} GB | Py={host['python']}"
    )
    print(f"[GPU]    {gpu_desc} | tier={compat['local_tier']}")
    print(
        f"[COMPAT] Kaggle target={compat['kaggle_target_shape']} "
        f"(dtype={compat['kaggle_recommended_dtype']}, "
        f"attn={compat['kaggle_recommended_attn']}) | "
        f"smoke={compat['recommended_smoke_location']} | "
        f"dtype_drift_risk={compat['dtype_drift_risk']}"
    )
    for note in compat["notes"]:
        print(f"         - {note}")
    if setup["ready"]:
        print("[SETUP]  READY (env, venv, and token file are configured).")
    else:
        print("[SETUP]  INCOMPLETE:")
        for act in setup["next_actions"]:
            print(f"         * {act}")
    if not args.no_save:
        print(f"[SAVED]  Host profile -> {profile_path}")
    return EXIT_OK


def _load_or_refresh_host_profile(
    cfg: dict[str, Any],
    force_refresh: bool = False,
    max_age_hours: float = DEFAULT_PROFILE_MAX_AGE_HOURS,
) -> tuple[dict[str, Any], bool]:
    """Load cached host profile or rebuild it if missing, invalid, or stale."""
    profile_path: Path = cfg["profile_file"]
    if not force_refresh and profile_path.is_file():
        try:
            cached = json.loads(profile_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            cached = None
        if isinstance(cached, dict) and isinstance(cached.get("detected_at_utc"), str):
            try:
                ts = dt.datetime.strptime(
                    cached["detected_at_utc"], "%Y-%m-%dT%H:%M:%SZ"
                ).replace(tzinfo=dt.UTC)
                age_h = (dt.datetime.now(dt.UTC) - ts).total_seconds() / 3600.0
                if 0.0 <= age_h <= max_age_hours:
                    return cached, False
            except ValueError:
                pass

    profile = build_host_profile(cfg)
    profile_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = profile_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(profile, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, profile_path)
    return profile, True


def _evaluate_smoke_promotion(
    smoke_path: Path,
    cpu_only: bool,
    max_vram_pct: float,
    timeout_buffer: float,
    min_full_timeout: int,
) -> tuple[dict[str, Any], int | None, list[str]]:
    """Evaluate smoke telemetry against VRAM/runtime gates and compute timeout."""
    reasons: list[str] = []
    if smoke_path.is_symlink():
        return {}, None, [f"Smoke receipt must not be a symlink: {smoke_path}"]
    rp = smoke_path.resolve()
    if not rp.is_file():
        return {}, None, [f"Smoke receipt not found: {rp}"]
    try:
        receipt = json.loads(rp.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return {}, None, [f"Invalid smoke receipt JSON ({rp.name}): {exc}"]
    if not isinstance(receipt, dict):
        return {}, None, [f"Smoke receipt {rp.name} must be a JSON object."]

    if receipt.get("status") != "ok":
        reasons.append(
            f"Smoke run did not succeed (status={receipt.get('status')!r}); "
            "cannot promote to full run."
        )

    telemetry = receipt.get("telemetry")
    if not isinstance(telemetry, dict):
        reasons.append("Smoke receipt is missing a 'telemetry' object.")
        telemetry = {}

    peak_vram_pct = telemetry.get("peak_vram_pct")
    if not cpu_only:
        if not isinstance(peak_vram_pct, (int, float)):
            reasons.append(
                "Smoke receipt missing numeric telemetry.peak_vram_pct for GPU gate."
            )
        elif float(peak_vram_pct) >= max_vram_pct:
            reasons.append(
                f"Smoke peak VRAM {float(peak_vram_pct):.2f}% reached/exceeded "
                f"gate threshold ({max_vram_pct:.2f}%)."
            )

    est_full_sec = telemetry.get("estimated_full_sec")
    recommended_timeout: int | None = None
    if not isinstance(est_full_sec, (int, float)) or float(est_full_sec) <= 0.0:
        reasons.append(
            "Smoke receipt missing positive telemetry.estimated_full_sec "
            "to auto-compute --timeout."
        )
    else:
        buffered = math.ceil(float(est_full_sec) * timeout_buffer)
        rounded = max(min_full_timeout, ((buffered + 59) // 60) * 60)
        if rounded > MAX_KAGGLE_TIMEOUT_SEC:
            reasons.append(
                f"Auto-computed full timeout ({rounded}s = {rounded / 3600.0:.2f}h) "
                f"exceeds Kaggle's {MAX_KAGGLE_TIMEOUT_SEC}s (12.0h) single-run limit."
            )
        else:
            recommended_timeout = rounded

    promotion = {
        "smoke_receipt": str(rp),
        "smoke_status": receipt.get("status"),
        "peak_vram_gb": telemetry.get("peak_vram_gb"),
        "total_vram_gb": telemetry.get("total_vram_gb"),
        "peak_vram_pct": peak_vram_pct,
        "max_vram_pct_gate": max_vram_pct,
        "samples_per_sec": telemetry.get("samples_per_sec"),
        "estimated_full_sec": est_full_sec,
        "timeout_buffer": timeout_buffer,
        "recommended_timeout_sec": recommended_timeout,
        "gates_passed": len(reasons) == 0,
    }
    return promotion, recommended_timeout, reasons


def _build_monitoring_schedule(
    timeout_sec: int, estimated_sec: float | None = None
) -> dict[str, Any]:
    """Compute backoff timer checkpoints (early 3-5m gate + ETA) for Step D."""
    target_sec = (
        min(timeout_sec, max(60, int(math.ceil(estimated_sec))))
        if estimated_sec is not None and estimated_sec > 0
        else timeout_sec
    )
    if target_sec <= 240:
        early_sec = max(60, min(EARLY_CHECK_MIN_SEC, target_sec // 2))
    elif target_sec <= 900:
        early_sec = EARLY_CHECK_MIN_SEC
    else:
        early_sec = EARLY_CHECK_LONG_SEC

    checkpoints: list[int] = [early_sec]
    if target_sec >= 3600:
        mid_sec = min(1800, target_sec // 2)
        if mid_sec > early_sec and mid_sec < target_sec:
            checkpoints.append(mid_sec)
    if target_sec > checkpoints[-1]:
        checkpoints.append(target_sec)

    return {
        "strategy": "early-gate-backoff",
        "early_check_sec": early_sec,
        "checkpoints_sec": checkpoints,
        "followup_backoff_sec": FOLLOWUP_BACKOFF_SEC,
        "on_error_command": "diagnose <slug> --json",
    }


def _classify_kaggle_logs(
    log_text: str,
    status_state: str,
    tail_lines: int = DEFAULT_DIAGNOSE_TAIL_LINES,
) -> dict[str, Any]:
    """Classify Kaggle kernel logs into structured error codes and fix hints."""
    lines = log_text.splitlines()
    findings: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []

    for rule in DIAGNOSE_RULES:
        matched_lines: list[str] = []
        for idx, line in enumerate(lines, start=1):
            if any(pat.search(line) for pat in rule["patterns"]):
                matched_lines.append(f"L{idx}: {line.strip()[:220]}")
                if len(matched_lines) >= 5:
                    break
        if not matched_lines:
            continue
        item = {
            "code": rule["code"],
            "category": rule["category"],
            "summary": rule["summary"],
            "retryable_after_fix": rule["retryable_after_fix"],
            "evidence": matched_lines,
            "suggestions": list(rule["suggestions"]),
        }
        if status_state == "COMPLETE" or (
            status_state in {"RUNNING", "QUEUED"} and not rule["early_fatal"]
        ):
            warnings.append(item)
        else:
            findings.append(item)

    if status_state == "CANCELLED" and not findings:
        timeout_rule = next(
            r for r in DIAGNOSE_RULES if r["code"] == "TIMEOUT_OR_CANCELLED"
        )
        findings.append(
            {
                "code": timeout_rule["code"],
                "category": timeout_rule["category"],
                "summary": timeout_rule["summary"],
                "retryable_after_fix": timeout_rule["retryable_after_fix"],
                "evidence": [f"Kernel status reported state={status_state}"],
                "suggestions": list(timeout_rule["suggestions"]),
            }
        )

    if findings:
        primary = findings[0]
        return {
            "ok": False,
            "primary_code": primary["code"],
            "summary": primary["summary"],
            "retryable_after_fix": primary["retryable_after_fix"],
            "findings": findings,
            "warnings": warnings,
            "total_log_lines": len(lines),
            "tail_excerpt": [],
        }

    if status_state == "COMPLETE":
        return {
            "ok": True,
            "primary_code": "OK",
            "summary": "Kernel completed without fatal errors.",
            "retryable_after_fix": False,
            "findings": [],
            "warnings": warnings,
            "total_log_lines": len(lines),
            "tail_excerpt": [],
        }

    if status_state in {"RUNNING", "QUEUED"}:
        return {
            "ok": True,
            "primary_code": "IN_PROGRESS",
            "summary": (
                f"Kernel is currently {status_state} with no early fatal "
                "errors detected."
            ),
            "retryable_after_fix": False,
            "findings": [],
            "warnings": warnings,
            "total_log_lines": len(lines),
            "tail_excerpt": [],
        }

    trimmed = list(lines)
    while trimmed and not trimmed[-1].strip():
        trimmed.pop()
    excerpt = trimmed[-tail_lines:] if tail_lines > 0 else trimmed
    return {
        "ok": False,
        "primary_code": "UNKNOWN_ERROR",
        "summary": (
            f"Kernel ended in state={status_state} without matching a known "
            "diagnostic signature; inspect tail_excerpt."
        ),
        "retryable_after_fix": False,
        "findings": [],
        "warnings": warnings,
        "total_log_lines": len(lines),
        "tail_excerpt": excerpt,
    }


def cmd_preflight(args: argparse.Namespace, cfg: dict[str, Any]) -> int:
    """Run host check, validate, timeout-aware quota check, and dry-run in one call."""
    blocked_reasons: list[str] = []
    warnings: list[str] = []

    effective_timeout = args.timeout
    promotion_block: dict[str, Any] | None = None
    if args.from_smoke:
        promotion_block, auto_timeout, promo_reasons = _evaluate_smoke_promotion(
            Path(args.from_smoke),
            cpu_only=args.cpu_only,
            max_vram_pct=args.max_vram_pct,
            timeout_buffer=args.timeout_buffer,
            min_full_timeout=args.min_full_timeout,
        )
        blocked_reasons.extend(promo_reasons)
        if auto_timeout is not None:
            effective_timeout = auto_timeout

    if not (60 <= effective_timeout <= MAX_KAGGLE_TIMEOUT_SEC):
        blocked_reasons.append(
            f"--timeout must be between 60 and {MAX_KAGGLE_TIMEOUT_SEC} seconds "
            f"(got {effective_timeout})."
        )

    profile, refreshed = _load_or_refresh_host_profile(
        cfg,
        force_refresh=args.refresh_host,
        max_age_hours=args.max_profile_age_hours,
    )
    setup_info = profile.get("setup") or {}
    if not setup_info.get("ready", False):
        for act in setup_info.get("next_actions") or ["Plugin setup is incomplete."]:
            blocked_reasons.append(f"Setup incomplete: {act}")

    project = ""
    try:
        project = resolve_project(args.project)
    except GuardBlocked as exc:
        blocked_reasons.append(str(exc))

    job_dir = Path(args.dir)
    meta: dict[str, Any] | None = None
    if project:
        try:
            meta = validate_kernel_dir(
                job_dir, cfg, project=project, cpu_only=args.cpu_only
            )
        except GuardBlocked as exc:
            blocked_reasons.append(str(exc))

    resolved_dir = job_dir.resolve()
    timeout_h = round(effective_timeout / 3600.0, 2)
    quota_block: dict[str, Any] = {
        "gpu_quota_required": not args.cpu_only and not args.no_run,
        "reserve_hours": cfg["reserve_hours"],
        "timeout_hours": timeout_h,
        "below_reserve": False,
        "requires_below_reserve_approval": False,
    }
    if not args.cpu_only and not args.no_run and setup_info.get("ready", False):
        try:
            q = fetch_quota(cfg)
        except Exception as exc:
            blocked_reasons.append(f"Could not verify GPU quota: {exc}")
        else:
            rem = q["gpu_remaining_h"]
            total_h = q["gpu_total_h"]
            reserve_h = cfg["reserve_hours"]
            if rem is None:
                blocked_reasons.append(
                    "Could not parse remaining GPU quota from `kaggle quota` output."
                )
            else:
                projected = round(rem - (effective_timeout / 3600.0), 2)
                below = rem < reserve_h or projected < reserve_h
                quota_block.update(
                    {
                        "gpu_remaining_h": rem,
                        "gpu_total_h": total_h,
                        "projected_remaining_h": projected,
                        "refresh_at": q["refresh_at"],
                        "below_reserve": below,
                        "requires_below_reserve_approval": below,
                    }
                )
                if rem <= 0.0:
                    blocked_reasons.append(
                        "GPU weekly quota is exhausted (0.00h remaining)."
                    )
                elif below and not args.allow_below_reserve:
                    blocked_reasons.append(
                        f"Projected GPU quota {rem:.2f}h - {timeout_h:.2f}h = "
                        f"{projected:.2f}h is below reserve {reserve_h:.2f}h "
                        "(needs explicit --allow-below-reserve approval)."
                    )
                elif args.allow_below_reserve and projected < 0.0:
                    warnings.append(
                        f"Timeout ({timeout_h:.2f}h) exceeds remaining GPU quota "
                        f"({rem:.2f}h); run may be cut off."
                    )

    sources = list(args.source or [])
    target_block: dict[str, Any] = {}
    artifacts_block: dict[str, Any] = {}
    dry_run_command = ""

    if meta is not None and project:
        for k in (
            "dataset_sources",
            "competition_sources",
            "kernel_sources",
            "model_sources",
        ):
            sources.extend(meta.get(k) or [])
        slug = str(meta["title"])
        username = _require_username(cfg)
        shape_label = "CPU" if args.cpu_only else ALLOWED_MACHINE_SHAPE
        kaggle_args = [
            "kernels",
            "push",
            "-p",
            str(resolved_dir),
            "--timeout",
            str(effective_timeout),
        ]
        if not args.cpu_only:
            kaggle_args.extend(["--accelerator", ALLOWED_MACHINE_SHAPE])
        if args.no_run:
            kaggle_args.append("--no-run")
        dry_run_command = f"kaggle {' '.join(kaggle_args)}"

        code_path = (resolved_dir / str(meta["code_file"])).resolve()
        meta_path = resolved_dir / "kernel-metadata.json"
        dual_warn = _check_dual_t4_utilization(meta, code_path)
        if dual_warn:
            warnings.append(dual_warn)
        target_block = {
            "id": meta["id"],
            "slug": slug,
            "project": project,
            "collection": f"antigravity-{project}",
            "is_private": meta["is_private"],
            "machine_shape": shape_label,
            "enable_tpu": meta["enable_tpu"],
            "timeout_sec": effective_timeout,
            "timeout_hours": timeout_h,
            "kaggle_url": f"https://www.kaggle.com/code/{username}/{slug}",
            "kaggle_search_url": (
                f"https://www.kaggle.com/work/code?search=antigravity-{project}-"
            ),
        }
        artifacts_block = {
            "code_file": meta["code_file"],
            "code_sha256": _sha256_file(code_path),
            "metadata_sha256": _sha256_file(meta_path),
            "bundle_sha256": _extract_bundle_sha256(code_path),
        }

    ok = len(blocked_reasons) == 0
    if promotion_block is not None:
        promotion_block["ready_to_promote"] = ok
    est_for_schedule = (
        promotion_block.get("estimated_full_sec")
        if promotion_block is not None
        else None
    )
    monitoring_schedule = _build_monitoring_schedule(
        effective_timeout,
        estimated_sec=(
            float(est_for_schedule)
            if isinstance(est_for_schedule, (int, float))
            else None
        ),
    )
    report: dict[str, Any] = {
        "ok": ok,
        "blocked_reasons": blocked_reasons,
        "warnings": warnings,
        "host_profile_refreshed": refreshed,
        "setup_ready": bool(setup_info.get("ready", False)),
        "compatibility": profile.get("compatibility") or {},
        "target": target_block,
        "quota": quota_block,
        "promotion": promotion_block,
        "monitoring_schedule": monitoring_schedule,
        "sources": sources,
        "artifacts": artifacts_block,
        "dry_run_command": dry_run_command,
    }

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        status_tag = "PASS" if ok else "BLOCKED"
        print(f"[PREFLIGHT {status_tag}] {target_block.get('id', str(resolved_dir))}")
        if target_block:
            print(
                f"  Target:  {target_block['id']} | "
                f"shape={target_block['machine_shape']} | "
                f"timeout={effective_timeout}s | coll={target_block['collection']}"
            )
        if promotion_block:
            print(
                f"  Smoke:   vram={promotion_block['peak_vram_pct']}% "
                f"(gate < {promotion_block['max_vram_pct_gate']}%) | "
                f"sps={promotion_block['samples_per_sec']} | "
                f"est_full={promotion_block['estimated_full_sec']}s -> "
                f"auto_timeout={promotion_block['recommended_timeout_sec']}s"
            )
        if quota_block.get("gpu_remaining_h") is not None:
            print(
                f"  Quota:   {quota_block['gpu_remaining_h']:.2f}h / "
                f"{quota_block['gpu_total_h']:.2f}h -> projected "
                f"{quota_block['projected_remaining_h']:.2f}h "
                f"(reserve {quota_block['reserve_hours']:.2f}h, "
                f"reset {quota_block.get('refresh_at')})"
            )
        if dry_run_command:
            print(f"  Dry-run: {dry_run_command}")
        print(
            "  Monitor: early check at "
            f"{monitoring_schedule['early_check_sec']}s -> backoff "
            f"{monitoring_schedule['checkpoints_sec']}s"
        )
        for w in warnings:
            print(f"  [WARN]   {w}", file=sys.stderr)
        for reason in blocked_reasons:
            print(f"  [BLOCK]  {reason}", file=sys.stderr)

    return EXIT_OK if ok else EXIT_BLOCKED


def cmd_quota(args: argparse.Namespace, cfg: dict[str, Any]) -> int:
    """Print weekly GPU/TPU quota status against the reserve buffer."""
    info = fetch_quota(cfg)
    if args.json:
        print(json.dumps({k: v for k, v in info.items() if k != "raw"}, indent=2))
        return EXIT_OK
    print(info["raw"])
    rem = info["gpu_remaining_h"]
    res_h = cfg["reserve_hours"]
    if rem is not None:
        if rem <= 0.0:
            print(
                f"[BLOCKED] GPU quota exhausted ({rem:.2f}h remaining). "
                f"Reset: {info['refresh_at']}"
            )
        elif rem < res_h:
            print(
                f"[WARN] GPU remaining {rem:.2f}h is BELOW reserve buffer "
                f"{res_h:.2f}h! Reset: {info['refresh_at']}"
            )
        else:
            print(
                f"[OK] GPU remaining {rem:.2f}h (reserve buffer: {res_h:.2f}h, "
                f"headroom: {rem - res_h:.2f}h)."
            )
    return EXIT_OK


def cmd_init(args: argparse.Namespace, cfg: dict[str, Any]) -> int:
    """Scaffold a compliant `kernel-metadata.json` and starter script."""
    project = resolve_project(args.project)
    slug = build_kernel_slug(project, args.job)
    job_dir = (
        Path(args.dir).resolve()
        if args.dir
        else (
            Path.cwd() / "antigravity_workspace" / "jobs" / sanitize_name(args.job)
        ).resolve()
    )
    job_dir.mkdir(parents=True, exist_ok=True)
    username = _require_username(cfg)
    target_id = f"{username}/{slug}"
    if args.cpu_only and args.template == "dual-t4":
        raise GuardBlocked("--template dual-t4 cannot be combined with --cpu-only.")
    kernel_sources = list(args.kernel_source or [])
    resume_slug = ""
    if args.resume_from:
        prev_ref, resume_slug = _resolve_resume_source(
            args.resume_from, username, target_id
        )
        if prev_ref not in kernel_sources:
            kernel_sources.append(prev_ref)
    meta = {
        "id": target_id,
        "title": slug,
        "code_file": args.code_file,
        "language": "python",
        "kernel_type": args.kernel_type,
        "is_private": True,
        "enable_gpu": not args.cpu_only,
        "enable_tpu": False,
        "enable_internet": not args.no_internet,
        "dataset_sources": args.dataset_source or [],
        "competition_sources": args.competition_source or [],
        "kernel_sources": kernel_sources,
        "model_sources": args.model_source or [],
    }
    _validate_sources(meta, username)
    _check_no_cross_project_collision(cfg, project, slug, "notebook")
    pinned_packages: list[str] = []
    if args.requirements:
        pinned_packages = _parse_requirements_file(
            Path(args.requirements),
            allow_torch_override=args.allow_torch_override,
            active_token=_read_active_token(cfg),
        )
    if not args.cpu_only:
        meta["machine_shape"] = ALLOWED_MACHINE_SHAPE
    meta_path = job_dir / "kernel-metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    code_path = job_dir / args.code_file
    if not code_path.exists() and args.code_file.endswith(".py"):
        code_path.write_text(
            _load_starter_template(
                slug,
                args.cpu_only,
                pinned_packages,
                template=args.template,
                resume_slug=resume_slug,
            ),
            encoding="utf-8",
        )
    print(f"[INIT] {meta['id']} -> {job_dir}")
    print(
        f"       Virtual collection: antigravity-{project} "
        f"| slug_len={len(slug)}/{MAX_SLUG_LEN}"
    )
    if resume_slug:
        print(
            f"[RESUME] Mounted previous kernel output '{username}/{resume_slug}' "
            f"-> /kaggle/input/{resume_slug}"
        )
    return EXIT_OK


def cmd_bundle(args: argparse.Namespace, cfg: dict[str, Any]) -> int:
    """Bundle a multi-file Python project into a self-contained `run.py`."""
    project = resolve_project(args.project)
    slug = build_kernel_slug(project, args.job)
    src_dir = Path(args.src)
    job_dir = (
        Path(args.dir).resolve()
        if args.dir
        else (
            Path.cwd() / "antigravity_workspace" / "jobs" / sanitize_name(args.job)
        ).resolve()
    )

    username = _require_username(cfg)
    target_id = f"{username}/{slug}"
    kernel_sources = list(args.kernel_source or [])
    resume_slug = ""
    if args.resume_from:
        prev_ref, resume_slug = _resolve_resume_source(
            args.resume_from, username, target_id
        )
        if prev_ref not in kernel_sources:
            kernel_sources.append(prev_ref)
    dataset_sources = list(args.dataset_source or [])
    meta = {
        "id": target_id,
        "title": slug,
        "code_file": "run.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": not args.cpu_only,
        "enable_tpu": False,
        "enable_internet": not args.no_internet,
        "dataset_sources": dataset_sources,
        "competition_sources": args.competition_source or [],
        "kernel_sources": kernel_sources,
        "model_sources": args.model_source or [],
    }
    if not args.cpu_only:
        meta["machine_shape"] = ALLOWED_MACHINE_SHAPE
    _validate_sources(meta, username)
    _check_no_cross_project_collision(cfg, project, slug, "notebook")

    active_tok = _read_active_token(cfg)
    pinned_packages: list[str] = []
    if args.requirements:
        pinned_packages = _parse_requirements_file(
            Path(args.requirements),
            allow_torch_override=args.allow_torch_override,
            active_token=active_tok,
        )
    overflow_dir = (
        Path(args.overflow_dataset_dir).resolve() if args.overflow_dataset_dir else None
    )
    zip_bytes, included_files, _ = _build_bundle_zip(
        src_dir,
        active_tok,
        respect_gitignore=not args.no_gitignore,
        allow_oversized=overflow_dir is not None,
        project=project,
        job=args.job,
    )
    entry_kind = _validate_bundle_entry(args.entry, included_files)
    bundle_sha256 = hashlib.sha256(zip_bytes).hexdigest()

    dataset_bundle: tuple[str, str] | None = None
    staged_ds_slug = ""
    if overflow_dir is not None:
        hash8 = bundle_sha256[:8]
        staged_ds_slug = _build_versioned_dataset_slug(project, args.job, hash8)
        zip_name = f"bundle_{hash8}.zip"
        overflow_dir.mkdir(parents=True, exist_ok=True)
        ds_meta = {
            "title": staged_ds_slug,
            "id": f"{username}/{staged_ds_slug}",
            "licenses": [{"name": "other"}],
        }
        (overflow_dir / "dataset-metadata.json").write_text(
            json.dumps(ds_meta, indent=2) + "\n", encoding="utf-8"
        )
        (overflow_dir / zip_name).write_bytes(zip_bytes)
        _validate_dataset_dir(overflow_dir, cfg, project)
        ds_ref = f"{username}/{staged_ds_slug}"
        if ds_ref not in meta["dataset_sources"]:
            meta["dataset_sources"].append(ds_ref)
        _validate_sources(meta, username)
        dataset_bundle = (staged_ds_slug, zip_name)
        payload_b64 = ""
    else:
        payload_b64 = base64.b64encode(zip_bytes).decode("ascii")

    runner_src = _render_bundle_runner(
        slug=slug,
        entry=args.entry,
        entry_kind=entry_kind,
        bundle_sha256=bundle_sha256,
        payload_b64=payload_b64,
        cpu_only=args.cpu_only,
        pinned_packages=pinned_packages,
        resume_slug=resume_slug,
        dataset_bundle=dataset_bundle,
    )

    job_dir.mkdir(parents=True, exist_ok=True)
    (job_dir / "kernel-metadata.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )
    (job_dir / "run.py").write_text(runner_src, encoding="utf-8")
    validate_kernel_dir(job_dir, cfg, project=project, cpu_only=args.cpu_only)

    print(f"[BUNDLE] {meta['id']} -> {job_dir / 'run.py'}")
    print(
        f"         files={len(included_files)} | zip={len(zip_bytes)} bytes | "
        f"bundle_sha256={bundle_sha256}"
    )
    if overflow_dir is not None and staged_ds_slug:
        print(
            f"[OVERFLOW DATASET] Staged private versioned dataset "
            f"'{username}/{staged_ds_slug}' -> {overflow_dir}"
        )
        print(
            "                   After user approval, upload via: "
            f"kaggle_guard.py dataset-create --project {project} --dir {overflow_dir}"
        )
    if resume_slug:
        print(
            f"[RESUME] Mounted previous kernel output '{username}/{resume_slug}' "
            f"-> /kaggle/input/{resume_slug}"
        )
    return EXIT_OK


def cmd_validate(args: argparse.Namespace, cfg: dict[str, Any]) -> int:
    """Validate a kernel directory offline without pushing."""
    proj = args.project
    job_dir = Path(args.dir)
    meta = validate_kernel_dir(job_dir, cfg, project=proj, cpu_only=args.cpu_only)
    code_path = (job_dir.resolve() / str(meta["code_file"])).resolve()
    dual_warn = _check_dual_t4_utilization(meta, code_path)
    if dual_warn:
        print(f"[WARN] {dual_warn}", file=sys.stderr)
    print(
        f"[PASS] Validated {meta['id']} (private={meta['is_private']}, "
        f"gpu={meta['enable_gpu']}, tpu={meta['enable_tpu']}, "
        f"shape={meta.get('machine_shape', 'CPU')}, "
        f"len={len(meta['title'])}/{MAX_SLUG_LEN})"
    )
    return EXIT_OK


def cmd_push(args: argparse.Namespace, cfg: dict[str, Any]) -> int:
    """Validate, verify quota, push to Kaggle, and record in index."""
    if not (60 <= args.timeout <= 43200):
        raise GuardBlocked(
            f"--timeout must be between 60 and 43200 seconds (got {args.timeout})."
        )
    job_dir = Path(args.dir)
    project = resolve_project(args.project)
    meta = validate_kernel_dir(job_dir, cfg, project=project, cpu_only=args.cpu_only)
    job_dir = job_dir.resolve()
    slug = meta["title"]
    dual_warn = _check_dual_t4_utilization(
        meta, (job_dir / str(meta["code_file"])).resolve()
    )
    if dual_warn:
        print(f"[WARN] {dual_warn}", file=sys.stderr)

    if not args.cpu_only and not args.no_run:
        try:
            quota_info = fetch_quota(cfg)
        except Exception as exc:
            # Fail closed on quota lookup errors; use `validate` for offline checks.
            raise GuardBlocked(
                f"Could not verify GPU quota before push: {exc}"
            ) from exc
        rem = quota_info["gpu_remaining_h"]
        total_h = quota_info["gpu_total_h"]
        reserve_h = cfg["reserve_hours"]
        if rem is None:
            raise GuardBlocked(
                "Could not parse remaining GPU quota from `kaggle quota` output."
            )
        timeout_h = args.timeout / 3600.0
        projected_rem = rem - timeout_h
        total_str = f"{total_h:.2f}h" if total_h is not None else "unknown"
        print(
            f"[QUOTA] GPU remaining: {rem:.2f}h / {total_str} | "
            f"timeout: {timeout_h:.2f}h | projected: {projected_rem:.2f}h | "
            f"reserve: {reserve_h:.2f}h | reset: {quota_info['refresh_at']}"
        )
        if rem <= 0.0:
            raise GuardBlocked("GPU weekly quota is exhausted (0.00h remaining).")
        if (rem < reserve_h or projected_rem < reserve_h) and not (
            args.allow_below_reserve
        ):
            raise GuardBlocked(
                f"Quota check failed: {rem:.2f}h - {timeout_h:.2f}h timeout = "
                f"{projected_rem:.2f}h, which is below reserve buffer "
                f"{reserve_h:.2f}h. Ask the user for explicit approval and "
                "re-run with --allow-below-reserve."
            )
        if args.allow_below_reserve and projected_rem < 0.0:
            print(
                f"[WARN] Timeout ({timeout_h:.2f}h) exceeds remaining weekly GPU "
                f"quota ({rem:.2f}h); run may be cut off.",
                file=sys.stderr,
            )

    kaggle_args = [
        "kernels",
        "push",
        "-p",
        str(job_dir),
        "--timeout",
        str(args.timeout),
    ]
    if not args.cpu_only:
        kaggle_args.extend(["--accelerator", ALLOWED_MACHINE_SHAPE])
    if args.no_run:
        kaggle_args.append("--no-run")

    sources = list(args.source or [])
    for k in (
        "dataset_sources",
        "competition_sources",
        "kernel_sources",
        "model_sources",
    ):
        sources.extend(meta.get(k) or [])

    if args.dry_run:
        print(
            f"[DRY-RUN PASS] Would push {meta['id']} "
            f"-> collection 'antigravity-{project}'"
        )
        print(f"               Command: kaggle {' '.join(kaggle_args)}")
        return EXIT_OK

    shape_label = "CPU" if args.cpu_only else ALLOWED_MACHINE_SHAPE
    print(f"[PUSH] {meta['id']} | timeout={args.timeout}s | shape={shape_label}")
    res = run_kaggle(cfg, kaggle_args)
    if res.returncode != 0:
        return res.returncode

    code_path = (job_dir / meta["code_file"]).resolve()
    meta_path = job_dir / "kernel-metadata.json"
    git_ctx = _collect_git_context(Path.cwd())
    repro: dict[str, Any] = {
        "code_sha256": _sha256_file(code_path),
        "metadata_sha256": _sha256_file(meta_path),
        "bundle_sha256": _extract_bundle_sha256(code_path),
        "timeout_sec": args.timeout,
        "git_commit": git_ctx.get("git_commit"),
        "git_dirty": git_ctx.get("git_dirty"),
    }
    manifest = {
        "schema_version": 1,
        "id": meta["id"],
        "project": project,
        "pushed_at_utc": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "machine_shape": shape_label,
        "sources": sources,
        "purpose": args.purpose or "",
        "repo_root": git_ctx.get("repo_root"),
        **repro,
    }
    manifest_path = job_dir / MANIFEST_FILENAME
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    coll = record_notebook(
        cfg,
        project=project,
        slug=slug,
        local_dir=str(job_dir),
        machine_shape=shape_label,
        sources=sources,
        purpose=args.purpose or "",
        legacy=False,
        repro=repro,
    )
    sched = _build_monitoring_schedule(args.timeout)
    print(f"[MANIFEST] Wrote {manifest_path}")
    print(f"[INDEXED]  Collection 'antigravity-{project}' -> {cfg['index_file']}")
    print(f"[URL]      https://www.kaggle.com/code/{cfg['username']}/{slug}")
    print(f"[COLL]     Pin in Kaggle Web UI: {coll['kaggle_search_url']}")
    print(
        f"[CHECK]    Early gate: {sched['early_check_sec']}s -> "
        f"backoff {sched['checkpoints_sec']}s | on error: diagnose {slug} --json"
    )
    return EXIT_OK


def cmd_list(args: argparse.Namespace, cfg: dict[str, Any]) -> int:
    """List only Antigravity-owned Kaggle kernels (personal notebooks hidden)."""
    if not args.all_antigravity and not args.project:
        raise GuardBlocked("Pass --project <project-name> or --all-antigravity.")
    prefix = (
        "antigravity-"
        if args.all_antigravity
        else f"antigravity-{resolve_project(args.project)}-"
    )
    res = run_kaggle(
        cfg,
        [
            "kernels",
            "list",
            "--mine",
            "--page-size",
            str(args.page_size),
            "--format",
            "csv",
        ],
        capture=True,
    )
    if res.returncode != 0:
        print(res.stderr or res.stdout, file=sys.stderr)
        return res.returncode
    # Parse CSV (skip leading warnings if any before header starting with 'ref,')
    lines = res.stdout.splitlines()
    start = next((i for i, ln in enumerate(lines) if ln.startswith("ref,")), None)
    if start is None:
        print("[INFO] No Antigravity kernels found.")
        return EXIT_OK
    rows = list(csv.DictReader(io.StringIO("\n".join(lines[start:]))))
    kept = []
    for r in rows:
        ref = r.get("ref", "")
        slug = ref.split("/", 1)[-1] if "/" in ref else ref
        if not slug.startswith("antigravity-"):
            continue
        if slug.startswith(prefix) or (
            args.include_legacy and slug.startswith("antigravity-workspace-")
        ):
            kept.append(r)
    if not kept:
        print(
            f"[INFO] No Kaggle kernels matching '{prefix}*' "
            "(personal notebooks are intentionally hidden)."
        )
        return EXIT_OK
    print(f"{'SLUG':<52} {'LAST_RUN':<20}")
    print("-" * 73)
    for r in kept:
        slug = r["ref"].split("/", 1)[-1]
        lrt = (r.get("lastRunTime") or "")[:19]
        print(f"{slug:<52} {lrt:<20}")
    print(
        f"\nShowing {len(kept)} Antigravity kernel(s) "
        "(personal notebooks hidden by guard)."
    )
    return EXIT_OK


def cmd_status(args: argparse.Namespace, cfg: dict[str, Any]) -> int:
    """Check execution status and return exit code 3 on ERROR/CANCELLED."""
    username = _require_username(cfg)
    ref, slug = normalize_read_slug(args.slug, username)
    res = run_kaggle(cfg, ["kernels", "status", ref], capture=True)
    if res.returncode != 0:
        if args.json:
            print(
                json.dumps(
                    {
                        "id": ref,
                        "slug": slug,
                        "state": "UNKNOWN",
                        "raw": (res.stderr or res.stdout).strip(),
                    },
                    indent=2,
                )
            )
        else:
            print(res.stderr or res.stdout, file=sys.stderr)
        return EXIT_ERR
    parsed = _parse_kernel_status(res.stdout or res.stderr)
    state = parsed["state"]
    if args.json:
        payload: dict[str, Any] = {"id": ref, "slug": slug, **parsed}
        if args.with_quota:
            payload["quota"] = {k: v for k, v in fetch_quota(cfg).items() if k != "raw"}
        print(json.dumps(payload, indent=2))
    else:
        print(parsed["raw"])
        if args.with_quota:
            print()
            cmd_quota(argparse.Namespace(json=False), cfg)
    if state in {"ERROR", "CANCELLED"}:
        return EXIT_KERNEL_FAILED
    if state == "UNKNOWN":
        return EXIT_ERR
    return EXIT_OK


def cmd_files(args: argparse.Namespace, cfg: dict[str, Any]) -> int:
    """List output files produced by an Antigravity kernel."""
    username = _require_username(cfg)
    ref, _ = normalize_read_slug(args.slug, username)
    return run_kaggle(cfg, ["kernels", "files", ref]).returncode


def cmd_logs(args: argparse.Namespace, cfg: dict[str, Any]) -> int:
    """Print execution logs of an Antigravity kernel."""
    username = _require_username(cfg)
    ref, _ = normalize_read_slug(args.slug, username)
    res = run_kaggle(cfg, ["kernels", "logs", ref], capture=True)
    if res.returncode != 0:
        print(res.stderr or res.stdout, file=sys.stderr)
        return res.returncode
    lines = res.stdout.splitlines()
    if args.tail and len(lines) > args.tail:
        omitted = len(lines) - args.tail
        print(f"... ({omitted} earlier lines omitted; showing last {args.tail}) ...")
        lines = lines[-args.tail :]
    print("\n".join(lines))
    return EXIT_OK


def cmd_diagnose(args: argparse.Namespace, cfg: dict[str, Any]) -> int:
    """Classify Kaggle kernel logs into structured error codes and fix suggestions."""
    username = _require_username(cfg)
    ref, slug = normalize_read_slug(args.slug, username)

    status_res = run_kaggle(cfg, ["kernels", "status", ref], capture=True)
    if status_res.returncode != 0:
        detail = (status_res.stderr or status_res.stdout).strip()
        if args.json:
            print(
                json.dumps(
                    {
                        "id": ref,
                        "slug": slug,
                        "state": "UNKNOWN",
                        "ok": False,
                        "primary_code": "CLI_ERROR",
                        "summary": f"Failed to fetch kernel status: {detail}",
                    },
                    indent=2,
                )
            )
        else:
            print(f"[ERROR] Failed to fetch kernel status: {detail}", file=sys.stderr)
        return EXIT_ERR

    parsed_status = _parse_kernel_status(status_res.stdout or status_res.stderr)
    state = parsed_status["state"]

    logs_res = run_kaggle(cfg, ["kernels", "logs", ref], capture=True)
    if logs_res.returncode != 0:
        detail = (logs_res.stderr or logs_res.stdout).strip()
        if args.json:
            print(
                json.dumps(
                    {
                        "id": ref,
                        "slug": slug,
                        "state": state,
                        "ok": False,
                        "primary_code": "CLI_ERROR",
                        "summary": f"Failed to fetch kernel logs: {detail}",
                    },
                    indent=2,
                )
            )
        else:
            print(f"[ERROR] Failed to fetch kernel logs: {detail}", file=sys.stderr)
        return EXIT_ERR

    diag = _classify_kaggle_logs(
        logs_res.stdout, status_state=state, tail_lines=args.tail
    )
    payload: dict[str, Any] = {
        "id": ref,
        "slug": slug,
        "state": state,
        **diag,
    }
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(
            f"[DIAGNOSE] {slug} | state={state} | code={diag['primary_code']} "
            f"| lines={diag['total_log_lines']}"
        )
        print(f"  Summary: {diag['summary']}")
        for finding in diag["findings"]:
            print(f"  Finding: [{finding['code']}] ({finding['category']})")
            for ev in finding["evidence"][:3]:
                print(f"    - {ev}")
            print("  Suggested fixes:")
            for fix in finding["suggestions"]:
                print(f"    * {fix}")
        if diag["tail_excerpt"]:
            print(f"  Tail excerpt (last {len(diag['tail_excerpt'])} lines):")
            for line in diag["tail_excerpt"]:
                print(f"    {line}")
        if diag["warnings"]:
            warn_codes = ", ".join(w["code"] for w in diag["warnings"])
            print(f"  Non-fatal warnings observed: {warn_codes}")

    if not diag["ok"] or state in {"ERROR", "CANCELLED"}:
        return EXIT_KERNEL_FAILED
    if state == "UNKNOWN":
        return EXIT_ERR
    return EXIT_OK


def cmd_output(args: argparse.Namespace, cfg: dict[str, Any]) -> int:
    """Verify kernel completion, download outputs, and validate receipt hashes."""
    username = _require_username(cfg)
    ref, slug = normalize_read_slug(args.slug, username)
    status_res = run_kaggle(cfg, ["kernels", "status", ref], capture=True)
    if status_res.returncode != 0:
        detail = (status_res.stderr or status_res.stdout).strip()
        raise GuardBlocked(f"Could not verify kernel status before download: {detail}")
    state = _parse_kernel_status(status_res.stdout or status_res.stderr)["state"]
    if state != "COMPLETE" and not args.allow_failed:
        raise GuardBlocked(
            f"Refusing to download outputs for '{slug}' in state '{state}'. "
            "Wait for COMPLETE or pass --allow-failed to inspect partial artifacts."
        )
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    res = run_kaggle(cfg, ["kernels", "output", ref, "-p", str(out_dir)])
    if res.returncode != 0:
        return res.returncode
    print(f"[OK] Downloaded outputs for '{slug}' -> {out_dir}")
    return _verify_run_receipt(out_dir, allow_failed=args.allow_failed)


def _validate_dataset_dir(
    ds_dir: Path, cfg: dict[str, Any], project: str
) -> dict[str, Any]:
    if ds_dir.is_symlink():
        raise GuardBlocked(f"Dataset directory must not be a symlink: {ds_dir}")
    ds_dir = ds_dir.resolve()
    if not ds_dir.is_dir():
        raise GuardBlocked(f"Dataset directory does not exist: {ds_dir}")
    _assert_no_symlinks_in_tree(ds_dir)
    meta_path = ds_dir / "dataset-metadata.json"
    if not meta_path.is_file():
        raise GuardBlocked(f"Missing dataset-metadata.json in {ds_dir}")
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise GuardBlocked(f"Invalid JSON in {meta_path}: {exc}") from exc
    if not isinstance(meta, dict):
        raise GuardBlocked("dataset-metadata.json must be a JSON object.")
    username = _require_username(cfg)
    did = meta.get("id", "")
    if not isinstance(did, str) or "/" not in did:
        raise GuardBlocked("dataset-metadata.json 'id' must be '<username>/<slug>'.")
    owner, slug = did.split("/", 1)
    if owner != username:
        raise GuardBlocked(f"Owner mismatch: '{owner}' != '{username}'.")
    proj = resolve_project(project)
    prefix = f"antigravity-{proj}-data-"
    if (
        not slug.startswith(prefix)
        or len(slug) <= len(prefix)
        or not SLUG_RE.match(slug)
    ):
        raise GuardBlocked(
            f"Dataset slug '{slug}' must match '{prefix}<name>' (lowercase kebab-case)."
        )
    if len(slug) > MAX_SLUG_LEN:
        raise GuardBlocked(
            f"Dataset slug '{slug}' is {len(slug)} chars (max {MAX_SLUG_LEN})."
        )
    if meta.get("title") != slug:
        raise GuardBlocked(
            f"dataset-metadata.json 'title' ({meta.get('title')!r}) "
            f"must equal slug ({slug!r})."
        )
    _check_no_cross_project_collision(cfg, proj, slug, "dataset")

    active_tok = _read_active_token(cfg)
    for p in ds_dir.rglob("*"):
        if not p.is_file():
            continue
        rel = p.relative_to(ds_dir)
        reason = _is_forbidden_filename(p.name)
        if reason:
            raise GuardBlocked(f"Forbidden {reason} inside dataset dir: {rel}")
        _scan_file_for_secrets(p, active_tok, display_name=str(rel))
    return meta


def cmd_dataset_init(args: argparse.Namespace, cfg: dict[str, Any]) -> int:
    """Scaffold `dataset-metadata.json` for a private local dataset upload."""
    project = resolve_project(args.project)
    slug = build_dataset_slug(project, args.name)
    ds_dir = Path(args.dir).resolve()
    ds_dir.mkdir(parents=True, exist_ok=True)
    username = _require_username(cfg)
    meta = {
        "title": slug,
        "id": f"{username}/{slug}",
        "licenses": [{"name": "other"}],
    }
    (ds_dir / "dataset-metadata.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"[INIT DATASET] {meta['id']} -> {ds_dir} "
        f"(len={len(slug)}/{MAX_SLUG_LEN}, private on upload)"
    )
    return EXIT_OK


def cmd_dataset_create(args: argparse.Namespace, cfg: dict[str, Any]) -> int:
    """Validate and upload a new private Kaggle dataset."""
    ds_dir = Path(args.dir).resolve()
    project = resolve_project(args.project)
    meta = _validate_dataset_dir(ds_dir, cfg, project)
    slug = meta["title"]
    kargs = [
        "datasets",
        "create",
        "-p",
        str(ds_dir),
        "-r",
        "zip",
    ]  # NEVER pass -u / --public
    if args.dry_run:
        print(f"[DRY-RUN PASS] Would create PRIVATE dataset {meta['id']}")
        print(f"               Command: kaggle {' '.join(kargs)}")
        return EXIT_OK
    res = run_kaggle(cfg, kargs)
    if res.returncode != 0:
        return res.returncode
    record_dataset(
        cfg,
        project=project,
        slug=slug,
        local_dir=str(ds_dir),
        purpose=args.purpose or "",
    )
    print(
        f"[INDEXED] Private dataset {meta['id']} -> collection 'antigravity-{project}'"
    )
    return EXIT_OK


def cmd_dataset_version(args: argparse.Namespace, cfg: dict[str, Any]) -> int:
    """Validate and upload a new version of an existing private Kaggle dataset."""
    ds_dir = Path(args.dir).resolve()
    project = resolve_project(args.project)
    meta = _validate_dataset_dir(ds_dir, cfg, project)
    slug = meta["title"]
    kargs = ["datasets", "version", "-p", str(ds_dir), "-m", args.message, "-r", "zip"]
    if args.dry_run:
        print(f"[DRY-RUN PASS] Would push new version of PRIVATE dataset {meta['id']}")
        return EXIT_OK
    res = run_kaggle(cfg, kargs)
    if res.returncode != 0:
        return res.returncode
    record_dataset(
        cfg,
        project=project,
        slug=slug,
        local_dir=str(ds_dir),
        purpose=args.purpose or args.message,
    )
    print(f"[INDEXED] Updated private dataset {meta['id']}")
    return EXIT_OK


def cmd_register(args: argparse.Namespace, cfg: dict[str, Any]) -> int:
    """Register an existing Antigravity kernel in the Virtual Collections index."""
    project = resolve_project(args.project)
    username = _require_username(cfg)
    _, slug = normalize_read_slug(args.slug, username)
    if not args.legacy and not slug.startswith(f"antigravity-{project}-"):
        raise GuardBlocked(
            f"Slug '{slug}' does not start with 'antigravity-{project}-'. "
            "Pass --legacy to record a legacy antigravity-workspace-* kernel."
        )
    coll = record_notebook(
        cfg,
        project=project,
        slug=slug,
        local_dir=args.local_dir or "",
        purpose=args.purpose or "",
        sources=args.source or [],
        legacy=args.legacy,
    )
    print(
        f"[REGISTERED] {slug} -> collection 'antigravity-{project}' "
        f"({len(coll['notebooks'])} notebook(s))"
    )
    return EXIT_OK


def cmd_index(args: argparse.Namespace, cfg: dict[str, Any]) -> int:
    """Display the Virtual Collections index and Kaggle Web UI pin URLs."""
    data = _load_index(cfg)
    colls = data.get("collections") or {}
    if args.project:
        key = f"antigravity-{resolve_project(args.project)}"
        colls = {key: colls[key]} if key in colls else {}
    if args.json:
        print(
            json.dumps(
                {"index_file": str(cfg["index_file"]), "collections": colls},
                indent=2,
                ensure_ascii=False,
            )
        )
        return EXIT_OK
    print(f"Virtual Collections Index: {cfg['index_file']}")
    if not colls:
        print("  (empty)")
        return EXIT_OK
    for cname, cinfo in colls.items():
        nbs = cinfo.get("notebooks") or []
        dss = cinfo.get("datasets") or []
        print(f"\n[{cname}] ({len(nbs)} notebook(s), {len(dss)} dataset(s))")
        print(f"  Search/Pin URL: {cinfo.get('kaggle_search_url')}")
        for nb in nbs:
            tag = " [LEGACY]" if nb.get("legacy") else ""
            print(f"  - NB: {nb['slug']}{tag} | {nb.get('purpose') or '(no note)'}")
            print(f"        {nb['url']}")
        for ds in dss:
            print(f"  - DS: {ds['slug']} | {ds.get('purpose') or '(no note)'}")
    return EXIT_OK


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line argument parser for `kaggle_guard.py`."""
    ap = argparse.ArgumentParser(
        description=(
            "Hard-enforced Kaggle Dual T4 wrapper CLI (kaggle-t4-worker plugin)."
        )
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_d = sub.add_parser(
        "doctor",
        help=(
            "Inspect local CPU/GPU/RAM/Python and compute Kaggle Dual T4 "
            "compatibility profile."
        ),
    )
    p_d.add_argument("--json", action="store_true")
    p_d.add_argument(
        "--no-save",
        action="store_true",
        help="Do not write ~/.kaggle/antigravity_host_profile.json.",
    )

    p_pf = sub.add_parser(
        "preflight",
        help=(
            "Run host profile check, validate, timeout-aware quota check, and "
            "dry-run push in one command for 1-shot approval."
        ),
    )
    p_pf.add_argument("--dir", required=True)
    p_pf.add_argument("--project", required=True)
    p_pf.add_argument(
        "--timeout", type=int, default=1200, help="Run timeout in seconds (60..43200)."
    )
    p_pf.add_argument("--cpu-only", action="store_true")
    p_pf.add_argument("--no-run", action="store_true")
    p_pf.add_argument("--allow-below-reserve", action="store_true")
    p_pf.add_argument("--refresh-host", action="store_true")
    p_pf.add_argument(
        "--max-profile-age-hours",
        type=float,
        default=DEFAULT_PROFILE_MAX_AGE_HOURS,
        help="Auto-refresh host profile when older than this many hours (default 168).",
    )
    p_pf.add_argument(
        "--from-smoke",
        default=None,
        help=(
            "Path to smoke _run_result.json to evaluate VRAM/ETA gates and "
            "auto-compute full --timeout."
        ),
    )
    p_pf.add_argument(
        "--max-vram-pct",
        type=float,
        default=DEFAULT_SMOKE_MAX_VRAM_PCT,
        help="Max allowed smoke peak VRAM %% for 2-phase promotion (default 85.0).",
    )
    p_pf.add_argument(
        "--timeout-buffer",
        type=float,
        default=DEFAULT_FULL_TIMEOUT_BUFFER,
        help="Safety multiplier applied to estimated_full_sec (default 1.35).",
    )
    p_pf.add_argument(
        "--min-full-timeout",
        type=int,
        default=DEFAULT_MIN_FULL_TIMEOUT_SEC,
        help="Minimum auto-computed full timeout in seconds (default 300).",
    )
    p_pf.add_argument("--source", action="append", default=[])
    p_pf.add_argument("--json", action="store_true")

    p_q = sub.add_parser(
        "quota", help="Show Kaggle GPU/TPU weekly quota and check reserve buffer."
    )
    p_q.add_argument("--json", action="store_true")

    p_i = sub.add_parser(
        "init",
        help="Scaffold a compliant kernel-metadata.json (and starter T4-guard run.py).",
    )
    p_i.add_argument(
        "--job", required=True, help="Short job suffix (lowercase kebab-case)."
    )
    p_i.add_argument(
        "--project",
        required=True,
        help="Explicit project name (lowercase kebab-case).",
    )
    p_i.add_argument("--dir", default=None, help="Target job folder.")
    p_i.add_argument("--code-file", default="run.py")
    p_i.add_argument("--kernel-type", default="script", choices=["script", "notebook"])
    p_i.add_argument("--no-internet", action="store_true")
    p_i.add_argument("--cpu-only", action="store_true")
    p_i.add_argument(
        "--template",
        default="gpu-t4",
        choices=["gpu-t4", "dual-t4"],
        help=(
            "Starter template for GPU jobs: 'gpu-t4' (default) or 'dual-t4' "
            "(torchrun DDP / device_map='balanced' + checkpoint resume)."
        ),
    )
    p_i.add_argument(
        "--resume-from",
        default=None,
        help=(
            "Mount a previous antigravity-* kernel's outputs in kernel_sources "
            "(/kaggle/input/<prev-slug>) to resume training from checkpoints."
        ),
    )
    p_i.add_argument("--kernel-source", action="append", default=[])
    p_i.add_argument("--dataset-source", action="append", default=[])
    p_i.add_argument("--competition-source", action="append", default=[])
    p_i.add_argument("--model-source", action="append", default=[])
    p_i.add_argument(
        "--requirements",
        default=None,
        help="Optional requirements file of pinned packages to install on Kaggle.",
    )
    p_i.add_argument(
        "--allow-torch-override",
        action="store_true",
        help="Allow torch/torchvision/torchaudio specs inside --requirements.",
    )

    p_b = sub.add_parser(
        "bundle",
        help="Bundle a multi-file Python project into a self-contained run.py.",
    )
    p_b.add_argument("--project", required=True)
    p_b.add_argument("--job", required=True)
    p_b.add_argument("--src", required=True, help="Source directory to bundle.")
    p_b.add_argument(
        "--entry",
        required=True,
        help="Relative .py script or 'pkg.mod:func' entrypoint.",
    )
    p_b.add_argument("--dir", default=None, help="Target job folder.")
    p_b.add_argument("--no-internet", action="store_true")
    p_b.add_argument("--cpu-only", action="store_true")
    p_b.add_argument(
        "--resume-from",
        default=None,
        help=(
            "Mount a previous antigravity-* kernel's outputs in kernel_sources "
            "(/kaggle/input/<prev-slug>) to resume training from checkpoints."
        ),
    )
    p_b.add_argument(
        "--overflow-dataset-dir",
        default=None,
        help=(
            "Stage the versioned bundle archive into a private Kaggle Dataset "
            "folder (when > 512 KB) and emit a lightweight dataset-backed run.py."
        ),
    )
    p_b.add_argument(
        "--no-gitignore",
        action="store_true",
        help="Do not filter bundle files using .gitignore rules.",
    )
    p_b.add_argument("--kernel-source", action="append", default=[])
    p_b.add_argument("--dataset-source", action="append", default=[])
    p_b.add_argument("--competition-source", action="append", default=[])
    p_b.add_argument("--model-source", action="append", default=[])
    p_b.add_argument(
        "--requirements",
        default=None,
        help="Optional requirements file of pinned packages to install on Kaggle.",
    )
    p_b.add_argument(
        "--allow-torch-override",
        action="store_true",
        help="Allow torch/torchvision/torchaudio specs inside --requirements.",
    )

    p_v = sub.add_parser(
        "validate",
        help="Validate kernel-metadata.json and scan code_file without pushing.",
    )
    p_v.add_argument("--dir", required=True)
    p_v.add_argument("--project", required=True)
    p_v.add_argument("--cpu-only", action="store_true")

    p_p = sub.add_parser(
        "push",
        help="Validate, check quota, push to Kaggle (Dual T4 ONLY), and update index.",
    )
    p_p.add_argument("--dir", required=True)
    p_p.add_argument("--project", required=True)
    p_p.add_argument(
        "--timeout", type=int, default=1200, help="Run timeout in seconds (60..43200)."
    )
    p_p.add_argument(
        "--purpose", default="", help="Short note stored in Virtual Collection index."
    )
    p_p.add_argument(
        "--source",
        action="append",
        default=[],
        help="Model/data source URL or ID for index.",
    )
    p_p.add_argument("--cpu-only", action="store_true")
    p_p.add_argument(
        "--no-run", action="store_true", help="Quick Save without executing."
    )
    p_p.add_argument(
        "--allow-below-reserve",
        action="store_true",
        help="Only use after explicit user approval.",
    )
    p_p.add_argument("--dry-run", action="store_true")

    p_l = sub.add_parser(
        "list",
        help="List only Antigravity-owned Kaggle kernels (personal notebooks hidden).",
    )
    p_l.add_argument("--project", default=None)
    p_l.add_argument("--all-antigravity", action="store_true")
    p_l.add_argument("--include-legacy", action="store_true")
    p_l.add_argument("--page-size", type=int, default=100)

    p_s = sub.add_parser("status", help="Check status of an Antigravity Kaggle kernel.")
    p_s.add_argument("slug")
    p_s.add_argument("--with-quota", action="store_true")
    p_s.add_argument("--json", action="store_true")

    p_f = sub.add_parser(
        "files", help="List output files of an Antigravity Kaggle kernel."
    )
    p_f.add_argument("slug")

    p_lg = sub.add_parser(
        "logs", help="Print execution logs of an Antigravity Kaggle kernel."
    )
    p_lg.add_argument("slug")
    p_lg.add_argument(
        "--tail", type=int, default=120, help="Show last N lines (0 = all)."
    )

    p_dg = sub.add_parser(
        "diagnose",
        help=(
            "Classify Kaggle kernel logs into structured error codes "
            "(CUDA_OOM, SM75_DTYPE_UNSUPPORTED, DISK_LIMIT_20GB, DEP_CONFLICT, ...) "
            "with fix suggestions."
        ),
    )
    p_dg.add_argument("slug")
    p_dg.add_argument(
        "--tail",
        type=int,
        default=DEFAULT_DIAGNOSE_TAIL_LINES,
        help="Tail lines to include on UNKNOWN_ERROR (default 25).",
    )
    p_dg.add_argument("--json", action="store_true")

    p_o = sub.add_parser(
        "output", help="Download outputs of an Antigravity Kaggle kernel."
    )
    p_o.add_argument("slug")
    p_o.add_argument("--out", required=True)
    p_o.add_argument(
        "--allow-failed",
        action="store_true",
        help="Download/inspect even if status != COMPLETE or receipt failed.",
    )

    p_di = sub.add_parser(
        "dataset-init",
        help="Initialize dataset-metadata.json for a private local upload.",
    )
    p_di.add_argument("--name", required=True)
    p_di.add_argument("--dir", required=True)
    p_di.add_argument("--project", required=True)

    p_dc = sub.add_parser(
        "dataset-create",
        help="Create a PRIVATE Kaggle dataset after scanning for secrets.",
    )
    p_dc.add_argument("--dir", required=True)
    p_dc.add_argument("--project", required=True)
    p_dc.add_argument("--purpose", default="")
    p_dc.add_argument("--dry-run", action="store_true")

    p_dv = sub.add_parser(
        "dataset-version", help="Push a new version of a PRIVATE Kaggle dataset."
    )
    p_dv.add_argument("--dir", required=True)
    p_dv.add_argument("--project", required=True)
    p_dv.add_argument("-m", "--message", required=True)
    p_dv.add_argument("--purpose", default="")
    p_dv.add_argument("--dry-run", action="store_true")

    p_r = sub.add_parser(
        "register",
        help="Register an existing Antigravity kernel in Virtual Collections index.",
    )
    p_r.add_argument("--project", required=True)
    p_r.add_argument("--slug", required=True)
    p_r.add_argument("--purpose", default="")
    p_r.add_argument("--local-dir", default="")
    p_r.add_argument("--source", action="append", default=[])
    p_r.add_argument("--legacy", action="store_true")

    p_x = sub.add_parser(
        "index", help="Display Virtual Collections index and Kaggle Web UI pin URLs."
    )
    p_x.add_argument("--project", default=None)
    p_x.add_argument("--json", action="store_true")

    return ap


def main() -> int:
    """Parse arguments, dispatch the subcommand, and map errors to exit codes."""
    ap = build_parser()
    args = ap.parse_args()
    cfg = load_config()
    handlers = {
        "doctor": cmd_doctor,
        "preflight": cmd_preflight,
        "quota": cmd_quota,
        "init": cmd_init,
        "bundle": cmd_bundle,
        "validate": cmd_validate,
        "push": cmd_push,
        "list": cmd_list,
        "status": cmd_status,
        "files": cmd_files,
        "logs": cmd_logs,
        "diagnose": cmd_diagnose,
        "output": cmd_output,
        "dataset-init": cmd_dataset_init,
        "dataset-create": cmd_dataset_create,
        "dataset-version": cmd_dataset_version,
        "register": cmd_register,
        "index": cmd_index,
    }
    try:
        return handlers[args.cmd](args, cfg)
    except GuardBlocked as exc:
        print(f"[BLOCKED] {exc}", file=sys.stderr)
        return EXIT_BLOCKED
    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return EXIT_ERR


if __name__ == "__main__":
    sys.exit(main())
