"""`doctor` subcommand: host hardware profiling and Kaggle T4 compatibility."""

from __future__ import annotations

import argparse
import ctypes
import datetime as dt
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, cast

from kaggle_guard.config import (
    ALLOWED_MACHINE_SHAPE,
    DEFAULT_PROFILE_MAX_AGE_HOURS,
    EXIT_OK,
    PLACEHOLDER_USERNAMES,
    resolve_env_file,
)


def detect_ram_gb() -> float | None:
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


def detect_local_gpus() -> list[dict[str, Any]]:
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
    ram_gb = detect_ram_gb()
    gpus = detect_local_gpus()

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
        Path(cfg["venv_dir"]) / "Scripts" / "python.exe",
        Path(cfg["venv_dir"]) / "bin" / "python",
        Path(sys.executable).resolve().parent
        / ("kaggle.exe" if os.name == "nt" else "kaggle"),
    ]
    venv_ready = any(p.is_file() for p in venv_py_candidates)
    username = str(cfg.get("username", "")).strip()
    username_ready = username.lower() not in PLACEHOLDER_USERNAMES
    token_ready = bool(cfg.get("token_direct")) or Path(cfg["token_file"]).is_file()

    next_actions: list[str] = []
    if not username_ready:
        next_actions.append(
            "Configure KAGGLE_USERNAME in .env (run `kaggle-guard setup`)."
        )
    if not venv_ready:
        next_actions.append(
            f"Install `kaggle-guard` via `uv tool install .` or create venv at "
            f"{cfg['venv_dir']}."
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
            "env_file_exists": resolve_env_file().is_file(),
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


def _save_host_profile(profile_path: Path, profile: dict[str, Any]) -> None:
    profile_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = profile_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(profile, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, profile_path)


def load_or_refresh_host_profile(
    cfg: dict[str, Any],
    *,
    force_refresh: bool = False,
    max_age_hours: float = DEFAULT_PROFILE_MAX_AGE_HOURS,
) -> tuple[dict[str, Any], bool]:
    """Return `(host_profile, refreshed)` refreshing when missing or stale."""
    profile_path: Path = Path(cfg["profile_file"])
    if not force_refresh and profile_path.is_file():
        try:
            cached = json.loads(profile_path.read_text(encoding="utf-8"))
            ts = str(cached.get("detected_at_utc", ""))
            detected = dt.datetime.strptime(ts, "%Y-%m-%dT%H:%M:%SZ").replace(
                tzinfo=dt.UTC
            )
            age_h = (dt.datetime.now(dt.UTC) - detected).total_seconds() / 3600.0
            if isinstance(cached, dict):
                cached_dict = cast(dict[str, Any], cached)
                setup_block = cached_dict.get("setup")
                if (
                    isinstance(setup_block, dict)
                    and age_h <= max_age_hours
                    and cast(dict[str, Any], setup_block).get("ready") is True
                ):
                    return cached_dict, False
        except (OSError, ValueError, KeyError, json.JSONDecodeError):
            pass

    profile = build_host_profile(cfg)
    _save_host_profile(profile_path, profile)
    return profile, True


def cmd_doctor(args: argparse.Namespace, cfg: dict[str, Any]) -> int:
    """Profile local host hardware and setup readiness for Kaggle Dual T4."""
    profile = build_host_profile(cfg)
    profile_path: Path = Path(cfg["profile_file"])
    if not args.no_save:
        _save_host_profile(profile_path, profile)

    if args.json:
        print(json.dumps(profile, indent=2))
        return EXIT_OK

    host = profile["host"]
    setup = profile["setup"]
    compat = profile["compatibility"]
    gpu_desc = (
        ", ".join(
            f"{g['name']} ({g.get('vram_gb')} GB, cc={g.get('compute_cap')})"
            if g.get("vram_gb")
            else str(g["name"])
            for g in host["gpus"]
        )
        or "None (CPU-only)"
    )
    print(f"[DOCTOR] Host: {host['os']} {host['arch']} | Python {host['python']}")
    print(
        f"         CPU={host['cpu_count']} | RAM={host['ram_gb']} GB | GPU={gpu_desc}"
    )
    print(
        f"         Tier={compat['local_tier']} | "
        f"smoke={compat['recommended_smoke_location']} | "
        f"dtype_drift_risk={compat['dtype_drift_risk']}"
    )
    print(
        f"         Setup ready={setup['ready']} "
        f"(env={setup['env_file_exists']}, user={setup['username_configured']}, "
        f"runtime={setup['venv_ready']}, token={setup['token_configured']})"
    )
    if not args.no_save:
        print(f"         Saved profile -> {profile_path}")
    for act in setup["next_actions"]:
        print(f"  [ACTION] {act}")
    for note in compat["notes"]:
        print(f"  [NOTE]   {note}")
    return EXIT_OK
