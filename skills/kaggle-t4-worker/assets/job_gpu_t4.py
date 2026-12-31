"""__JOB_SLUG__ — Private Antigravity Kaggle Dual T4 (NvidiaTeslaT4) job."""

from __future__ import annotations

import datetime as dt
import hashlib
import importlib.metadata
import json
import os
import platform
import random
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Job configuration (keep pinned and explicit at the top of the script)
# ---------------------------------------------------------------------------
JOB_SLUG = "__JOB_SLUG__"
MODEL_ID = ""  # e.g. "org/model-name"
MODEL_REVISION = ""  # Pin exact commit SHA or release tag before full runs
SEED = 42
SMOKE_MODE = True  # Set False only after smoke run passes and receipt is verified
PINNED_PACKAGES: list[str] = []  # __PINNED_PACKAGES__
OUTPUT_DIR = Path(os.environ.get("AG_OUTPUT_DIR", "/kaggle/working"))
RECEIPT_PATH = OUTPUT_DIR / "_run_result.json"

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
)

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HOME", "/tmp/hf_cache")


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
        print(f"[ENV] Installing pinned packages: {to_install}", flush=True)
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "-q", *to_install]
        )


def _collect_packages_snapshot(extra_specs: list[str]) -> dict[str, str]:
    names = list(SNAPSHOT_PACKAGES)
    for spec in extra_specs:
        pkg = spec.split("==", 1)[0].split(">=", 1)[0].split("<=", 1)[0].strip()
        if pkg and pkg not in names:
            names.append(pkg)
    versions: dict[str, str] = {}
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


def _utc_now() -> str:
    return dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _check_gpu() -> dict[str, Any]:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError(
            "[ABORT] No CUDA GPU detected! Rules require NVIDIA Dual T4 "
            "(NvidiaTeslaT4)."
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
    print(
        f"[GPU] {devices} | torch={torch.__version__} | py={sys.version.split()[0]}",
        flush=True,
    )
    if not any("T4" in d["name"] for d in devices):
        raise RuntimeError(f"[ABORT] Expected NVIDIA Tesla T4, got: {devices}")

    random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    return {
        "kind": "NvidiaTeslaT4",
        "devices": devices,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "python": platform.python_version(),
    }


def _collect_outputs(output_dir: Path, paths: list[Path]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    root = output_dir.resolve()
    for p in paths:
        rp = p.resolve()
        if not rp.is_file():
            raise FileNotFoundError(f"Declared output file missing: {p}")
        rel = rp.relative_to(root).as_posix()
        records.append(
            {
                "path": rel,
                "size_bytes": rp.stat().st_size,
                "sha256": _sha256_file(rp),
            }
        )
    return records


def run_workload(output_dir: Path, smoke_mode: bool) -> list[Path]:
    """Implement the GPU job here and return every output file to verify.

    Note: T4 is Turing sm_75 — no native bfloat16 tensor cores and no flash-attn.
    Use torch.float16 or torch.float32 with attn_implementation="sdpa" or "eager".
    """
    marker = output_dir / ("smoke_output.json" if smoke_mode else "output.json")
    payload = {"job": JOB_SLUG, "smoke_mode": smoke_mode, "seed": SEED}
    marker.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"[TODO] Replace run_workload(); wrote {marker}", flush=True)
    return [marker]


def main() -> int:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    started_at = _utc_now()
    t0 = time.monotonic()
    hardware: dict[str, Any] = {"python": platform.python_version()}

    if MODEL_ID and not MODEL_REVISION:
        print(
            f"[WARN] MODEL_ID='{MODEL_ID}' has empty MODEL_REVISION. "
            "Pin an exact commit SHA/tag for reproducible full runs.",
            file=sys.stderr,
            flush=True,
        )

    receipt: dict[str, Any] = {
        "schema_version": 1,
        "job_slug": JOB_SLUG,
        "status": "error",
        "smoke_mode": SMOKE_MODE,
        "started_at_utc": started_at,
        "config": {
            "model_id": MODEL_ID,
            "model_revision": MODEL_REVISION,
            "seed": SEED,
            "pinned_packages": PINNED_PACKAGES,
        },
        "hardware": hardware,
        "packages": {},
        "outputs": [],
    }
    try:
        hardware = _check_gpu()
        receipt["hardware"] = hardware
        _install_pinned_packages(PINNED_PACKAGES)
        receipt["packages"] = _collect_packages_snapshot(PINNED_PACKAGES)
        produced = run_workload(OUTPUT_DIR, smoke_mode=SMOKE_MODE)
        receipt["outputs"] = _collect_outputs(OUTPUT_DIR, produced)
        receipt["status"] = "ok"
        return 0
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
        RECEIPT_PATH.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        print(
            f"[RECEIPT] status={receipt['status']} -> {RECEIPT_PATH}",
            flush=True,
        )


if __name__ == "__main__":
    sys.exit(main())
