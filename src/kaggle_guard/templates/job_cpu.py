"""__JOB_SLUG__ — Private Antigravity Kaggle CPU job."""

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
MODEL_ID = ""
MODEL_REVISION = ""
SEED = 42
SMOKE_MODE = True  # Set False only after smoke run passes and receipt is verified
SMOKE_SAMPLES = 8
FULL_SAMPLES = 1000
PINNED_PACKAGES: list[str] = []  # __PINNED_PACKAGES__
OUTPUT_DIR = Path(os.environ.get("AG_OUTPUT_DIR", "/kaggle/working"))
RECEIPT_PATH = OUTPUT_DIR / "_run_result.json"

SNAPSHOT_PACKAGES = (
    "transformers",
    "datasets",
    "huggingface-hub",
    "numpy",
    "scipy",
    "pandas",
    "pyyaml",
)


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


def run_workload(
    output_dir: Path, smoke_mode: bool, metrics: dict[str, Any]
) -> list[Path]:
    """Implement the CPU job here and return every output file to verify."""
    n_samples = SMOKE_SAMPLES if smoke_mode else FULL_SAMPLES
    marker = output_dir / ("smoke_output.json" if smoke_mode else "output.json")
    payload = {
        "job": JOB_SLUG,
        "smoke_mode": smoke_mode,
        "samples": n_samples,
        "seed": SEED,
    }
    marker.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    metrics["samples_processed"] = n_samples
    metrics["full_samples"] = FULL_SAMPLES
    print(f"[TODO] Replace run_workload(); wrote {marker}", flush=True)
    return [marker]


def _build_telemetry(
    setup_sec: float, workload_sec: float, metrics: dict[str, Any]
) -> dict[str, Any]:
    samples = int(metrics.get("samples_processed") or 0)
    full_samples = int(metrics.get("full_samples") or FULL_SAMPLES)
    sps = round(samples / workload_sec, 4) if samples > 0 and workload_sec > 0 else 0.0
    est_full_sec = (
        round(setup_sec + (full_samples / sps), 2)
        if sps > 0 and full_samples > 0
        else None
    )
    return {
        "setup_sec": round(setup_sec, 3),
        "workload_sec": round(workload_sec, 3),
        "samples_processed": samples,
        "full_samples": full_samples,
        "samples_per_sec": sps,
        "estimated_full_sec": est_full_sec,
        "peak_vram_gb": None,
        "total_vram_gb": None,
        "peak_vram_pct": None,
    }


def main() -> int:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    started_at = _utc_now()
    t0 = time.perf_counter()
    random.seed(SEED)
    hardware = {
        "kind": "CPU",
        "platform": platform.platform(),
        "python": platform.python_version(),
    }
    print(f"[ENV] Python {hardware['python']} on {hardware['platform']}", flush=True)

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
            "smoke_samples": SMOKE_SAMPLES,
            "full_samples": FULL_SAMPLES,
            "pinned_packages": PINNED_PACKAGES,
        },
        "hardware": hardware,
        "packages": {},
        "telemetry": {},
        "outputs": [],
    }
    metrics: dict[str, Any] = {
        "samples_processed": SMOKE_SAMPLES if SMOKE_MODE else FULL_SAMPLES,
        "full_samples": FULL_SAMPLES,
    }
    try:
        _install_pinned_packages(PINNED_PACKAGES)
        receipt["packages"] = _collect_packages_snapshot(PINNED_PACKAGES)
        setup_sec = time.perf_counter() - t0
        t_work0 = time.perf_counter()
        produced = run_workload(OUTPUT_DIR, smoke_mode=SMOKE_MODE, metrics=metrics)
        workload_sec = max(time.perf_counter() - t_work0, 1e-6)
        receipt["telemetry"] = _build_telemetry(
            setup_sec=setup_sec, workload_sec=workload_sec, metrics=metrics
        )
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
        receipt["duration_sec"] = round(time.perf_counter() - t0, 3)
        RECEIPT_PATH.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        print(
            f"[RECEIPT] status={receipt['status']} -> {RECEIPT_PATH}",
            flush=True,
        )


if __name__ == "__main__":
    sys.exit(main())
