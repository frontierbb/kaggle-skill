"""__JOB_SLUG__ — Private Antigravity Kaggle Dual T4 (NvidiaTeslaT4) job."""

from __future__ import annotations

import contextlib
import datetime as dt
import hashlib
import importlib.metadata
import json
import os
import platform
import random
import signal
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
SMOKE_SAMPLES = 8  # Sample count processed in smoke mode for telemetry estimation
FULL_SAMPLES = 1000  # Target sample count for full run ETA projection
MAX_WALL_SEC = int(os.environ.get("AG_MAX_WALL_SEC", "42000"))  # 11h40m safe cap
DRAIN_MARGIN_SEC = int(os.environ.get("AG_DRAIN_MARGIN_SEC", "300"))  # 5m flush buffer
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


class SafeDrainGuard:
    """Trigger graceful checkpoint flush & exit 0 before Kaggle's 12h hard kill."""

    def __init__(
        self, max_wall_sec: int = MAX_WALL_SEC, drain_margin_sec: int = DRAIN_MARGIN_SEC
    ) -> None:
        self.started_at = time.monotonic()
        self.max_wall_sec = max(1, int(max_wall_sec))
        self.drain_margin_sec = max(0, int(drain_margin_sec))
        self.deadline = self.started_at + max(
            1, self.max_wall_sec - self.drain_margin_sec
        )
        self._signal_reason: str | None = None
        for sig_name in ("SIGTERM", "SIGINT"):
            sig = getattr(signal, sig_name, None)
            if sig is not None:
                with contextlib.suppress(ValueError, OSError):
                    signal.signal(sig, self._on_signal)

    def _on_signal(self, signum: int, _frame: Any) -> None:
        self._signal_reason = f"signal:{signum}"
        print(
            f"[DRAIN] Caught {self._signal_reason}; flushing checkpoint before exit 0.",
            flush=True,
        )

    def remaining_sec(self) -> float:
        return max(0.0, self.deadline - time.monotonic())

    def should_drain(self) -> bool:
        return self._signal_reason is not None or time.monotonic() >= self.deadline

    def reason(self) -> str | None:
        if self._signal_reason is not None:
            return self._signal_reason
        if time.monotonic() >= self.deadline:
            return f"wall_clock_drain({self.max_wall_sec}s - {self.drain_margin_sec}s)"
        return None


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
    for i in range(count):
        torch.cuda.reset_peak_memory_stats(i)
    return {
        "kind": "NvidiaTeslaT4",
        "devices": devices,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "python": platform.python_version(),
    }


def _collect_gpu_peak_vram() -> dict[str, Any]:
    import torch

    per_device: list[dict[str, Any]] = []
    max_pct = 0.0
    max_peak_gb = 0.0
    max_total_gb = 0.0
    for i in range(torch.cuda.device_count()):
        total_b = torch.cuda.get_device_properties(i).total_memory
        alloc_b = torch.cuda.max_memory_allocated(i)
        res_b = torch.cuda.max_memory_reserved(i)
        peak_b = max(alloc_b, res_b)
        total_gb = round(total_b / (1024**3), 3)
        alloc_gb = round(alloc_b / (1024**3), 3)
        res_gb = round(res_b / (1024**3), 3)
        peak_pct = round((peak_b / total_b) * 100.0, 2) if total_b > 0 else 0.0
        per_device.append(
            {
                "index": i,
                "peak_allocated_gb": alloc_gb,
                "peak_reserved_gb": res_gb,
                "total_gb": total_gb,
                "peak_pct": peak_pct,
            }
        )
        if peak_pct >= max_pct:
            max_pct = peak_pct
            max_peak_gb = round(peak_b / (1024**3), 3)
            max_total_gb = total_gb
    return {
        "peak_vram_gb": max_peak_gb,
        "total_vram_gb": max_total_gb,
        "peak_vram_pct": max_pct,
        "per_device_peak_vram": per_device,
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


def run_workload(
    output_dir: Path,
    smoke_mode: bool,
    metrics: dict[str, Any],
    drain: SafeDrainGuard | None = None,
) -> list[Path]:
    """Implement the GPU job here and return every output file to verify.

    Check `drain.should_drain()` inside training/inference loops to flush the
    latest checkpoint and return cleanly (exit 0) before Kaggle's 12h kill.

    Update `metrics["samples_processed"]` (and optionally `metrics["full_samples"]`)
    so `_run_result.json` reports accurate throughput and full-run ETA telemetry.

    Note: T4 is Turing sm_75 — no native bfloat16 tensor cores and no flash-attn.
    Use torch.float16 or torch.float32 with attn_implementation="sdpa" or "eager".
    """
    n_samples = SMOKE_SAMPLES if smoke_mode else FULL_SAMPLES
    processed = 0
    for step in range(n_samples):
        if drain is not None and drain.should_drain():
            print(
                f"[DRAIN] Stopping cleanly at step {step}/{n_samples} "
                f"({drain.reason()})",
                flush=True,
            )
            break
        processed += 1
    marker = output_dir / ("smoke_output.json" if smoke_mode else "output.json")
    payload = {
        "job": JOB_SLUG,
        "smoke_mode": smoke_mode,
        "samples": processed,
        "drained_early": bool(drain and drain.should_drain()),
        "seed": SEED,
    }
    marker.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    metrics["samples_processed"] = max(processed, 1)
    metrics["full_samples"] = FULL_SAMPLES
    print(f"[TODO] Replace run_workload(); wrote {marker}", flush=True)
    return [marker]


def _build_telemetry(
    setup_sec: float,
    workload_sec: float,
    metrics: dict[str, Any],
    vram_stats: dict[str, Any],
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
        **vram_stats,
    }


def main() -> int:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    started_at = _utc_now()
    t0 = time.perf_counter()
    hardware: dict[str, Any] = {"python": platform.python_version()}

    if MODEL_ID and not MODEL_REVISION:
        print(
            f"[WARN] MODEL_ID='{MODEL_ID}' has empty MODEL_REVISION. "
            "Pin an exact commit SHA/tag for reproducible full runs.",
            file=sys.stderr,
            flush=True,
        )

    drain = SafeDrainGuard()
    receipt: dict[str, Any] = {
        "schema_version": 1,
        "job_slug": JOB_SLUG,
        "status": "error",
        "smoke_mode": SMOKE_MODE,
        "drained_early": False,
        "drain_reason": None,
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
    gpu_ready = False
    setup_sec = 0.0
    t_work0: float | None = None
    try:
        hardware = _check_gpu()
        gpu_ready = True
        receipt["hardware"] = hardware
        _install_pinned_packages(PINNED_PACKAGES)
        receipt["packages"] = _collect_packages_snapshot(PINNED_PACKAGES)
        setup_sec = time.perf_counter() - t0
        t_work0 = time.perf_counter()
        produced = run_workload(
            OUTPUT_DIR, smoke_mode=SMOKE_MODE, metrics=metrics, drain=drain
        )
        workload_sec = max(time.perf_counter() - t_work0, 1e-6)
        receipt["drained_early"] = drain.should_drain()
        receipt["drain_reason"] = drain.reason()
        receipt["telemetry"] = _build_telemetry(
            setup_sec=setup_sec,
            workload_sec=workload_sec,
            metrics=metrics,
            vram_stats=_collect_gpu_peak_vram(),
        )
        receipt["outputs"] = _collect_outputs(OUTPUT_DIR, produced)
        receipt["status"] = "ok"
        return 0
    except BaseException as exc:
        if gpu_ready:
            work_elapsed = time.perf_counter() - t_work0 if t_work0 is not None else 0.0
            receipt["telemetry"] = _build_telemetry(
                setup_sec=setup_sec,
                workload_sec=work_elapsed,
                metrics=metrics,
                vram_stats=_collect_gpu_peak_vram(),
            )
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
