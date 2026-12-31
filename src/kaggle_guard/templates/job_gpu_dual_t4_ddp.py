"""__JOB_SLUG__ — Default Antigravity Kaggle Dual T4 (2x15GB, sm_75) job template.

Domain-neutral across Data Science and AI, built on two core pillars:
  1. Full 2xT4 utilization via 3 universal orchestration modes (`EXECUTION_MODE`):
     - "workers"  -> 2 independent GPU workers (cuda:0 & cuda:1, no NCCL):
                     Data Science (K-Fold CV, Optuna, XGBoost/CatBoost/LightGBM)
                     or AI batch inference (TTS, OCR, VLM, embeddings).
     - "ddp"      -> PyTorch DDP via `torchrun --nproc_per_node=2` with PCIe-safe
                     NCCL flags and synchronized SafeDrain broadcast across ranks.
     - "balanced" -> Multi-GPU inference via `device_map="balanced"` for models
                     exceeding 15 GB VRAM.
  2. Strict storage & lifecycle management:
     - `/tmp` holds all scratch/caches (`HF_HOME`, `TORCH_HOME`, `TMPDIR`, ...).
     - `/kaggle/working` (20 GB cap) stores only final outputs, the latest
       checkpoint (`save_total_limit=1`, neutral `checkpoints/state.json`), and
       `_run_result.json`.
     - Shared `_find_resume_checkpoint()` and `SafeDrainGuard` (11h35m drain cap)
       enable seamless multi-session chaining via `--resume-from <prev-slug>`.
"""

from __future__ import annotations

import contextlib
import datetime as dt
import hashlib
import importlib.metadata
import json
import os
import platform
import random
import shutil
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
EXECUTION_MODE = "__EXECUTION_MODE__"  # "workers" | "ddp" | "balanced"
RESUME_KERNEL_SLUG = "__RESUME_KERNEL_SLUG__"  # Previous antigravity-* kernel slug
MODEL_ID = ""  # Optional: e.g. "org/model-name"
MODEL_REVISION = ""  # Pin exact commit SHA or release tag before full runs
SEED = 42
SMOKE_MODE = True  # Set False only after smoke run passes and receipt is verified
SMOKE_SAMPLES = 8  # Units processed in smoke mode for telemetry estimation
FULL_SAMPLES = 1000  # Target units (steps / folds / trials / chunks) for full ETA
PROGRESS_UNIT = (
    "step"  # Neutral unit name: "step" | "epoch" | "fold_id" | "trial_id" | "chunk_id"
)
MAX_WALL_SEC = int(os.environ.get("AG_MAX_WALL_SEC", "41700"))  # 11h35m safe cap
DRAIN_MARGIN_SEC = int(os.environ.get("AG_DRAIN_MARGIN_SEC", "300"))  # 5m flush buffer
CHECKPOINT_SUBDIR = "checkpoints"
SAVE_TOTAL_LIMIT = 1  # Keep only latest checkpoint in /kaggle/working (20 GB cap)
PINNED_PACKAGES: list[str] = []  # __PINNED_PACKAGES__

INPUT_ROOT = Path(os.environ.get("AG_INPUT_DIR", "/kaggle/input"))
OUTPUT_DIR = Path(os.environ.get("AG_OUTPUT_DIR", "/kaggle/working"))
CHECKPOINT_DIR = OUTPUT_DIR / CHECKPOINT_SUBDIR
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
    "scikit-learn",
    "xgboost",
    "lightgbm",
    "catboost",
    "optuna",
)

# Kaggle Dual T4 (Turing sm_75) has no NVLink; disable P2P/IB to prevent NCCL hangs.
os.environ.setdefault("NCCL_P2P_DISABLE", "1")
os.environ.setdefault("NCCL_IB_DISABLE", "1")
os.environ.setdefault("TORCH_NCCL_BLOCKING_WAIT", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
# Keep all caches & temporary files in /tmp so /kaggle/working stays within 20 GB.
os.environ.setdefault("TMPDIR", "/tmp")
os.environ.setdefault("HF_HOME", "/tmp/hf_cache")
os.environ.setdefault("TORCH_HOME", "/tmp/torch_cache")
os.environ.setdefault("PIP_CACHE_DIR", "/tmp/pip_cache")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp/xdg_cache")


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


def _select_t4_dtype() -> Any:
    """Select float16 on T4 (sm_75) and bfloat16 only on Ampere+ (sm_80+)."""
    import torch

    major, _ = torch.cuda.get_device_capability(0)
    return torch.bfloat16 if major >= 8 else torch.float16


def _check_dual_t4() -> dict[str, Any]:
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
    if count < 2:
        print(
            f"[WARN] Expected 2x Tesla T4 GPUs, detected {count}. "
            "Falling back to single-GPU process count.",
            file=sys.stderr,
            flush=True,
        )

    random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    for i in range(count):
        torch.cuda.reset_peak_memory_stats(i)
    return {
        "kind": "NvidiaTeslaT4",
        "device_count": count,
        "devices": devices,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "python": platform.python_version(),
    }


def _find_resume_checkpoint(resume_slug: str) -> Path | None:
    """Locate the latest checkpoint mounted from a previous Kaggle kernel output.

    Shared across all GPU modes (`workers`, `ddp`, `balanced`):
    - AI Training / LoRA: `checkpoints/checkpoint-<step>/` or `checkpoints/state.json`
    - Data Science: `checkpoints/state.json` (plus OOF / Optuna SQLite study)
    - Batch Inference: `checkpoints/state.json` (completed `chunk_id` list)
    """
    if not resume_slug.strip():
        return None
    base = INPUT_ROOT / resume_slug.strip()
    if not base.exists():
        print(
            f"[WARN] Resume source dir not found: {base}. Starting fresh.",
            file=sys.stderr,
            flush=True,
        )
        return None

    ckpt_root = base / CHECKPOINT_SUBDIR
    search_root = ckpt_root if ckpt_root.is_dir() else base

    step_dirs: list[tuple[int, Path]] = []
    for cand in search_root.iterdir():
        if cand.is_dir() and cand.name.startswith("checkpoint-"):
            suffix = cand.name.split("-", 1)[1]
            if suffix.isdigit():
                step_dirs.append((int(suffix), cand))
    if step_dirs:
        step_dirs.sort(key=lambda pair: pair[0])
        chosen = step_dirs[-1][1]
        print(f"[RESUME] Found checkpoint directory: {chosen}", flush=True)
        return chosen

    for fname in ("state.json", "latest.pt", "checkpoint.pt"):
        cand = search_root / fname
        if cand.is_file():
            print(f"[RESUME] Found checkpoint file: {cand}", flush=True)
            return cand

    print(f"[RESUME] Using mounted previous output root: {search_root}", flush=True)
    return search_root


def _load_resume_state(resume_from: Path | None) -> dict[str, Any]:
    """Read neutral progress state (`checkpoints/state.json`) if present."""
    if resume_from is None:
        return {}
    state_path = (
        resume_from
        if resume_from.is_file() and resume_from.suffix == ".json"
        else (resume_from / "state.json" if resume_from.is_dir() else None)
    )
    if state_path is None or not state_path.is_file():
        return {}
    try:
        data = json.loads(state_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _prune_old_checkpoints(checkpoint_dir: Path, keep: int = SAVE_TOTAL_LIMIT) -> None:
    """Enforce `save_total_limit` in /kaggle/working to stay within the 20 GB cap."""
    if keep < 1 or not checkpoint_dir.is_dir():
        return
    step_dirs: list[tuple[int, Path]] = []
    for cand in checkpoint_dir.iterdir():
        if cand.is_dir() and cand.name.startswith("checkpoint-"):
            suffix = cand.name.split("-", 1)[1]
            if suffix.isdigit():
                step_dirs.append((int(suffix), cand))
    step_dirs.sort(key=lambda pair: pair[0])
    for _, stale_dir in step_dirs[:-keep]:
        shutil.rmtree(stale_dir, ignore_errors=True)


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


def run_independent_workers(
    output_dir: Path,
    checkpoint_dir: Path,
    resume_from: Path | None,
    smoke_mode: bool,
    metrics: dict[str, Any],
    drain: SafeDrainGuard | None = None,
) -> list[Path]:
    """Run 2 independent GPU workers pinned to `cuda:0` and `cuda:1` (no NCCL).

    Ideal for Data Science (parallel K-Fold CV, Optuna trials, XGBoost/CatBoost/
    LightGBM GPU) and AI batch inference (TTS, OCR, VLM, embeddings).
    """
    import torch

    n_gpus = max(1, torch.cuda.device_count())
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    prev_state = _load_resume_state(resume_from)
    completed: set[int] = {int(u) for u in prev_state.get("completed_units") or []}

    total_units = SMOKE_SAMPLES if smoke_mode else FULL_SAMPLES
    pending = [u for u in range(total_units) if u not in completed]
    shards: list[list[int]] = [pending[i::n_gpus] for i in range(n_gpus)]

    worker_path = Path("/tmp/gpu_independent_worker.py")
    worker_code = '''"""Independent single-GPU worker (CUDA_VISIBLE_DEVICES)."""
import json
import os
import sys
import time
from pathlib import Path

def main() -> None:
    gpu_id = int(os.environ["AG_WORKER_GPU"])
    units = json.loads(os.environ["AG_WORKER_UNITS"])
    out_file = Path(os.environ["AG_WORKER_OUT"])
    rem_sec = float(os.environ.get("AG_DRAIN_REMAINING_SEC", "41400"))
    deadline = time.monotonic() + max(1.0, rem_sec)

    done: list[int] = []
    drained = False
    for unit_id in units:
        if time.monotonic() >= deadline:
            drained = True
            break
        # TODO: Replace with fold training, Optuna trial, or batch inference
        # using `cuda:0` (maps to physical `cuda:{gpu_id}` via CUDA_VISIBLE_DEVICES).
        done.append(unit_id)

    payload = {"gpu": gpu_id, "completed_units": done, "drained_early": drained}
    out_file.write_text(json.dumps(payload, indent=2) + "\\n", encoding="utf-8")

if __name__ == "__main__":
    main()
'''
    worker_path.write_text(worker_code, encoding="utf-8")

    procs: list[tuple[int, subprocess.Popen[str], Path]] = []
    for gpu_idx in range(n_gpus):
        shard_out = Path(f"/tmp/worker_gpu{gpu_idx}.json")
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_idx)
        env["AG_WORKER_GPU"] = str(gpu_idx)
        env["AG_WORKER_UNITS"] = json.dumps(shards[gpu_idx])
        env["AG_WORKER_OUT"] = str(shard_out)
        if drain is not None:
            env["AG_DRAIN_REMAINING_SEC"] = str(int(drain.remaining_sec()))
        print(
            f"[WORKERS] Spawning cuda:{gpu_idx} worker ({len(shards[gpu_idx])} units)",
            flush=True,
        )
        proc = subprocess.Popen([sys.executable, str(worker_path)], env=env)
        procs.append((gpu_idx, proc, shard_out))

    newly_completed: list[int] = []
    worker_drained = False
    for gpu_idx, proc, shard_out in procs:
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"GPU worker cuda:{gpu_idx} exited with code {rc}")
        w_res = json.loads(shard_out.read_text(encoding="utf-8"))
        newly_completed.extend(int(u) for u in w_res.get("completed_units") or [])
        worker_drained = worker_drained or bool(w_res.get("drained_early"))

    all_completed = sorted(completed.union(newly_completed))
    state_file = checkpoint_dir / "state.json"
    state = {
        "mode": "workers",
        "unit_type": PROGRESS_UNIT,
        "completed_units": all_completed,
        "total_units": total_units,
        "workers": n_gpus,
        "drained_early": worker_drained or bool(drain and drain.should_drain()),
    }
    state_file.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")

    metrics["samples_processed"] = max(len(newly_completed), 1)
    metrics["full_samples"] = FULL_SAMPLES
    metrics["latest_checkpoint"] = str(state_file.relative_to(output_dir).as_posix())
    return [state_file]


def run_ddp_training(
    output_dir: Path,
    checkpoint_dir: Path,
    resume_from: Path | None,
    smoke_mode: bool,
    metrics: dict[str, Any],
    drain: SafeDrainGuard | None = None,
) -> list[Path]:
    """Launch a 2-GPU DDP training worker via torchrun with synchronized SafeDrain.

    Rank 0 checks `AG_DRAIN_REMAINING_SEC` each step and broadcasts `should_stop`
    via `torch.distributed.broadcast` to all ranks before saving the checkpoint
    so NCCL collectives never deadlock near Kaggle's 12h wall-clock limit.
    """
    import torch

    n_gpus = max(1, torch.cuda.device_count())
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    n_samples = SMOKE_SAMPLES if smoke_mode else FULL_SAMPLES
    prev_state = _load_resume_state(resume_from)
    start_step = int(prev_state.get("step", 0))

    worker_path = Path("/tmp/ddp_worker.py")
    worker_code = '''"""Dual-T4 torchrun DDP worker with SafeDrain broadcast."""
import json
import os
import time
from pathlib import Path
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

def main() -> None:
    backend = "nccl" if torch.cuda.is_available() else "gloo"
    dist.init_process_group(backend=backend)
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = dist.get_world_size()
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    prev_step = int(os.environ.get("AG_START_STEP", "0"))
    n_samples = int(os.environ.get("AG_N_SAMPLES", "8"))
    rem_sec = float(os.environ.get("AG_DRAIN_REMAINING_SEC", "41400"))
    deadline = time.monotonic() + max(1.0, rem_sec)

    model = DDP(torch.nn.Linear(128, 128).to(device), device_ids=[local_rank])
    completed = 0
    drained_early = False
    stop_flag = torch.zeros(1, dtype=torch.int32, device=device)

    for step_idx in range(n_samples):
        # Synchronize SafeDrain decision across all ranks before collectives/save.
        if local_rank == 0:
            stop_flag.fill_(1 if time.monotonic() >= deadline else 0)
        dist.broadcast(stop_flag, src=0)
        if int(stop_flag.item()) == 1:
            drained_early = True
            break

        x = torch.randn(16, 128, device=device, dtype=torch.float16)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            y = model(x).sum()
        y.backward()
        completed = step_idx + 1

    dist.barrier()
    if local_rank == 0:
        out_path = Path(os.environ["AG_DDP_STATE_FILE"])
        state = {
            "mode": "ddp",
            "unit_type": os.environ.get("AG_PROGRESS_UNIT", "step"),
            "world_size": world_size,
            "step": prev_step + completed,
            "completed_in_session": completed,
            "drained_early": drained_early,
            "dtype": "float16",
        }
        out_path.write_text(json.dumps(state, indent=2) + "\\n", encoding="utf-8")
    dist.destroy_process_group()

if __name__ == "__main__":
    main()
'''
    worker_path.write_text(worker_code, encoding="utf-8")

    state_file = checkpoint_dir / "state.json"
    env = os.environ.copy()
    env["AG_DDP_STATE_FILE"] = str(state_file)
    env["AG_START_STEP"] = str(start_step)
    env["AG_N_SAMPLES"] = str(n_samples)
    env["AG_PROGRESS_UNIT"] = PROGRESS_UNIT
    if drain is not None:
        env["AG_DRAIN_REMAINING_SEC"] = str(int(drain.remaining_sec()))

    torchrun_exe = shutil.which("torchrun")
    if torchrun_exe:
        cmd = [
            torchrun_exe,
            "--standalone",
            f"--nproc_per_node={n_gpus}",
            str(worker_path),
        ]
    else:
        cmd = [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            f"--nproc_per_node={n_gpus}",
            str(worker_path),
        ]
    print(f"[DDP] Launching across {n_gpus} GPU(s): {' '.join(cmd)}", flush=True)
    subprocess.check_call(cmd, env=env)
    _prune_old_checkpoints(checkpoint_dir, keep=SAVE_TOTAL_LIMIT)

    saved = json.loads(state_file.read_text(encoding="utf-8"))
    metrics["samples_processed"] = max(
        int(saved.get("completed_in_session", n_samples)), 1
    )
    metrics["full_samples"] = FULL_SAMPLES
    metrics["latest_checkpoint"] = str(state_file.relative_to(output_dir).as_posix())
    return [state_file]


def run_balanced_inference(
    output_dir: Path,
    checkpoint_dir: Path,
    resume_from: Path | None,
    smoke_mode: bool,
    metrics: dict[str, Any],
    drain: SafeDrainGuard | None = None,
) -> list[Path]:
    """Multi-GPU inference template using device_map='balanced' across 2x T4.

    Example HuggingFace loading pattern (uncomment once MODEL_ID is set):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        dtype = _select_t4_dtype()  # torch.float16 on T4 sm_75
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            revision=MODEL_REVISION or None,
            dtype=dtype,
            device_map="balanced",
            max_memory={0: "13GiB", 1: "13GiB"},
            attn_implementation="sdpa",
        )
    """
    dtype = _select_t4_dtype()
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    prev_state = _load_resume_state(resume_from)
    completed_chunks: list[int] = [
        int(c) for c in prev_state.get("completed_units") or []
    ]
    n_samples = SMOKE_SAMPLES if smoke_mode else FULL_SAMPLES
    processed = 0
    for chunk_id in range(n_samples):
        if chunk_id in completed_chunks:
            continue
        if drain is not None and drain.should_drain():
            print(
                f"[DRAIN] Stopping balanced inference cleanly at chunk {chunk_id} "
                f"({drain.reason()})",
                flush=True,
            )
            break
        completed_chunks.append(chunk_id)
        processed += 1

    state_file = checkpoint_dir / "state.json"
    state_file.write_text(
        json.dumps(
            {
                "mode": "balanced",
                "unit_type": "chunk_id",
                "completed_units": sorted(set(completed_chunks)),
                "total_units": n_samples,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    out_file = output_dir / (
        "smoke_inference.json" if smoke_mode else "inference_output.json"
    )
    payload = {
        "job": JOB_SLUG,
        "mode": "balanced",
        "device_map": "balanced",
        "dtype": str(dtype),
        "resume_from": str(resume_from) if resume_from else None,
        "smoke_mode": smoke_mode,
        "samples": processed,
        "drained_early": bool(drain and drain.should_drain()),
        "seed": SEED,
    }
    out_file.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    metrics["samples_processed"] = max(processed, 1)
    metrics["full_samples"] = FULL_SAMPLES
    metrics["latest_checkpoint"] = str(state_file.relative_to(output_dir).as_posix())
    print(f"[INFERENCE] Wrote {out_file}", flush=True)
    return [out_file, state_file]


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
    resume_path = _find_resume_checkpoint(RESUME_KERNEL_SLUG)
    receipt: dict[str, Any] = {
        "schema_version": 1,
        "job_slug": JOB_SLUG,
        "execution_mode": EXECUTION_MODE,
        "resume_kernel_slug": RESUME_KERNEL_SLUG or None,
        "resume_checkpoint_path": str(resume_path) if resume_path else None,
        "latest_checkpoint": None,
        "drained_early": False,
        "drain_reason": None,
        "status": "error",
        "smoke_mode": SMOKE_MODE,
        "started_at_utc": started_at,
        "config": {
            "model_id": MODEL_ID,
            "model_revision": MODEL_REVISION,
            "seed": SEED,
            "smoke_samples": SMOKE_SAMPLES,
            "full_samples": FULL_SAMPLES,
            "progress_unit": PROGRESS_UNIT,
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
        hardware = _check_dual_t4()
        gpu_ready = True
        receipt["hardware"] = hardware
        _install_pinned_packages(PINNED_PACKAGES)
        receipt["packages"] = _collect_packages_snapshot(PINNED_PACKAGES)
        setup_sec = time.perf_counter() - t0
        t_work0 = time.perf_counter()
        if EXECUTION_MODE in {"balanced", "balanced_inference"}:
            produced = run_balanced_inference(
                OUTPUT_DIR,
                checkpoint_dir=CHECKPOINT_DIR,
                resume_from=resume_path,
                smoke_mode=SMOKE_MODE,
                metrics=metrics,
                drain=drain,
            )
        elif EXECUTION_MODE == "workers":
            produced = run_independent_workers(
                OUTPUT_DIR,
                checkpoint_dir=CHECKPOINT_DIR,
                resume_from=resume_path,
                smoke_mode=SMOKE_MODE,
                metrics=metrics,
                drain=drain,
            )
        else:
            produced = run_ddp_training(
                OUTPUT_DIR,
                checkpoint_dir=CHECKPOINT_DIR,
                resume_from=resume_path,
                smoke_mode=SMOKE_MODE,
                metrics=metrics,
                drain=drain,
            )
        workload_sec = max(time.perf_counter() - t_work0, 1e-6)
        receipt["drained_early"] = drain.should_drain()
        receipt["drain_reason"] = drain.reason()
        receipt["latest_checkpoint"] = metrics.get("latest_checkpoint")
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
