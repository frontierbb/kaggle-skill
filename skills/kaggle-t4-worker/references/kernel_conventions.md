# Kaggle Kernel Conventions (`kaggle-t4-worker`)

Follow these conventions when writing jobs pushed by `kaggle_guard.py`.

## 1. Dual T4 Hardware (`NvidiaTeslaT4`)
- Kaggle's `NvidiaTeslaT4` gives **two separate 14.56 GB Tesla T4 GPUs** (Turing `sm_75`), **not** one contiguous 32 GB GPU.
- Use `cuda:0` / `cuda:1` explicitly, `device_map="auto"`, `DDP`, or `Accelerate` to span both.
- **No native `bfloat16` tensor cores and no `flash-attn` (FlashAttention-2).** Load weights in `torch.float16` or `torch.float32` with `attn_implementation="sdpa"` or `"eager"`.
- Keep the T4 check at the top of GPU jobs (included in `assets/job_gpu_t4.py` and generated `bundle` runners).

## 2. Reproducibility & Pinned Config
- Place configuration constants at the top of the script: `JOB_SLUG`, `MODEL_ID`, `MODEL_REVISION`, `SEED`, `SMOKE_MODE`, `OUTPUT_DIR`.
- Pin package versions when installing on Kaggle (e.g., `pip install package==x.y.z` or `uv sync` in `/tmp/<repo>` with `UV_LINK_MODE=copy`).
- Pin exact git commit SHAs when cloning repositories and exact HuggingFace commit SHAs/tags in `MODEL_REVISION`.
- On every real `push`, `kaggle_guard.py` writes `run-manifest.json` in the job folder and records `code_sha256`, `metadata_sha256`, `bundle_sha256` (if bundled), `timeout_sec`, `git_commit`, and `git_dirty` in `~/.kaggle/antigravity_collections.yaml`.

## 3. Smoke Test First & 2-Phase Telemetry Promotion
- Start with `SMOKE_MODE = True` (`SMOKE_SAMPLES` small, `FULL_SAMPLES` set to full dataset size) and a short `--timeout` (e.g., `600`s).
- `assets/job_gpu_t4.py` automatically records `telemetry` in `_run_result.json`: `setup_sec`, `workload_sec`, `samples_processed`, `full_samples`, `samples_per_sec`, `estimated_full_sec`, `peak_vram_gb`, `total_vram_gb`, and `peak_vram_pct`.
- If the user granted **2-phase conditional approval** in Step B, run:
  ```powershell
  & $KG $GUARD preflight --dir <job_dir> --project <p> --from-smoke <smoke_out>/_run_result.json --json
  ```
  `kaggle_guard.py` verifies `status == "ok"`, `peak_vram_pct < 85%`, auto-computes `--timeout` (`ceil(estimated_full_sec * 1.35)` rounded to 60s, max 12h), and verifies `remaining - auto_timeout >= 2.0h` before promoting to `SMOKE_MODE = False`.

## 4. Output Receipt Contract (`_run_result.json`)
`assets/job_gpu_t4.py`, `assets/job_cpu.py`, and `bundle` runners write `/kaggle/working/_run_result.json` (overridable via `AG_OUTPUT_DIR` for local dry testing):

```json
{
  "schema_version": 1,
  "job_slug": "antigravity-<project>-<job>",
  "status": "ok",
  "smoke_mode": true,
  "started_at_utc": "2026-01-01T00:00:00Z",
  "finished_at_utc": "2026-01-01T00:01:00Z",
  "duration_sec": 60.0,
  "hardware": {},
  "outputs": [
    {"path": "output.json", "size_bytes": 123, "sha256": "..."}
  ]
}
```

- On failure, `status` is `"error"` with `error_type`, `error_message`, and `traceback`, and the script exits non-zero (`1`).
- `kaggle_guard.py output` checks kernel status first and then verifies every file listed in `outputs` exists inside `--out` and matches both `size_bytes` and `sha256`.
- Put git clones, virtualenvs, and caches in `/tmp` so `/kaggle/working` stays lean.

## 5. Local Host ↔ Kaggle Dual T4 (`sm_75`, Linux) Compatibility
Run `kaggle_guard.py doctor` on every new machine to auto-detect local OS, CPU, RAM, GPU architecture, and Python version. Apply the matching adaptation rules:

| Local Machine Tier | Key Difference vs Kaggle Dual T4 (`sm_75`, Linux) | Recommended Adaptation |
| :--- | :--- | :--- |
| **CPU-only / Low-RAM** | No local CUDA GPU | Run syntax/unit tests locally; run GPU smoke tests directly on Kaggle with short `--timeout 300–600`. |
| **Apple Silicon (MPS)** | `mps` backend + macOS ARM64 | Guard device selection (`cuda` → `mps` → `cpu`); never hardcode `bfloat16`/`mps` in Kaggle jobs. |
| **NVIDIA Ampere+ (`sm_80+`, e.g. RTX 30/40/50)** | Supports `bfloat16` & `flash-attn`, whereas Kaggle T4 (`sm_75`) does **not** | Always pick `dtype` via `torch.cuda.get_device_capability()` (`float16` + `sdpa` on T4). |
| **NVIDIA Turing/older (`sm_75`)** | Same compute capability as T4 | Still pin upper packages & check VRAM split (`2 × 14.56 GB`). |

### Capability-Aware `dtype` & Attention
Never hardcode `bfloat16` or `flash_attention_2` in shared code. Select precision from GPU compute capability and use `dtype=` (not deprecated `torch_dtype=` on `transformers>=5`):

```python
import torch

if torch.cuda.is_available():
    major, _ = torch.cuda.get_device_capability(0)
    model_dtype = torch.bfloat16 if major >= 8 else torch.float16
else:
    model_dtype = torch.float32
attn_impl = "sdpa"  # safe on both Ampere+ local GPUs and Kaggle Dual T4 (sm_75)
```

### Two-Tier Environment Control
1. **Tier 1 — Fast Default (keep Kaggle's PyTorch + CUDA):**
   - Put only upper-level pinned packages (e.g. `transformers==4.49.0`, `accelerate==1.4.0`, `peft==0.14.0`) in `requirements-kaggle.txt` — omit `torch`/`torchvision`/`torchaudio`.
   - Pass `--requirements requirements-kaggle.txt` to `kaggle_guard.py init` or `bundle`.
   - `kaggle_guard.py` blocks overriding `torch`/`torchvision`/`torchaudio`/`triton`/`xformers` unless `--allow-torch-override` is passed explicitly, and records the resulting `packages` snapshot in `_run_result.json`.
2. **Tier 2 — Full Python Isolation (`/tmp/job-venv` via `uv`):**
   Use when a project requires the local Python minor version (reported by `doctor` as `kaggle_uv_python`, e.g. `3.12`) or conflicts with Kaggle's preinstalled packages:
   ```python
   import os, subprocess

   env = os.environ.copy()
   env["UV_LINK_MODE"] = "copy"
   subprocess.check_call(["pip", "install", "-q", "uv"], env=env)
   subprocess.check_call(["uv", "venv", "/tmp/job-venv", "--python", "3.12"], env=env)
   subprocess.check_call(
       [
           "uv",
           "pip",
           "install",
           "--python",
           "/tmp/job-venv/bin/python",
           "-r",
           "requirements-lock.txt",
       ],
       env=env,
   )
   subprocess.check_call(["/tmp/job-venv/bin/python", "worker.py"], env=env)
   ```

## 6. Multi-File Projects (Choose the Right Packaging)
Kaggle `kernels push` uploads **only `code_file`**. `kaggle_guard.py validate` blocks sibling/relative Python imports.

1. **Small/medium Python code (<= 512 KB compressed):**
   Use `kaggle_guard.py bundle`:
   ```powershell
   & $KG $GUARD bundle --project <p> --job <j> --src <src_dir> --entry pkg/main.py --dir <job_dir>
   ```
   Or target a callable: `--entry pkg.main:run`.
   `bundle` respects `.gitignore` by default (pass `--no-gitignore` to override), excludes `.git`/`.venv`/caches, rejects symlinks and secrets (fixed token prefixes **plus Shannon entropy** on suspicious secret assignments in code/config, including inside archives and `.jsonl`), builds a deterministic ZIP, and emits a single self-contained `run.py` with `BUNDLE_SHA256` verification and `_run_result.json` receipt.
2. **Oversized multi-file projects (> 512 KB compressed):**
   `bundle` blocks inline embedding and automatically reports the top largest files plus two concrete options:
   - **Private versioned Kaggle Dataset:** Re-run `bundle --overflow-dataset-dir <ds_dir>` to stage a hash-versioned private dataset (`antigravity-<p>-data-<job>-<hash8>`) containing `bundle_<hash8>.zip` plus a lightweight `run.py` that verifies `BUNDLE_SHA256` from `/kaggle/input/<ds_slug>/`. Upload via `dataset-create` only after explicit user approval.
   - **Large public/approved code repos:** Clone at a pinned commit SHA into `/tmp/<repo>` inside a self-contained job script (exact remote URL & commit SHA are suggested automatically when `src_dir` is a git repo).
3. **Large local files, weights, or datasets:**
   After explicit user approval, upload as a private dataset via `dataset-init` + `dataset-create` (`antigravity-<project>-data-<name>`).

## 7. Backoff Monitoring & Structured Diagnosis (`diagnose`)
- **Early-gate backoff schedule (Step D):** Never wait until the end of a multi-hour run before checking status.
  - Schedule Check 1 at **3–5 minutes (`180s–240s`)** after `push` to catch package conflicts, syntax errors, T4 `sm_75` incompatibilities, or immediate OOM on model load.
  - If still `RUNNING`, schedule the next one-shot timer using backoff checkpoints from `preflight --json` (`monitoring_schedule.checkpoints_sec`, e.g. 30 min mid-run for jobs ≥ 1h, then ETA, then 5 min follow-up).
- **Structured error codes (`kaggle_guard.py diagnose <slug> --json`):**
  - `CUDA_OOM`: T4 15 GB VRAM exhausted → reduce batch size, add grad accumulation/checkpointing, quantize (4-bit/8-bit), or shard across both T4s (`device_map="auto"`).
  - `SM75_DTYPE_UNSUPPORTED`: `bfloat16` or `flash_attn` on Turing `sm_75` → switch to `torch.float16` + `attn_implementation="sdpa"`.
  - `DISK_LIMIT_20GB`: `/kaggle/working` cap exceeded → move HF/tmp caches to `/tmp` (`HF_HOME=/tmp/hf_cache`), prune checkpoints (`save_total_limit=1`).
  - `DEP_CONFLICT`: `pip` resolver conflict, missing module, or PyTorch ABI mismatch → keep Kaggle's PyTorch+CUDA, use Tier 1 `--requirements` or Tier 2 `/tmp` `uv` venv, or `bundle` local modules.
  - Also detects `HARDWARE_GUARD_ABORT`, `SYNTAX_OR_NAME_ERROR`, `AUTH_OR_NETWORK_ERROR`, `CPU_RAM_OOM`, `TIMEOUT_OR_CANCELLED`, and falls back to `UNKNOWN_ERROR` with `tail_excerpt`.

## 8. Dual T4 Multi-GPU Utilization & Checkpoint Resume Chaining
- **Avoid wasting 50% of Dual T4 (`2 x 15 GB`, Turing `sm_75`, no NVLink):**
  - Default PyTorch scripts often run only on `cuda:0`. `kaggle_guard.py validate` / `preflight` / `push` emit a non-blocking `[WARN]` when `NvidiaTeslaT4` is enabled without multi-GPU usage (`torchrun`, `accelerate`, `DistributedDataParallel`, `device_map="balanced"` / `"auto"`, etc.).
  - Use `kaggle_guard.py init --project <p> --job <j> --template dual-t4` (copies `assets/job_gpu_dual_t4_ddp.py`), which sets PCIe-safe NCCL flags (`NCCL_P2P_DISABLE=1`, `NCCL_IB_DISABLE=1`) and provides ready-to-use `EXECUTION_MODE = "ddp"` (`torchrun --nproc_per_node=2`) and `EXECUTION_MODE = "balanced_inference"` (`device_map="balanced"`, `max_memory={0: "13GiB", 1: "13GiB"}`).
- **Resume training across `--timeout` boundaries without local re-upload:**
  - Kaggle rejects circular `kernel_sources` (a kernel cannot mount itself). To continue from a previous run's checkpoints, create a new stage slug (e.g., `<job>-s2`) with `--resume-from <prev-slug>`:
    ```powershell
    & $KG $GUARD init --project <p> --job train-s2 --template dual-t4 --resume-from antigravity-<p>-train-s1 --dir <dir_s2>
    ```
  - `kaggle_guard.py` validates the `antigravity-*` prefix, blocks self-mounts, appends `<user>/<prev-slug>` to `kernel_sources`, and injects `RESUME_KERNEL_SLUG` (`AG_RESUME_KERNEL_SLUG` for `bundle`), so the job reads checkpoints directly from `/kaggle/input/<prev-slug>/checkpoints/`.
