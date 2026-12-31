# Multi-GPU Dual T4 Recipes (Data Science & AI)

This reference keeps domain-specific recipes decoupled from the neutral `kaggle_guard` core.
The core CLI/template (`init --mode workers|ddp|balanced`) handles **2×T4 (`sm_75`, `float16`/`sdpa`) orchestration**, **`/tmp` vs `/kaggle/working` (20 GB) storage hygiene**, **`SafeDrainGuard`**, and **`--resume-from`**. Activate a recipe below only when it matches your workload.

---

## 1. Domain-Neutral Storage & Checkpoint Contract

- **Scratch & Caches (`/tmp`):** Always keep HuggingFace, PyTorch, pip, and temporary intermediate files in `/tmp` (`HF_HOME=/tmp/hf_cache`, `TORCH_HOME=/tmp/torch_cache`, `TMPDIR=/tmp`).
- **Persistent Outputs (`/kaggle/working`, 20 GB hard cap):** Store only final artifacts, `_run_result.json`, and `checkpoints/` with `save_total_limit=1`.
- **Neutral Progress State (`checkpoints/state.json`):** Every project defines its own progress unit:
  - **AI Training / LoRA:** `unit_type="step"` or `"epoch"`, latest `checkpoints/checkpoint-<step>/` (`save_total_limit=1`).
  - **Data Science:** `unit_type="fold_id"` or `"trial_id"`, OOF predictions (`oof.parquet`) or Optuna study SQLite (`checkpoints/optuna.db`).
  - **Batch Inference (TTS / OCR / VLM / Embeddings):** `unit_type="chunk_id"`, completed shard files (`part_0001.parquet` / `.jsonl`).

When `preflight --from-smoke` projects > 12h, inspect `promotion.session_plan` (`estimated_sessions = ceil(est_hours / 10.5)` and `recommended_timeout_per_session_sec`), run session 1, then chain subsequent sessions with:
```bash
kaggle-guard init --project <proj> --job <job>-s2 --mode <mode> \
  --resume-from antigravity-<proj>-<job>-s1 --dir <job_dir_s2>
```

---

## 2. AI Recipe — LLM LoRA / QLoRA on 2×T4 with `anhvth/opensloth`

Use `opensloth` (built on Unsloth + PyTorch DDP/NCCL) **only** for LLM LoRA/QLoRA fine-tuning (e.g. Qwen, Llama, Gemma) on Kaggle 2×T4. Do not bake it into the core template.

### Pin Exact Commit SHA (Required)
Pin an exact commit SHA in `PINNED_PACKAGES` (or `--requirements`) after verifying the latest commit on `https://github.com/anhvth/opensloth`:
```python
PINNED_PACKAGES = [
    "opensloth @ git+https://github.com/anhvth/opensloth.git@<PINNED_COMMIT_SHA>",
]
```

### Kaggle Dual T4 (`sm_75`) Settings
- Keep PCIe-safe NCCL flags enabled (already set in the default template):
  - `NCCL_P2P_DISABLE=1`, `NCCL_IB_DISABLE=1`, `TORCH_NCCL_BLOCKING_WAIT=1`
- Precision: **`fp16=True`, `bf16=False`** (Turing `sm_75` has no native `bfloat16` tensor cores and no `flash-attn`; use `sdpa` or Unsloth's T4-compatible kernels).
- Storage cap: set `save_total_limit=1`, `output_dir="/kaggle/working/checkpoints"`, and keep dataset/model caches in `/tmp/hf_cache`.
- SafeDrain & Resume: pass `resume_from_checkpoint=str(resume_path)` when `_find_resume_checkpoint(RESUME_KERNEL_SLUG)` returns a `checkpoint-<step>` directory, and trigger graceful stop via a Trainer callback checking `SafeDrainGuard.should_drain()` (synchronized across ranks).

---

## 3. Data Science Recipe — 2 Independent GPU Workers (`--mode workers`)

No NCCL is needed. Spawn 2 independent processes with `CUDA_VISIBLE_DEVICES=0` and `CUDA_VISIBLE_DEVICES=1`:

- **Parallel K-Fold CV:** Assign even folds (`0, 2, 4`) to `cuda:0` and odd folds (`1, 3`) to `cuda:1`. After each fold, save `checkpoints/oof_fold_<k>.parquet` and update `checkpoints/state.json` (`unit_type="fold_id"`, `completed_units`).
- **Optuna HPO across 2 GPUs:** Point both workers to a shared SQLite storage (`sqlite:////kaggle/working/checkpoints/optuna.db` with `PRAGMA journal_mode=WAL`), running `study.optimize(..., n_trials=...)` on `cuda:0` and `cuda:1` concurrently while checking `AG_DRAIN_REMAINING_SEC` between trials.
- **GPU GBDT Libraries:**
  - **XGBoost:** `tree_method="hist"`, `device="cuda:0"` (each worker sees its assigned physical GPU as `cuda:0` under `CUDA_VISIBLE_DEVICES`).
  - **CatBoost:** `task_type="GPU"`, `devices="0"`.
  - **LightGBM:** `device="gpu"` (or `cuda` when compiled with CUDA).

---

## 4. AI Batch Inference Recipe — 2 Workers vs `device_map="balanced"`

- **Model fits in 1×T4 (< 13 GB VRAM — TTS, OCR, Whisper, Embeddings, 7B 4-bit):**
  - Use `--mode workers` (`CUDA_VISIBLE_DEVICES=0` & `1`) to run **2 independent model replicas** at 2× throughput without inter-GPU communication overhead.
  - Split inputs into deterministic chunks (`chunk_id`), write per-chunk outputs (`part_<chunk_id>.jsonl` / `.parquet`), and record `completed_units` in `checkpoints/state.json` for `--resume-from`.
- **Model exceeds 1×T4 (13–26 GB VRAM — 14B–32B 4-bit or 7B–13B fp16):**
  - Use `--mode balanced` (`device_map="balanced"`, `max_memory={0: "13GiB", 1: "13GiB"}`, `dtype=torch.float16`, `attn_implementation="sdpa"`).
  - Iterate by `chunk_id`, check `drain.should_drain()` between chunks, and flush `checkpoints/state.json`.
