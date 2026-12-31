---
name: kaggle-t4-worker
description: Portable cross-platform skill to offload heavy ML inference, training, data science, or benchmarking jobs from any machine to Kaggle Dual T4 (NvidiaTeslaT4) via a hard-enforced local wrapper CLI (`kaggle_guard.py`) with first-run host profiling, per-project isolation, TPU ban, timeout-aware 2.0h quota reserve guard, data-source approval, multi-file bundling, failure receipts, and Virtual Collections.
---

# Kaggle Dual T4 Worker (Runbook)

Portable, cross-project skill (works on Windows, Linux, and macOS from **any** workspace without installing packages globally or into the target project). Invoke via `uv tool install` / `uvx` (recommended), MCP (`kaggle-guard-mcp`), or the legacy isolated venv launcher:

**Recommended (`uv tool install` / `uvx` — cross-platform):**
```bash
# After `uv tool install .` (or `setup.ps1` / `setup.sh`):
kaggle-guard <command>

# Or zero-install via uvx:
uvx --from git+https://github.com/frontierbb/kaggle-skill kaggle-guard <command>
```

**Legacy direct script invocation (Windows PowerShell / Bash):**
```powershell
$KG = "$env:USERPROFILE\.kaggle\antigravity-venv\Scripts\python.exe"
$GUARD = "$env:USERPROFILE\.gemini\config\plugins\kaggle-t4-worker\skills\kaggle-t4-worker\scripts\kaggle_guard.py"
& $KG $GUARD <command>
```

**MCP Server (Antigravity / Gemini CLI / Claude Code / Cursor):**
Run `kaggle-guard-mcp` (or `uvx --from git+https://github.com/frontierbb/kaggle-skill kaggle-guard-mcp`) to expose schema-validated MCP tools (`kaggle_doctor`, `kaggle_quota`, `kaggle_preflight`, `kaggle_push`, `kaggle_status`, `kaggle_diagnose`, `kaggle_output`, `kaggle_watch_start`) backed by the same `kaggle_guard` core.

> Auth token lives strictly at `~/.kaggle/access_token` (referenced via local gitignored `.env`). **Never** read, print, commit, or embed the token. Never call raw `kaggle kernels push`, `kaggle datasets create`, or any delete command.

---

## 1. Mandatory Workflow (Every Kaggle Job)

### Step 0 — First-Run Host Profiling & Auto-Compatibility (`doctor`)
Whenever the plugin is used on a machine for the first time (or `~/.kaggle/antigravity_host_profile.json` does not exist yet), run `doctor`:
```powershell
& $KG $GUARD doctor --json
```
- If `setup.ready` is `false`, guide the user to run `setup.ps1` (Windows) or `setup.sh` (Linux/macOS) before attempting Kaggle API calls.
- Automatically apply the `compatibility` recommendations:
  - **`dtype_drift_risk == true`** (e.g., local Ampere+ NVIDIA GPU or Apple Silicon MPS): never hardcode `bfloat16`/`flash-attn`; select `float16` + `sdpa` for Kaggle Dual T4 (`sm_75`).
  - **`local_tier == "cpu-only"`**: run short-timeout smoke tests directly on Kaggle rather than trying to run GPU smoke tests locally.
  - **`kaggle_uv_python` drift**: use `--requirements` (Tier 1, keeps Kaggle PyTorch+CUDA) by default, or an isolated `/tmp` `uv` venv matching local Python (Tier 2) if dependencies conflict with Kaggle's Python.

### Step A — Prepare Job & Run Single-Command `preflight` (Host + Quota + Validate + Dry-Run)
1. Resolve model/data sources first:
   - **Priority 1 — HuggingFace / GitHub:** Search HuggingFace Hub and GitHub first. Verify the **license** and pin exact commit SHA / model revision.
   - **Priority 2 — Fallback (only if unavailable on HF/GitHub):** Stop and report to the user, then ask whether to use a **public/approved Kaggle Dataset** (`dataset_sources`), a **Kaggle Competition** (`competition_sources`), or **local data** (uploaded as a **private** dataset `antigravity-<project>-data-<name>`).
   - **Never** mount personal own-account notebooks/datasets/models outside the `antigravity-` prefix (blocked by `kaggle_guard.py`).
2. Scaffold or bundle the job (always pass explicit `--project <project-lowercase>`):
   ```powershell
   # Option 1 (default): Universal 2xT4 starter (SafeDrain + --resume-from + /tmp cache)
   # Choose --mode: workers (DS K-Fold/Optuna/GBDT or AI batch inference), ddp (torchrun), or balanced (device_map='balanced')
   kaggle-guard init --project <project-lowercase> --job <short-job> --mode workers --dir <job_dir>
   kaggle-guard init --project <project-lowercase> --job <short-job> --mode ddp --dir <job_dir>
   kaggle-guard init --project <project-lowercase> --job <short-job> --mode balanced --dir <job_dir>

   # Option 2: Multi-file Python project (<= 512 KB compressed -> deterministic self-contained run.py)
   kaggle-guard bundle --project <project-lowercase> --job <short-job> `
     --src <src_dir> --entry pkg/main.py --dir <job_dir>

   # Resuming across sessions after hitting --timeout / SafeDrain (mounts /kaggle/input/<prev-slug>/):
   kaggle-guard init --project <project-lowercase> --job <short-job>-s2 --mode ddp `
     --resume-from antigravity-<project-lowercase>-<short-job> --dir <job_dir_s2>
   ```
3. Run **one single `preflight` call** to refresh stale host profile (`doctor`), validate metadata/secrets/imports/`*_sources`, verify timeout-aware GPU quota vs `2.0h` reserve, and build the dry-run push plan:
   ```powershell
   & $KG $GUARD preflight --dir <job_dir> --project <project-lowercase> --timeout 600 --json
   ```

### Step B — One-Shot (or 2-Phase Conditional) Preflight Approval (HARD STOP before `push` / `dataset-create`)
Using the JSON returned by `preflight`, send **one concise block** and wait for the user's explicit confirmation:
- **Task & est. runtime:** What runs + smoke vs full + expected minutes + `--timeout` value.
- **Quota:** `<remaining>h / <total>h` GPU, projected after timeout `<rem - timeout>h` vs reserve `2.0h` (resets `<refreshAt>`). If `< 2.0h`, warn loudly and ask whether to authorize `--allow-below-reserve`.
- **Target & Virtual Collection:** `<kaggle-username>/antigravity-<project>-<job>` (≤ 50 chars, `private`, `NvidiaTeslaT4`, `TPU=off`) → collection `antigravity-<project>`.
- **Data / Model Sources:** Exact repo/URL/ID + pinned revision/commit + license + any local upload size.
- **Optional 2-Phase Conditional Approval:** For smoke-first jobs, the user can approve **both phases once** with telemetry gates (e.g., *"run 10-min smoke → if `peak_vram_pct < 85%` and auto-computed full `--timeout` keeps remaining quota `>= 2.0h`, auto-promote to full run"*). After smoke completes, run:
  ```powershell
  & $KG $GUARD preflight --dir <job_dir> --project <project-lowercase> `
    --from-smoke <smoke_out_dir>/_run_result.json --json
  ```
  - If `ok == true` (exit `0`) and user pre-approved 2-phase promotion: set `SMOKE_MODE = False` and push immediately using `promotion.recommended_timeout_sec`.
  - If `ok == false` (exit `2`): **HARD STOP** — report the breached gate (VRAM ≥ 85%, >12h limit, or quota reserve) and wait for user decision.

### Step C — Push (Only After Explicit User Approval)
```powershell
# After user approves, push (writes run-manifest.json + updates Virtual Collection index)
& $KG $GUARD push --dir <job_dir> --project <project-lowercase> --timeout 600 `
  --purpose "<1-line summary>" --source "hf:<org/repo>@<rev>"
```

Prefer a short **smoke run** (`SMOKE_MODE = True`, small slice, short `--timeout`) before launching the full run.

### Step D — Non-Blocking Full Automation (Timer or Event-Driven Watch), Auto-Diagnose & Honest Reporting
- **Never** poll in a foreground/blocking shell `sleep` loop (coding agent tool calls time out and block the session). Choose one of two **100% hands-free** non-blocking patterns:
  1. **Timer-based (`schedule` early-gate backoff — zero background process):** Use checkpoints emitted in `preflight --json` (`monitoring_schedule`):
     - **Early Startup Gate (3–5 min, `180s–240s`):** Catch `DEP_CONFLICT`, `SYNTAX_OR_NAME_ERROR`, `SM75_DTYPE_UNSUPPORTED`, or early `CUDA_OOM`.
     - **Backoff to ETA:** Schedule mid-run (for jobs >= 1h) and ETA checkpoints, then 5-min (`300s`) follow-up if still running.
  2. **Event-driven (`watch --detach` + callback — 0 LLM tokens while waiting, instant wake-up):** Right after `push`, spawn a detached local watcher and exit the turn immediately:
     ```powershell
     kaggle-guard watch antigravity-<project>-<job> --detach `
       --auto-output <local_output_dir> `
       --agent-callback claude --desktop --json
     # Or custom callback / webhook (MCP agents: call `kaggle_watch_start`):
     kaggle-guard watch antigravity-<project>-<job> --detach `
       --auto-output <local_output_dir> `
       --on-finish-cmd 'my-trigger --event {event_file} --state {state}' --json
     ```
     When the kernel finishes (`COMPLETE`/`ERROR`/`CANCELLED`), the detached watcher automatically downloads & SHA-256-verifies outputs (or runs structured `diagnose`), writes `event_file`, and wakes the agent immediately.
     - **Callback safety gate:** Headless wake-ups may automatically summarize results, run `diagnose`, and prepare patches/reports, but MUST NOT auto-push retries unless within pre-approved bounds (e.g., 2-phase smoke → full passing `preflight --from-smoke` exit `0`, or an explicit user-approved retry cap + `--timeout`).
- Check progress, diagnose errors, & download:
  ```powershell
  & $KG $GUARD status antigravity-<project>-<job> --with-quota
  # On ERROR/CANCELLED (exit 3) or suspicious early stall, run structured diagnosis first:
  & $KG $GUARD diagnose antigravity-<project>-<job> --json
  # Only pull raw logs if diagnose returns UNKNOWN_ERROR or extra context is needed:
  & $KG $GUARD logs antigravity-<project>-<job> --tail 120
  & $KG $GUARD files antigravity-<project>-<job>
  & $KG $GUARD output antigravity-<project>-<job> --out <local_output_dir>
  ```
- **Failure transparency & structured diagnosis:**
  - `status` exits **`3`** on `ERROR` or `CANCELLED` (not `0`).
  - `diagnose <slug> --json` classifies full logs into structured codes (`CUDA_OOM`, `SM75_DTYPE_UNSUPPORTED`, `DISK_LIMIT_20GB`, `DEP_CONFLICT`, `HARDWARE_GUARD_ABORT`, `SYNTAX_OR_NAME_ERROR`, `AUTH_OR_NETWORK_ERROR`, `CPU_RAM_OOM`, `TIMEOUT_OR_CANCELLED`, or `UNKNOWN_ERROR` with tail excerpt) plus actionable fix suggestions (exits `3` on failure, `0` when healthy/in-progress).
  - `output` checks kernel status first and refuses to download non-`COMPLETE` runs unless `--allow-failed` is passed explicitly.
  - When `_run_result.json` is present, `output` verifies `status == "ok"` and every output file's existence, `size_bytes`, and `sha256` (exits `3` on mismatch/error).

---

## 2. Command Quick Reference

| Command | Purpose |
| :--- | :--- |
| `setup [--username U] [--reserve-hours 2.0]` | Cross-platform setup writing non-secret `~/.kaggle/antigravity.env` and ACL/chmod-600 locked `~/.kaggle/access_token`. |
| `doctor [--json] [--no-save]` | Inspect local OS/CPU/RAM/GPU/Python & setup readiness; save host-to-Kaggle compatibility profile. |
| `preflight --project P --dir D [--timeout S] [--from-smoke R] [--max-vram-pct 85] [--timeout-buffer 1.35] [--cpu-only] [--no-run] [--allow-below-reserve] [--refresh-host] [--json]` | Single-command preflight: refresh stale host profile, validate dir, evaluate optional 2-phase smoke telemetry gates (`peak_vram_pct < 85%`, auto `--timeout`), check quota vs `2.0h`, and emit dry-run approval JSON. |
| `quota [--json]` | Weekly GPU/TPU quota vs `2.0h` minimum reserve buffer. |
| `init --project P --job J [--dir D] [--mode workers\|ddp\|balanced] [--template dual-t4\|gpu-t4] [--resume-from S] [--cpu-only] [--requirements F] [--allow-torch-override] [--kernel-source ...] [--dataset-source ...] [--model-source ...]` | Scaffold `kernel-metadata.json` + default 2×T4 starter (`workers` for DS/batch inference, `ddp` with synchronized SafeDrain, or `balanced` `device_map`, plus `/tmp` cache separation and checkpoint resume). |
| `bundle --project P --job J --src S --entry E [--dir D] [--overflow-dataset-dir DS] [--no-gitignore] [--resume-from K] [--cpu-only] [--requirements F] [--allow-torch-override]` | Deterministically bundle a multi-file Python project (respects `.gitignore`, Shannon-entropy secret scan) into self-contained `run.py`; if > 512 KB, proposes pinned `git clone` or stages a versioned private dataset via `--overflow-dataset-dir`. |
| `validate --project P --dir D [--cpu-only]` | Offline invariant, `*_sources` (incl. self-mount block), symlink, sibling-import AST, streaming + Shannon-entropy secret check, and Dual T4 multi-GPU utilization warning (`0` PASS, `2` BLOCKED). |
| `push --project P --dir D --timeout S [--dry-run] [--no-run] [--allow-below-reserve]` | Validate, enforce `remaining - timeout >= reserve`, push Dual T4, write `run-manifest.json`, update index. |
| `list (--project P \| --all-antigravity) [--include-legacy]` | List only `antigravity-*` kernels (personal notebooks hidden). |
| `status <slug> [--with-quota] [--json]` | Check status (`0` COMPLETE/RUNNING/QUEUED, `3` ERROR/CANCELLED, `1` UNKNOWN/CLI error). |
| `logs <slug> [--tail 120] [--raw]` | Print latest execution logs (compacts `tqdm` progress bars by default; `--raw` disables compaction). |
| `diagnose <slug> [--tail 25] [--json]` | Classify compacted kernel logs into structured error codes (`CUDA_OOM`, `SM75_DTYPE_UNSUPPORTED`, `DISK_LIMIT_20GB`, `DEP_CONFLICT`, etc.) with fix suggestions (`0` healthy/in-progress, `3` error). |
| `files <slug>` | List output files produced by latest run. |
| `output <slug> --out <dir> [--allow-failed]` | Verify `COMPLETE` status, download outputs, and validate `_run_result.json` SHA-256 integrity. |
| `watch <slug> [--detach] [--interval 150] [--auto-output D] [--agent-callback claude\|codex\|gemini] [--on-finish-cmd CMD] [--desktop] [--webhook URL] [--event-file F] [--log-file L] [--json]` | Zero-LLM-token local watcher (foreground or `--detach` non-blocking background): polls status every 2–3 min, auto-downloads/verifies outputs or runs `diagnose`, writes `event_file`, and wakes headless agents via callback/webhook. |
| `dataset-init --project P --name N --dir D` | Create `dataset-metadata.json` (`antigravity-<P>-data-<N>`, ≤ 50 chars). |
| `dataset-create --project P --dir D [--dry-run]` | Symlink/archive/streaming secret-scan & upload a **private** dataset (`-r zip`). |
| `dataset-version --project P --dir D -m "note" [--dry-run]` | Push a new version of an existing private dataset. |
| `index [--project P] [--json]` | Show Virtual Collections (`~/.kaggle/antigravity_collections.yaml`) + Web UI pin URLs. |
| `register --project P --slug S [--legacy] [--purpose "..."]` | Record an existing `antigravity-*` kernel in the Virtual Collection index. |

---

## 3. Supporting Files
- Templates (packaged inside wheel via `importlib.resources`): `src/kaggle_guard/templates/` (`job_gpu_dual_t4_ddp.py` default 2×T4 universal template, `job_gpu_t4.py`, `job_cpu.py`)
- Kernel writing, Dual T4 `sm_75`, host compatibility, receipt schema, and multi-file packaging guide: [references/kernel_conventions.md](references/kernel_conventions.md)
- Domain-specific 2×T4 recipes (LLM LoRA with `anhvth/opensloth`, Data Science K-Fold/Optuna/GBDT 2-worker, AI Batch Inference): [references/multi_gpu_recipes.md](references/multi_gpu_recipes.md)
