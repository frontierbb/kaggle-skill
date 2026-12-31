# Kaggle Dual T4 Worker (Antigravity Plugin)

Portable, cross-project Antigravity plugin for offloading GPU workloads (inference, training, data science, benchmarking) from **any machine** (Windows, Linux, or macOS — CPU-only or local GPU) to **Kaggle Dual T4 (`NvidiaTeslaT4`)**.

> **Zero-secret repository.** Your Kaggle API token is stored strictly outside this repo at `~/.kaggle/access_token` (ACL-locked on Windows / `chmod 600` on Linux & macOS) and referenced by the gitignored local `.env` via `KAGGLE_ACCESS_TOKEN_FILE`. Never commit `.env` or tokens.

## Quick Setup on Any Machine

### Recommended: `uv tool install` / `uvx` (Windows, Linux, macOS)
```bash
# Install `kaggle-guard` and `kaggle-guard-mcp` globally in an isolated uv tool env:
uv tool install git+https://github.com/frontierbb/kaggle-skill

# Or run directly without installing:
uvx --from git+https://github.com/frontierbb/kaggle-skill kaggle-guard doctor
```
Configure `~/.kaggle/antigravity.env` (with `KAGGLE_USERNAME=<your-handle>`) and save your `KGAT_` token at `~/.kaggle/access_token`, or run the one-command bootstrap below when cloning as an Antigravity plugin:

### Antigravity Plugin Bootstrap (Windows PowerShell)
```powershell
git clone https://github.com/frontierbb/kaggle-skill.git "$env:USERPROFILE\.gemini\config\plugins\kaggle-t4-worker"
cd "$env:USERPROFILE\.gemini\config\plugins\kaggle-t4-worker"
powershell -ExecutionPolicy Bypass -File .\setup.ps1
```

### Antigravity Plugin Bootstrap (Linux / macOS Bash)
```bash
git clone https://github.com/frontierbb/kaggle-skill.git "${HOME}/.gemini/config/plugins/kaggle-t4-worker"
cd "${HOME}/.gemini/config/plugins/kaggle-t4-worker"
bash ./setup.sh
```

The setup script:
1. Installs `kaggle-guard` and `kaggle-guard-mcp` via `uv tool install` (falling back to `~/.kaggle/antigravity-venv` only if `uv` is not installed).
2. Prompts for your Kaggle username and writes a local non-secret `.env`.
3. Securely prompts once for your `KGAT_` token (hidden input, locked permissions).
4. Runs `kaggle-guard doctor` to inspect this machine's CPU, RAM, local GPU (NVIDIA / Apple Silicon / CPU-only), OS, and Python version, saving a local compatibility profile at `~/.kaggle/antigravity_host_profile.json`.
5. Verifies connectivity via `kaggle-guard quota`. Antigravity loads the plugin automatically on the next turn.

## MCP Server (Gemini CLI, Claude Code, Cursor, Antigravity)
The package includes a zero-dependency stdio MCP server (`kaggle-guard-mcp`) wrapping the same `kaggle_t4_worker.guard` core with strict JSON schemas (`kaggle_doctor`, `kaggle_quota`, `kaggle_preflight`, `kaggle_push` with `user_approved` guard, `kaggle_status`, `kaggle_diagnose`, `kaggle_output`):

```json
{
  "mcpServers": {
    "kaggle-t4-worker": {
      "command": "uvx",
      "args": [
        "--from",
        "git+https://github.com/frontierbb/kaggle-skill",
        "kaggle-guard-mcp"
      ]
    }
  }
}
```

## First-Run Host Profiling (`doctor`)
Whenever the plugin is attached to a new machine, the agent runs `kaggle_guard.py doctor` first. It automatically detects:
- Whether the local machine is **CPU-only**, **Apple Silicon (MPS)**, **low-VRAM NVIDIA**, or **high-VRAM NVIDIA** (e.g. Ampere+ `sm_86` where `bfloat16`/`flash-attn` works locally but will fail on Kaggle T4 `sm_75`).
- Whether smoke tests should run locally or on Kaggle with a short timeout.
- Whether local Python differs from Kaggle's container Python (recommending `--requirements` Tier 1 or an isolated `/tmp` `uv` venv Tier 2).

## What's Inside
- `plugin.json` — Plugin manifest (`kaggle-t4-worker`).
- `pyproject.toml` — Standard `src/` Python package (`kaggle-guard`, hatchling) with `[project.scripts]` (`kaggle-guard`, `kaggle-guard-mcp`), optional `legacy-yaml` extra, plus `ruff`, `pyright`, `pytest` config.
- `src/kaggle_guard/` — Modular package: `cli.py`, `mcp_server.py`, `config.py`, `models.py`, `templates/` (packaged in wheel via `importlib.resources` with `SafeDrainGuard`), `backends/` (`CliBackend`, `ApiBackend`), `state/` (SQLite WAL + one-time YAML migration), `guards/` (`secrets` + optional `gitleaks`, `ast_check`, `policy`), `packaging/` (`bundler`), and `commands/` (`doctor`, `quota`, `preflight`, `diagnose`, `watch`, `kernel`, `dataset`, `index`, `setup`).
- `skills/kaggle-t4-worker/scripts/kaggle_guard.py` — Thin backwards-compatible shim (~15 lines) delegating to `kaggle_guard.cli:main()`.
- `setup.ps1` / `setup.sh` + `requirements.txt` — Cross-platform portable bootstrap (`kaggle==2.2.5`, `six==1.17.0`, `pyyaml`).
- `rules/AGENTS.md` — Always-on governance rules (plain Markdown without frontmatter; first-run host profiling, 1-shot user approval, TPU ban, private-only, strict prefix allowlist including `*_sources`, timeout-aware `2.0h` reserve floor, honest failure reporting, secret hygiene).
- `skills/kaggle-t4-worker/SKILL.md` — Operational runbook for Antigravity.
- `skills/kaggle-t4-worker/assets/` — Self-contained job templates (`job_gpu_t4.py`, `job_gpu_dual_t4_ddp.py`, `job_cpu.py`) with `SMOKE_MODE`, Dual T4 DDP/`device_map="balanced"`, checkpoint resume, pinned package installs, and `_run_result.json` receipts.
- `skills/kaggle-t4-worker/references/kernel_conventions.md` — Host-to-Kaggle Dual T4 (`sm_75`) compatibility, pinning, smoke test, receipt schema, and multi-file packaging guide.
- `skills/kaggle-t4-worker/scripts/kaggle_guard.py` — Code-enforced wrapper CLI around the official `kaggle` CLI (`doctor`, `preflight`, `bundle` with `.gitignore` & >512 KB versioned dataset overflow, `validate`, `push`, `status`, `diagnose`, `output`, streaming + Shannon-entropy secret scanning, symlink & sibling-import guards, reproducibility manifests).
- `tests/` — `pytest` suite (`tests/unit/` for guards/bundler/SQLite WAL, `tests/contract/` shared across `CliBackend` & `ApiBackend`, plus end-to-end CLI & MCP tests using a fake Kaggle CLI shim).
- `.env` *(gitignored, generated by setup)* — Local non-secret paths/settings (username, `2.0h` reserve floor, host profile, virtual collection index).

## Running Dev Checks Locally
No extra runtime dependencies are added to `requirements.txt`. Run checks via `uv`:
```powershell
uvx ruff format --check .
uvx ruff check .
uv run --no-project --with pyright --with pyyaml --with types-PyYAML --with pytest pyright
uv run --no-project --with pytest --with pyyaml pytest -v
```

## Naming & Virtual Collections
Kaggle's API does not expose a Collections/Lists endpoint (Collections are Web-UI-only). Isolation is enforced via explicit `--project` and strict lowercase slugs:
- **Notebooks:** `<kaggle-username>/antigravity-<project-lowercase>-<job>` (≤ 50 chars, `title == slug`, `is_private: true`).
- **Datasets (for local uploads):** `<kaggle-username>/antigravity-<project-lowercase>-data-<name>` (≤ 50 chars, private).
- **Virtual Collection Index:** `~/.kaggle/antigravity_collections.yaml` — tracks all notebooks/datasets per project, reproducibility metadata (`code_sha256`, `metadata_sha256`, `bundle_sha256`, `git_commit`), and a direct Kaggle search link (`kaggle.com/work/code?search=antigravity-<project>-`).

## Rotating Your Token
1. Revoke the old token and generate a new `KGAT_` token at `https://www.kaggle.com/settings`.
2. Replace the single line inside `~/.kaggle/access_token` (UTF-8, no BOM).
3. Verify with `kaggle_guard.py quota`.
