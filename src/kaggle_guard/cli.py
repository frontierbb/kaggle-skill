"""Argparse CLI router & exit code mapping (0/1/2/3) for `kaggle-guard`."""

from __future__ import annotations

import argparse
import io
import sys

from kaggle_guard.commands.dataset import (
    cmd_dataset_create,
    cmd_dataset_init,
    cmd_dataset_version,
)
from kaggle_guard.commands.diagnose import cmd_diagnose
from kaggle_guard.commands.doctor import cmd_doctor
from kaggle_guard.commands.index import cmd_index, cmd_list, cmd_register
from kaggle_guard.commands.kernel import (
    cmd_bundle,
    cmd_files,
    cmd_init,
    cmd_logs,
    cmd_output,
    cmd_push,
    cmd_status,
    cmd_validate,
)
from kaggle_guard.commands.preflight import cmd_preflight
from kaggle_guard.commands.quota import cmd_quota
from kaggle_guard.commands.setup import cmd_setup
from kaggle_guard.commands.watch import (
    AGENT_CALLBACK_PRESETS,
    DEFAULT_CALLBACK_TIMEOUT_SEC,
    DEFAULT_WATCH_INTERVAL_SEC,
    DEFAULT_WATCH_MAX_ERRORS,
    DEFAULT_WATCH_MAX_WAIT_SEC,
    cmd_watch,
)
from kaggle_guard.config import (
    DEFAULT_DIAGNOSE_TAIL_LINES,
    DEFAULT_FULL_TIMEOUT_BUFFER,
    DEFAULT_MIN_FULL_TIMEOUT_SEC,
    DEFAULT_PROFILE_MAX_AGE_HOURS,
    DEFAULT_SMOKE_MAX_VRAM_PCT,
    EXIT_BLOCKED,
    EXIT_ERR,
    MIN_GPU_RESERVE_HOURS,
    GuardBlocked,
    load_config,
)


def _configure_stdio() -> None:
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[reportUnknownMemberType]
    if isinstance(sys.stderr, io.TextIOWrapper):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[reportUnknownMemberType]


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line argument parser for `kaggle-guard`."""
    ap = argparse.ArgumentParser(
        description=(
            "Hard-enforced Kaggle Dual T4 wrapper CLI (kaggle-t4-worker plugin)."
        )
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_st = sub.add_parser(
        "setup",
        help="Configure non-secret .env and ACL-locked ~/.kaggle/access_token.",
    )
    p_st.add_argument("--username", default="")
    p_st.add_argument("--reserve-hours", type=float, default=MIN_GPU_RESERVE_HOURS)
    p_st.add_argument("--env-file", default=None)
    p_st.add_argument("--token-file", default=None)
    p_st.add_argument("--skip-token", action="store_true")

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
        default=None,
        choices=["dual-t4", "gpu-t4"],
        help=(
            "Starter template for GPU jobs: 'dual-t4' (default, 2xT4 workers/"
            "DDP/balanced + SafeDrain + resume) or legacy 'gpu-t4'."
        ),
    )
    p_i.add_argument(
        "--mode",
        default="ddp",
        choices=["workers", "ddp", "balanced"],
        help=(
            "Dual-T4 orchestration mode for the default template: 'workers' "
            "(2 independent cuda:0/cuda:1 workers for DS/batch inference), "
            "'ddp' (torchrun 2-GPU DDP, default), or 'balanced' (device_map)."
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
    p_b.add_argument(
        "--gitleaks",
        action="store_true",
        help="Also run external `gitleaks detect` across the source directory.",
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
    p_v.add_argument(
        "--gitleaks",
        action="store_true",
        help="Also run external `gitleaks detect` across the job directory.",
    )

    p_p = sub.add_parser(
        "push",
        help="Validate, check quota, push to Kaggle (Dual T4 ONLY), and update state.",
    )
    p_p.add_argument("--dir", required=True)
    p_p.add_argument("--project", required=True)
    p_p.add_argument(
        "--timeout", type=int, default=1200, help="Run timeout in seconds (60..43200)."
    )
    p_p.add_argument(
        "--purpose", default="", help="Short note stored in Virtual Collection state."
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
    p_lg.add_argument(
        "--raw",
        action="store_true",
        help="Disable tqdm / progress-bar compaction and print raw logs.",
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

    p_w = sub.add_parser(
        "watch",
        help=(
            "Lightweight local background watcher (0 LLM tokens): poll status "
            "every 2-3 min and notify/auto-diagnose on COMPLETE/ERROR/CANCELLED."
        ),
    )
    p_w.add_argument("slug")
    p_w.add_argument(
        "--interval",
        type=int,
        default=DEFAULT_WATCH_INTERVAL_SEC,
        help="Poll interval in seconds (>= 30, default 150).",
    )
    p_w.add_argument(
        "--max-wait",
        type=int,
        default=DEFAULT_WATCH_MAX_WAIT_SEC,
        help="Maximum watch duration in seconds (default 45000 = 12.5h).",
    )
    p_w.add_argument(
        "--max-errors",
        type=int,
        default=DEFAULT_WATCH_MAX_ERRORS,
        help="Consecutive transient status errors before aborting (default 5).",
    )
    p_w.add_argument(
        "--desktop",
        action="store_true",
        help="Send native OS desktop notification on completion/failure.",
    )
    p_w.add_argument(
        "--webhook",
        default=None,
        help="POST completion/failure JSON event to an http(s) webhook URL.",
    )
    p_w.add_argument(
        "--event-file",
        default=None,
        help="Atomically write terminal JSON event to this local file path.",
    )
    p_w.add_argument(
        "--no-diagnose",
        action="store_true",
        help="Skip automatic log diagnosis on ERROR/CANCELLED.",
    )
    p_w.add_argument(
        "--auto-output",
        default=None,
        help="Automatically download & verify outputs into this dir on COMPLETE.",
    )
    p_w.add_argument(
        "--detach",
        action="store_true",
        help=(
            "Spawn the watcher in a detached background process and exit "
            "immediately (non-blocking for coding agents, 0 LLM tokens while waiting)."
        ),
    )
    p_w.add_argument(
        "--log-file",
        default=None,
        help=(
            "Log file path for --detach mode "
            "(default ~/.kaggle/antigravity_watch/<slug>.log)."
        ),
    )
    p_w.add_argument(
        "--on-finish-cmd",
        default=None,
        help=(
            "Headless callback command to run on completion/failure "
            "(supports {event_file}, {slug}, {state}, {output_dir}, {primary_code})."
        ),
    )
    p_w.add_argument(
        "--agent-callback",
        default=None,
        choices=sorted(AGENT_CALLBACK_PRESETS),
        help=(
            "Built-in headless agent wake-up preset (claude, codex, gemini) "
            "with safety prompt forbidding unapproved re-pushes."
        ),
    )
    p_w.add_argument(
        "--callback-cwd",
        default=None,
        help="Working directory for --on-finish-cmd / --agent-callback (default: cwd).",
    )
    p_w.add_argument(
        "--callback-timeout",
        type=int,
        default=DEFAULT_CALLBACK_TIMEOUT_SEC,
        help="Timeout in seconds for finish callback execution (default 300).",
    )
    p_w.add_argument("--json", action="store_true")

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
    p_dc.add_argument(
        "--gitleaks",
        action="store_true",
        help="Also run external `gitleaks detect` across the dataset directory.",
    )

    p_dv = sub.add_parser(
        "dataset-version", help="Push a new version of a PRIVATE Kaggle dataset."
    )
    p_dv.add_argument("--dir", required=True)
    p_dv.add_argument("--project", required=True)
    p_dv.add_argument("-m", "--message", required=True)
    p_dv.add_argument("--purpose", default="")
    p_dv.add_argument("--dry-run", action="store_true")
    p_dv.add_argument(
        "--gitleaks",
        action="store_true",
        help="Also run external `gitleaks detect` across the dataset directory.",
    )

    p_r = sub.add_parser(
        "register",
        help="Register an existing Antigravity kernel in Virtual Collections state.",
    )
    p_r.add_argument("--project", required=True)
    p_r.add_argument("--slug", required=True)
    p_r.add_argument("--purpose", default="")
    p_r.add_argument("--local-dir", default="")
    p_r.add_argument("--source", action="append", default=[])
    p_r.add_argument("--legacy", action="store_true")

    p_x = sub.add_parser(
        "index", help="Display Virtual Collections state and Kaggle Web UI pin URLs."
    )
    p_x.add_argument("--project", default=None)
    p_x.add_argument("--json", action="store_true")

    return ap


def main(argv: list[str] | None = None) -> int:
    """Parse arguments, dispatch the subcommand, and map errors to exit codes."""
    _configure_stdio()
    ap = build_parser()
    args = ap.parse_args(argv)
    cfg = load_config()
    handlers = {
        "setup": cmd_setup,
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
        "watch": cmd_watch,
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
