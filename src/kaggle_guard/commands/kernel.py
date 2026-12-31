"""Kernel commands: preflight, init, bundle, validate, push, status, logs, output."""

from __future__ import annotations

import argparse
import base64
import datetime as dt
import hashlib
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

from kaggle_guard.backends import get_backend, parse_kernel_status
from kaggle_guard.commands.doctor import load_or_refresh_host_profile
from kaggle_guard.commands.quota import cmd_quota, fetch_quota
from kaggle_guard.config import (
    ALLOWED_MACHINE_SHAPE,
    DEFAULT_DIAGNOSE_TAIL_LINES,
    DEFAULT_FULL_TIMEOUT_BUFFER,
    DEFAULT_MIN_FULL_TIMEOUT_SEC,
    DEFAULT_SMOKE_MAX_VRAM_PCT,
    EARLY_CHECK_LONG_SEC,
    EARLY_CHECK_MIN_SEC,
    EXIT_BLOCKED,
    EXIT_ERR,
    EXIT_KERNEL_FAILED,
    EXIT_OK,
    FOLLOWUP_BACKOFF_SEC,
    MANIFEST_FILENAME,
    MAX_KAGGLE_TIMEOUT_SEC,
    MAX_SLUG_LEN,
    RECEIPT_FILENAME,
    GuardBlocked,
    read_active_token,
    require_username,
)
from kaggle_guard.guards.ast_check import check_dual_t4_utilization
from kaggle_guard.guards.policy import (
    build_kernel_slug,
    build_versioned_dataset_slug,
    normalize_read_slug,
    parse_requirements_file,
    resolve_project,
    resolve_resume_source,
    sanitize_name,
    validate_dataset_dir,
    validate_kernel_dir,
    validate_sources,
)
from kaggle_guard.packaging.bundler import (
    build_bundle_zip,
    collect_git_context,
    extract_bundle_sha256,
    render_bundle_runner,
    render_starter_template,
    sha256_file,
    validate_bundle_entry,
)
from kaggle_guard.state.repository import (
    check_no_cross_project_collision,
    record_notebook,
)

# Structured diagnostic rules ordered by root-cause specificity.
DIAGNOSE_RULES: list[dict[str, Any]] = [
    {
        "code": "CUDA_OOM",
        "category": "gpu_memory",
        "summary": "GPU out of memory on Kaggle Dual T4 (15 GB per GPU).",
        "retryable_after_fix": True,
        "early_fatal": True,
        "patterns": [
            re.compile(r"torch\.(?:cuda\.)?OutOfMemoryError", re.IGNORECASE),
            re.compile(r"CUDA out of memory", re.IGNORECASE),
            re.compile(r"CUBLAS_STATUS_ALLOC_FAILED", re.IGNORECASE),
            re.compile(r"CUDA error:\s*out of memory", re.IGNORECASE),
        ],
        "suggestions": [
            (
                "Reduce batch_size / per_device_train_batch_size and increase "
                "gradient_accumulation_steps."
            ),
            (
                "Enable gradient_checkpointing and/or 4-bit/8-bit quantization "
                "(bitsandbytes)."
            ),
            (
                "Shard large models across both T4 GPUs with device_map='auto' "
                "(2 x 15 GB VRAM) and call torch.cuda.empty_cache()."
            ),
            (
                "Run a short SMOKE_MODE=True check first to verify "
                "peak_vram_pct < 85% via `preflight --from-smoke`."
            ),
        ],
    },
    {
        "code": "SM75_DTYPE_UNSUPPORTED",
        "category": "gpu_compatibility",
        "summary": (
            "Unsupported dtype or kernel for Kaggle Dual T4 Turing architecture "
            "(sm_75)."
        ),
        "retryable_after_fix": True,
        "early_fatal": True,
        "patterns": [
            re.compile(
                r"BFloat16 is only supported on GPUs with compute capability",
                re.IGNORECASE,
            ),
            re.compile(
                r"(?:bfloat16|bf16).{0,40}not supported|"
                r"unsupported.{0,40}(?:bfloat16|bf16)",
                re.IGNORECASE,
            ),
            re.compile(
                r"FlashAttention only supports Ampere GPUs or newer",
                re.IGNORECASE,
            ),
            re.compile(
                r"(?:flash_attn|flash-attn|flash_attention_2).{0,50}"
                r"(?:sm_75|compute capability|not supported|No module named)",
                re.IGNORECASE,
            ),
            re.compile(r"No module named ['\"]flash_attn['\"]", re.IGNORECASE),
            re.compile(
                r"(?:sm_75|compute capability\s*7\.5).{0,40}not supported",
                re.IGNORECASE,
            ),
        ],
        "suggestions": [
            (
                "Replace bfloat16 / bf16=True with torch.float16 / fp16=True "
                "(T4 sm_75 lacks native bf16)."
            ),
            (
                "Use capability-aware dtype: torch.bfloat16 if "
                "torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16."
            ),
            (
                "Replace flash_attention_2 / flash_attn with "
                "attn_implementation='sdpa' or 'eager'."
            ),
        ],
    },
    {
        "code": "DISK_LIMIT_20GB",
        "category": "storage",
        "summary": "Exceeded Kaggle /kaggle/working (~20 GB) or container disk quota.",
        "retryable_after_fix": True,
        "early_fatal": True,
        "patterns": [
            re.compile(r"No space left on device", re.IGNORECASE),
            re.compile(r"Disk quota exceeded", re.IGNORECASE),
            re.compile(r"Insufficient disk space", re.IGNORECASE),
            re.compile(r"Errno 28\b", re.IGNORECASE),
        ],
        "suggestions": [
            (
                "Redirect caches and temp files to /tmp (HF_HOME=/tmp/hf_cache, "
                "TMPDIR=/tmp) instead of /kaggle/working."
            ),
            (
                "Limit saved checkpoints (save_total_limit=1 or 2) and delete "
                "intermediate files before final save."
            ),
            (
                "Filter unnecessary model shards/weights when downloading from "
                "HuggingFace (allow_patterns / ignore_patterns)."
            ),
        ],
    },
    {
        "code": "DEP_CONFLICT",
        "category": "environment",
        "summary": (
            "Python package dependency conflict, missing module, or ABI mismatch."
        ),
        "retryable_after_fix": True,
        "early_fatal": False,
        "patterns": [
            re.compile(r"ResolutionImpossible", re.IGNORECASE),
            re.compile(
                r"Cannot install .+ because these package versions have "
                r"conflicting dependencies",
                re.IGNORECASE,
            ),
            re.compile(
                r"pip's dependency resolver does not currently take into account",
                re.IGNORECASE,
            ),
            re.compile(r"ModuleNotFoundError:\s*No module named", re.IGNORECASE),
            re.compile(
                r"ImportError:\s*(?:cannot import name|.+undefined symbol)",
                re.IGNORECASE,
            ),
            re.compile(r"No matching distribution found for", re.IGNORECASE),
            re.compile(
                r"AttributeError:\s*module 'torch' has no attribute", re.IGNORECASE
            ),
        ],
        "suggestions": [
            (
                "Keep Kaggle's preinstalled PyTorch+CUDA; omit "
                "torch/torchvision/torchaudio from --requirements."
            ),
            (
                "Pin compatible upper-level packages via "
                "`init/bundle --requirements <file>` (Tier 1)."
            ),
            (
                "If dependencies still conflict with Kaggle's Python/packages, "
                "isolate them in a /tmp uv venv (Tier 2 in kernel_conventions.md)."
            ),
            (
                "If ModuleNotFoundError refers to a local project module, "
                "package all files with `kaggle-guard bundle --src <dir> "
                "--entry <entry>`."
            ),
        ],
    },
    {
        "code": "HARDWARE_GUARD_ABORT",
        "category": "hardware",
        "summary": (
            "Kernel aborted because expected NVIDIA Dual T4 GPU was not attached."
        ),
        "retryable_after_fix": True,
        "early_fatal": True,
        "patterns": [
            re.compile(r"\[ABORT\]\s*No CUDA GPU detected", re.IGNORECASE),
            re.compile(r"\[ABORT\]\s*Expected NVIDIA Tesla T4", re.IGNORECASE),
        ],
        "suggestions": [
            (
                "Verify kernel-metadata.json has enable_gpu=true, "
                "enable_tpu=false, machine_shape='NvidiaTeslaT4'."
            ),
            "Re-push without --cpu-only via `kaggle-guard push`.",
        ],
    },
    {
        "code": "SYNTAX_OR_NAME_ERROR",
        "category": "code",
        "summary": "Python syntax, indentation, or undefined name error in job script.",
        "retryable_after_fix": True,
        "early_fatal": True,
        "patterns": [
            re.compile(r"\b(?:SyntaxError|IndentationError|TabError|NameError):"),
        ],
        "suggestions": [
            (
                "Fix the reported line locally and run `python -m py_compile "
                "<script>` plus `kaggle-guard validate` before re-pushing."
            ),
        ],
    },
    {
        "code": "AUTH_OR_NETWORK_ERROR",
        "category": "network",
        "summary": (
            "Failed to access remote model/data repository "
            "(auth, gated repo, or network)."
        ),
        "retryable_after_fix": True,
        "early_fatal": False,
        "patterns": [
            re.compile(r"GatedRepoError|RepositoryNotFoundError", re.IGNORECASE),
            re.compile(r"\b(?:401|403)\s+Client Error\b", re.IGNORECASE),
            re.compile(
                r"Temporary failure in name resolution|MaxRetryError|ReadTimeoutError",
                re.IGNORECASE,
            ),
        ],
        "suggestions": [
            (
                "Verify kernel-metadata.json has enable_internet=true "
                "(do not pass --no-internet for HF/GitHub downloads)."
            ),
            (
                "Confirm the HuggingFace/GitHub repo and pinned revision are "
                "public and non-gated."
            ),
        ],
    },
    {
        "code": "CPU_RAM_OOM",
        "category": "system_memory",
        "summary": (
            "Container ran out of host CPU RAM (MemoryError or Linux OOM killer)."
        ),
        "retryable_after_fix": True,
        "early_fatal": True,
        "patterns": [
            re.compile(r"\bMemoryError\b"),
            re.compile(r"Cannot allocate memory", re.IGNORECASE),
            re.compile(r"exit code 137|SIGKILL|Killed\s*$"),
        ],
        "suggestions": [
            (
                "Stream large datasets (`datasets.load_dataset(..., "
                "streaming=True)`) instead of loading all into RAM."
            ),
            (
                "Lower DataLoader num_workers (e.g., 0 or 2) and free unused "
                "objects with `gc.collect()`."
            ),
        ],
    },
    {
        "code": "TIMEOUT_OR_CANCELLED",
        "category": "timeout",
        "summary": "Kernel execution timed out or was cancelled before completion.",
        "retryable_after_fix": True,
        "early_fatal": False,
        "patterns": [
            re.compile(r"Execution timed out|killed due to timeout", re.IGNORECASE),
            re.compile(r"\bTimeoutError\b"),
        ],
        "suggestions": [
            (
                "Run a short SMOKE_MODE=True pass and use "
                "`preflight --from-smoke <receipt>` to auto-compute a buffered "
                "--timeout."
            ),
            (
                "Increase --timeout (up to 43200s / 12h) while keeping "
                "remaining GPU quota >= 2.0h reserve."
            ),
        ],
    },
]


def build_monitoring_schedule(
    timeout_sec: int, estimated_sec: float | None = None
) -> dict[str, Any]:
    """Compute backoff timer checkpoints (early 3-5m gate + ETA) for Step D."""
    target_sec = (
        min(timeout_sec, max(60, int(math.ceil(estimated_sec))))
        if estimated_sec is not None and estimated_sec > 0
        else timeout_sec
    )
    if target_sec <= 240:
        early_sec = max(60, min(EARLY_CHECK_MIN_SEC, target_sec // 2))
    elif target_sec <= 900:
        early_sec = EARLY_CHECK_MIN_SEC
    else:
        early_sec = EARLY_CHECK_LONG_SEC

    checkpoints: list[int] = [early_sec]
    if target_sec >= 3600:
        mid_sec = min(1800, target_sec // 2)
        if mid_sec > early_sec and mid_sec < target_sec:
            checkpoints.append(mid_sec)
    if target_sec > checkpoints[-1]:
        checkpoints.append(target_sec)

    return {
        "strategy": "early-gate-backoff",
        "early_check_sec": early_sec,
        "checkpoints_sec": checkpoints,
        "followup_backoff_sec": FOLLOWUP_BACKOFF_SEC,
        "on_error_command": "diagnose <slug> --json",
    }


def classify_kaggle_logs(
    log_text: str,
    status_state: str,
    tail_lines: int = DEFAULT_DIAGNOSE_TAIL_LINES,
) -> dict[str, Any]:
    """Classify Kaggle kernel logs into structured error codes and fix hints."""
    lines = log_text.splitlines()
    findings: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []

    for rule in DIAGNOSE_RULES:
        matched_lines: list[str] = []
        for idx, line in enumerate(lines, start=1):
            if any(pat.search(line) for pat in rule["patterns"]):
                matched_lines.append(f"L{idx}: {line.strip()[:220]}")
                if len(matched_lines) >= 5:
                    break
        if not matched_lines:
            continue
        item = {
            "code": rule["code"],
            "category": rule["category"],
            "summary": rule["summary"],
            "retryable_after_fix": rule["retryable_after_fix"],
            "evidence": matched_lines,
            "suggestions": list(rule["suggestions"]),
        }
        if status_state == "COMPLETE" or (
            status_state in {"RUNNING", "QUEUED"} and not rule["early_fatal"]
        ):
            warnings.append(item)
        else:
            findings.append(item)

    if status_state == "CANCELLED" and not findings:
        timeout_rule = next(
            r for r in DIAGNOSE_RULES if r["code"] == "TIMEOUT_OR_CANCELLED"
        )
        findings.append(
            {
                "code": timeout_rule["code"],
                "category": timeout_rule["category"],
                "summary": timeout_rule["summary"],
                "retryable_after_fix": timeout_rule["retryable_after_fix"],
                "evidence": [f"Kernel status reported state={status_state}"],
                "suggestions": list(timeout_rule["suggestions"]),
            }
        )

    if findings:
        primary = findings[0]
        return {
            "ok": False,
            "primary_code": primary["code"],
            "summary": primary["summary"],
            "retryable_after_fix": primary["retryable_after_fix"],
            "findings": findings,
            "warnings": warnings,
            "total_log_lines": len(lines),
            "tail_excerpt": [],
        }

    if status_state == "COMPLETE":
        return {
            "ok": True,
            "primary_code": "OK",
            "summary": "Kernel completed without fatal errors.",
            "retryable_after_fix": False,
            "findings": [],
            "warnings": warnings,
            "total_log_lines": len(lines),
            "tail_excerpt": [],
        }

    if status_state in {"RUNNING", "QUEUED"}:
        return {
            "ok": True,
            "primary_code": "IN_PROGRESS",
            "summary": (
                f"Kernel is currently {status_state} with no early fatal "
                "errors detected."
            ),
            "retryable_after_fix": False,
            "findings": [],
            "warnings": warnings,
            "total_log_lines": len(lines),
            "tail_excerpt": [],
        }

    trimmed = list(lines)
    while trimmed and not trimmed[-1].strip():
        trimmed.pop()
    excerpt = trimmed[-tail_lines:] if tail_lines > 0 else trimmed
    return {
        "ok": False,
        "primary_code": "UNKNOWN_ERROR",
        "summary": (
            f"Kernel ended in state={status_state} without matching a known "
            "diagnostic signature; inspect tail_excerpt."
        ),
        "retryable_after_fix": False,
        "findings": [],
        "warnings": warnings,
        "total_log_lines": len(lines),
        "tail_excerpt": excerpt,
    }


def verify_run_receipt(out_dir: Path, allow_failed: bool) -> int:
    """Verify `_run_result.json` status, output existence, size, and SHA-256."""
    receipt_path = out_dir / RECEIPT_FILENAME
    if not receipt_path.is_file():
        print(
            f"[WARN] No {RECEIPT_FILENAME} receipt found in outputs; "
            "output integrity not verified."
        )
        return EXIT_OK
    try:
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"[FAILED] Invalid {RECEIPT_FILENAME}: {exc}", file=sys.stderr)
        return EXIT_OK if allow_failed else EXIT_KERNEL_FAILED
    if not isinstance(receipt, dict):
        print(f"[FAILED] {RECEIPT_FILENAME} must be a JSON object.", file=sys.stderr)
        return EXIT_OK if allow_failed else EXIT_KERNEL_FAILED

    if receipt.get("status") != "ok":
        err_type = receipt.get("error_type", "UnknownError")
        err_msg = receipt.get("error_message", "(no error message)")
        print(
            f"[FAILED] Job receipt status={receipt.get('status')!r}: "
            f"{err_type}: {err_msg}",
            file=sys.stderr,
        )
        return EXIT_OK if allow_failed else EXIT_KERNEL_FAILED

    outputs = receipt.get("outputs")
    if not isinstance(outputs, list):
        print(
            f"[FAILED] {RECEIPT_FILENAME} 'outputs' must be a list.",
            file=sys.stderr,
        )
        return EXIT_OK if allow_failed else EXIT_KERNEL_FAILED

    root = out_dir.resolve()
    errors: list[str] = []
    for item in outputs:
        if not isinstance(item, dict) or not isinstance(item.get("path"), str):
            errors.append(f"Malformed output entry: {item!r}")
            continue
        rel = item["path"]
        target = (root / rel).resolve()
        try:
            target.relative_to(root)
        except ValueError:
            errors.append(f"Output path escapes download dir: {rel!r}")
            continue
        if not target.is_file():
            errors.append(f"Missing output file listed in receipt: {rel}")
            continue
        expected_size = item.get("size_bytes")
        actual_size = target.stat().st_size
        if expected_size is not None and actual_size != expected_size:
            errors.append(
                f"Size mismatch for {rel}: expected {expected_size}, got {actual_size}"
            )
            continue
        expected_sha = item.get("sha256")
        if expected_sha is not None:
            actual_sha = sha256_file(target)
            if actual_sha != expected_sha:
                errors.append(
                    f"SHA-256 mismatch for {rel}: "
                    f"expected {expected_sha}, got {actual_sha}"
                )

    if errors:
        for err in errors:
            print(f"[FAILED] {err}", file=sys.stderr)
        return EXIT_OK if allow_failed else EXIT_KERNEL_FAILED

    print(
        f"[VERIFIED] Receipt {RECEIPT_FILENAME}: status=ok, "
        f"{len(outputs)} output file(s) matched size & SHA-256."
    )
    return EXIT_OK


def _evaluate_smoke_promotion(
    smoke_path: Path,
    *,
    cpu_only: bool,
    max_vram_pct: float = DEFAULT_SMOKE_MAX_VRAM_PCT,
    timeout_buffer: float = DEFAULT_FULL_TIMEOUT_BUFFER,
    min_full_timeout: int = DEFAULT_MIN_FULL_TIMEOUT_SEC,
) -> tuple[dict[str, Any], int | None, list[str]]:
    reasons: list[str] = []
    if smoke_path.is_symlink():
        reasons.append(f"Smoke receipt must not be a symlink: {smoke_path}")
        return {"smoke_receipt": str(smoke_path), "gates_passed": False}, None, reasons

    rp = smoke_path.resolve()
    if not rp.is_file():
        reasons.append(f"Smoke receipt not found: {rp}")
        return {"smoke_receipt": str(rp), "gates_passed": False}, None, reasons
    try:
        receipt = json.loads(rp.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        reasons.append(f"Invalid smoke receipt JSON ({rp.name}): {exc}")
        return {"smoke_receipt": str(rp), "gates_passed": False}, None, reasons
    if not isinstance(receipt, dict):
        reasons.append("Smoke receipt must be a JSON object.")
        return {"smoke_receipt": str(rp), "gates_passed": False}, None, reasons

    if receipt.get("status") != "ok":
        reasons.append(f"Smoke run did not succeed (status={receipt.get('status')!r}).")

    telemetry = receipt.get("telemetry")
    if not isinstance(telemetry, dict):
        reasons.append("Smoke receipt is missing 'telemetry' block.")
        return (
            {
                "smoke_receipt": str(rp),
                "smoke_status": receipt.get("status"),
                "gates_passed": False,
            },
            None,
            reasons,
        )

    peak_vram_pct = telemetry.get("peak_vram_pct")
    if not cpu_only:
        if not isinstance(peak_vram_pct, (int, float)):
            reasons.append(
                "Smoke receipt missing numeric telemetry.peak_vram_pct for GPU gate."
            )
        elif float(peak_vram_pct) >= max_vram_pct:
            reasons.append(
                f"Smoke peak VRAM {float(peak_vram_pct):.2f}% reached/exceeded "
                f"gate threshold ({max_vram_pct:.2f}%)."
            )

    est_full_sec = telemetry.get("estimated_full_sec")
    recommended_timeout: int | None = None
    if not isinstance(est_full_sec, (int, float)) or float(est_full_sec) <= 0.0:
        reasons.append(
            "Smoke receipt missing positive telemetry.estimated_full_sec "
            "to auto-compute --timeout."
        )
    else:
        buffered = math.ceil(float(est_full_sec) * timeout_buffer)
        rounded = max(min_full_timeout, ((buffered + 59) // 60) * 60)
        if rounded > MAX_KAGGLE_TIMEOUT_SEC:
            reasons.append(
                f"Auto-computed full timeout ({rounded}s = {rounded / 3600.0:.2f}h) "
                f"exceeds Kaggle's {MAX_KAGGLE_TIMEOUT_SEC}s (12.0h) single-run limit."
            )
        else:
            recommended_timeout = rounded

    promotion = {
        "smoke_receipt": str(rp),
        "smoke_status": receipt.get("status"),
        "peak_vram_gb": telemetry.get("peak_vram_gb"),
        "total_vram_gb": telemetry.get("total_vram_gb"),
        "peak_vram_pct": peak_vram_pct,
        "max_vram_pct_gate": max_vram_pct,
        "samples_per_sec": telemetry.get("samples_per_sec"),
        "estimated_full_sec": est_full_sec,
        "timeout_buffer": timeout_buffer,
        "recommended_timeout_sec": recommended_timeout,
        "gates_passed": len(reasons) == 0,
    }
    return promotion, recommended_timeout, reasons


def cmd_preflight(args: argparse.Namespace, cfg: dict[str, Any]) -> int:
    """Run host check, validate, timeout-aware quota check, and dry-run in one call."""
    blocked_reasons: list[str] = []
    warnings: list[str] = []

    effective_timeout = args.timeout
    promotion_block: dict[str, Any] | None = None
    if args.from_smoke:
        promotion_block, auto_timeout, promo_reasons = _evaluate_smoke_promotion(
            Path(args.from_smoke),
            cpu_only=args.cpu_only,
            max_vram_pct=args.max_vram_pct,
            timeout_buffer=args.timeout_buffer,
            min_full_timeout=args.min_full_timeout,
        )
        blocked_reasons.extend(promo_reasons)
        if auto_timeout is not None:
            effective_timeout = auto_timeout

    if not (60 <= effective_timeout <= MAX_KAGGLE_TIMEOUT_SEC):
        blocked_reasons.append(
            f"--timeout must be between 60 and {MAX_KAGGLE_TIMEOUT_SEC} seconds "
            f"(got {effective_timeout})."
        )

    profile, refreshed = load_or_refresh_host_profile(
        cfg,
        force_refresh=args.refresh_host,
        max_age_hours=args.max_profile_age_hours,
    )
    setup_info = profile.get("setup") or {}
    if not setup_info.get("ready", False):
        for act in setup_info.get("next_actions") or ["Plugin setup is incomplete."]:
            blocked_reasons.append(f"Setup incomplete: {act}")

    project = ""
    try:
        project = resolve_project(args.project)
    except GuardBlocked as exc:
        blocked_reasons.append(str(exc))

    job_dir = Path(args.dir)
    meta: dict[str, Any] | None = None
    if project:
        try:
            meta = validate_kernel_dir(
                job_dir,
                cfg,
                project=project,
                cpu_only=args.cpu_only,
                collision_checker=check_no_cross_project_collision,
            )
        except GuardBlocked as exc:
            blocked_reasons.append(str(exc))

    resolved_dir = job_dir.resolve()
    timeout_h = round(effective_timeout / 3600.0, 2)
    quota_block: dict[str, Any] = {
        "gpu_quota_required": not args.cpu_only and not args.no_run,
        "reserve_hours": cfg["reserve_hours"],
        "timeout_hours": timeout_h,
        "below_reserve": False,
        "requires_below_reserve_approval": False,
    }
    if not args.cpu_only and not args.no_run and setup_info.get("ready", False):
        try:
            q = fetch_quota(cfg)
        except Exception as exc:
            blocked_reasons.append(f"Could not verify GPU quota: {exc}")
        else:
            rem = q.gpu_remaining_h
            total_h = q.gpu_total_h
            reserve_h = float(cfg["reserve_hours"])
            if rem is None:
                blocked_reasons.append(
                    "Could not parse remaining GPU quota from `kaggle quota` output."
                )
            else:
                projected = round(rem - (effective_timeout / 3600.0), 2)
                below = rem < reserve_h or projected < reserve_h
                quota_block.update(
                    {
                        "gpu_remaining_h": rem,
                        "gpu_total_h": total_h,
                        "projected_remaining_h": projected,
                        "refresh_at": q.refresh_at,
                        "below_reserve": below,
                        "requires_below_reserve_approval": below,
                    }
                )
                if rem <= 0.0:
                    blocked_reasons.append(
                        "GPU weekly quota is exhausted (0.00h remaining)."
                    )
                elif below and not args.allow_below_reserve:
                    blocked_reasons.append(
                        f"Projected GPU quota {rem:.2f}h - {timeout_h:.2f}h = "
                        f"{projected:.2f}h is below reserve {reserve_h:.2f}h "
                        "(needs explicit --allow-below-reserve approval)."
                    )
                elif args.allow_below_reserve and projected < 0.0:
                    warnings.append(
                        f"Timeout ({timeout_h:.2f}h) exceeds remaining GPU quota "
                        f"({rem:.2f}h); run may be cut off."
                    )

    sources = list(args.source or [])
    target_block: dict[str, Any] = {}
    artifacts_block: dict[str, Any] = {}
    dry_run_command = ""

    if meta is not None and project:
        for k in (
            "dataset_sources",
            "competition_sources",
            "kernel_sources",
            "model_sources",
        ):
            sources.extend(meta.get(k) or [])
        slug = str(meta["title"])
        username = require_username(cfg)
        shape_label = "CPU" if args.cpu_only else ALLOWED_MACHINE_SHAPE
        kaggle_args = [
            "kernels",
            "push",
            "-p",
            str(resolved_dir),
            "--timeout",
            str(effective_timeout),
        ]
        if not args.cpu_only:
            kaggle_args.extend(["--accelerator", ALLOWED_MACHINE_SHAPE])
        if args.no_run:
            kaggle_args.append("--no-run")
        dry_run_command = f"kaggle {' '.join(kaggle_args)}"

        code_path = (resolved_dir / str(meta["code_file"])).resolve()
        meta_path = resolved_dir / "kernel-metadata.json"
        dual_warn = check_dual_t4_utilization(meta, code_path)
        if dual_warn:
            warnings.append(dual_warn)
        target_block = {
            "id": meta["id"],
            "slug": slug,
            "project": project,
            "collection": f"antigravity-{project}",
            "is_private": meta["is_private"],
            "machine_shape": shape_label,
            "enable_tpu": meta["enable_tpu"],
            "timeout_sec": effective_timeout,
            "timeout_hours": timeout_h,
            "kaggle_url": f"https://www.kaggle.com/code/{username}/{slug}",
            "kaggle_search_url": (
                f"https://www.kaggle.com/work/code?search=antigravity-{project}-"
            ),
        }
        artifacts_block = {
            "code_file": meta["code_file"],
            "code_sha256": sha256_file(code_path),
            "metadata_sha256": sha256_file(meta_path),
            "bundle_sha256": extract_bundle_sha256(code_path),
        }

    ok = len(blocked_reasons) == 0
    if promotion_block is not None:
        promotion_block["ready_to_promote"] = ok
    est_for_schedule = (
        promotion_block.get("estimated_full_sec")
        if promotion_block is not None
        else None
    )
    monitoring_schedule = build_monitoring_schedule(
        effective_timeout,
        estimated_sec=(
            float(est_for_schedule)
            if isinstance(est_for_schedule, (int, float))
            else None
        ),
    )
    report: dict[str, Any] = {
        "ok": ok,
        "blocked_reasons": blocked_reasons,
        "warnings": warnings,
        "host_profile_refreshed": refreshed,
        "setup_ready": bool(setup_info.get("ready", False)),
        "compatibility": profile.get("compatibility") or {},
        "target": target_block,
        "quota": quota_block,
        "promotion": promotion_block,
        "monitoring_schedule": monitoring_schedule,
        "sources": sources,
        "artifacts": artifacts_block,
        "dry_run_command": dry_run_command,
    }

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        status_tag = "PASS" if ok else "BLOCKED"
        print(f"[PREFLIGHT {status_tag}] {target_block.get('id', str(resolved_dir))}")
        if target_block:
            print(
                f"  Target:  {target_block['id']} | "
                f"shape={target_block['machine_shape']} | "
                f"timeout={effective_timeout}s | coll={target_block['collection']}"
            )
        if promotion_block:
            print(
                f"  Smoke:   vram={promotion_block['peak_vram_pct']}% "
                f"(gate < {promotion_block['max_vram_pct_gate']}%) | "
                f"sps={promotion_block['samples_per_sec']} | "
                f"est_full={promotion_block['estimated_full_sec']}s -> "
                f"auto_timeout={promotion_block['recommended_timeout_sec']}s"
            )
        if quota_block.get("gpu_remaining_h") is not None:
            print(
                f"  Quota:   {quota_block['gpu_remaining_h']:.2f}h / "
                f"{quota_block['gpu_total_h']:.2f}h -> projected "
                f"{quota_block['projected_remaining_h']:.2f}h "
                f"(reserve {quota_block['reserve_hours']:.2f}h, "
                f"reset {quota_block.get('refresh_at')})"
            )
        if dry_run_command:
            print(f"  Dry-run: {dry_run_command}")
        print(
            "  Monitor: early check at "
            f"{monitoring_schedule['early_check_sec']}s -> backoff "
            f"{monitoring_schedule['checkpoints_sec']}s"
        )
        for w in warnings:
            print(f"  [WARN]   {w}", file=sys.stderr)
        for reason in blocked_reasons:
            print(f"  [BLOCK]  {reason}", file=sys.stderr)

    return EXIT_OK if ok else EXIT_BLOCKED


def cmd_init(args: argparse.Namespace, cfg: dict[str, Any]) -> int:
    """Scaffold a compliant `kernel-metadata.json` and starter script."""
    project = resolve_project(args.project)
    slug = build_kernel_slug(project, args.job)
    job_dir = (
        Path(args.dir).resolve()
        if args.dir
        else (
            Path.cwd() / "antigravity_workspace" / "jobs" / sanitize_name(args.job)
        ).resolve()
    )
    job_dir.mkdir(parents=True, exist_ok=True)
    username = require_username(cfg)
    target_id = f"{username}/{slug}"
    if args.cpu_only and args.template == "dual-t4":
        raise GuardBlocked("--template dual-t4 cannot be combined with --cpu-only.")
    kernel_sources = list(args.kernel_source or [])
    resume_slug = ""
    if args.resume_from:
        prev_ref, resume_slug = resolve_resume_source(
            args.resume_from, username, target_id
        )
        if prev_ref not in kernel_sources:
            kernel_sources.append(prev_ref)
    meta = {
        "id": target_id,
        "title": slug,
        "code_file": args.code_file,
        "language": "python",
        "kernel_type": args.kernel_type,
        "is_private": True,
        "enable_gpu": not args.cpu_only,
        "enable_tpu": False,
        "enable_internet": not args.no_internet,
        "dataset_sources": args.dataset_source or [],
        "competition_sources": args.competition_source or [],
        "kernel_sources": kernel_sources,
        "model_sources": args.model_source or [],
    }
    validate_sources(meta, username)
    check_no_cross_project_collision(cfg, project, slug, "notebook")
    pinned_packages: list[str] = []
    if args.requirements:
        pinned_packages = parse_requirements_file(
            Path(args.requirements),
            allow_torch_override=args.allow_torch_override,
            active_token=read_active_token(cfg),
        )
    if not args.cpu_only:
        meta["machine_shape"] = ALLOWED_MACHINE_SHAPE
    meta_path = job_dir / "kernel-metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    code_path = job_dir / args.code_file
    if not code_path.exists() and args.code_file.endswith(".py"):
        code_path.write_text(
            render_starter_template(
                slug,
                args.cpu_only,
                pinned_packages,
                template=args.template,
                resume_slug=resume_slug,
            ),
            encoding="utf-8",
        )
    print(f"[INIT] {meta['id']} -> {job_dir}")
    print(
        f"       Virtual collection: antigravity-{project} "
        f"| slug_len={len(slug)}/{MAX_SLUG_LEN}"
    )
    if resume_slug:
        print(
            f"[RESUME] Mounted previous kernel output '{username}/{resume_slug}' "
            f"-> /kaggle/input/{resume_slug}"
        )
    return EXIT_OK


def cmd_bundle(args: argparse.Namespace, cfg: dict[str, Any]) -> int:
    """Bundle a multi-file Python project into a self-contained `run.py`."""
    project = resolve_project(args.project)
    slug = build_kernel_slug(project, args.job)
    src_dir = Path(args.src)
    job_dir = (
        Path(args.dir).resolve()
        if args.dir
        else (
            Path.cwd() / "antigravity_workspace" / "jobs" / sanitize_name(args.job)
        ).resolve()
    )

    username = require_username(cfg)
    target_id = f"{username}/{slug}"
    kernel_sources = list(args.kernel_source or [])
    resume_slug = ""
    if args.resume_from:
        prev_ref, resume_slug = resolve_resume_source(
            args.resume_from, username, target_id
        )
        if prev_ref not in kernel_sources:
            kernel_sources.append(prev_ref)
    dataset_sources = list(args.dataset_source or [])
    meta = {
        "id": target_id,
        "title": slug,
        "code_file": "run.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": not args.cpu_only,
        "enable_tpu": False,
        "enable_internet": not args.no_internet,
        "dataset_sources": dataset_sources,
        "competition_sources": args.competition_source or [],
        "kernel_sources": kernel_sources,
        "model_sources": args.model_source or [],
    }
    if not args.cpu_only:
        meta["machine_shape"] = ALLOWED_MACHINE_SHAPE
    validate_sources(meta, username)
    check_no_cross_project_collision(cfg, project, slug, "notebook")

    active_tok = read_active_token(cfg)
    pinned_packages: list[str] = []
    if args.requirements:
        pinned_packages = parse_requirements_file(
            Path(args.requirements),
            allow_torch_override=args.allow_torch_override,
            active_token=active_tok,
        )
    overflow_dir = (
        Path(args.overflow_dataset_dir).resolve() if args.overflow_dataset_dir else None
    )
    zip_bytes, included_files, _ = build_bundle_zip(
        src_dir,
        active_tok,
        respect_gitignore=not args.no_gitignore,
        allow_oversized=overflow_dir is not None,
        project=project,
        job=args.job,
    )
    entry_kind = validate_bundle_entry(args.entry, included_files)
    bundle_sha256 = hashlib.sha256(zip_bytes).hexdigest()

    dataset_bundle: tuple[str, str] | None = None
    staged_ds_slug = ""
    if overflow_dir is not None:
        hash8 = bundle_sha256[:8]
        staged_ds_slug = build_versioned_dataset_slug(project, args.job, hash8)
        zip_name = f"bundle_{hash8}.zip"
        overflow_dir.mkdir(parents=True, exist_ok=True)
        ds_meta = {
            "title": staged_ds_slug,
            "id": f"{username}/{staged_ds_slug}",
            "licenses": [{"name": "other"}],
        }
        (overflow_dir / "dataset-metadata.json").write_text(
            json.dumps(ds_meta, indent=2) + "\n", encoding="utf-8"
        )
        (overflow_dir / zip_name).write_bytes(zip_bytes)
        validate_dataset_dir(
            overflow_dir,
            cfg,
            project,
            collision_checker=check_no_cross_project_collision,
        )
        ds_ref = f"{username}/{staged_ds_slug}"
        if ds_ref not in meta["dataset_sources"]:
            meta["dataset_sources"].append(ds_ref)
        validate_sources(meta, username)
        dataset_bundle = (staged_ds_slug, zip_name)
        payload_b64 = ""
    else:
        payload_b64 = base64.b64encode(zip_bytes).decode("ascii")

    runner_src = render_bundle_runner(
        slug=slug,
        entry=args.entry,
        entry_kind=entry_kind,
        bundle_sha256=bundle_sha256,
        payload_b64=payload_b64,
        cpu_only=args.cpu_only,
        pinned_packages=pinned_packages,
        resume_slug=resume_slug,
        dataset_bundle=dataset_bundle,
    )

    job_dir.mkdir(parents=True, exist_ok=True)
    (job_dir / "kernel-metadata.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )
    (job_dir / "run.py").write_text(runner_src, encoding="utf-8")
    validate_kernel_dir(
        job_dir,
        cfg,
        project=project,
        cpu_only=args.cpu_only,
        collision_checker=check_no_cross_project_collision,
    )

    print(f"[BUNDLE] {meta['id']} -> {job_dir / 'run.py'}")
    print(
        f"         files={len(included_files)} | zip={len(zip_bytes)} bytes | "
        f"bundle_sha256={bundle_sha256}"
    )
    if overflow_dir is not None and staged_ds_slug:
        print(
            f"[OVERFLOW DATASET] Staged private versioned dataset "
            f"'{username}/{staged_ds_slug}' -> {overflow_dir}"
        )
        print(
            "                   After user approval, upload via: "
            f"kaggle-guard dataset-create --project {project} --dir {overflow_dir}"
        )
    if resume_slug:
        print(
            f"[RESUME] Mounted previous kernel output '{username}/{resume_slug}' "
            f"-> /kaggle/input/{resume_slug}"
        )
    return EXIT_OK


def cmd_validate(args: argparse.Namespace, cfg: dict[str, Any]) -> int:
    """Validate a kernel directory offline without pushing."""
    proj = args.project
    job_dir = Path(args.dir)
    meta = validate_kernel_dir(
        job_dir,
        cfg,
        project=proj,
        cpu_only=args.cpu_only,
        collision_checker=check_no_cross_project_collision,
    )
    code_path = (job_dir.resolve() / str(meta["code_file"])).resolve()
    dual_warn = check_dual_t4_utilization(meta, code_path)
    if dual_warn:
        print(f"[WARN] {dual_warn}", file=sys.stderr)
    print(
        f"[PASS] Validated {meta['id']} (private={meta['is_private']}, "
        f"gpu={meta['enable_gpu']}, tpu={meta['enable_tpu']}, "
        f"shape={meta.get('machine_shape', 'CPU')}, "
        f"len={len(meta['title'])}/{MAX_SLUG_LEN})"
    )
    return EXIT_OK


def cmd_push(args: argparse.Namespace, cfg: dict[str, Any]) -> int:
    """Validate, verify quota, push to Kaggle, and record in SQLite state."""
    if not (60 <= args.timeout <= MAX_KAGGLE_TIMEOUT_SEC):
        raise GuardBlocked(
            f"--timeout must be between 60 and {MAX_KAGGLE_TIMEOUT_SEC} seconds "
            f"(got {args.timeout})."
        )
    job_dir = Path(args.dir)
    project = resolve_project(args.project)
    meta = validate_kernel_dir(
        job_dir,
        cfg,
        project=project,
        cpu_only=args.cpu_only,
        collision_checker=check_no_cross_project_collision,
    )
    job_dir = job_dir.resolve()
    slug = meta["title"]
    dual_warn = check_dual_t4_utilization(
        meta, (job_dir / str(meta["code_file"])).resolve()
    )
    if dual_warn:
        print(f"[WARN] {dual_warn}", file=sys.stderr)

    if not args.cpu_only and not args.no_run:
        try:
            quota_info = fetch_quota(cfg)
        except Exception as exc:
            raise GuardBlocked(
                f"Could not verify GPU quota before push: {exc}"
            ) from exc
        rem = quota_info.gpu_remaining_h
        total_h = quota_info.gpu_total_h
        reserve_h = float(cfg["reserve_hours"])
        if rem is None:
            raise GuardBlocked(
                "Could not parse remaining GPU quota from `kaggle quota` output."
            )
        timeout_h = args.timeout / 3600.0
        projected_rem = rem - timeout_h
        total_str = f"{total_h:.2f}h" if total_h is not None else "unknown"
        print(
            f"[QUOTA] GPU remaining: {rem:.2f}h / {total_str} | "
            f"timeout: {timeout_h:.2f}h | projected: {projected_rem:.2f}h | "
            f"reserve: {reserve_h:.2f}h | reset: {quota_info.refresh_at}"
        )
        if rem <= 0.0:
            raise GuardBlocked("GPU weekly quota is exhausted (0.00h remaining).")
        if (rem < reserve_h or projected_rem < reserve_h) and not (
            args.allow_below_reserve
        ):
            raise GuardBlocked(
                f"Quota check failed: {rem:.2f}h - {timeout_h:.2f}h timeout = "
                f"{projected_rem:.2f}h, which is below reserve buffer "
                f"{reserve_h:.2f}h. Ask the user for explicit approval and "
                "re-run with --allow-below-reserve."
            )
        if args.allow_below_reserve and projected_rem < 0.0:
            print(
                f"[WARN] Timeout ({timeout_h:.2f}h) exceeds remaining weekly GPU "
                f"quota ({rem:.2f}h); run may be cut off.",
                file=sys.stderr,
            )

    accelerator = None if args.cpu_only else ALLOWED_MACHINE_SHAPE
    kaggle_args = [
        "kernels",
        "push",
        "-p",
        str(job_dir),
        "--timeout",
        str(args.timeout),
    ]
    if accelerator:
        kaggle_args.extend(["--accelerator", accelerator])
    if args.no_run:
        kaggle_args.append("--no-run")

    sources = list(args.source or [])
    for k in (
        "dataset_sources",
        "competition_sources",
        "kernel_sources",
        "model_sources",
    ):
        sources.extend(meta.get(k) or [])

    if args.dry_run:
        print(
            f"[DRY-RUN PASS] Would push {meta['id']} "
            f"-> collection 'antigravity-{project}'"
        )
        print(f"               Command: kaggle {' '.join(kaggle_args)}")
        return EXIT_OK

    shape_label = "CPU" if args.cpu_only else ALLOWED_MACHINE_SHAPE
    print(f"[PUSH] {meta['id']} | timeout={args.timeout}s | shape={shape_label}")
    res = get_backend(cfg).push_kernel(
        job_dir,
        timeout=args.timeout,
        accelerator=accelerator,
        no_run=args.no_run,
    )
    if res.returncode != 0:
        return res.returncode

    code_path = (job_dir / meta["code_file"]).resolve()
    meta_path = job_dir / "kernel-metadata.json"
    git_ctx = collect_git_context(Path.cwd())
    repro: dict[str, Any] = {
        "code_sha256": sha256_file(code_path),
        "metadata_sha256": sha256_file(meta_path),
        "bundle_sha256": extract_bundle_sha256(code_path),
        "timeout_sec": args.timeout,
        "git_commit": git_ctx.get("git_commit"),
        "git_dirty": git_ctx.get("git_dirty"),
    }
    manifest = {
        "schema_version": 1,
        "id": meta["id"],
        "project": project,
        "pushed_at_utc": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "machine_shape": shape_label,
        "sources": sources,
        "purpose": args.purpose or "",
        "repo_root": git_ctx.get("repo_root"),
        **repro,
    }
    manifest_path = job_dir / MANIFEST_FILENAME
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    coll = record_notebook(
        cfg,
        project=project,
        slug=slug,
        local_dir=str(job_dir),
        machine_shape=shape_label,
        sources=sources,
        purpose=args.purpose or "",
        legacy=False,
        repro=repro,
    )
    sched = build_monitoring_schedule(args.timeout)
    print(f"[MANIFEST] Wrote {manifest_path}")
    print(f"[INDEXED]  Collection 'antigravity-{project}' -> {cfg['state_db']}")
    print(f"[URL]      https://www.kaggle.com/code/{cfg['username']}/{slug}")
    print(f"[COLL]     Pin in Kaggle Web UI: {coll['kaggle_search_url']}")
    print(
        f"[CHECK]    Early gate: {sched['early_check_sec']}s -> "
        f"backoff {sched['checkpoints_sec']}s | on error: diagnose {slug} --json"
    )
    return EXIT_OK


def cmd_status(args: argparse.Namespace, cfg: dict[str, Any]) -> int:
    """Check execution status and return exit code 3 on ERROR/CANCELLED."""
    username = require_username(cfg)
    ref, slug = normalize_read_slug(args.slug, username)
    res = get_backend(cfg).kernel_status(ref)
    if res.returncode != 0:
        if args.json:
            print(
                json.dumps(
                    {
                        "id": ref,
                        "slug": slug,
                        "state": "UNKNOWN",
                        "raw": (res.stderr or res.stdout).strip(),
                    },
                    indent=2,
                )
            )
        else:
            print(res.stderr or res.stdout, file=sys.stderr)
        return EXIT_ERR
    parsed = parse_kernel_status(res.stdout or res.stderr)
    state = parsed["state"]
    if args.json:
        payload: dict[str, Any] = {"id": ref, "slug": slug, **parsed}
        if args.with_quota:
            payload["quota"] = fetch_quota(cfg).to_dict(include_raw=False)
        print(json.dumps(payload, indent=2))
    else:
        print(parsed["raw"])
        if args.with_quota:
            print()
            cmd_quota(argparse.Namespace(json=False), cfg)
    if state in {"ERROR", "CANCELLED"}:
        return EXIT_KERNEL_FAILED
    if state == "UNKNOWN":
        return EXIT_ERR
    return EXIT_OK


def cmd_files(args: argparse.Namespace, cfg: dict[str, Any]) -> int:
    """List output files produced by an Antigravity kernel."""
    username = require_username(cfg)
    ref, _ = normalize_read_slug(args.slug, username)
    return get_backend(cfg).kernel_files(ref).returncode


def cmd_logs(args: argparse.Namespace, cfg: dict[str, Any]) -> int:
    """Print execution logs of an Antigravity kernel."""
    username = require_username(cfg)
    ref, _ = normalize_read_slug(args.slug, username)
    res = get_backend(cfg).kernel_logs(ref)
    if res.returncode != 0:
        print(res.stderr or res.stdout, file=sys.stderr)
        return res.returncode
    lines = res.stdout.splitlines()
    if args.tail and len(lines) > args.tail:
        omitted = len(lines) - args.tail
        print(f"... ({omitted} earlier lines omitted; showing last {args.tail}) ...")
        lines = lines[-args.tail :]
    print("\n".join(lines))
    return EXIT_OK


def cmd_diagnose(args: argparse.Namespace, cfg: dict[str, Any]) -> int:
    """Classify Kaggle kernel logs into structured error codes and fix hints."""
    username = require_username(cfg)
    ref, slug = normalize_read_slug(args.slug, username)
    backend = get_backend(cfg)

    status_res = backend.kernel_status(ref)
    if status_res.returncode != 0:
        detail = (status_res.stderr or status_res.stdout).strip()
        if args.json:
            print(
                json.dumps(
                    {
                        "id": ref,
                        "slug": slug,
                        "state": "UNKNOWN",
                        "ok": False,
                        "primary_code": "CLI_ERROR",
                        "summary": f"Failed to fetch kernel status: {detail}",
                    },
                    indent=2,
                )
            )
        else:
            print(f"[ERROR] Failed to fetch kernel status: {detail}", file=sys.stderr)
        return EXIT_ERR

    state = parse_kernel_status(status_res.stdout or status_res.stderr)["state"]
    logs_res = backend.kernel_logs(ref)
    if logs_res.returncode != 0:
        detail = (logs_res.stderr or logs_res.stdout).strip()
        if args.json:
            print(
                json.dumps(
                    {
                        "id": ref,
                        "slug": slug,
                        "state": state,
                        "ok": False,
                        "primary_code": "CLI_ERROR",
                        "summary": f"Failed to fetch kernel logs: {detail}",
                    },
                    indent=2,
                )
            )
        else:
            print(f"[ERROR] Failed to fetch kernel logs: {detail}", file=sys.stderr)
        return EXIT_ERR

    diag = classify_kaggle_logs(
        logs_res.stdout, status_state=state, tail_lines=args.tail
    )
    payload: dict[str, Any] = {"id": ref, "slug": slug, "state": state, **diag}
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(
            f"[DIAGNOSE] {slug} | state={state} | code={diag['primary_code']} "
            f"| lines={diag['total_log_lines']}"
        )
        print(f"  Summary: {diag['summary']}")
        for finding in diag["findings"]:
            print(f"  Finding: [{finding['code']}] ({finding['category']})")
            for ev in finding["evidence"][:3]:
                print(f"    - {ev}")
            print("  Suggested fixes:")
            for fix in finding["suggestions"]:
                print(f"    * {fix}")
        if diag["tail_excerpt"]:
            print(f"  Tail excerpt (last {len(diag['tail_excerpt'])} lines):")
            for line in diag["tail_excerpt"]:
                print(f"    {line}")
        if diag["warnings"]:
            warn_codes = ", ".join(w["code"] for w in diag["warnings"])
            print(f"  Non-fatal warnings observed: {warn_codes}")

    if not diag["ok"] or state in {"ERROR", "CANCELLED"}:
        return EXIT_KERNEL_FAILED
    if state == "UNKNOWN":
        return EXIT_ERR
    return EXIT_OK


def cmd_output(args: argparse.Namespace, cfg: dict[str, Any]) -> int:
    """Verify kernel completion, download outputs, and validate receipt hashes."""
    username = require_username(cfg)
    ref, slug = normalize_read_slug(args.slug, username)
    backend = get_backend(cfg)
    status_res = backend.kernel_status(ref)
    if status_res.returncode != 0:
        detail = (status_res.stderr or status_res.stdout).strip()
        raise GuardBlocked(f"Could not verify kernel status before download: {detail}")
    state = parse_kernel_status(status_res.stdout or status_res.stderr)["state"]
    if state != "COMPLETE" and not args.allow_failed:
        raise GuardBlocked(
            f"Refusing to download outputs for '{slug}' in state '{state}'. "
            "Wait for COMPLETE or pass --allow-failed to inspect partial artifacts."
        )
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    res = backend.kernel_output(ref, out_dir)
    if res.returncode != 0:
        return res.returncode
    print(f"[OK] Downloaded outputs for '{slug}' -> {out_dir}")
    return verify_run_receipt(out_dir, allow_failed=args.allow_failed)
