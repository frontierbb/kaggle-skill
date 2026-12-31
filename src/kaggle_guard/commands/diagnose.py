"""`diagnose` command: structured Kaggle log classification and fix suggestions."""

from __future__ import annotations

import argparse
import json
import re
import sys
from typing import Any

from kaggle_guard.backends import get_backend, parse_kernel_status
from kaggle_guard.config import (
    DEFAULT_DIAGNOSE_TAIL_LINES,
    EXIT_ERR,
    EXIT_KERNEL_FAILED,
    EXIT_OK,
    require_username,
)
from kaggle_guard.guards.policy import normalize_read_slug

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


# Matches tqdm / HuggingFace progress bar lines (carriage-return or newline mode).
_PROGRESS_BAR_RE = re.compile(
    r"^(?P<prefix>.*?)\s*(?:\b\d{1,3}%\|.*|\b\d+/\d+\s+\[[^\]]*(?:it/s|s/it)[^\]]*\])$"
)


def compact_progress_logs(raw: str) -> tuple[str, int]:
    r"""Collapse `\r` redraws and repeated tqdm progress-bar frames.

    Returns `(compacted_text, collapsed_count)` to save LLM context window
    without losing the final progress state or surrounding error lines.
    """
    normalized = raw.replace("\r\n", "\n")
    collapsed = 0
    out_lines: list[str] = []
    last_bar_prefix: str | None = None

    for raw_line in normalized.split("\n"):
        if "\r" in raw_line:
            segments = [seg for seg in raw_line.split("\r") if seg.strip()]
            if segments:
                collapsed += max(0, len(segments) - 1)
                line = segments[-1]
            else:
                line = ""
        else:
            line = raw_line

        m = _PROGRESS_BAR_RE.match(line.strip())
        if m:
            prefix = m.group("prefix").strip()
            if last_bar_prefix is not None and prefix == last_bar_prefix and out_lines:
                out_lines[-1] = line
                collapsed += 1
                continue
            last_bar_prefix = prefix
        else:
            last_bar_prefix = None

        out_lines.append(line)

    return "\n".join(out_lines), collapsed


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

    compacted_logs, collapsed = compact_progress_logs(logs_res.stdout)
    diag = classify_kaggle_logs(
        compacted_logs, status_state=state, tail_lines=args.tail
    )
    payload: dict[str, Any] = {
        "id": ref,
        "slug": slug,
        "state": state,
        "collapsed_progress_lines": collapsed,
        **diag,
    }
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
