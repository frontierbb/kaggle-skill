"""`preflight` command: 1-shot approval check, 2-phase smoke gates, & backoff."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, cast

from kaggle_guard.commands.doctor import load_or_refresh_host_profile
from kaggle_guard.commands.quota import fetch_quota
from kaggle_guard.config import (
    ALLOWED_MACHINE_SHAPE,
    DEFAULT_FULL_TIMEOUT_BUFFER,
    DEFAULT_MIN_FULL_TIMEOUT_SEC,
    DEFAULT_SMOKE_MAX_VRAM_PCT,
    EARLY_CHECK_LONG_SEC,
    EARLY_CHECK_MIN_SEC,
    EXIT_BLOCKED,
    EXIT_OK,
    FOLLOWUP_BACKOFF_SEC,
    MAX_KAGGLE_TIMEOUT_SEC,
    GuardBlocked,
    require_username,
)
from kaggle_guard.guards.ast_check import check_dual_t4_utilization
from kaggle_guard.guards.policy import resolve_project, validate_kernel_dir
from kaggle_guard.packaging.bundler import extract_bundle_sha256, sha256_file
from kaggle_guard.state.repository import check_no_cross_project_collision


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


def evaluate_smoke_promotion(
    smoke_path: Path,
    *,
    cpu_only: bool,
    max_vram_pct: float = DEFAULT_SMOKE_MAX_VRAM_PCT,
    timeout_buffer: float = DEFAULT_FULL_TIMEOUT_BUFFER,
    min_full_timeout: int = DEFAULT_MIN_FULL_TIMEOUT_SEC,
) -> tuple[dict[str, Any], int | None, list[str]]:
    """Evaluate 2-phase smoke telemetry gates and compute buffered full timeout."""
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
    receipt_map = cast(dict[str, Any], receipt)

    if receipt_map.get("status") != "ok":
        reasons.append(
            f"Smoke run did not succeed (status={receipt_map.get('status')!r})."
        )

    telemetry_raw = receipt_map.get("telemetry")
    if not isinstance(telemetry_raw, dict):
        reasons.append("Smoke receipt is missing 'telemetry' block.")
        return (
            {
                "smoke_receipt": str(rp),
                "smoke_status": receipt_map.get("status"),
                "gates_passed": False,
            },
            None,
            reasons,
        )
    telemetry = cast(dict[str, Any], telemetry_raw)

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
    session_plan: dict[str, Any] | None = None
    if not isinstance(est_full_sec, (int, float)) or float(est_full_sec) <= 0.0:
        reasons.append(
            "Smoke receipt missing positive telemetry.estimated_full_sec "
            "to auto-compute --timeout."
        )
    else:
        buffered = math.ceil(float(est_full_sec) * timeout_buffer)
        rounded = max(min_full_timeout, ((buffered + 59) // 60) * 60)
        if rounded > MAX_KAGGLE_TIMEOUT_SEC:
            est_hours = round(float(est_full_sec) / 3600.0, 2)
            effective_hours_per_session = 10.5
            est_sessions = max(2, math.ceil(est_hours / effective_hours_per_session))
            per_session_raw = math.ceil(
                (float(est_full_sec) / est_sessions) * timeout_buffer
            )
            per_session_timeout = min(
                40800,
                max(min_full_timeout, ((per_session_raw + 59) // 60) * 60),
            )
            session_plan = {
                "estimated_total_hours": est_hours,
                "effective_hours_per_session": effective_hours_per_session,
                "estimated_sessions": est_sessions,
                "recommended_timeout_per_session_sec": per_session_timeout,
                "resume_strategy": (
                    f"Split across ~{est_sessions} sessions with --timeout "
                    f"{per_session_timeout} each; let SafeDrain flush "
                    "checkpoints/state.json and chain sessions via "
                    "`kaggle-guard init --resume-from <prev-slug>`."
                ),
            }
            reasons.append(
                f"Auto-computed full timeout ({rounded}s = {rounded / 3600.0:.2f}h) "
                f"exceeds Kaggle's {MAX_KAGGLE_TIMEOUT_SEC}s (12.0h) single-run limit. "
                f"Suggested multi-session plan: ~{est_sessions} sessions x "
                f"--timeout {per_session_timeout}s via --resume-from."
            )
        else:
            recommended_timeout = rounded

    promotion: dict[str, Any] = {
        "smoke_receipt": str(rp),
        "smoke_status": receipt_map.get("status"),
        "peak_vram_gb": telemetry.get("peak_vram_gb"),
        "total_vram_gb": telemetry.get("total_vram_gb"),
        "peak_vram_pct": peak_vram_pct,
        "max_vram_pct_gate": max_vram_pct,
        "samples_per_sec": telemetry.get("samples_per_sec"),
        "estimated_full_sec": est_full_sec,
        "timeout_buffer": timeout_buffer,
        "recommended_timeout_sec": recommended_timeout,
        "session_plan": session_plan,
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
        promotion_block, auto_timeout, promo_reasons = evaluate_smoke_promotion(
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
    setup_info: dict[str, Any] = cast(dict[str, Any], profile.get("setup") or {})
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
            splan = promotion_block.get("session_plan")
            if isinstance(splan, dict):
                splan_map = cast(dict[str, Any], splan)
                print(
                    f"  Plan:    ~{splan_map['estimated_sessions']} sessions x "
                    f"--timeout {splan_map['recommended_timeout_per_session_sec']}s "
                    f"(est_total={splan_map['estimated_total_hours']}h)"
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
