"""Kernel commands: init, bundle, validate, push, status, files, logs, output."""

from __future__ import annotations

import argparse
import base64
import datetime as dt
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, cast

from kaggle_guard.backends import get_backend, parse_kernel_status
from kaggle_guard.commands.diagnose import compact_progress_logs
from kaggle_guard.commands.preflight import build_monitoring_schedule
from kaggle_guard.commands.quota import cmd_quota, fetch_quota
from kaggle_guard.config import (
    ALLOWED_MACHINE_SHAPE,
    EXIT_ERR,
    EXIT_KERNEL_FAILED,
    EXIT_OK,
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
    receipt_map = cast(dict[str, Any], receipt)

    if receipt_map.get("status") != "ok":
        err_type = receipt_map.get("error_type", "UnknownError")
        err_msg = receipt_map.get("error_message", "(no error message)")
        print(
            f"[FAILED] Job receipt status={receipt_map.get('status')!r}: "
            f"{err_type}: {err_msg}",
            file=sys.stderr,
        )
        return EXIT_OK if allow_failed else EXIT_KERNEL_FAILED

    outputs = receipt_map.get("outputs")
    if not isinstance(outputs, list):
        print(
            f"[FAILED] {RECEIPT_FILENAME} 'outputs' must be a list.",
            file=sys.stderr,
        )
        return EXIT_OK if allow_failed else EXIT_KERNEL_FAILED

    root = out_dir.resolve()
    errors: list[str] = []
    for raw_item in cast(list[Any], outputs):
        if not isinstance(raw_item, dict):
            errors.append(f"Malformed output entry: {raw_item!r}")
            continue
        item = cast(dict[str, Any], raw_item)
        rel = item.get("path")
        if not isinstance(rel, str):
            errors.append(f"Malformed output entry: {item!r}")
            continue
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
        f"{len(cast(list[Any], outputs))} output file(s) matched size & SHA-256."
    )
    return EXIT_OK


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
    effective_template = args.template or "dual-t4"
    execution_mode = getattr(args, "mode", "ddp") or "ddp"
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
                template=effective_template,
                resume_slug=resume_slug,
                execution_mode=execution_mode,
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
    dataset_sources: list[str] = list(args.dataset_source or [])
    meta: dict[str, Any] = {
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
        use_gitleaks=bool(getattr(args, "gitleaks", False)),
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
        use_gitleaks=bool(getattr(args, "gitleaks", False)),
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
    """Print execution logs of an Antigravity kernel (compacting tqdm by default)."""
    username = require_username(cfg)
    ref, _ = normalize_read_slug(args.slug, username)
    res = get_backend(cfg).kernel_logs(ref)
    if res.returncode != 0:
        print(res.stderr or res.stdout, file=sys.stderr)
        return res.returncode
    raw_logs = res.stdout
    collapsed = 0
    if not getattr(args, "raw", False):
        raw_logs, collapsed = compact_progress_logs(raw_logs)
    lines = raw_logs.splitlines()
    if collapsed > 0:
        print(
            f"[INFO] Collapsed {collapsed} progress-bar redraw(s) "
            "(pass --raw for full)."
        )
    if args.tail and len(lines) > args.tail:
        omitted = len(lines) - args.tail
        print(f"... ({omitted} earlier lines omitted; showing last {args.tail}) ...")
        lines = lines[-args.tail :]
    print("\n".join(lines))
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
