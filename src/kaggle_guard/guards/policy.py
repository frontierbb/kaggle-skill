"""Governance policy enforcement: slugs, privacy, T4-only, symlinks, & sources."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, cast

from kaggle_guard.config import (
    ALLOWED_MACHINE_SHAPE,
    MAX_SLUG_LEN,
    PROTECTED_TORCH_PACKAGES,
    RESERVED_PROJECTS,
    SLUG_RE,
    GuardBlocked,
    read_active_token,
    require_username,
)
from kaggle_guard.guards.ast_check import check_no_sibling_imports
from kaggle_guard.guards.secrets import (
    is_forbidden_filename,
    scan_dir_with_optional_gitleaks,
    scan_file_for_secrets,
)


def sanitize_name(raw: str) -> str:
    """Normalize a raw label into lowercase ASCII kebab-case."""
    s = re.sub(r"[^a-z0-9-]+", "-", raw.lower()).strip("-")
    s = re.sub(r"-{2,}", "-", s)
    return s


def resolve_project(raw: str | None) -> str:
    """Resolve and validate an explicit project slug segment."""
    if not raw or not raw.strip():
        raise GuardBlocked(
            "Explicit --project <project-name> is required "
            "(silent cwd fallback is disabled to prevent cross-project overwrites)."
        )
    proj = sanitize_name(raw)
    if proj in RESERVED_PROJECTS:
        raise GuardBlocked(
            f"Invalid/reserved project name '{proj}' from --project. "
            "Pass a concrete project name (e.g., --project yt-education; "
            "'workspace' is reserved/legacy)."
        )
    return proj


def build_kernel_slug(project: str, job: str) -> str:
    """Build and length-check an `antigravity-<project>-<job>` kernel slug."""
    j = sanitize_name(job)
    if not j:
        raise GuardBlocked("Job name must contain at least one ASCII letter or digit.")
    prefix = f"antigravity-{project}-"
    if j.startswith(prefix):
        slug = j
    elif j.startswith("antigravity-"):
        raise GuardBlocked(
            f"Job slug '{j}' starts with 'antigravity-' for a different project; "
            f"expected prefix '{prefix}'."
        )
    else:
        slug = prefix + j
    if len(slug) > MAX_SLUG_LEN:
        over = len(slug) - MAX_SLUG_LEN
        raise GuardBlocked(
            f"Slug '{slug}' is {len(slug)} chars (max {MAX_SLUG_LEN}). "
            f"Shorten job name by {over} char(s)."
        )
    return slug


def build_dataset_slug(project: str, name: str) -> str:
    """Build and length-check an `antigravity-<project>-data-<name>` dataset slug."""
    n = sanitize_name(name)
    if not n:
        raise GuardBlocked(
            "Dataset name must contain at least one ASCII letter or digit."
        )
    prefix = f"antigravity-{project}-data-"
    slug = n if n.startswith(prefix) else prefix + n
    if len(slug) > MAX_SLUG_LEN:
        over = len(slug) - MAX_SLUG_LEN
        raise GuardBlocked(
            f"Dataset slug '{slug}' is {len(slug)} chars (max {MAX_SLUG_LEN}). "
            f"Shorten name by {over} char(s)."
        )
    return slug


def build_versioned_dataset_slug(project: str, job: str, hash8: str) -> str:
    """Build a <= 50-char private dataset slug with an 8-char bundle hash."""
    prefix = f"antigravity-{project}-data-"
    suffix = f"-{hash8}"
    max_job_len = MAX_SLUG_LEN - len(prefix) - len(suffix)
    if max_job_len < 1:
        raise GuardBlocked(
            f"Project '{project}' is too long to construct a versioned dataset slug "
            f"(max {MAX_SLUG_LEN} chars)."
        )
    job_clean = sanitize_name(job)
    if job_clean.startswith(f"antigravity-{project}-"):
        job_clean = job_clean[len(f"antigravity-{project}-") :]
    job_part = (job_clean[:max_job_len].rstrip("-")) or "src"
    return build_dataset_slug(project, f"{job_part}{suffix}")


def normalize_read_slug(raw: str, username: str) -> tuple[str, str]:
    """Validate and normalize a read-only kernel reference to `(owner/slug, slug)`."""
    raw = raw.strip()
    if "/" in raw:
        parts = raw.split("/")
        if len(parts) not in (2, 3):
            raise GuardBlocked(
                f"Invalid kernel ref '{raw}'. Expected <owner>/<slug> or <slug>."
            )
        owner, slug = parts[0], parts[1]
        if owner != username:
            raise GuardBlocked(
                f"Refusing to access kernel owned by '{owner}' "
                f"(configured user: '{username}')."
            )
    else:
        slug = raw
    if not slug.startswith("antigravity-"):
        raise GuardBlocked(
            f"Refusing to access personal notebook '{username}/{slug}'. "
            "kaggle_guard ONLY permits slugs starting with 'antigravity-'."
        )
    if not SLUG_RE.match(slug):
        raise GuardBlocked(f"Malformed kernel slug '{slug}'.")
    return f"{username}/{slug}", slug


def resolve_resume_source(
    resume_from: str, username: str, target_id: str
) -> tuple[str, str]:
    """Validate `--resume-from <prev-slug>` for mounting prior kernel outputs."""
    prev_ref, prev_slug = normalize_read_slug(resume_from, username)
    if prev_ref.lower() == target_id.lower():
        raise GuardBlocked(
            f"--resume-from '{prev_ref}' cannot match target kernel '{target_id}' "
            "(Kaggle rejects circular kernel_sources). Use a new stage slug "
            "(e.g. '<job>-s2')."
        )
    return prev_ref, prev_slug


def assert_no_symlinks_in_path(root: Path, target: Path, label: str) -> None:
    """Reject symlink root, escaping paths, or symlink components along `target`."""
    if root.is_symlink():
        raise GuardBlocked(f"Symlink directory is forbidden: {root}")
    cur = root
    try:
        rel_parts = target.relative_to(root).parts
    except ValueError as exc:
        raise GuardBlocked(f"{label} '{target}' escapes '{root}'.") from exc
    for part in rel_parts:
        cur = cur / part
        if cur.is_symlink():
            raise GuardBlocked(f"Symlink is forbidden inside {label}: {cur}")


def assert_no_symlinks_in_tree(root: Path, skip_dirs: set[str] | None = None) -> None:
    """Reject any symlink file or directory under `root`."""
    if root.is_symlink():
        raise GuardBlocked(f"Symlink directory is forbidden: {root}")
    skipped = skip_dirs or set()
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dp = Path(dirpath)
        kept_dirs: list[str] = []
        for d in dirnames:
            if d in skipped:
                continue
            cand = dp / d
            if cand.is_symlink():
                raise GuardBlocked(
                    f"Symlink directory is forbidden: {cand.relative_to(root)}"
                )
            kept_dirs.append(d)
        dirnames[:] = kept_dirs
        for f in filenames:
            cand = dp / f
            if cand.is_symlink():
                raise GuardBlocked(
                    f"Symlink file is forbidden: {cand.relative_to(root)}"
                )


def validate_sources(meta: dict[str, Any], username: str) -> None:
    """Block mounting personal own-account sources outside `antigravity-` or self."""
    self_id = str(meta.get("id", "")).strip().lower()
    for kind in ("kernel_sources", "dataset_sources", "model_sources"):
        raw_list = meta.get(kind, [])
        if raw_list is None:
            raw_list = []
        if not isinstance(raw_list, list):
            raise GuardBlocked(f"kernel-metadata.json '{kind}' must be a list.")
        for entry in cast(list[Any], raw_list):
            if not isinstance(entry, str) or not entry.strip() or "/" not in entry:
                raise GuardBlocked(
                    f"Invalid entry in '{kind}': {entry!r} (expected '<owner>/<slug>')."
                )
            norm_entry = entry.strip()
            owner, slug = norm_entry.split("/", 2)[:2]
            if owner.lower() == username.lower() and (
                not slug.startswith("antigravity-") or not SLUG_RE.match(slug)
            ):
                raise GuardBlocked(
                    f"Refusing to mount personal {kind} '{entry}': "
                    "own-account sources must use the 'antigravity-' prefix."
                )
            if kind == "kernel_sources" and self_id and norm_entry.lower() == self_id:
                raise GuardBlocked(
                    f"Kernel '{meta.get('id')}' cannot mount itself in kernel_sources "
                    "(circular dependency on Kaggle). Create a new stage slug "
                    "(e.g. '<job>-s2') with --resume-from <prev-slug>."
                )
    comp = meta.get("competition_sources", [])
    if comp is not None and (
        not isinstance(comp, list)
        or not all(isinstance(x, str) for x in cast(list[Any], comp))
    ):
        raise GuardBlocked(
            "kernel-metadata.json 'competition_sources' must be a list of strings."
        )


def parse_requirements_file(
    req_path: Path, allow_torch_override: bool, active_token: str
) -> list[str]:
    """Parse and validate a pinned requirements file for Kaggle jobs."""
    if req_path.is_symlink():
        raise GuardBlocked(f"Requirements file must not be a symlink: {req_path}")
    rp = req_path.resolve()
    if not rp.is_file():
        raise GuardBlocked(f"Requirements file not found: {rp}")
    scan_file_for_secrets(rp, active_token, display_name=rp.name)

    specs: list[str] = []
    for lineno, raw in enumerate(rp.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        if line.startswith("-"):
            raise GuardBlocked(
                f"Requirements line {lineno} ('{line}') uses pip flags; list only "
                "explicit package specs (e.g. 'transformers==4.49.0')."
            )
        pkg_match = re.match(r"^([A-Za-z0-9_.-]+)", line)
        if not pkg_match:
            raise GuardBlocked(
                f"Malformed package spec at {rp.name}:{lineno}: {line!r}"
            )
        pkg_norm = pkg_match.group(1).lower().replace("_", "-")
        if pkg_norm in PROTECTED_TORCH_PACKAGES and not allow_torch_override:
            raise GuardBlocked(
                f"Refusing to override Kaggle CUDA package '{pkg_norm}' "
                f"({rp.name}:{lineno}). Keep Kaggle's preinstalled PyTorch+CUDA, "
                "or pass --allow-torch-override explicitly."
            )
        specs.append(line)
    return specs


def validate_kernel_dir(
    job_dir: Path,
    cfg: dict[str, Any],
    project: str,
    cpu_only: bool = False,
    collision_checker: Any = None,
    use_gitleaks: bool = False,
) -> dict[str, Any]:
    """Enforce all kernel metadata, symlink, source, sibling-import, & secret rules."""
    if job_dir.is_symlink():
        raise GuardBlocked(f"Job directory must not be a symlink: {job_dir}")
    job_dir = job_dir.resolve()
    if not job_dir.is_dir():
        raise GuardBlocked(f"Job directory does not exist: {job_dir}")

    meta_path = job_dir / "kernel-metadata.json"
    if not meta_path.is_file():
        raise GuardBlocked(f"Missing kernel-metadata.json in {job_dir}")
    assert_no_symlinks_in_path(job_dir, meta_path, "kernel-metadata.json")
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise GuardBlocked(f"Invalid JSON in {meta_path}: {exc}") from exc
    if not isinstance(meta, dict):
        raise GuardBlocked("kernel-metadata.json must be a JSON object.")
    meta_map = cast(dict[str, Any], meta)
    meta = meta_map

    username = require_username(cfg)
    kid = meta.get("id", "")
    if not isinstance(kid, str) or "/" not in kid:
        raise GuardBlocked("kernel-metadata.json 'id' must be '<username>/<slug>'.")
    owner, slug = kid.split("/", 1)
    if owner != username:
        raise GuardBlocked(
            f"kernel-metadata.json owner '{owner}' != configured user '{username}'."
        )

    proj = resolve_project(project)
    expected_prefix = f"antigravity-{proj}-"
    if (
        not slug.startswith(expected_prefix)
        or len(slug) <= len(expected_prefix)
        or not SLUG_RE.match(slug)
    ):
        raise GuardBlocked(
            f"Slug '{slug}' must match '{expected_prefix}<job>' (lowercase kebab-case)."
        )
    if len(slug) > MAX_SLUG_LEN:
        raise GuardBlocked(f"Slug '{slug}' is {len(slug)} chars (max {MAX_SLUG_LEN}).")
    if meta.get("title") != slug:
        raise GuardBlocked(
            f"kernel-metadata.json 'title' ({meta.get('title')!r}) "
            f"must equal slug ({slug!r})."
        )
    if meta.get("is_private") is not True:
        raise GuardBlocked("Privacy invariant violated: 'is_private' MUST be true.")
    if meta.get("enable_tpu") is not False:
        raise GuardBlocked(
            "TPU BAN violated: 'enable_tpu' MUST be false. TPU is strictly forbidden."
        )

    if cpu_only:
        if meta.get("enable_gpu") is not False:
            raise GuardBlocked("--cpu-only requires 'enable_gpu': false.")
        if meta.get("machine_shape"):
            raise GuardBlocked("--cpu-only must not set 'machine_shape'.")
    else:
        if meta.get("enable_gpu") is not True:
            raise GuardBlocked(
                "Dual T4 policy requires 'enable_gpu': true (or pass --cpu-only)."
            )
        shape = meta.get("machine_shape")
        if shape != ALLOWED_MACHINE_SHAPE:
            raise GuardBlocked(
                f"GPU invariant violated: machine_shape={shape!r}. "
                f"ONLY '{ALLOWED_MACHINE_SHAPE}' (Dual T4) is allowed."
            )

    validate_sources(meta, username)
    if collision_checker is not None:
        collision_checker(cfg, proj, slug, "notebook")

    code_file = meta.get("code_file", "")
    if not isinstance(code_file, str) or not code_file.strip():
        raise GuardBlocked("kernel-metadata.json 'code_file' is missing.")
    code_raw = job_dir / code_file
    assert_no_symlinks_in_path(job_dir, code_raw, "code_file")
    code_path = code_raw.resolve()
    try:
        code_path.relative_to(job_dir)
    except ValueError as exc:
        raise GuardBlocked(
            f"code_file '{code_file}' escapes job directory '{job_dir}'."
        ) from exc
    if not code_path.is_file():
        raise GuardBlocked(f"code_file not found: {code_path}")

    active_tok = read_active_token(cfg)
    scan_file_for_secrets(code_path, active_tok, display_name=code_path.name)
    scan_file_for_secrets(meta_path, active_tok, display_name=meta_path.name)
    scan_dir_with_optional_gitleaks(job_dir, required=use_gitleaks)
    check_no_sibling_imports(job_dir, code_path)
    return meta


def validate_dataset_dir(
    ds_dir: Path,
    cfg: dict[str, Any],
    project: str,
    collision_checker: Any = None,
    use_gitleaks: bool = False,
) -> dict[str, Any]:
    """Validate dataset metadata, prefix isolation, symlinks, and secrets."""
    if ds_dir.is_symlink():
        raise GuardBlocked(f"Dataset directory must not be a symlink: {ds_dir}")
    ds_dir = ds_dir.resolve()
    if not ds_dir.is_dir():
        raise GuardBlocked(f"Dataset directory does not exist: {ds_dir}")
    assert_no_symlinks_in_tree(ds_dir)
    meta_path = ds_dir / "dataset-metadata.json"
    if not meta_path.is_file():
        raise GuardBlocked(f"Missing dataset-metadata.json in {ds_dir}")
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise GuardBlocked(f"Invalid JSON in {meta_path}: {exc}") from exc
    if not isinstance(meta, dict):
        raise GuardBlocked("dataset-metadata.json must be a JSON object.")
    meta = cast(dict[str, Any], meta)
    username = require_username(cfg)
    did = meta.get("id", "")
    if not isinstance(did, str) or "/" not in did:
        raise GuardBlocked("dataset-metadata.json 'id' must be '<username>/<slug>'.")
    owner, slug = did.split("/", 1)
    if owner != username:
        raise GuardBlocked(f"Owner mismatch: '{owner}' != '{username}'.")
    proj = resolve_project(project)
    prefix = f"antigravity-{proj}-data-"
    if (
        not slug.startswith(prefix)
        or len(slug) <= len(prefix)
        or not SLUG_RE.match(slug)
    ):
        raise GuardBlocked(
            f"Dataset slug '{slug}' must match '{prefix}<name>' (lowercase kebab-case)."
        )
    if len(slug) > MAX_SLUG_LEN:
        raise GuardBlocked(
            f"Dataset slug '{slug}' is {len(slug)} chars (max {MAX_SLUG_LEN})."
        )
    if meta.get("title") != slug:
        raise GuardBlocked(
            f"dataset-metadata.json 'title' ({meta.get('title')!r}) "
            f"must equal slug ({slug!r})."
        )
    if collision_checker is not None:
        collision_checker(cfg, proj, slug, "dataset")

    active_tok = read_active_token(cfg)
    for p in ds_dir.rglob("*"):
        if not p.is_file():
            continue
        rel = p.relative_to(ds_dir)
        reason = is_forbidden_filename(p.name)
        if reason:
            raise GuardBlocked(f"Forbidden {reason} inside dataset dir: {rel}")
        scan_file_for_secrets(p, active_tok, display_name=str(rel))
    scan_dir_with_optional_gitleaks(ds_dir, required=use_gitleaks)
    return meta
