"""Private dataset commands: dataset-init, dataset-create, dataset-version."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from kaggle_guard.backends import get_backend
from kaggle_guard.config import EXIT_OK, MAX_SLUG_LEN, require_username
from kaggle_guard.guards.policy import (
    build_dataset_slug,
    resolve_project,
    validate_dataset_dir,
)
from kaggle_guard.state.repository import (
    check_no_cross_project_collision,
    record_dataset,
)


def cmd_dataset_init(args: argparse.Namespace, cfg: dict[str, Any]) -> int:
    """Scaffold `dataset-metadata.json` for a private local dataset upload."""
    project = resolve_project(args.project)
    slug = build_dataset_slug(project, args.name)
    ds_dir = Path(args.dir).resolve()
    ds_dir.mkdir(parents=True, exist_ok=True)
    username = require_username(cfg)
    meta = {
        "title": slug,
        "id": f"{username}/{slug}",
        "licenses": [{"name": "other"}],
    }
    (ds_dir / "dataset-metadata.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"[INIT DATASET] {meta['id']} -> {ds_dir} "
        f"(len={len(slug)}/{MAX_SLUG_LEN}, private on upload)"
    )
    return EXIT_OK


def cmd_dataset_create(args: argparse.Namespace, cfg: dict[str, Any]) -> int:
    """Validate and upload a new private Kaggle dataset."""
    ds_dir = Path(args.dir).resolve()
    project = resolve_project(args.project)
    meta = validate_dataset_dir(
        ds_dir,
        cfg,
        project,
        collision_checker=check_no_cross_project_collision,
        use_gitleaks=bool(getattr(args, "gitleaks", False)),
    )
    slug = meta["title"]
    kargs = ["datasets", "create", "-p", str(ds_dir), "-r", "zip"]
    if args.dry_run:
        print(f"[DRY-RUN PASS] Would create PRIVATE dataset {meta['id']}")
        print(f"               Command: kaggle {' '.join(kargs)}")
        return EXIT_OK
    res = get_backend(cfg).dataset_create(ds_dir)
    if res.returncode != 0:
        return res.returncode
    record_dataset(
        cfg,
        project=project,
        slug=slug,
        local_dir=str(ds_dir),
        purpose=args.purpose or "",
    )
    print(
        f"[INDEXED] Private dataset {meta['id']} -> collection 'antigravity-{project}'"
    )
    return EXIT_OK


def cmd_dataset_version(args: argparse.Namespace, cfg: dict[str, Any]) -> int:
    """Validate and upload a new version of an existing private Kaggle dataset."""
    ds_dir = Path(args.dir).resolve()
    project = resolve_project(args.project)
    meta = validate_dataset_dir(
        ds_dir,
        cfg,
        project,
        collision_checker=check_no_cross_project_collision,
        use_gitleaks=bool(getattr(args, "gitleaks", False)),
    )
    slug = meta["title"]
    if args.dry_run:
        print(f"[DRY-RUN PASS] Would push new version of PRIVATE dataset {meta['id']}")
        return EXIT_OK
    res = get_backend(cfg).dataset_version(ds_dir, args.message)
    if res.returncode != 0:
        return res.returncode
    record_dataset(
        cfg,
        project=project,
        slug=slug,
        local_dir=str(ds_dir),
        purpose=args.purpose or args.message,
    )
    print(f"[INDEXED] Updated private dataset {meta['id']}")
    return EXIT_OK
