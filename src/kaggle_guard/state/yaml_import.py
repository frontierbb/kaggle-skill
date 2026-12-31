"""One-time migration from legacy `antigravity_collections.yaml` into SQLite."""

from __future__ import annotations

import datetime as dt
import json
import sqlite3
import sys
from pathlib import Path
from typing import Any, cast

YAML_IMPORT_MARKER_VERSION = 1001
_WARNED_YAML_PATHS: set[Path] = set()


def maybe_import_legacy_yaml(
    conn: sqlite3.Connection, yaml_path: Path, username: str = ""
) -> int:
    """Import legacy YAML collections into SQLite once if present and PyYAML exists."""
    if not yaml_path.is_file():
        return 0
    row = conn.execute(
        "SELECT 1 FROM schema_migrations WHERE version = ?",
        (YAML_IMPORT_MARKER_VERSION,),
    ).fetchone()
    if row is not None:
        return 0

    try:
        import yaml  # type: ignore[import-untyped]
    except ImportError:
        resolved = yaml_path.resolve()
        if resolved not in _WARNED_YAML_PATHS:
            _WARNED_YAML_PATHS.add(resolved)
            print(
                f"[WARN] Legacy index '{resolved}' exists but PyYAML is not "
                "installed, so legacy runs/datasets were not migrated to SQLite. "
                "Install the optional extra to migrate: "
                "uv tool install --force 'kaggle-guard[legacy-yaml]'",
                file=sys.stderr,
            )
        return 0

    try:
        raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    except Exception as exc:
        resolved = yaml_path.resolve()
        if resolved not in _WARNED_YAML_PATHS:
            _WARNED_YAML_PATHS.add(resolved)
            print(
                f"[WARN] Failed to parse legacy index '{resolved}': {exc}. "
                "Legacy runs/datasets were not migrated to SQLite.",
                file=sys.stderr,
            )
        return 0

    if not isinstance(raw, dict):
        return 0
    raw_map = cast(dict[str, Any], raw)

    colls_raw = raw_map.get("collections")
    if not isinstance(colls_raw, dict):
        return 0
    colls = cast(dict[str, Any], colls_raw)

    imported = 0
    now = dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    for cname, cinfo_raw in colls.items():
        if not isinstance(cinfo_raw, dict):
            continue
        cinfo = cast(dict[str, Any], cinfo_raw)
        project = str(
            cinfo.get("project")
            or (
                cname[len("antigravity-") :]
                if cname.startswith("antigravity-")
                else cname
            )
        )
        slug_prefix = str(cinfo.get("slug_prefix") or f"antigravity-{project}-")
        search_url = str(
            cinfo.get("kaggle_search_url")
            or f"https://www.kaggle.com/work/code?search={slug_prefix}"
        )
        colls_url = str(
            cinfo.get("kaggle_collections_url")
            or "https://www.kaggle.com/work/collections"
        )
        conn.execute(
            """
            INSERT OR IGNORE INTO collections
                (name, project, slug_prefix, workspace_path,
                 kaggle_search_url, kaggle_collections_url)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                str(cname),
                project,
                slug_prefix,
                str(cinfo.get("workspace_path") or ""),
                search_url,
                colls_url,
            ),
        )
        for nb_raw in cast(list[Any], cinfo.get("notebooks") or []):
            if not isinstance(nb_raw, dict):
                continue
            nb = cast(dict[str, Any], nb_raw)
            if not nb.get("slug"):
                continue
            slug = str(nb["slug"])
            kid = str(nb.get("id") or (f"{username}/{slug}" if username else slug))
            url = str(nb.get("url") or f"https://www.kaggle.com/code/{kid}")
            git_dirty = nb.get("git_dirty")
            conn.execute(
                """
                INSERT OR IGNORE INTO runs (
                    slug, collection_name, project, kernel_id, url,
                    machine_shape, local_dir, purpose, sources_json, legacy,
                    last_updated_utc, code_sha256, metadata_sha256,
                    bundle_sha256, timeout_sec, git_commit, git_dirty
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    slug,
                    str(cname),
                    project,
                    kid,
                    url,
                    str(nb.get("machine_shape") or "NvidiaTeslaT4"),
                    str(nb.get("local_dir") or ""),
                    str(nb.get("purpose") or ""),
                    json.dumps(nb.get("sources") or []),
                    1 if nb.get("legacy") else 0,
                    str(nb.get("last_updated_utc") or now),
                    nb.get("code_sha256"),
                    nb.get("metadata_sha256"),
                    nb.get("bundle_sha256"),
                    nb.get("timeout_sec"),
                    nb.get("git_commit"),
                    None if git_dirty is None else (1 if git_dirty else 0),
                ),
            )
            imported += 1

        for ds_raw in cast(list[Any], cinfo.get("datasets") or []):
            if not isinstance(ds_raw, dict):
                continue
            ds = cast(dict[str, Any], ds_raw)
            if not ds.get("slug"):
                continue
            slug = str(ds["slug"])
            did = str(ds.get("id") or (f"{username}/{slug}" if username else slug))
            url = str(ds.get("url") or f"https://www.kaggle.com/datasets/{did}")
            conn.execute(
                """
                INSERT OR IGNORE INTO datasets (
                    slug, collection_name, project, dataset_id, url,
                    local_dir, purpose, last_updated_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    slug,
                    str(cname),
                    project,
                    did,
                    url,
                    str(ds.get("local_dir") or ""),
                    str(ds.get("purpose") or ""),
                    str(ds.get("last_updated_utc") or now),
                ),
            )
            imported += 1

    conn.execute(
        "INSERT OR IGNORE INTO schema_migrations (version, name, applied_at_utc) "
        "VALUES (?, ?, ?)",
        (YAML_IMPORT_MARKER_VERSION, f"yaml_import:{yaml_path.name}", now),
    )
    conn.commit()
    return imported


def export_collections_yaml(yaml_path: Path, data: dict[str, Any]) -> None:
    """Best-effort atomic YAML mirror when optional PyYAML is installed."""
    try:
        import yaml  # type: ignore[import-untyped]
    except ImportError:
        return
    yaml_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = yaml_path.with_suffix(".yaml.tmp")
    tmp.write_text(
        yaml.safe_dump(data, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    tmp.replace(yaml_path)
