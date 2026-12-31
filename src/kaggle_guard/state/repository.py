"""CRUD repository for runs, datasets, virtual collections, and quota snapshots."""

from __future__ import annotations

import contextlib
import datetime as dt
import json
import sqlite3
from collections.abc import Generator
from pathlib import Path
from typing import Any

from kaggle_guard.config import ALLOWED_MACHINE_SHAPE, GuardBlocked
from kaggle_guard.models import QuotaInfo
from kaggle_guard.state.db import connect_db
from kaggle_guard.state.yaml_import import (
    export_collections_yaml,
    maybe_import_legacy_yaml,
)


class StateRepository:
    """SQLite-backed state repository with automatic one-time legacy YAML import."""

    def __init__(
        self,
        db_path: Path,
        legacy_yaml_path: Path | None = None,
        username: str = "",
    ) -> None:
        self.db_path = db_path
        self.legacy_yaml_path = legacy_yaml_path
        self.username = username

    @contextlib.contextmanager
    def _open(self) -> Generator[sqlite3.Connection, None, None]:
        with connect_db(self.db_path) as conn:
            if self.legacy_yaml_path is not None:
                maybe_import_legacy_yaml(conn, self.legacy_yaml_path, self.username)
            yield conn

    def _ensure_collection(
        self, conn: Any, project: str, workspace_path: str = ""
    ) -> dict[str, Any]:
        cname = f"antigravity-{project}"
        slug_prefix = f"antigravity-{project}-"
        search_url = f"https://www.kaggle.com/work/code?search={slug_prefix}"
        colls_url = "https://www.kaggle.com/work/collections"
        row = conn.execute(
            "SELECT * FROM collections WHERE name = ?", (cname,)
        ).fetchone()
        if row is None:
            conn.execute(
                """
                INSERT INTO collections
                    (name, project, slug_prefix, workspace_path,
                     kaggle_search_url, kaggle_collections_url)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (cname, project, slug_prefix, workspace_path, search_url, colls_url),
            )
        elif workspace_path and not row["workspace_path"]:
            conn.execute(
                "UPDATE collections SET workspace_path = ? WHERE name = ?",
                (workspace_path, cname),
            )
        return {
            "name": cname,
            "project": project,
            "slug_prefix": slug_prefix,
            "workspace_path": workspace_path,
            "kaggle_search_url": search_url,
            "kaggle_collections_url": colls_url,
        }

    def check_no_cross_project_collision(
        self, project: str, slug: str, kind: str
    ) -> None:
        """Block reusing a slug already registered under a different project."""
        table = "runs" if kind == "notebook" else "datasets"
        with self._open() as conn:
            row = conn.execute(
                f"SELECT collection_name, project FROM {table} WHERE slug = ?",
                (slug,),
            ).fetchone()
            if row is not None and row["project"] != project:
                raise GuardBlocked(
                    f"Cross-project collision: {kind} slug '{slug}' is already "
                    f"registered under collection '{row['collection_name']}' "
                    f"(project '{row['project']}'), not '{project}'."
                )

    def upsert_run(
        self,
        *,
        project: str,
        slug: str,
        username: str,
        local_dir: str = "",
        machine_shape: str = ALLOWED_MACHINE_SHAPE,
        sources: list[str] | None = None,
        purpose: str = "",
        legacy: bool = False,
        repro: dict[str, Any] | None = None,
        workspace_path: str = "",
    ) -> dict[str, Any]:
        """Insert or update a notebook run record and return collection summary."""
        now = dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        repro_map = repro or {}
        with self._open() as conn:
            coll = self._ensure_collection(conn, project, workspace_path)
            existing = conn.execute(
                "SELECT purpose, sources_json, local_dir FROM runs WHERE slug = ?",
                (slug,),
            ).fetchone()
            eff_purpose = purpose or (existing["purpose"] if existing else "")
            eff_local_dir = local_dir or (existing["local_dir"] if existing else "")
            eff_sources = (
                list(sources)
                if sources
                else (json.loads(existing["sources_json"]) if existing else [])
            )
            git_dirty = repro_map.get("git_dirty")
            conn.execute(
                """
                INSERT INTO runs (
                    slug, collection_name, project, kernel_id, url,
                    machine_shape, local_dir, purpose, sources_json, legacy,
                    last_updated_utc, code_sha256, metadata_sha256,
                    bundle_sha256, timeout_sec, git_commit, git_dirty
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(slug) DO UPDATE SET
                    collection_name=excluded.collection_name,
                    project=excluded.project,
                    kernel_id=excluded.kernel_id,
                    url=excluded.url,
                    machine_shape=excluded.machine_shape,
                    local_dir=excluded.local_dir,
                    purpose=excluded.purpose,
                    sources_json=excluded.sources_json,
                    legacy=excluded.legacy,
                    last_updated_utc=excluded.last_updated_utc,
                    code_sha256=COALESCE(excluded.code_sha256, runs.code_sha256),
                    metadata_sha256=COALESCE(
                        excluded.metadata_sha256, runs.metadata_sha256
                    ),
                    bundle_sha256=COALESCE(
                        excluded.bundle_sha256, runs.bundle_sha256
                    ),
                    timeout_sec=COALESCE(excluded.timeout_sec, runs.timeout_sec),
                    git_commit=COALESCE(excluded.git_commit, runs.git_commit),
                    git_dirty=COALESCE(excluded.git_dirty, runs.git_dirty)
                """,
                (
                    slug,
                    coll["name"],
                    project,
                    f"{username}/{slug}",
                    f"https://www.kaggle.com/code/{username}/{slug}",
                    machine_shape,
                    eff_local_dir,
                    eff_purpose,
                    json.dumps(eff_sources),
                    1 if legacy else 0,
                    now,
                    repro_map.get("code_sha256"),
                    repro_map.get("metadata_sha256"),
                    repro_map.get("bundle_sha256"),
                    repro_map.get("timeout_sec"),
                    repro_map.get("git_commit"),
                    None if git_dirty is None else (1 if git_dirty else 0),
                ),
            )
            conn.commit()

        view = self.export_collections_dict(username=username)
        if self.legacy_yaml_path is not None:
            export_collections_yaml(self.legacy_yaml_path, view)
        return view["collections"][f"antigravity-{project}"]

    def upsert_dataset(
        self,
        *,
        project: str,
        slug: str,
        username: str,
        local_dir: str = "",
        purpose: str = "",
        workspace_path: str = "",
    ) -> dict[str, Any]:
        """Insert or update a private dataset record and return collection summary."""
        now = dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        with self._open() as conn:
            coll = self._ensure_collection(conn, project, workspace_path)
            conn.execute(
                """
                INSERT INTO datasets (
                    slug, collection_name, project, dataset_id, url,
                    local_dir, purpose, last_updated_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(slug) DO UPDATE SET
                    collection_name=excluded.collection_name,
                    project=excluded.project,
                    dataset_id=excluded.dataset_id,
                    url=excluded.url,
                    local_dir=excluded.local_dir,
                    purpose=excluded.purpose,
                    last_updated_utc=excluded.last_updated_utc
                """,
                (
                    slug,
                    coll["name"],
                    project,
                    f"{username}/{slug}",
                    f"https://www.kaggle.com/datasets/{username}/{slug}",
                    local_dir,
                    purpose,
                    now,
                ),
            )
            conn.commit()

        view = self.export_collections_dict(username=username)
        if self.legacy_yaml_path is not None:
            export_collections_yaml(self.legacy_yaml_path, view)
        return view["collections"][f"antigravity-{project}"]

    def record_quota_snapshot(self, quota: QuotaInfo) -> None:
        """Persist a quota snapshot row for historical telemetry."""
        now = dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        with self._open() as conn:
            conn.execute(
                """
                INSERT INTO quota_snapshots (
                    captured_at_utc, gpu_used_h, gpu_remaining_h,
                    gpu_total_h, tpu_remaining_h, refresh_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    now,
                    quota.gpu_used_h,
                    quota.gpu_remaining_h,
                    quota.gpu_total_h,
                    quota.tpu_remaining_h,
                    quota.refresh_at,
                ),
            )
            conn.commit()

    def list_quota_snapshots(self, limit: int = 10) -> list[dict[str, Any]]:
        """Return recent quota snapshots ordered newest-first."""
        with self._open() as conn:
            rows = conn.execute(
                "SELECT * FROM quota_snapshots ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
            return [dict(r) for r in rows]

    def export_collections_dict(
        self, username: str = "", project: str | None = None
    ) -> dict[str, Any]:
        """Build the Virtual Collections dictionary view from SQLite."""
        colls: dict[str, Any] = {}
        with self._open() as conn:
            if project:
                c_rows = conn.execute(
                    "SELECT * FROM collections WHERE project = ? ORDER BY name",
                    (project,),
                ).fetchall()
            else:
                c_rows = conn.execute(
                    "SELECT * FROM collections ORDER BY name"
                ).fetchall()
            for crow in c_rows:
                cname = crow["name"]
                run_rows = conn.execute(
                    "SELECT * FROM runs WHERE collection_name = ? ORDER BY slug",
                    (cname,),
                ).fetchall()
                ds_rows = conn.execute(
                    "SELECT * FROM datasets WHERE collection_name = ? ORDER BY slug",
                    (cname,),
                ).fetchall()
                nbs: list[dict[str, Any]] = []
                for r in run_rows:
                    item: dict[str, Any] = {
                        "slug": r["slug"],
                        "id": r["kernel_id"],
                        "url": r["url"],
                        "machine_shape": r["machine_shape"],
                        "local_dir": r["local_dir"],
                        "purpose": r["purpose"],
                        "sources": json.loads(r["sources_json"] or "[]"),
                        "legacy": bool(r["legacy"]),
                        "last_updated_utc": r["last_updated_utc"],
                    }
                    for col in (
                        "code_sha256",
                        "metadata_sha256",
                        "bundle_sha256",
                        "timeout_sec",
                        "git_commit",
                    ):
                        if r[col] is not None:
                            item[col] = r[col]
                    if r["git_dirty"] is not None:
                        item["git_dirty"] = bool(r["git_dirty"])
                    nbs.append(item)

                dss = [
                    {
                        "slug": d["slug"],
                        "id": d["dataset_id"],
                        "url": d["url"],
                        "local_dir": d["local_dir"],
                        "purpose": d["purpose"],
                        "last_updated_utc": d["last_updated_utc"],
                    }
                    for d in ds_rows
                ]
                colls[cname] = {
                    "project": crow["project"],
                    "slug_prefix": crow["slug_prefix"],
                    "workspace_path": crow["workspace_path"],
                    "kaggle_search_url": crow["kaggle_search_url"],
                    "kaggle_collections_url": crow["kaggle_collections_url"],
                    "notebooks": nbs,
                    "datasets": dss,
                }
        return {
            "schema_version": 2,
            "kaggle_username": username or self.username,
            "updated_at_utc": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "collections": colls,
        }


def get_repository(cfg: dict[str, Any]) -> StateRepository:
    """Create a `StateRepository` bound to `cfg['state_db']` and legacy YAML path."""
    return StateRepository(
        db_path=Path(cfg["state_db"]),
        legacy_yaml_path=Path(cfg["index_file"]) if cfg.get("index_file") else None,
        username=str(cfg.get("username", "")),
    )


def check_no_cross_project_collision(
    cfg: dict[str, Any], project: str, slug: str, kind: str
) -> None:
    """Check cross-project slug collision via the configured SQLite repository."""
    get_repository(cfg).check_no_cross_project_collision(project, slug, kind)


def record_notebook(
    cfg: dict[str, Any],
    project: str,
    slug: str,
    local_dir: str = "",
    machine_shape: str = ALLOWED_MACHINE_SHAPE,
    sources: list[str] | None = None,
    purpose: str = "",
    legacy: bool = False,
    repro: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Record or update a notebook in SQLite (and mirror YAML if PyYAML installed)."""
    return get_repository(cfg).upsert_run(
        project=project,
        slug=slug,
        username=str(cfg.get("username", "")),
        local_dir=local_dir,
        machine_shape=machine_shape,
        sources=sources,
        purpose=purpose,
        legacy=legacy,
        repro=repro,
        workspace_path=str(Path.cwd()),
    )


def record_dataset(
    cfg: dict[str, Any],
    project: str,
    slug: str,
    local_dir: str = "",
    purpose: str = "",
) -> dict[str, Any]:
    """Record or update a private dataset in SQLite (and mirror YAML if available)."""
    return get_repository(cfg).upsert_dataset(
        project=project,
        slug=slug,
        username=str(cfg.get("username", "")),
        local_dir=local_dir,
        purpose=purpose,
        workspace_path=str(Path.cwd()),
    )
