"""SQLite connection manager (WAL mode) and schema migrations."""

from __future__ import annotations

import contextlib
import datetime as dt
import sqlite3
from collections.abc import Generator
from pathlib import Path

SCHEMA_VERSION = 1

_MIGRATION_V1_SQL = """
CREATE TABLE IF NOT EXISTS schema_migrations (
    version INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    applied_at_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS collections (
    name TEXT PRIMARY KEY,
    project TEXT NOT NULL UNIQUE,
    slug_prefix TEXT NOT NULL,
    workspace_path TEXT NOT NULL DEFAULT '',
    kaggle_search_url TEXT NOT NULL,
    kaggle_collections_url TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS runs (
    slug TEXT PRIMARY KEY,
    collection_name TEXT NOT NULL,
    project TEXT NOT NULL,
    kernel_id TEXT NOT NULL,
    url TEXT NOT NULL,
    machine_shape TEXT NOT NULL DEFAULT 'NvidiaTeslaT4',
    local_dir TEXT NOT NULL DEFAULT '',
    purpose TEXT NOT NULL DEFAULT '',
    sources_json TEXT NOT NULL DEFAULT '[]',
    legacy INTEGER NOT NULL DEFAULT 0,
    last_updated_utc TEXT NOT NULL,
    code_sha256 TEXT,
    metadata_sha256 TEXT,
    bundle_sha256 TEXT,
    timeout_sec INTEGER,
    git_commit TEXT,
    git_dirty INTEGER,
    FOREIGN KEY (collection_name) REFERENCES collections(name) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS datasets (
    slug TEXT PRIMARY KEY,
    collection_name TEXT NOT NULL,
    project TEXT NOT NULL,
    dataset_id TEXT NOT NULL,
    url TEXT NOT NULL,
    local_dir TEXT NOT NULL DEFAULT '',
    purpose TEXT NOT NULL DEFAULT '',
    last_updated_utc TEXT NOT NULL,
    FOREIGN KEY (collection_name) REFERENCES collections(name) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS quota_snapshots (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    captured_at_utc TEXT NOT NULL,
    gpu_used_h REAL,
    gpu_remaining_h REAL,
    gpu_total_h REAL,
    tpu_remaining_h REAL,
    refresh_at TEXT
);
"""


@contextlib.contextmanager
def connect_db(db_path: Path) -> Generator[sqlite3.Connection, None, None]:
    """Open SQLite DB in WAL mode, run migrations, and always close on exit."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=5.0)
    try:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        conn.execute("PRAGMA busy_timeout=5000;")
        _apply_migrations(conn)
        yield conn
    finally:
        conn.close()


def _apply_migrations(conn: sqlite3.Connection) -> None:
    conn.executescript(_MIGRATION_V1_SQL)
    cur = conn.execute(
        "SELECT 1 FROM schema_migrations WHERE version = ?", (SCHEMA_VERSION,)
    )
    if cur.fetchone() is None:
        now = dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        conn.execute(
            "INSERT INTO schema_migrations (version, name, applied_at_utc) "
            "VALUES (?, ?, ?)",
            (SCHEMA_VERSION, "initial_v1", now),
        )
        conn.commit()
