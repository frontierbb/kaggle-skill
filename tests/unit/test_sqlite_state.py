from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

import pytest
import yaml

from kaggle_guard.config import GuardBlocked, load_template_text
from kaggle_guard.models import QuotaInfo
from kaggle_guard.state.db import connect_db
from kaggle_guard.state.repository import StateRepository


def test_sqlite_db_uses_wal_mode_and_records_crud_and_quota(tmp_path: Path) -> None:
    db_path = tmp_path / "state.db"
    with connect_db(db_path) as conn:
        mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
    assert str(mode).lower() == "wal"
    # Connection must be closed on exit to prevent FD / Windows WAL lock leaks.
    with pytest.raises(sqlite3.ProgrammingError, match="closed"):
        conn.execute("SELECT 1;")

    repo = StateRepository(db_path=db_path, username="testuser")
    coll = repo.upsert_run(
        project="alpha",
        slug="antigravity-alpha-train",
        username="testuser",
        purpose="smoke",
        repro={"code_sha256": "a" * 64, "timeout_sec": 600},
    )
    assert coll["project"] == "alpha"
    assert coll["notebooks"][0]["slug"] == "antigravity-alpha-train"
    assert coll["notebooks"][0]["code_sha256"] == "a" * 64

    # Cross-project collision must be blocked
    with pytest.raises(GuardBlocked, match="Cross-project collision"):
        repo.check_no_cross_project_collision(
            "beta", "antigravity-alpha-train", "notebook"
        )

    repo.upsert_dataset(
        project="alpha",
        slug="antigravity-alpha-data-ds1",
        username="testuser",
        purpose="local dataset",
    )
    exported = repo.export_collections_dict(username="testuser")
    assert len(exported["collections"]["antigravity-alpha"]["datasets"]) == 1

    repo.record_quota_snapshot(
        QuotaInfo(
            gpu_used_h=5.0,
            gpu_remaining_h=25.0,
            gpu_total_h=30.0,
            refresh_at="2026-12-31",
        )
    )
    snaps = repo.list_quota_snapshots(limit=5)
    assert len(snaps) == 1
    assert snaps[0]["gpu_remaining_h"] == 25.0


def test_one_time_legacy_yaml_migration(tmp_path: Path) -> None:
    yaml_path = tmp_path / "antigravity_collections.yaml"
    legacy_payload = {
        "schema_version": 1,
        "kaggle_username": "testuser",
        "collections": {
            "antigravity-legacyproj": {
                "project": "legacyproj",
                "slug_prefix": "antigravity-legacyproj-",
                "notebooks": [
                    {
                        "slug": "antigravity-legacyproj-run1",
                        "id": "testuser/antigravity-legacyproj-run1",
                        "purpose": "migrated run",
                    }
                ],
                "datasets": [
                    {
                        "slug": "antigravity-legacyproj-data-d1",
                        "id": "testuser/antigravity-legacyproj-data-d1",
                        "purpose": "migrated ds",
                    }
                ],
            }
        },
    }
    yaml_path.write_text(yaml.safe_dump(legacy_payload), encoding="utf-8")

    db_path = tmp_path / "migrated.db"
    repo = StateRepository(
        db_path=db_path, legacy_yaml_path=yaml_path, username="testuser"
    )
    data = repo.export_collections_dict(username="testuser")
    coll = data["collections"]["antigravity-legacyproj"]
    assert coll["notebooks"][0]["slug"] == "antigravity-legacyproj-run1"
    assert coll["datasets"][0]["slug"] == "antigravity-legacyproj-data-d1"

    # Verify migration marker was recorded once
    conn = sqlite3.connect(str(db_path))
    rows = conn.execute(
        "SELECT version FROM schema_migrations WHERE version = 1001"
    ).fetchall()
    conn.close()
    assert len(rows) == 1


def test_legacy_yaml_missing_pyyaml_emits_clear_stderr_warning(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import builtins

    from kaggle_guard.state import yaml_import

    yaml_path = tmp_path / "antigravity_collections.yaml"
    yaml_path.write_text("collections: {}\n", encoding="utf-8")
    yaml_import._WARNED_YAML_PATHS.clear()

    real_import = builtins.__import__

    def fake_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "yaml":
            raise ImportError("No module named 'yaml'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with connect_db(tmp_path / "warn.db") as conn:
        count = yaml_import.maybe_import_legacy_yaml(conn, yaml_path, "testuser")
    assert count == 0
    err = capsys.readouterr().err
    assert "PyYAML is not installed" in err
    assert "legacy-yaml" in err


def test_templates_load_via_importlib_resources() -> None:
    for name in ("job_cpu.py", "job_gpu_t4.py", "job_gpu_dual_t4_ddp.py"):
        text = load_template_text(name)
        assert "__JOB_SLUG__" in text
        assert "_run_result.json" in text


def test_setup_command_writes_non_secret_env(
    fake_env: dict[str, Any], tmp_path: Path
) -> None:
    env_out = tmp_path / "custom.env"
    tok_out = tmp_path / "tok"
    rc = fake_env["run_cli"](
        [
            "setup",
            "--username",
            "alice",
            "--reserve-hours",
            "2.5",
            "--env-file",
            str(env_out),
            "--token-file",
            str(tok_out),
            "--skip-token",
        ]
    )
    assert rc == 0
    content = env_out.read_text(encoding="utf-8")
    assert "KAGGLE_USERNAME=alice" in content
    assert "KAGGLE_GPU_RESERVE_HOURS=2.5" in content
    assert "KAGGLE_STATE_DB=" in content

    # Reserve below 2.0h must be blocked
    assert (
        fake_env["run_cli"](
            [
                "setup",
                "--username",
                "alice",
                "--reserve-hours",
                "1.0",
                "--env-file",
                str(tmp_path / "bad.env"),
                "--skip-token",
            ]
        )
        == 2
    )
