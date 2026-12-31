from __future__ import annotations

import zipfile
from pathlib import Path
from typing import Any

import pytest


def _init_ds(fake_env: dict[str, Any], ds_dir: Path) -> None:
    assert (
        fake_env["run_cli"](
            [
                "dataset-init",
                "--project",
                "demo",
                "--name",
                "sample",
                "--dir",
                str(ds_dir),
            ]
        )
        == 0
    )


@pytest.mark.parametrize("filename", ["rows.jsonl", "events.ndjson", "NOEXTFILE"])
def test_catches_secret_in_jsonl_ndjson_and_extensionless(
    fake_env: dict[str, Any], filename: str
) -> None:
    ds_dir = fake_env["root"] / f"ds-{filename}"
    _init_ds(fake_env, ds_dir)
    leak = "ghp_" + "A" * 30
    (ds_dir / filename).write_text(f'{{"tok": "{leak}"}}\n', encoding="utf-8")
    rc = fake_env["run_cli"](
        ["dataset-create", "--project", "demo", "--dir", str(ds_dir), "--dry-run"]
    )
    assert rc == 2


def test_catches_secret_in_large_file_and_across_chunk_boundary(
    fake_env: dict[str, Any],
) -> None:
    ds_dir = fake_env["root"] / "ds-large"
    _init_ds(fake_env, ds_dir)
    secret = fake_env["token"]
    chunk = fake_env["config"].SECRET_SCAN_CHUNK_BYTES
    # Place the token straddling the exact 1 MiB boundary in a > 6 MiB file.
    prefix_len = chunk - 10
    big_file = ds_dir / "big.jsonl"
    with big_file.open("wb") as fh:
        fh.write(b"a" * prefix_len)
        fh.write(secret.encode("utf-8"))
        fh.write(b"b" * (5 * 1024 * 1024 + 100))

    rc = fake_env["run_cli"](
        ["dataset-create", "--project", "demo", "--dir", str(ds_dir), "--dry-run"]
    )
    assert rc == 2


def test_catches_forbidden_file_and_secret_inside_zip(fake_env: dict[str, Any]) -> None:
    ds_dir = fake_env["root"] / "ds-zip-env"
    _init_ds(fake_env, ds_dir)
    zpath = ds_dir / "payload.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.writestr("nested/.env", "FOO=bar\n")
    assert (
        fake_env["run_cli"](
            ["dataset-create", "--project", "demo", "--dir", str(ds_dir), "--dry-run"]
        )
        == 2
    )

    ds_dir2 = fake_env["root"] / "ds-zip-tok"
    _init_ds(fake_env, ds_dir2)
    zpath2 = ds_dir2 / "data.zip"
    with zipfile.ZipFile(zpath2, "w") as zf:
        zf.writestr("items.jsonl", f'{{"k": "{"sk-ant-" + "Z" * 28}"}}\n')
    assert (
        fake_env["run_cli"](
            ["dataset-create", "--project", "demo", "--dir", str(ds_dir2), "--dry-run"]
        )
        == 2
    )


def test_binary_file_does_not_false_positive(fake_env: dict[str, Any]) -> None:
    ds_dir = fake_env["root"] / "ds-bin"
    _init_ds(fake_env, ds_dir)
    (ds_dir / "weights.bin").write_bytes(b"\x00\x01\x02" * 500)
    assert (
        fake_env["run_cli"](
            ["dataset-create", "--project", "demo", "--dir", str(ds_dir), "--dry-run"]
        )
        == 0
    )


def test_blocks_symlinks_in_job_and_dataset_dirs(
    fake_env: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    job_dir = fake_env["root"] / "job-sym"
    assert (
        fake_env["run_cli"](
            ["init", "--project", "demo", "--job", "sym", "--dir", str(job_dir)]
        )
        == 0
    )
    orig_is_symlink = Path.is_symlink

    def fake_is_symlink(self: Path) -> bool:
        if self.name == "run.py":
            return True
        return orig_is_symlink(self)

    monkeypatch.setattr(Path, "is_symlink", fake_is_symlink)
    assert (
        fake_env["run_cli"](["validate", "--project", "demo", "--dir", str(job_dir)])
        == 2
    )

    monkeypatch.setattr(Path, "is_symlink", orig_is_symlink)
    ds_dir = fake_env["root"] / "ds-sym"
    _init_ds(fake_env, ds_dir)
    (ds_dir / "evil.txt").write_text("hi\n", encoding="utf-8")

    def fake_ds_symlink(self: Path) -> bool:
        if self.name == "evil.txt":
            return True
        return orig_is_symlink(self)

    monkeypatch.setattr(Path, "is_symlink", fake_ds_symlink)
    assert (
        fake_env["run_cli"](
            ["dataset-create", "--project", "demo", "--dir", str(ds_dir), "--dry-run"]
        )
        == 2
    )


def test_shannon_entropy_catches_unknown_prefix_secrets_without_false_positives(
    fake_env: dict[str, Any],
) -> None:
    # 1. High-entropy custom webhook/API secret without known prefix -> BLOCKED
    ds_secret = fake_env["root"] / "ds-entropy-hit"
    _init_ds(fake_env, ds_secret)
    (ds_secret / "config.yaml").write_text(
        'custom_api_key: "9fK3mP8xQ2vL7nR4tY6wZ1cB5dH0jA8e"\n',
        encoding="utf-8",
    )
    assert (
        fake_env["run_cli"](
            [
                "dataset-create",
                "--project",
                "demo",
                "--dir",
                str(ds_secret),
                "--dry-run",
            ]
        )
        == 2
    )

    # 2. High-entropy 32-char random hex assigned to secret key -> BLOCKED
    ds_hex = fake_env["root"] / "ds-entropy-hex"
    _init_ds(fake_env, ds_hex)
    (ds_hex / "settings.py").write_text(
        'CLIENT_SECRET = "a8f3e2c91b4d70f6e5a2c8d1b3f4e7a9"\n',
        encoding="utf-8",
    )
    assert (
        fake_env["run_cli"](
            ["dataset-create", "--project", "demo", "--dir", str(ds_hex), "--dry-run"]
        )
        == 2
    )

    # 3. Normal ML config (git SHA, placeholders, file paths, low-entropy) -> PASS
    ds_ok = fake_env["root"] / "ds-entropy-clean"
    _init_ds(fake_env, ds_ok)
    (ds_ok / "config.py").write_text(
        'MODEL_REVISION = "12fd25f77366fa6b3b4b768ec3050bf629380bac"\n'
        'API_KEY = "your_api_key_placeholder_here"\n'
        'TOKEN_FILE = "/home/user/.kaggle/access_token"\n'
        'SECRET_LABEL = "super_long_readable_snake_case_label"\n',
        encoding="utf-8",
    )
    assert (
        fake_env["run_cli"](
            ["dataset-create", "--project", "demo", "--dir", str(ds_ok), "--dry-run"]
        )
        == 0
    )


def test_secret_scanner_skips_binary_exts_bounds_stream_and_gitleaks_timeout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import io
    import subprocess
    import zipfile

    from kaggle_guard.config import GuardBlocked
    from kaggle_guard.guards import secrets as sec_mod

    # 1. Known binary ML/media extensions are skipped without reading gigabytes.
    bin_file = tmp_path / "weights.safetensors"
    bin_file.write_text(
        "KGAT_FAKE_TOKEN_INSIDE_BINARY_EXT_1234567890", encoding="utf-8"
    )
    sec_mod.scan_file_for_secrets(
        bin_file, "KGAT_FAKE_TOKEN_INSIDE_BINARY_EXT_1234567890"
    )

    # 2. Stream scanner enforces max_bytes bound cleanly.
    stream = io.BytesIO(b"a" * 2048 + b"KGAT_LATE_TOKEN_1234567890")
    consumed = sec_mod.scan_stream_for_secrets(stream, "big.jsonl", "", max_bytes=512)
    assert consumed == 512

    # 3. Archive scanner enforces total byte budget while still checking member names.
    zpath = tmp_path / "bounded.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.writestr("a.txt", "x" * 1024)
        zf.writestr(".env", "SECRET=1")
    with pytest.raises(GuardBlocked, match="sensitive filename"):
        sec_mod._scan_archive_for_secrets(zpath, "bounded.zip", "", max_total_bytes=128)

    # 4. gitleaks invocation enforces timeout and raises GuardBlocked on expiry.
    monkeypatch.setattr(sec_mod.shutil, "which", lambda _exe: "/usr/bin/gitleaks")

    def fake_timeout(*args: Any, **kwargs: Any) -> Any:
        assert kwargs.get("timeout") == 15
        assert kwargs.get("stdin") == subprocess.DEVNULL
        raise subprocess.TimeoutExpired(cmd="gitleaks", timeout=15)

    monkeypatch.setattr(sec_mod.subprocess, "run", fake_timeout)
    with pytest.raises(GuardBlocked, match="timed out"):
        sec_mod.scan_dir_with_optional_gitleaks(tmp_path, required=True, timeout_sec=15)
