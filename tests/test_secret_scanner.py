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
    chunk = fake_env["guard"].SECRET_SCAN_CHUNK_BYTES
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
