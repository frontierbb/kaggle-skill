from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest
import yaml


def _write_receipt_bundle(src_dir: Path, status: str = "ok") -> None:
    src_dir.mkdir(parents=True, exist_ok=True)
    out_file = src_dir / "result.json"
    out_file.write_text('{"ok": true}\n', encoding="utf-8")
    sha = hashlib.sha256(out_file.read_bytes()).hexdigest()
    receipt: dict[str, Any] = {
        "schema_version": 1,
        "job_slug": "antigravity-demo-job",
        "status": status,
        "outputs": [
            {
                "path": "result.json",
                "size_bytes": out_file.stat().st_size,
                "sha256": sha,
            }
        ],
    }
    if status != "ok":
        receipt["error_type"] = "RuntimeError"
        receipt["error_message"] = "boom"
    (src_dir / "_run_result.json").write_text(json.dumps(receipt), encoding="utf-8")


@pytest.mark.parametrize(
    ("raw_status", "expected_rc", "expected_state"),
    [
        (
            'testuser/antigravity-demo-job has status "KernelWorkerStatus.COMPLETE"',
            0,
            "COMPLETE",
        ),
        (
            'testuser/antigravity-demo-job has status "KernelWorkerStatus.RUNNING"',
            0,
            "RUNNING",
        ),
        (
            'testuser/antigravity-demo-job has status "KernelWorkerStatus.ERROR"',
            3,
            "ERROR",
        ),
        (
            "testuser/antigravity-demo-job has status "
            '"KernelWorkerStatus.CANCEL_ACKNOWLEDGED"',
            3,
            "CANCELLED",
        ),
    ],
)
def test_status_exit_codes_and_json(
    fake_env: dict[str, Any],
    capsys: pytest.CaptureFixture[str],
    raw_status: str,
    expected_rc: int,
    expected_state: str,
) -> None:
    fake_env["set_state"](status_stdout=raw_status)
    rc = fake_env["run_cli"](["status", "antigravity-demo-job", "--json"])
    assert rc == expected_rc
    payload = json.loads(capsys.readouterr().out)
    assert payload["state"] == expected_state


def test_output_refuses_non_complete_unless_allow_failed(
    fake_env: dict[str, Any],
) -> None:
    src = fake_env["root"] / "remote_out"
    _write_receipt_bundle(src, status="error")
    out_dir = fake_env["root"] / "dl"
    fake_env["set_state"](
        status_stdout=(
            'testuser/antigravity-demo-job has status "KernelWorkerStatus.ERROR"'
        ),
        output_src_dir=str(src),
    )
    assert (
        fake_env["run_cli"](["output", "antigravity-demo-job", "--out", str(out_dir)])
        == 2
    )
    assert (
        fake_env["run_cli"](
            [
                "output",
                "antigravity-demo-job",
                "--out",
                str(out_dir),
                "--allow-failed",
            ]
        )
        == 0
    )


def test_output_verifies_receipt_integrity(fake_env: dict[str, Any]) -> None:
    src = fake_env["root"] / "remote_ok"
    _write_receipt_bundle(src, status="ok")
    out_dir = fake_env["root"] / "dl_ok"
    fake_env["set_state"](output_src_dir=str(src))
    assert (
        fake_env["run_cli"](["output", "antigravity-demo-job", "--out", str(out_dir)])
        == 0
    )

    # Corrupt output file -> exit 3
    (src / "result.json").write_text('{"corrupt": true}\n', encoding="utf-8")
    out_bad = fake_env["root"] / "dl_bad"
    assert (
        fake_env["run_cli"](["output", "antigravity-demo-job", "--out", str(out_bad)])
        == 3
    )

    # Missing declared output file -> exit 3
    (src / "result.json").unlink()
    out_missing = fake_env["root"] / "dl_missing"
    assert (
        fake_env["run_cli"](
            ["output", "antigravity-demo-job", "--out", str(out_missing)]
        )
        == 3
    )


def test_push_writes_manifest_and_repro_index(fake_env: dict[str, Any]) -> None:
    job_dir = fake_env["root"] / "job-repro"
    assert (
        fake_env["run_cli"](
            ["init", "--project", "demo", "--job", "repro", "--dir", str(job_dir)]
        )
        == 0
    )
    assert (
        fake_env["run_cli"](
            ["push", "--project", "demo", "--dir", str(job_dir), "--timeout", "600"]
        )
        == 0
    )
    manifest_path = job_dir / "run-manifest.json"
    assert manifest_path.is_file()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert len(manifest["code_sha256"]) == 64
    assert len(manifest["metadata_sha256"]) == 64
    assert manifest["timeout_sec"] == 600

    idx = yaml.safe_load(fake_env["index_file"].read_text(encoding="utf-8"))
    nb = idx["collections"]["antigravity-demo"]["notebooks"][0]
    assert nb["code_sha256"] == manifest["code_sha256"]
    assert nb["metadata_sha256"] == manifest["metadata_sha256"]
