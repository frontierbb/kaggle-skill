from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any


def _make_multifile_project(src: Path, crash: bool = False) -> None:
    pkg = src / "pkg"
    pkg.mkdir(parents=True, exist_ok=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "helper.py").write_text(
        "def compute(x: int) -> int:\n    return x * 2 + 1\n",
        encoding="utf-8",
    )
    body = (
        "raise RuntimeError('intentional failure')\n"
        if crash
        else (
            "from pathlib import Path\n"
            "import json, os\n"
            "from pkg.helper import compute\n"
            "out = Path(os.environ['AG_OUTPUT_DIR'])\n"
            "(out / 'answer.json').write_text("
            "json.dumps({'answer': compute(20)}), encoding='utf-8')\n"
        )
    )
    (src / "main.py").write_text(body, encoding="utf-8")
    (pkg / "entry.py").write_text(
        "import json, os\n"
        "from pathlib import Path\n"
        "from pkg.helper import compute\n"
        "def run() -> None:\n"
        "    out = Path(os.environ['AG_OUTPUT_DIR'])\n"
        "    (out / 'callable.json').write_text("
        "json.dumps({'v': compute(10)}), encoding='utf-8')\n",
        encoding="utf-8",
    )


def test_bundle_is_deterministic_and_runs_locally(fake_env: dict[str, Any]) -> None:
    src = fake_env["root"] / "proj_src"
    _make_multifile_project(src, crash=False)
    job_a = fake_env["root"] / "job_a"
    job_b = fake_env["root"] / "job_b"

    assert (
        fake_env["run_cli"](
            [
                "bundle",
                "--project",
                "demo",
                "--job",
                "multi",
                "--src",
                str(src),
                "--entry",
                "main.py",
                "--dir",
                str(job_a),
                "--cpu-only",
            ]
        )
        == 0
    )
    assert (
        fake_env["run_cli"](
            [
                "bundle",
                "--project",
                "demo",
                "--job",
                "multi",
                "--src",
                str(src),
                "--entry",
                "main.py",
                "--dir",
                str(job_b),
                "--cpu-only",
            ]
        )
        == 0
    )
    assert (job_a / "run.py").read_text(encoding="utf-8") == (
        job_b / "run.py"
    ).read_text(encoding="utf-8")

    out_dir = fake_env["root"] / "run_out"
    env = os.environ.copy()
    env["AG_OUTPUT_DIR"] = str(out_dir)
    proc = subprocess.run(
        [sys.executable, str(job_a / "run.py")],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert json.loads((out_dir / "answer.json").read_text(encoding="utf-8")) == {
        "answer": 41
    }
    receipt = json.loads((out_dir / "_run_result.json").read_text(encoding="utf-8"))
    assert receipt["status"] == "ok"
    assert receipt["outputs"][0]["path"] == "answer.json"
    assert fake_env["kernel"].verify_run_receipt(out_dir, allow_failed=False) == 0


def test_bundle_callable_entry_and_crash_receipt(fake_env: dict[str, Any]) -> None:
    src = fake_env["root"] / "proj_call"
    _make_multifile_project(src, crash=False)
    job_dir = fake_env["root"] / "job_call"
    assert (
        fake_env["run_cli"](
            [
                "bundle",
                "--project",
                "demo",
                "--job",
                "call",
                "--src",
                str(src),
                "--entry",
                "pkg.entry:run",
                "--dir",
                str(job_dir),
                "--cpu-only",
            ]
        )
        == 0
    )
    out_dir = fake_env["root"] / "call_out"
    env = os.environ.copy()
    env["AG_OUTPUT_DIR"] = str(out_dir)
    proc = subprocess.run(
        [sys.executable, str(job_dir / "run.py")],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert json.loads((out_dir / "callable.json").read_text(encoding="utf-8")) == {
        "v": 21
    }

    src_crash = fake_env["root"] / "proj_crash"
    _make_multifile_project(src_crash, crash=True)
    job_crash = fake_env["root"] / "job_crash"
    assert (
        fake_env["run_cli"](
            [
                "bundle",
                "--project",
                "demo",
                "--job",
                "crash",
                "--src",
                str(src_crash),
                "--entry",
                "main.py",
                "--dir",
                str(job_crash),
                "--cpu-only",
            ]
        )
        == 0
    )
    crash_out = fake_env["root"] / "crash_out"
    env["AG_OUTPUT_DIR"] = str(crash_out)
    proc_c = subprocess.run(
        [sys.executable, str(job_crash / "run.py")],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_c.returncode != 0
    receipt = json.loads((crash_out / "_run_result.json").read_text(encoding="utf-8"))
    assert receipt["status"] == "error"
    assert receipt["error_type"] == "RuntimeError"
    assert "intentional failure" in receipt["traceback"]


def test_bundle_blocks_secret_and_oversized_payload(fake_env: dict[str, Any]) -> None:
    src = fake_env["root"] / "proj_sec"
    _make_multifile_project(src)
    (src / "pkg" / "leak.jsonl").write_text(
        f'{{"k": "{fake_env["token"]}"}}\n', encoding="utf-8"
    )
    assert (
        fake_env["run_cli"](
            [
                "bundle",
                "--project",
                "demo",
                "--job",
                "sec",
                "--src",
                str(src),
                "--entry",
                "main.py",
                "--dir",
                str(fake_env["root"] / "job_sec"),
                "--cpu-only",
            ]
        )
        == 2
    )

    big_src = fake_env["root"] / "proj_big"
    _make_multifile_project(big_src)
    # Use incompressible pseudo-random bytes so deflated zip exceeds 512 KB.
    (big_src / "blob.bin").write_bytes(b"\x00" + os.urandom(600 * 1024))
    assert (
        fake_env["run_cli"](
            [
                "bundle",
                "--project",
                "demo",
                "--job",
                "big",
                "--src",
                str(big_src),
                "--entry",
                "main.py",
                "--dir",
                str(fake_env["root"] / "job_big"),
                "--cpu-only",
            ]
        )
        == 2
    )


def test_bundle_respects_gitignore_and_negation(fake_env: dict[str, Any]) -> None:
    src = fake_env["root"] / "proj_gi"
    _make_multifile_project(src)
    (src / ".gitignore").write_text(
        "# ignore large checkpoints and logs\ncheckpoints/\n*.log\n!important.log\n",
        encoding="utf-8",
    )
    ckpt_dir = src / "checkpoints"
    ckpt_dir.mkdir()
    # Would exceed 512 KB if not ignored by .gitignore!
    (ckpt_dir / "model.bin").write_bytes(b"\x00" + os.urandom(600 * 1024))
    (src / "debug.log").write_text("ignored log\n", encoding="utf-8")
    (src / "important.log").write_text("kept log\n", encoding="utf-8")

    job_dir = fake_env["root"] / "job_gi"
    assert (
        fake_env["run_cli"](
            [
                "bundle",
                "--project",
                "demo",
                "--job",
                "gi1",
                "--src",
                str(src),
                "--entry",
                "main.py",
                "--dir",
                str(job_dir),
                "--cpu-only",
            ]
        )
        == 0
    )

    # With --no-gitignore, the 600 KB ignored file IS included (> 512 KB -> exit 2).
    assert (
        fake_env["run_cli"](
            [
                "bundle",
                "--project",
                "demo",
                "--job",
                "gi2",
                "--src",
                str(src),
                "--entry",
                "main.py",
                "--dir",
                str(fake_env["root"] / "job_gi2"),
                "--cpu-only",
                "--no-gitignore",
            ]
        )
        == 2
    )


def test_bundle_overflow_guidance_and_versioned_dataset_staging(
    fake_env: dict[str, Any],
    capsys: Any,
) -> None:
    big_src = fake_env["root"] / "proj_overflow"
    _make_multifile_project(big_src)
    (big_src / "weights_aux.bin").write_bytes(b"\x00" + os.urandom(600 * 1024))

    # 1. Without --overflow-dataset-dir: blocked with actionable guidance
    rc_blk = fake_env["run_cli"](
        [
            "bundle",
            "--project",
            "demo",
            "--job",
            "ovf",
            "--src",
            str(big_src),
            "--entry",
            "main.py",
            "--dir",
            str(fake_env["root"] / "job_ovf_blk"),
            "--cpu-only",
        ]
    )
    assert rc_blk == 2
    err = capsys.readouterr().err
    assert "weights_aux.bin" in err
    assert "--overflow-dataset-dir" in err
    assert "antigravity-demo-data-ovf-" in err
    assert "git clone" in err

    # 2. With --overflow-dataset-dir: stages private versioned dataset + tiny run.py
    ds_dir = fake_env["root"] / "ds_ovf_stage"
    job_dir = fake_env["root"] / "job_ovf_ok"
    rc_ok = fake_env["run_cli"](
        [
            "bundle",
            "--project",
            "demo",
            "--job",
            "ovf",
            "--src",
            str(big_src),
            "--entry",
            "main.py",
            "--dir",
            str(job_dir),
            "--overflow-dataset-dir",
            str(ds_dir),
            "--cpu-only",
        ]
    )
    assert rc_ok == 0
    ds_meta = json.loads((ds_dir / "dataset-metadata.json").read_text(encoding="utf-8"))
    ds_slug = ds_meta["title"]
    assert ds_slug.startswith("antigravity-demo-data-ovf-")
    assert len(ds_slug) <= 50

    kmeta = json.loads((job_dir / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert f"testuser/{ds_slug}" in kmeta["dataset_sources"]
    # Lightweight runner stays well under 15 KB even though bundle is > 600 KB
    assert (job_dir / "run.py").stat().st_size < 15 * 1024

    # Execute the dataset-backed runner locally via AG_BUNDLE_DATASET_DIR
    out_dir = fake_env["root"] / "ovf_out"
    env = os.environ.copy()
    env["AG_OUTPUT_DIR"] = str(out_dir)
    env["AG_BUNDLE_DATASET_DIR"] = str(ds_dir)
    proc = subprocess.run(
        [sys.executable, str(job_dir / "run.py")],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert json.loads((out_dir / "answer.json").read_text(encoding="utf-8")) == {
        "answer": 41
    }
    assert fake_env["kernel"].verify_run_receipt(out_dir, allow_failed=False) == 0
