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
    assert fake_env["guard"]._verify_run_receipt(out_dir, allow_failed=False) == 0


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
