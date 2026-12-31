from __future__ import annotations

import importlib.metadata
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest


def test_requirements_blocks_torch_override_by_default(
    fake_env: dict[str, Any],
) -> None:
    req = fake_env["root"] / "reqs.txt"
    req.write_text("torch==2.5.0\ntransformers==4.49.0\n", encoding="utf-8")
    job_dir = fake_env["root"] / "job-torch-blocked"
    assert (
        fake_env["run_cli"](
            [
                "init",
                "--project",
                "demo",
                "--job",
                "reqblock",
                "--dir",
                str(job_dir),
                "--requirements",
                str(req),
            ]
        )
        == 2
    )

    # Explicit override is allowed
    assert (
        fake_env["run_cli"](
            [
                "init",
                "--project",
                "demo",
                "--job",
                "reqallow",
                "--dir",
                str(job_dir),
                "--requirements",
                str(req),
                "--allow-torch-override",
            ]
        )
        == 0
    )
    script = (job_dir / "run.py").read_text(encoding="utf-8")
    assert '"torch==2.5.0"' in script
    assert '"transformers==4.49.0"' in script


def test_requirements_blocks_pip_flags_secrets_and_symlinks(
    fake_env: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    req_flag = fake_env["root"] / "req_flag.txt"
    req_flag.write_text("-r other.txt\n", encoding="utf-8")
    assert (
        fake_env["run_cli"](
            [
                "init",
                "--project",
                "demo",
                "--job",
                "flag",
                "--dir",
                str(fake_env["root"] / "j1"),
                "--requirements",
                str(req_flag),
            ]
        )
        == 2
    )

    req_sec = fake_env["root"] / "req_sec.txt"
    req_sec.write_text(f"# {fake_env['token']}\npyyaml==6.0.0\n", encoding="utf-8")
    assert (
        fake_env["run_cli"](
            [
                "init",
                "--project",
                "demo",
                "--job",
                "sec",
                "--dir",
                str(fake_env["root"] / "j2"),
                "--requirements",
                str(req_sec),
            ]
        )
        == 2
    )

    req_sym = fake_env["root"] / "req_sym.txt"
    req_sym.write_text("pyyaml==6.0.0\n", encoding="utf-8")
    orig = Path.is_symlink
    monkeypatch.setattr(
        Path,
        "is_symlink",
        lambda self: True if self.name == "req_sym.txt" else orig(self),
    )
    assert (
        fake_env["run_cli"](
            [
                "init",
                "--project",
                "demo",
                "--job",
                "sym",
                "--dir",
                str(fake_env["root"] / "j3"),
                "--requirements",
                str(req_sym),
            ]
        )
        == 2
    )


def test_bundle_with_requirements_records_packages_snapshot(
    fake_env: dict[str, Any],
) -> None:
    src = fake_env["root"] / "src_env"
    src.mkdir(parents=True, exist_ok=True)
    (src / "main.py").write_text(
        "import os\n"
        "from pathlib import Path\n"
        "out = Path(os.environ['AG_OUTPUT_DIR']) / 'ok.txt'\n"
        "out.write_text('ok', encoding='utf-8')\n",
        encoding="utf-8",
    )
    pyyaml_ver = importlib.metadata.version("pyyaml")
    req = fake_env["root"] / "reqs_ok.txt"
    req.write_text(f"pyyaml=={pyyaml_ver}\n", encoding="utf-8")
    job_dir = fake_env["root"] / "job_env"

    assert (
        fake_env["run_cli"](
            [
                "bundle",
                "--project",
                "demo",
                "--job",
                "envsnap",
                "--src",
                str(src),
                "--entry",
                "main.py",
                "--dir",
                str(job_dir),
                "--cpu-only",
                "--requirements",
                str(req),
            ]
        )
        == 0
    )

    out_dir = fake_env["root"] / "out_env"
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
    receipt = json.loads((out_dir / "_run_result.json").read_text(encoding="utf-8"))
    assert receipt["status"] == "ok"
    assert receipt["pinned_packages"] == [f"pyyaml=={pyyaml_ver}"]
    assert receipt["packages"]["pyyaml"] == pyyaml_ver
