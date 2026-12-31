from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from kaggle_guard import cli as kg_cli  # noqa: E402 - src/ injected before import
from kaggle_guard import config as kg_config  # noqa: E402 - src/ injected
from kaggle_guard.backends import cli_adapter  # noqa: E402 - src/ injected
from kaggle_guard.commands import doctor as kg_doctor  # noqa: E402 - src/ injected
from kaggle_guard.commands import kernel as kg_kernel  # noqa: E402 - src/ injected

FAKE_TOKEN = "KGAT_FAKE_TEST_TOKEN_0123456789abcdef"

FAKE_KAGGLE_PY = """
import json
import os
import shutil
import sys
from pathlib import Path

state = json.loads(Path(os.environ["FAKE_KAGGLE_STATE"]).read_text(encoding="utf-8"))
args = sys.argv[1:]
log_path = Path(os.environ["FAKE_KAGGLE_LOG"])
with log_path.open("a", encoding="utf-8") as lf:
    entry = {"args": args, "has_token": bool(os.environ.get("KAGGLE_API_TOKEN"))}
    lf.write(json.dumps(entry) + "\\n")

if state.get("echo_token_stdout"):
    print(f"leaked={os.environ.get('KAGGLE_API_TOKEN', '')}")
if state.get("echo_token_stderr"):
    print(f"stderr_leaked={os.environ.get('KAGGLE_API_TOKEN', '')}", file=sys.stderr)

if not args:
    sys.exit(2)

if args[0] == "quota":
    if state.get("quota_rc", 0) != 0:
        print(state.get("quota_err", "quota error"), file=sys.stderr)
        sys.exit(state["quota_rc"])
    default_quota = (
        "RESOURCE USED REMAINING TOTAL REFRESH\\nGPU 10h 20h 30h 2026-12-31\\n"
    )
    print(state.get("quota_stdout", default_quota))
    sys.exit(0)

if args[:2] == ["kernels", "push"]:
    if state.get("push_rc", 0) != 0:
        print(state.get("push_err", "push failed"), file=sys.stderr)
        sys.exit(state["push_rc"])
    print("Kernel version 1 successfully pushed.")
    sys.exit(0)

if args[:2] == ["kernels", "status"]:
    if state.get("status_rc", 0) != 0:
        print(state.get("status_err", "status error"), file=sys.stderr)
        sys.exit(state["status_rc"])
    default_status = (
        'testuser/antigravity-demo-job has status "KernelWorkerStatus.COMPLETE"'
    )
    print(state.get("status_stdout", default_status))
    sys.exit(0)

if args[:2] == ["kernels", "output"]:
    out_dir = Path(args[args.index("-p") + 1])
    out_dir.mkdir(parents=True, exist_ok=True)
    src_dir = state.get("output_src_dir")
    if src_dir:
        for item in Path(src_dir).rglob("*"):
            if item.is_file():
                dest = out_dir / item.relative_to(src_dir)
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(item, dest)
    print(f"Output file downloaded to {out_dir}")
    sys.exit(state.get("output_rc", 0))

if args[:2] == ["kernels", "list"]:
    print(state.get("list_stdout", "ref,title,author,lastRunTime\\n"))
    sys.exit(0)

if args[:2] == ["kernels", "logs"]:
    if state.get("logs_rc", 0) != 0:
        print(state.get("logs_err", "logs error"), file=sys.stderr)
        sys.exit(state["logs_rc"])
    print(state.get("logs_stdout", "[INFO] Running job...\\n[RECEIPT] status=ok\\n"))
    sys.exit(0)

if args[:2] == ["datasets", "create"]:
    print("Dataset created.")
    sys.exit(state.get("dataset_rc", 0))

if args[:2] == ["datasets", "version"]:
    print("Dataset version created.")
    sys.exit(state.get("dataset_rc", 0))

print(f"Unhandled fake kaggle args: {args}", file=sys.stderr)
sys.exit(2)
"""


@pytest.fixture
def fake_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    for key in list(os.environ):
        if key.startswith("KAGGLE_"):
            monkeypatch.delenv(key, raising=False)

    token_file = tmp_path / "access_token"
    token_file.write_text(FAKE_TOKEN, encoding="utf-8")
    index_file = tmp_path / "antigravity_collections.yaml"
    state_db = tmp_path / "antigravity_state.db"
    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "KAGGLE_USERNAME=testuser",
                f"KAGGLE_ACCESS_TOKEN_FILE={token_file}",
                "KAGGLE_GPU_RESERVE_HOURS=2.0",
                f"KAGGLE_COLLECTIONS_INDEX={index_file}",
                f"KAGGLE_STATE_DB={state_db}",
                f"KAGGLE_GUARD_VENV={tmp_path / 'fake-venv'}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    state_file = tmp_path / "fake_state.json"
    log_file = tmp_path / "fake_log.jsonl"
    fake_py = tmp_path / "fake_kaggle.py"
    fake_py.write_text(FAKE_KAGGLE_PY, encoding="utf-8")

    state: dict[str, Any] = {
        "quota_stdout": (
            "RESOURCE USED REMAINING TOTAL REFRESH\nGPU 20h 10h 30h 2026-12-31\n"
        )
    }
    state_file.write_text(json.dumps(state), encoding="utf-8")

    shim_dir = tmp_path / "bin"
    shim_dir.mkdir(parents=True, exist_ok=True)
    if os.name == "nt":
        shim = shim_dir / "kaggle.cmd"
        shim.write_text(f'@echo off\r\n"{sys.executable}" "{fake_py}" %*\r\n')
    else:
        shim = shim_dir / "kaggle"
        shim.write_text(f'#!/bin/sh\n"{sys.executable}" "{fake_py}" "$@"\n')
        shim.chmod(0o755)

    monkeypatch.setenv("FAKE_KAGGLE_STATE", str(state_file))
    monkeypatch.setenv("FAKE_KAGGLE_LOG", str(log_file))
    monkeypatch.setattr(kg_config, "ENV_FILE", env_file)
    monkeypatch.setattr(kg_config, "USER_ENV_FILE", tmp_path / "missing.env")
    monkeypatch.setattr(cli_adapter, "resolve_kaggle_exe", lambda cfg: str(shim))

    def set_state(**kwargs: Any) -> None:
        state.update(kwargs)
        state_file.write_text(json.dumps(state), encoding="utf-8")

    def read_calls() -> list[dict[str, Any]]:
        if not log_file.is_file():
            return []
        return [
            json.loads(line)
            for line in log_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    def run_cli(argv: list[str]) -> int:
        return kg_cli.main(argv)

    return {
        "root": tmp_path,
        "token": FAKE_TOKEN,
        "env_file": env_file,
        "index_file": index_file,
        "state_db": state_db,
        "set_state": set_state,
        "read_calls": read_calls,
        "run_cli": run_cli,
        "config": kg_config,
        "doctor": kg_doctor,
        "kernel": kg_kernel,
        "cli_adapter": cli_adapter,
    }
