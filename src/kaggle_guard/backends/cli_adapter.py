"""Subprocess adapter wrapping the official `kaggle` CLI with token redaction."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from kaggle_guard.backends.base import BackendError, parse_quota_output
from kaggle_guard.config import PLUGIN_ROOT, GuardBlocked, read_active_token
from kaggle_guard.guards.secrets import redact_secret
from kaggle_guard.models import BackendResult, QuotaInfo


def resolve_kaggle_exe(cfg: dict[str, Any]) -> str:
    """Locate the `kaggle` executable in current env, fallback venv, or PATH."""
    py_bin_dir = Path(sys.executable).resolve().parent
    candidates = [
        py_bin_dir / ("kaggle.exe" if os.name == "nt" else "kaggle"),
        Path(cfg["venv_dir"]) / "Scripts" / "kaggle.exe",
        Path(cfg["venv_dir"]) / "bin" / "kaggle",
        PLUGIN_ROOT / ".venv" / "Scripts" / "kaggle.exe",
        PLUGIN_ROOT / ".venv" / "bin" / "kaggle",
    ]
    for c in candidates:
        if c.is_file():
            return str(c)
    found = shutil.which("kaggle")
    if found:
        return found
    raise GuardBlocked(
        f"kaggle CLI not found alongside {sys.executable}, in {cfg['venv_dir']}, "
        "or on PATH. Install via `uv tool install .` (or run setup.ps1 / setup.sh)."
    )


def _child_env(cfg: dict[str, Any]) -> tuple[dict[str, str], str]:
    tok = read_active_token(cfg)
    if not tok:
        raise GuardBlocked(
            "Kaggle auth token missing. Place your KGAT_ token (UTF-8, no BOM) in "
            f"{cfg['token_file']} or set KAGGLE_API_TOKEN in environment."
        )
    env = os.environ.copy()
    env["KAGGLE_API_TOKEN"] = tok
    return env, tok


def run_kaggle_cli(
    cfg: dict[str, Any], args: list[str], capture: bool = False
) -> BackendResult:
    """Run the official `kaggle` CLI with token injection and output redaction."""
    exe = resolve_kaggle_exe(cfg)
    env, tok = _child_env(cfg)
    proc = subprocess.run(
        [exe, *args],
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    out = redact_secret(proc.stdout or "", tok)
    err = redact_secret(proc.stderr or "", tok)
    if not capture:
        if out:
            print(out, end="" if out.endswith("\n") else "\n")
        if err:
            print(err, end="" if err.endswith("\n") else "\n", file=sys.stderr)
    return BackendResult(returncode=proc.returncode, stdout=out, stderr=err)


class CliBackend:
    """`KaggleBackend` implementation delegating to the official `kaggle` CLI."""

    def __init__(self, cfg: dict[str, Any]) -> None:
        self.cfg = cfg

    def get_quota(self) -> QuotaInfo:
        """Fetch weekly GPU/TPU quota via `kaggle quota`."""
        res = run_kaggle_cli(self.cfg, ["quota"], capture=True)
        if res.returncode != 0:
            raise BackendError(
                f"kaggle quota failed (exit {res.returncode}): "
                f"{res.stderr or res.stdout}"
            )
        return parse_quota_output(res.stdout)

    def push_kernel(
        self,
        job_dir: Path,
        *,
        timeout: int,
        accelerator: str | None = None,
        no_run: bool = False,
    ) -> BackendResult:
        """Push kernel via `kaggle kernels push`."""
        args = ["kernels", "push", "-p", str(job_dir), "--timeout", str(timeout)]
        if accelerator:
            args.extend(["--accelerator", accelerator])
        if no_run:
            args.append("--no-run")
        return run_kaggle_cli(self.cfg, args, capture=False)

    def list_kernels(self, *, page_size: int = 100) -> BackendResult:
        """List user's kernels in CSV format."""
        return run_kaggle_cli(
            self.cfg,
            [
                "kernels",
                "list",
                "--mine",
                "--page-size",
                str(page_size),
                "--format",
                "csv",
            ],
            capture=True,
        )

    def kernel_status(self, ref: str) -> BackendResult:
        """Fetch raw kernel status."""
        return run_kaggle_cli(self.cfg, ["kernels", "status", ref], capture=True)

    def kernel_files(self, ref: str) -> BackendResult:
        """List kernel output files."""
        return run_kaggle_cli(self.cfg, ["kernels", "files", ref], capture=False)

    def kernel_logs(self, ref: str) -> BackendResult:
        """Fetch kernel execution logs."""
        return run_kaggle_cli(self.cfg, ["kernels", "logs", ref], capture=True)

    def kernel_output(self, ref: str, out_dir: Path) -> BackendResult:
        """Download kernel output artifacts into `out_dir`."""
        return run_kaggle_cli(
            self.cfg,
            ["kernels", "output", ref, "-p", str(out_dir)],
            capture=False,
        )

    def dataset_create(self, ds_dir: Path) -> BackendResult:
        """Create a PRIVATE Kaggle dataset (`-r zip`; never passes `-u/--public`)."""
        return run_kaggle_cli(
            self.cfg,
            ["datasets", "create", "-p", str(ds_dir), "-r", "zip"],
            capture=False,
        )

    def dataset_version(self, ds_dir: Path, message: str) -> BackendResult:
        """Push a new version of an existing PRIVATE dataset."""
        return run_kaggle_cli(
            self.cfg,
            ["datasets", "version", "-p", str(ds_dir), "-m", message, "-r", "zip"],
            capture=False,
        )
