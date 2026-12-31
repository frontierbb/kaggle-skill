"""`setup` subcommand: cross-platform token/ACL and non-secret `.env` setup."""

from __future__ import annotations

import argparse
import getpass
import os
import platform
import subprocess
from pathlib import Path
from typing import Any

from kaggle_guard.config import (
    EXIT_OK,
    HOST_PROFILE_FILENAME,
    MIN_GPU_RESERVE_HOURS,
    STATE_DB_FILENAME,
    USER_ENV_FILE,
    GuardBlocked,
)


def _lock_token_permissions(token_file: Path) -> None:
    """Restrict token file permissions to the current user (ACL / chmod 600)."""
    if platform.system() == "Windows":
        domain = os.environ.get("USERDOMAIN", "")
        user = os.environ.get("USERNAME", "")
        principal = f"{domain}\\{user}" if domain else user
        if principal:
            subprocess.run(
                [
                    "icacls",
                    str(token_file),
                    "/inheritance:r",
                    "/grant:r",
                    f"{principal}:(R,W)",
                ],
                capture_output=True,
                check=False,
            )
    else:
        os.chmod(token_file, 0o600)


def cmd_setup(args: argparse.Namespace, cfg: dict[str, Any]) -> int:
    """Configure non-secret `.env` and ACL-locked `~/.kaggle/access_token`."""
    reserve_h = float(args.reserve_hours)
    if reserve_h < MIN_GPU_RESERVE_HOURS:
        raise GuardBlocked(
            f"--reserve-hours ({reserve_h:.2f}h) cannot be below "
            f"{MIN_GPU_RESERVE_HOURS:.2f}h."
        )

    kaggle_dir = Path.home() / ".kaggle"
    kaggle_dir.mkdir(parents=True, exist_ok=True)
    token_file = (
        Path(args.token_file).expanduser()
        if args.token_file
        else (kaggle_dir / "access_token")
    )
    env_target = Path(args.env_file).expanduser() if args.env_file else USER_ENV_FILE

    username = (args.username or "").strip()
    if not username and not env_target.is_file():
        username = input(
            "Enter your Kaggle username (exact handle from kaggle.com/<username>): "
        ).strip()
    if not env_target.is_file():
        if not username:
            raise GuardBlocked("Kaggle username is required to create .env.")
        env_target.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            "# Local config for kaggle-guard (zero plaintext secrets).",
            f"KAGGLE_USERNAME={username}",
            f"KAGGLE_ACCESS_TOKEN_FILE={token_file}",
            f"KAGGLE_GPU_RESERVE_HOURS={reserve_h}",
            f"KAGGLE_STATE_DB={kaggle_dir / STATE_DB_FILENAME}",
            f"KAGGLE_COLLECTIONS_INDEX={kaggle_dir / 'antigravity_collections.yaml'}",
            f"KAGGLE_HOST_PROFILE={kaggle_dir / HOST_PROFILE_FILENAME}",
        ]
        env_target.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"[SETUP] Wrote non-secret config -> {env_target}")
    else:
        print(f"[SETUP] Keeping existing config -> {env_target}")

    if not token_file.is_file():
        if args.skip_token:
            print(f"[WARN] Token file missing ({token_file}); skipped prompt.")
        else:
            raw_tok = getpass.getpass(
                "Paste your Kaggle API token (KGAT_...) [input hidden]: "
            ).strip()
            if not raw_tok:
                raise GuardBlocked("Empty token entered. Aborting setup.")
            token_file.parent.mkdir(parents=True, exist_ok=True)
            token_file.write_bytes(raw_tok.encode("utf-8"))
            _lock_token_permissions(token_file)
            print(f"[SETUP] Saved & locked token -> {token_file}")
    else:
        print(f"[SETUP] Found existing token -> {token_file}")

    return EXIT_OK
