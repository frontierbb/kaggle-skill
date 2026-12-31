"""`quota` subcommand: fetch weekly GPU/TPU quota and persist SQLite snapshot."""

from __future__ import annotations

import argparse
import contextlib
import json
from typing import Any

from kaggle_guard.backends import get_backend
from kaggle_guard.config import EXIT_OK
from kaggle_guard.models import QuotaInfo
from kaggle_guard.state.repository import get_repository


def fetch_quota(cfg: dict[str, Any]) -> QuotaInfo:
    """Fetch weekly GPU/TPU quota via active backend and record a DB snapshot."""
    info = get_backend(cfg).get_quota()
    with contextlib.suppress(Exception):
        # Snapshot telemetry should never block quota reporting.
        get_repository(cfg).record_quota_snapshot(info)
    return info


def cmd_quota(args: argparse.Namespace, cfg: dict[str, Any]) -> int:
    """Print weekly GPU/TPU quota status against the 2.0h reserve floor."""
    info = fetch_quota(cfg)
    if args.json:
        print(json.dumps(info.to_dict(include_raw=False), indent=2))
        return EXIT_OK
    print(info.raw)
    rem = info.gpu_remaining_h
    res_h = float(cfg["reserve_hours"])
    if rem is not None:
        if rem <= 0.0:
            print(
                f"[BLOCKED] GPU quota exhausted ({rem:.2f}h remaining). "
                f"Reset: {info.refresh_at}"
            )
        elif rem < res_h:
            print(
                f"[WARN] GPU remaining {rem:.2f}h is BELOW reserve buffer "
                f"{res_h:.2f}h! Reset: {info.refresh_at}"
            )
        else:
            print(
                f"[OK] GPU remaining {rem:.2f}h (reserve buffer: {res_h:.2f}h, "
                f"headroom: {rem - res_h:.2f}h)."
            )
    return EXIT_OK
