"""Kaggle backend protocol and CLI / Python SDK adapters."""

from __future__ import annotations

from typing import Any

from kaggle_guard.backends.api_adapter import ApiBackend
from kaggle_guard.backends.base import (
    BackendError,
    KaggleBackend,
    parse_kernel_status,
    parse_quota_output,
)
from kaggle_guard.backends.cli_adapter import CliBackend
from kaggle_guard.config import GuardBlocked


def get_backend(cfg: dict[str, Any]) -> KaggleBackend:
    """Return configured Kaggle backend (`cli` default, or `api` Python SDK)."""
    raw_kind = str(cfg.get("backend", "cli") or "cli").strip().lower()
    if raw_kind == "cli":
        return CliBackend(cfg)
    if raw_kind == "api":
        return ApiBackend(cfg)
    raise GuardBlocked(
        f"Unsupported KAGGLE_GUARD_BACKEND={raw_kind!r}. Expected 'cli' or 'api'."
    )


__all__ = [
    "ApiBackend",
    "BackendError",
    "CliBackend",
    "KaggleBackend",
    "get_backend",
    "parse_kernel_status",
    "parse_quota_output",
]
