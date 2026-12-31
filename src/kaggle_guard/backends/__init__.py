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


def get_backend(cfg: dict[str, Any]) -> KaggleBackend:
    """Return configured Kaggle backend (`cli` default, or `api` Python SDK)."""
    kind = str(cfg.get("backend", "cli")).strip().lower()
    if kind == "api":
        return ApiBackend(cfg)
    return CliBackend(cfg)


__all__ = [
    "ApiBackend",
    "BackendError",
    "CliBackend",
    "KaggleBackend",
    "get_backend",
    "parse_kernel_status",
    "parse_quota_output",
]
