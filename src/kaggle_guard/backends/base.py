"""KaggleBackend Protocol, typed exceptions, and response parsers."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Protocol, runtime_checkable

from kaggle_guard.models import BackendResult, QuotaInfo


class BackendError(RuntimeError):
    """Raised when a Kaggle CLI or Python SDK backend operation fails."""


def parse_hours(val: str) -> float | None:
    """Parse a Kaggle quota duration string (`20h`, `90m`, `3600s`) into hours."""
    s = val.strip().lower()
    if not s or s in ("-", "n/a", "none"):
        return None
    m = re.match(r"^([0-9]+(?:\.[0-9]+)?)\s*([hms])?$", s)
    if not m:
        return None
    num = float(m.group(1))
    unit = m.group(2) or "h"
    if unit == "m":
        return num / 60.0
    if unit == "s":
        return num / 3600.0
    return num


def parse_quota_output(raw: str) -> QuotaInfo:
    """Parse `kaggle quota` tabular output into a typed `QuotaInfo`."""
    info = QuotaInfo(raw=raw)
    for line in raw.splitlines():
        parts = line.split()
        if not parts:
            continue
        head = parts[0].upper()
        if head == "GPU" and len(parts) >= 4:
            info.gpu_used_h = parse_hours(parts[1])
            info.gpu_remaining_h = parse_hours(parts[2])
            info.gpu_total_h = parse_hours(parts[3])
            if len(parts) >= 5:
                info.refresh_at = " ".join(parts[4:])
        elif head == "TPU" and len(parts) >= 3:
            info.tpu_remaining_h = parse_hours(parts[2])
    return info


def parse_kernel_status(raw: str) -> dict[str, str]:
    """Normalize Kaggle kernel status string into a canonical state."""
    text = (raw or "").strip()
    upper = text.upper()
    if "ERROR" in upper or "FAILED" in upper:
        state = "ERROR"
    elif "CANCEL" in upper:
        state = "CANCELLED"
    elif "COMPLETE" in upper:
        state = "COMPLETE"
    elif "RUNNING" in upper:
        state = "RUNNING"
    elif "QUEUED" in upper or "PENDING" in upper:
        state = "QUEUED"
    else:
        state = "UNKNOWN"
    return {"state": state, "raw": text}


@runtime_checkable
class KaggleBackend(Protocol):
    """Unified interface implemented by both `CliBackend` and `ApiBackend`."""

    def get_quota(self) -> QuotaInfo:
        """Fetch current weekly GPU/TPU quota."""
        ...

    def push_kernel(
        self,
        job_dir: Path,
        *,
        timeout: int,
        accelerator: str | None = None,
        no_run: bool = False,
    ) -> BackendResult:
        """Push a validated kernel directory to Kaggle."""
        ...

    def list_kernels(self, *, page_size: int = 100) -> BackendResult:
        """List kernels owned by the current user as CSV text."""
        ...

    def kernel_status(self, ref: str) -> BackendResult:
        """Fetch raw execution status for `<user>/<slug>`."""
        ...

    def kernel_files(self, ref: str) -> BackendResult:
        """List output files produced by `<user>/<slug>`."""
        ...

    def kernel_logs(self, ref: str) -> BackendResult:
        """Fetch execution logs for `<user>/<slug>`."""
        ...

    def kernel_output(self, ref: str, out_dir: Path) -> BackendResult:
        """Download outputs of `<user>/<slug>` into `out_dir`."""
        ...

    def dataset_create(self, ds_dir: Path) -> BackendResult:
        """Upload a new PRIVATE dataset (`-r zip`)."""
        ...

    def dataset_version(self, ds_dir: Path, message: str) -> BackendResult:
        """Upload a new version of an existing PRIVATE dataset (`-r zip`)."""
        ...
