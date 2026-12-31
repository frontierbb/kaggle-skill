"""Typed dataclasses shared across guards, state, backends, and commands."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(slots=True)
class QuotaInfo:
    """Parsed weekly Kaggle GPU/TPU quota snapshot."""

    gpu_used_h: float | None = None
    gpu_remaining_h: float | None = None
    gpu_total_h: float | None = None
    tpu_remaining_h: float | None = None
    refresh_at: str | None = None
    raw: str = ""

    def to_dict(self, *, include_raw: bool = True) -> dict[str, Any]:
        """Serialize quota info into a plain dictionary."""
        data = asdict(self)
        if not include_raw:
            data.pop("raw", None)
        return data


@dataclass(slots=True)
class HostProfile:
    """Detected local machine specs and Kaggle Dual T4 compatibility advice."""

    schema_version: int
    detected_at_utc: str
    host: dict[str, Any]
    setup: dict[str, Any]
    compatibility: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        """Serialize host profile into a JSON-compatible dictionary."""
        return asdict(self)


@dataclass(slots=True)
class RunRecord:
    """Tracked Antigravity Kaggle notebook/run record."""

    project: str
    slug: str
    id: str
    url: str
    machine_shape: str = "NvidiaTeslaT4"
    local_dir: str = ""
    purpose: str = ""
    sources: list[str] = field(default_factory=list[str])
    legacy: bool = False
    last_updated_utc: str = ""
    code_sha256: str | None = None
    metadata_sha256: str | None = None
    bundle_sha256: str | None = None
    timeout_sec: int | None = None
    git_commit: str | None = None
    git_dirty: bool | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize run record, omitting unset optional repro fields."""
        base = {
            "slug": self.slug,
            "id": self.id,
            "url": self.url,
            "machine_shape": self.machine_shape,
            "local_dir": self.local_dir,
            "purpose": self.purpose,
            "sources": list(self.sources),
            "legacy": self.legacy,
            "last_updated_utc": self.last_updated_utc,
        }
        for key in (
            "code_sha256",
            "metadata_sha256",
            "bundle_sha256",
            "timeout_sec",
            "git_commit",
            "git_dirty",
        ):
            val = getattr(self, key)
            if val is not None and val != "":
                base[key] = val
        return base


@dataclass(slots=True)
class DatasetRecord:
    """Tracked private Antigravity Kaggle dataset record."""

    project: str
    slug: str
    id: str
    url: str
    local_dir: str = ""
    purpose: str = ""
    last_updated_utc: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Serialize dataset record into a plain dictionary."""
        return {
            "slug": self.slug,
            "id": self.id,
            "url": self.url,
            "local_dir": self.local_dir,
            "purpose": self.purpose,
            "last_updated_utc": self.last_updated_utc,
        }


@dataclass(slots=True)
class BackendResult:
    """Uniform result returned by both CLI and API Kaggle backends."""

    returncode: int
    stdout: str = ""
    stderr: str = ""
