"""Secret scanning: filename blocklist, regexes, Shannon entropy, & archives."""

from __future__ import annotations

import io
import math
import os
import re
import shutil
import subprocess
import tarfile
import zipfile
from pathlib import Path
from typing import Any

from kaggle_guard.config import (
    BINARY_SNIFF_BYTES,
    SECRET_SCAN_CHUNK_BYTES,
    SECRET_SCAN_OVERLAP_BYTES,
    GuardBlocked,
)

FORBIDDEN_DATASET_FILENAMES = {
    ".env",
    "access_token",
    "kaggle.json",
    "id_rsa",
    "id_ed25519",
    "credentials.json",
    "token.json",
}
FORBIDDEN_DATASET_EXTS = {".pem", ".key", ".p12", ".pfx", ".jks"}
BINARY_SKIP_EXTS = {
    ".parquet",
    ".feather",
    ".arrow",
    ".jpg",
    ".jpeg",
    ".png",
    ".gif",
    ".webp",
    ".bmp",
    ".ico",
    ".tiff",
    ".tif",
    ".mp4",
    ".mov",
    ".avi",
    ".mkv",
    ".wav",
    ".mp3",
    ".flac",
    ".ogg",
    ".safetensors",
    ".onnx",
    ".pt",
    ".pth",
    ".ckpt",
    ".bin",
    ".gguf",
    ".npy",
    ".npz",
    ".h5",
    ".hdf5",
    ".pdf",
    ".woff",
    ".woff2",
    ".ttf",
    ".otf",
    ".so",
    ".dll",
    ".exe",
    ".dylib",
    ".pyc",
    ".o",
    ".a",
}
TAR_ARCHIVE_SUFFIXES = (".tar", ".tar.gz", ".tgz", ".tar.bz2", ".tar.xz")
MAX_SECRET_SCAN_BYTES = 50 * 1024 * 1024
MAX_ARCHIVE_SCAN_BYTES = 100 * 1024 * 1024
GITLEAKS_TIMEOUT_SEC = 120

SECRET_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("Kaggle API token (KGAT_)", re.compile(r"KGAT_[A-Za-z0-9_-]{10,}")),
    ("Google API key (AIzaSy)", re.compile(r"AIzaSy[A-Za-z0-9_-]{20,}")),
    (
        "GitHub token (ghp_/gho_/github_pat_)",
        re.compile(r"(?:ghp_|gho_|github_pat_)[A-Za-z0-9_]{20,}"),
    ),
    ("HuggingFace token (hf_)", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")),
    ("OpenAI/API secret key (sk-)", re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b")),
    ("Anthropic API key (sk-ant-)", re.compile(r"\bsk-ant-[A-Za-z0-9_-]{20,}\b")),
    ("AWS access key (AKIA)", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("Slack token (xox*)", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b")),
    ("Private key block", re.compile(r"BEGIN (?:RSA |EC |DSA |OPENSSH |)PRIVATE KEY")),
]

SECRET_ASSIGN_RE = re.compile(
    r"""(?:^|[\s,{])['"]?"""
    r"""([A-Za-z0-9_.-]*(?:api[_-]?key|apikey|secret|token|password|passwd|pwd|"""
    r"""access[_-]?key|private[_-]?key|client[_-]?secret|auth[_-]?key|bearer)"""
    r"""[A-Za-z0-9_.-]*)"""
    r"""['"]?\s*[:=]\s*['"]?([A-Za-z0-9+/=._-]{20,128})['"]?""",
    re.IGNORECASE,
)
HEX_ONLY_RE = re.compile(r"^[0-9a-fA-F]{24,}$")
ENTROPY_PLACEHOLDER_SUBSTRS = (
    "example",
    "placeholder",
    "changeme",
    "your_",
    "your-",
    "dummy",
    "sample",
    "xxxx",
    "000000",
    "12345678",
    "abcdef",
    "localhost",
    "http://",
    "https://",
)
MIN_HEX_ENTROPY_BITS = 3.5
MIN_GENERAL_ENTROPY_BITS = 4.0


def redact_secret(text: str, secret: str) -> str:
    """Replace active token occurrences in subprocess output with redacted marker."""
    if not text or not secret:
        return text
    return text.replace(secret, "[REDACTED_KAGGLE_TOKEN]")


def is_forbidden_filename(name: str) -> str | None:
    """Return block reason if `name` is a known credential/key filename."""
    low = Path(name).name.lower()
    if low in FORBIDDEN_DATASET_FILENAMES or (
        low.startswith(".env.") and low != ".env.example"
    ):
        return "sensitive filename"
    if low.startswith("client_secret") and low.endswith(".json"):
        return "OAuth client secret file"
    if Path(low).suffix in FORBIDDEN_DATASET_EXTS:
        return "key/certificate file"
    return None


def shannon_entropy(value: str) -> float:
    """Compute Shannon entropy in bits per character for `value`."""
    if not value:
        return 0.0
    counts: dict[str, int] = {}
    for ch in value:
        counts[ch] = counts.get(ch, 0) + 1
    length = float(len(value))
    return -sum((c / length) * math.log2(c / length) for c in counts.values())


def is_high_entropy_secret_value(value: str) -> tuple[bool, float]:
    """Return `(is_suspicious, entropy)` for a candidate secret assignment value."""
    low = value.lower()
    if any(sub in low for sub in ENTROPY_PLACEHOLDER_SUBSTRS):
        return False, 0.0
    if value.startswith(("/", "./", "../", "~")) or "://" in value:
        return False, 0.0
    entropy = shannon_entropy(value)
    if HEX_ONLY_RE.match(value):
        return entropy >= MIN_HEX_ENTROPY_BITS, entropy
    has_lower = any(c.islower() for c in value)
    has_upper = any(c.isupper() for c in value)
    has_digit = any(c.isdigit() for c in value)
    has_symbol = any(c in "+/=-_" for c in value)
    alnum_classes = int(has_lower) + int(has_upper) + int(has_digit)
    if alnum_classes < 2 and not (
        alnum_classes >= 1 and has_symbol and len(value) >= 28
    ):
        return False, entropy
    return entropy >= MIN_GENERAL_ENTROPY_BITS, entropy


def scan_text_chunk(text: str, label_prefix: str, active_token: str) -> None:
    """Scan a decoded text chunk for active token, regexes, and high-entropy secrets."""
    if active_token and active_token in text:
        raise GuardBlocked(
            f"Secret detected in '{label_prefix}': "
            "active Kaggle API token MUST NOT be uploaded!"
        )
    for label, pat in SECRET_PATTERNS:
        if pat.search(text):
            raise GuardBlocked(
                f"Potential secret detected in '{label_prefix}' ({label}). "
                "Remove it before uploading."
            )
    for m in SECRET_ASSIGN_RE.finditer(text):
        key_name, val = m.group(1), m.group(2)
        suspicious, entropy = is_high_entropy_secret_value(val)
        if suspicious:
            raise GuardBlocked(
                f"High-entropy secret detected in '{label_prefix}' for key "
                f"'{key_name}' (Shannon entropy {entropy:.2f} bits/char). "
                "Move secrets out of code/config before uploading."
            )


def _is_known_binary_ext(name: str) -> bool:
    return Path(name).suffix.lower() in BINARY_SKIP_EXTS


def scan_stream_for_secrets(
    stream: io.BufferedIOBase | Any,
    label_prefix: str,
    active_token: str,
    *,
    max_bytes: int = MAX_SECRET_SCAN_BYTES,
) -> int:
    """Stream a file/member in overlapping chunks up to `max_bytes`."""
    if max_bytes <= 0:
        return 0
    first_read = min(BINARY_SNIFF_BYTES, max_bytes)
    head: bytes = stream.read(first_read)
    if not head:
        return 0
    bytes_read = len(head)
    if b"\x00" in head:
        return bytes_read
    tail = b""
    chunk = head
    while chunk:
        buf = tail + chunk
        text = buf.decode("utf-8", errors="ignore")
        scan_text_chunk(text, label_prefix, active_token)
        remaining = max_bytes - bytes_read
        if remaining <= 0:
            break
        overlap = max(SECRET_SCAN_OVERLAP_BYTES, len(active_token) + 16)
        tail = buf[-overlap:] if len(buf) > overlap else buf
        chunk = stream.read(min(SECRET_SCAN_CHUNK_BYTES, remaining))
        bytes_read += len(chunk)
    return bytes_read


def _is_archive_path(path: Path) -> bool:
    low = path.name.lower()
    return low.endswith(".zip") or low.endswith(TAR_ARCHIVE_SUFFIXES)


def _check_archive_member_name(archive_label: str, member_name: str) -> None:
    norm = member_name.replace("\\", "/")
    parts = [p for p in norm.split("/") if p]
    if norm.startswith("/") or ".." in parts:
        raise GuardBlocked(
            f"Archive path traversal detected in '{archive_label}': {member_name!r}"
        )
    reason = is_forbidden_filename(member_name)
    if reason:
        raise GuardBlocked(
            f"Forbidden {reason} inside archive '{archive_label}': {member_name}"
        )


def _scan_archive_for_secrets(
    path: Path,
    display_name: str,
    active_token: str,
    *,
    max_total_bytes: int = MAX_ARCHIVE_SCAN_BYTES,
) -> None:
    low = path.name.lower()
    remaining_budget = max_total_bytes
    try:
        if low.endswith(".zip"):
            with zipfile.ZipFile(path, "r") as zf:
                for info in zf.infolist():
                    if info.is_dir():
                        continue
                    _check_archive_member_name(display_name, info.filename)
                    if remaining_budget <= 0 or _is_known_binary_ext(info.filename):
                        continue
                    with zf.open(info, "r") as member:
                        consumed = scan_stream_for_secrets(
                            member,
                            f"{display_name}:{info.filename}",
                            active_token,
                            max_bytes=min(MAX_SECRET_SCAN_BYTES, remaining_budget),
                        )
                        remaining_budget = max(0, remaining_budget - consumed)
        elif low.endswith(TAR_ARCHIVE_SUFFIXES):
            with tarfile.open(path, "r:*") as tf:
                for info in tf.getmembers():
                    if info.isdir():
                        continue
                    _check_archive_member_name(display_name, info.name)
                    if not info.isfile():
                        raise GuardBlocked(
                            f"Forbidden non-regular member (symlink/device) in "
                            f"archive '{display_name}': {info.name}"
                        )
                    if remaining_budget <= 0 or _is_known_binary_ext(info.name):
                        continue
                    member = tf.extractfile(info)
                    if member is not None:
                        with member:
                            consumed = scan_stream_for_secrets(
                                member,
                                f"{display_name}:{info.name}",
                                active_token,
                                max_bytes=min(MAX_SECRET_SCAN_BYTES, remaining_budget),
                            )
                            remaining_budget = max(0, remaining_budget - consumed)
    except (zipfile.BadZipFile, tarfile.TarError, OSError) as exc:
        raise GuardBlocked(
            f"Cannot inspect archive '{display_name}' for secrets: {exc}"
        ) from exc


def scan_dir_with_optional_gitleaks(
    target_path: Path,
    *,
    required: bool = False,
    timeout_sec: int = GITLEAKS_TIMEOUT_SEC,
) -> None:
    """Run `gitleaks detect` once over `target_path` when enabled via flag or env."""
    env_enabled = os.environ.get("KAGGLE_GUARD_USE_GITLEAKS", "").strip() == "1"
    if not required and not env_enabled:
        return
    exe = shutil.which("gitleaks")
    if not exe:
        if required:
            raise GuardBlocked(
                "--gitleaks was requested, but the 'gitleaks' binary was not found "
                "on PATH. Install gitleaks or omit --gitleaks."
            )
        return
    try:
        res = subprocess.run(
            [
                exe,
                "detect",
                "--no-git",
                "--source",
                str(target_path),
                "--exit-code",
                "1",
            ],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_sec,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise GuardBlocked(
            f"gitleaks timed out after {timeout_sec}s scanning '{target_path}'."
        ) from exc
    if res.returncode != 0:
        raise GuardBlocked(
            f"gitleaks detected a potential secret in '{target_path}'. "
            "Remove it before uploading."
        )


def scan_file_for_secrets(
    path: Path, active_token: str, display_name: str | None = None
) -> None:
    """Scan a single file (or archive) for secrets without skipping unreadable files."""
    label = display_name or path.name
    if not path.is_file():
        return
    if _is_archive_path(path):
        _scan_archive_for_secrets(path, label, active_token)
        return
    if _is_known_binary_ext(path.name):
        return
    try:
        with path.open("rb") as fh:
            scan_stream_for_secrets(fh, label, active_token)
    except OSError as exc:
        raise GuardBlocked(f"Cannot read '{label}' for secret scanning: {exc}") from exc
