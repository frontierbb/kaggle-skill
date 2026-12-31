"""AST sibling-import guard and Dual T4 multi-GPU static utilization check."""

from __future__ import annotations

import ast
import base64
import io
import json
import re
import zipfile
from pathlib import Path
from typing import Any, cast

from kaggle_guard.config import ALLOWED_MACHINE_SHAPE, GuardBlocked

# Static heuristics indicating a script intentionally uses multiple GPUs on Dual T4.
MULTI_GPU_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bdevice_map\s*="),
    re.compile(r"\bDistributedDataParallel\b"),
    re.compile(r"\bDataParallel\b"),
    re.compile(r"\btorch\.distributed\b"),
    re.compile(r"\binit_process_group\b"),
    re.compile(r"\btorchrun\b"),
    re.compile(r"\b(?:from|import)\s+accelerate\b"),
    re.compile(r"\baccelerate\s+launch\b"),
    re.compile(r"\bAccelerator\s*\("),
    re.compile(r"\b(?:from|import)\s+deepspeed\b"),
    re.compile(r"\bFullyShardedDataParallel\b"),
    re.compile(r"cuda:1\b"),
    re.compile(r"\bCUDA_VISIBLE_DEVICES\b"),
    re.compile(r"\btorch\.multiprocessing\b"),
    re.compile(r"\bmp\.spawn\b"),
    re.compile(r"\btensor_parallel_size\b"),
    re.compile(r"\b(?:from|import)\s+vllm\b"),
)


def check_no_sibling_imports(job_dir: Path, code_path: Path) -> None:
    """Ensure a Python kernel `code_file` is self-contained (no sibling imports)."""
    if code_path.suffix.lower() != ".py":
        return
    try:
        src = code_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise GuardBlocked(f"Cannot read code_file '{code_path.name}': {exc}") from exc
    try:
        tree = ast.parse(src, filename=str(code_path))
    except SyntaxError as exc:
        raise GuardBlocked(
            f"Syntax error in '{code_path.name}' at line {exc.lineno}: {exc.msg}"
        ) from exc

    siblings: set[str] = set()
    for p in job_dir.iterdir():
        if p == code_path:
            continue
        if p.is_file() and p.suffix == ".py":
            siblings.add(p.stem)
        elif p.is_dir() and (p / "__init__.py").is_file():
            siblings.add(p.name)

    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            if node.level > 0:
                raise GuardBlocked(
                    f"'{code_path.name}' line {node.lineno} uses a relative import; "
                    "Kaggle only uploads code_file, so use `bundle` for multi-file "
                    "projects."
                )
            if node.module:
                top = node.module.split(".", 1)[0]
                if top in siblings:
                    raise GuardBlocked(
                        f"'{code_path.name}' line {node.lineno} imports sibling "
                        f"module '{top}'; Kaggle only uploads code_file. "
                        "Use `bundle` for multi-file projects."
                    )
        elif isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".", 1)[0]
                if top in siblings:
                    raise GuardBlocked(
                        f"'{code_path.name}' line {node.lineno} imports sibling "
                        f"module '{top}'; Kaggle only uploads code_file. "
                        "Use `bundle` for multi-file projects."
                    )


def extract_searchable_code(code_path: Path) -> str:
    """Return combined Python source from a script, bundled ZIP, or notebook."""
    suffix = code_path.suffix.lower()
    if suffix == ".ipynb":
        try:
            nb = json.loads(code_path.read_text(encoding="utf-8", errors="ignore"))
        except (OSError, json.JSONDecodeError):
            return ""
        cells_raw: Any = (
            cast(dict[str, Any], nb).get("cells") if isinstance(nb, dict) else []
        )
        if not isinstance(cells_raw, list):
            return ""
        parts: list[str] = []
        for raw_cell in cast(list[Any], cells_raw):
            if isinstance(raw_cell, dict):
                cell = cast(dict[str, Any], raw_cell)
                if cell.get("cell_type") == "code":
                    src: Any = cell.get("source", "")
                    parts.append(
                        "".join(str(line) for line in cast(list[Any], src))
                        if isinstance(src, list)
                        else str(src)
                    )
        return "\n".join(parts)

    if suffix != ".py":
        return ""
    try:
        text = code_path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return ""

    # For bundled runners, inspect only user .py files inside BUNDLE_B64 so
    # wrapper boilerplate cannot mask single-GPU code.
    m = re.search(r"BUNDLE_B64\s*=\s*\((.*?)\)", text, re.DOTALL)
    if not m:
        return text
    b64_chunks = re.findall(r'"([A-Za-z0-9+/=]+)"', m.group(1))
    if not b64_chunks:
        return text
    bundled_sources: list[str] = []
    try:
        raw_zip = base64.b64decode("".join(b64_chunks).encode("ascii"))
        with zipfile.ZipFile(io.BytesIO(raw_zip), "r") as zf:
            for info in zf.infolist():
                if not info.is_dir() and info.filename.lower().endswith(".py"):
                    bundled_sources.append(
                        zf.read(info).decode("utf-8", errors="ignore")
                    )
    except (ValueError, zipfile.BadZipFile, OSError):
        return text
    return "\n".join(bundled_sources) if bundled_sources else text


def check_dual_t4_utilization(meta: dict[str, Any], code_path: Path) -> str | None:
    """Return a non-blocking warning if Dual T4 is enabled without multi-GPU usage."""
    if not meta.get("enable_gpu") or meta.get("machine_shape") != ALLOWED_MACHINE_SHAPE:
        return None
    source = extract_searchable_code(code_path)
    if not source:
        return None
    if any(pat.search(source) for pat in MULTI_GPU_PATTERNS):
        return None
    return (
        f"Dual T4 (2x15GB) is enabled, but '{code_path.name}' shows no multi-GPU "
        "usage (torchrun/accelerate/DDP/device_map='balanced'). 50% of GPU "
        "capacity may sit idle; consider `init --template dual-t4` or sharding."
    )
