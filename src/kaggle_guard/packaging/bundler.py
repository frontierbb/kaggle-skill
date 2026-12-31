"""Deterministic ZIP bundler, .gitignore filter, and self-contained runner gen."""

from __future__ import annotations

import fnmatch
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import zipfile
from pathlib import Path
from typing import Any

from kaggle_guard.config import (
    BUNDLE_EXCLUDED_DIRS,
    BUNDLE_EXCLUDED_EXTS,
    BUNDLE_FIXED_DT,
    MAX_BUNDLE_COMPRESSED_BYTES,
    MAX_BUNDLE_SCRIPT_BYTES,
    PINNED_PACKAGES_MARKER,
    RECEIPT_FILENAME,
    SECRET_SCAN_CHUNK_BYTES,
    GuardBlocked,
    load_template_text,
)
from kaggle_guard.guards.policy import build_versioned_dataset_slug
from kaggle_guard.guards.secrets import (
    is_forbidden_filename,
    scan_dir_with_optional_gitleaks,
    scan_file_for_secrets,
)


def sha256_file(path: Path) -> str:
    """Compute hex SHA-256 of `path` using streaming reads."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(SECRET_SCAN_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def extract_bundle_sha256(code_path: Path) -> str | None:
    """Extract `BUNDLE_SHA256` from a generated bundle runner script, if present."""
    if code_path.suffix.lower() != ".py":
        return None
    text = code_path.read_text(encoding="utf-8", errors="ignore")
    m = re.search(r'^BUNDLE_SHA256\s*=\s*"([0-9a-f]{64})"', text, re.MULTILINE)
    return m.group(1) if m else None


def collect_git_context(cwd: Path) -> dict[str, Any]:
    """Collect git repo root, HEAD commit SHA, dirty flag, and sanitized remote URL."""
    git_exe = shutil.which("git")
    if not git_exe:
        return {}
    try:
        top = subprocess.run(
            [git_exe, "rev-parse", "--show-toplevel"],
            cwd=cwd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if top.returncode != 0:
            return {}
        commit = subprocess.run(
            [git_exe, "rev-parse", "HEAD"],
            cwd=cwd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        status = subprocess.run(
            [git_exe, "status", "--porcelain"],
            cwd=cwd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        remote = subprocess.run(
            [git_exe, "remote", "get-url", "origin"],
            cwd=cwd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        remote_url = remote.stdout.strip() if remote.returncode == 0 else None
        if remote_url and "@" in remote_url and "://" in remote_url:
            scheme, rest = remote_url.split("://", 1)
            if "@" in rest.split("/", 1)[0]:
                remote_url = f"{scheme}://{rest.split('@', 1)[1]}"
        return {
            "repo_root": top.stdout.strip(),
            "git_commit": commit.stdout.strip() if commit.returncode == 0 else None,
            "git_dirty": bool(status.stdout.strip())
            if status.returncode == 0
            else None,
            "git_remote": remote_url,
        }
    except OSError:
        return {}


def render_starter_template(
    slug: str,
    cpu_only: bool,
    pinned_packages: list[str] | None = None,
    template: str = "dual-t4",
    resume_slug: str = "",
    execution_mode: str = "ddp",
) -> str:
    """Load starter template from package resources and substitute placeholders."""
    if cpu_only:
        tpl_name = "job_cpu.py"
    elif template == "gpu-t4":
        tpl_name = "job_gpu_t4.py"
    else:
        tpl_name = "job_gpu_dual_t4_ddp.py"
    content = (
        load_template_text(tpl_name)
        .replace("__JOB_SLUG__", slug)
        .replace("__RESUME_KERNEL_SLUG__", resume_slug)
        .replace("__EXECUTION_MODE__", execution_mode)
    )
    pkgs = pinned_packages or []
    replacement = f"PINNED_PACKAGES: list[str] = {json.dumps(pkgs)}"
    return content.replace(PINNED_PACKAGES_MARKER, replacement)


def _parse_gitignore_file(
    gitignore_path: Path, base_rel: str
) -> list[tuple[str, bool, bool, bool, str]]:
    rules: list[tuple[str, bool, bool, bool, str]] = []
    if not gitignore_path.is_file():
        return rules
    for raw in gitignore_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        negated = line.startswith("!")
        if negated:
            line = line[1:].strip()
            if not line:
                continue
        dir_only = line.endswith("/")
        if dir_only:
            line = line.rstrip("/")
        anchored = line.startswith("/") or ("/" in line)
        pattern = line.lstrip("/")
        if pattern:
            rules.append((base_rel, negated, dir_only, anchored, pattern))
    return rules


def _match_gitignore_pattern(
    sub_rel: str, is_dir: bool, dir_only: bool, anchored: bool, pattern: str
) -> bool:
    if dir_only and not is_dir:
        return False
    if anchored:
        if "**/" in pattern:
            suffix_pat = pattern.split("**/", 1)[1]
            if fnmatch.fnmatch(sub_rel, suffix_pat):
                return True
        return fnmatch.fnmatch(sub_rel, pattern)
    return fnmatch.fnmatch(Path(sub_rel).name, pattern)


def _is_gitignored(
    rel_posix: str,
    is_dir: bool,
    rules: list[tuple[str, bool, bool, bool, str]],
) -> bool:
    ignored = False
    for base_rel, negated, dir_only, anchored, pattern in rules:
        if base_rel:
            if rel_posix == base_rel or not rel_posix.startswith(base_rel + "/"):
                continue
            sub_rel = rel_posix[len(base_rel) + 1 :]
        else:
            sub_rel = rel_posix
        if _match_gitignore_pattern(sub_rel, is_dir, dir_only, anchored, pattern):
            ignored = not negated
    return ignored


def build_bundle_zip(
    src_dir: Path,
    active_token: str,
    *,
    respect_gitignore: bool = True,
    allow_oversized: bool = False,
    project: str = "",
    job: str = "",
    use_gitleaks: bool = False,
) -> tuple[bytes, list[str], list[tuple[str, int]]]:
    """Build a deterministic ZIP of `src_dir` after ignore, symlink & secret checks."""
    if src_dir.is_symlink():
        raise GuardBlocked(f"Bundle source directory must not be a symlink: {src_dir}")
    src_root = src_dir.resolve()
    if not src_root.is_dir():
        raise GuardBlocked(f"Bundle source directory does not exist: {src_root}")

    rules: list[tuple[str, bool, bool, bool, str]] = []
    if respect_gitignore:
        rules.extend(_parse_gitignore_file(src_root / ".gitignore", ""))

    collected: list[tuple[str, Path, int]] = []
    for dirpath, dirnames, filenames in os.walk(src_root, followlinks=False):
        dp = Path(dirpath)
        rel_dir = "" if dp == src_root else dp.relative_to(src_root).as_posix()
        if respect_gitignore and rel_dir:
            rules.extend(_parse_gitignore_file(dp / ".gitignore", rel_dir))

        kept_dirs: list[str] = []
        for d in sorted(dirnames):
            if d in BUNDLE_EXCLUDED_DIRS:
                continue
            cand_dir = dp / d
            cand_rel = f"{rel_dir}/{d}" if rel_dir else d
            if respect_gitignore and _is_gitignored(cand_rel, True, rules):
                continue
            if cand_dir.is_symlink():
                raise GuardBlocked(f"Symlink directory is forbidden: {cand_rel}")
            kept_dirs.append(d)
        dirnames[:] = kept_dirs

        for fname in sorted(filenames):
            if fname == ".gitignore":
                continue
            fpath = dp / fname
            if fpath.suffix.lower() in BUNDLE_EXCLUDED_EXTS:
                continue
            rel = fpath.relative_to(src_root).as_posix()
            if respect_gitignore and _is_gitignored(rel, False, rules):
                continue
            if fpath.is_symlink():
                raise GuardBlocked(f"Symlink file is forbidden: {rel}")
            reason = is_forbidden_filename(fname)
            if reason:
                raise GuardBlocked(
                    f"Forbidden {reason} inside bundle source dir: {rel}"
                )
            scan_file_for_secrets(fpath, active_token, display_name=rel)
            collected.append((rel, fpath, fpath.stat().st_size))

    if not collected:
        raise GuardBlocked(f"No files found to bundle inside {src_root}.")
    scan_dir_with_optional_gitleaks(src_root, required=use_gitleaks)

    collected.sort(key=lambda item: item[0])
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel, fpath, _ in collected:
            zi = zipfile.ZipInfo(filename=rel, date_time=BUNDLE_FIXED_DT)
            zi.compress_type = zipfile.ZIP_DEFLATED
            zi.external_attr = 0o644 << 16
            zf.writestr(zi, fpath.read_bytes())
    payload = buf.getvalue()
    largest = sorted(
        ((rel, sz) for rel, _, sz in collected), key=lambda p: p[1], reverse=True
    )

    if len(payload) > MAX_BUNDLE_COMPRESSED_BYTES and not allow_oversized:
        hash8 = hashlib.sha256(payload).hexdigest()[:8]
        top_str = ", ".join(f"{rel} ({sz / 1024:.1f} KB)" for rel, sz in largest[:5])
        ds_hint = (
            build_versioned_dataset_slug(project, job or "bundle", hash8)
            if project
            else f"antigravity-<project>-data-src-{hash8}"
        )
        git_ctx = collect_git_context(src_root)
        if git_ctx.get("git_commit"):
            remote_str = git_ctx.get("git_remote") or "<public-repo-url>"
            git_hint = (
                f"Option 2 (public repo): git clone {remote_str} /tmp/repo && "
                f"git -C /tmp/repo checkout {git_ctx['git_commit']}"
            )
        else:
            git_hint = (
                "Option 2 (public repo): git clone <repo-url> /tmp/repo && "
                "git -C /tmp/repo checkout <pinned-commit-sha>"
            )
        raise GuardBlocked(
            f"Compressed bundle is {len(payload)} bytes "
            f"(max {MAX_BUNDLE_COMPRESSED_BYTES} bytes / 512 KB). "
            f"Largest files: {top_str}. "
            f"Option 1 (private versioned dataset '{ds_hint}'): re-run `bundle` "
            "with `--overflow-dataset-dir <ds_dir>` to stage the versioned private "
            "dataset + lightweight run.py (then ask approval & run `dataset-create`). "
            f"{git_hint}"
        )
    return payload, [rel for rel, _, _ in collected], largest


def validate_bundle_entry(entry: str, included_files: list[str]) -> str:
    """Validate bundle entrypoint (`script.py` or `pkg.mod:func`)."""
    entry = entry.strip()
    if not entry:
        raise GuardBlocked("--entry must be a relative .py path or 'pkg.mod:func'.")
    if ":" in entry:
        mod_name, func_name = entry.split(":", 1)
        if not mod_name or not func_name:
            raise GuardBlocked(
                f"Invalid callable entry '{entry}' (expected 'pkg.mod:func')."
            )
        rel_mod = mod_name.replace(".", "/")
        if (
            f"{rel_mod}.py" not in included_files
            and f"{rel_mod}/__init__.py" not in included_files
        ):
            raise GuardBlocked(
                f"Entry module '{mod_name}' not found among bundled files."
            )
        return "callable"
    norm = entry.replace("\\", "/").lstrip("./")
    if norm not in included_files or not norm.endswith(".py"):
        raise GuardBlocked(f"Entry script '{entry}' not found among bundled .py files.")
    return "script"


def render_bundle_runner(
    slug: str,
    entry: str,
    entry_kind: str,
    bundle_sha256: str,
    payload_b64: str,
    cpu_only: bool,
    pinned_packages: list[str] | None = None,
    resume_slug: str = "",
    dataset_bundle: tuple[str, str] | None = None,
) -> str:
    """Render a self-contained Kaggle runner script (inline or dataset-backed)."""
    norm_entry = entry.replace("\\", "/").lstrip("./")
    pkgs_json = json.dumps(pinned_packages or [])
    if dataset_bundle is not None:
        ds_slug, ds_zip_name = dataset_bundle
        payload_const = (
            f'BUNDLE_DATASET_SLUG = "{ds_slug}"\n'
            f'BUNDLE_ZIP_NAME = "{ds_zip_name}"\n'
            'BUNDLE_B64 = ""'
        )
        load_raw_block = """
def _load_bundle_bytes() -> bytes:
    base = Path(
        os.environ.get("AG_BUNDLE_DATASET_DIR", f"/kaggle/input/{BUNDLE_DATASET_SLUG}")
    )
    zpath = base / BUNDLE_ZIP_NAME
    if not zpath.is_file():
        raise FileNotFoundError(
            f"Mounted bundle archive not found: {zpath}. "
            "Verify dataset_sources includes the private versioned bundle dataset."
        )
    return zpath.read_bytes()
"""
    else:
        b64_lines = "\n".join(
            f'    "{payload_b64[i : i + 76]}"' for i in range(0, len(payload_b64), 76)
        )
        payload_const = (
            'BUNDLE_DATASET_SLUG = ""\n'
            'BUNDLE_ZIP_NAME = ""\n'
            f"BUNDLE_B64 = (\n{b64_lines}\n)"
        )
        load_raw_block = """
def _load_bundle_bytes() -> bytes:
    return base64.b64decode(BUNDLE_B64.encode("ascii"))
"""
    gpu_block = (
        """
def _check_hardware() -> dict[str, Any]:
    return {
        "kind": "CPU",
        "platform": platform.platform(),
        "python": platform.python_version(),
    }
"""
        if cpu_only
        else """
def _check_hardware() -> dict[str, Any]:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError(
            "[ABORT] No CUDA GPU detected! Rules require NVIDIA Dual T4."
        )
    count = torch.cuda.device_count()
    devices = [
        {
            "index": i,
            "name": torch.cuda.get_device_name(i),
            "capability": (
                f"sm_{torch.cuda.get_device_capability(i)[0]}"
                f"{torch.cuda.get_device_capability(i)[1]}"
            ),
            "vram_gb": round(
                torch.cuda.get_device_properties(i).total_memory / (1024**3), 2
            ),
        }
        for i in range(count)
    ]
    if not any("T4" in d["name"] for d in devices):
        raise RuntimeError(f"[ABORT] Expected NVIDIA Tesla T4, got: {devices}")
    return {
        "kind": "NvidiaTeslaT4",
        "devices": devices,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "python": platform.python_version(),
    }
"""
    )
    script = f'''"""{slug} — Self-contained bundled Antigravity Kaggle job."""

from __future__ import annotations

import base64
import datetime as dt
import hashlib
import importlib
import importlib.metadata
import io
import json
import os
import platform
import runpy
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
import zipfile
from pathlib import Path
from typing import Any

JOB_SLUG = "{slug}"
BUNDLE_SHA256 = "{bundle_sha256}"
ENTRY = "{norm_entry}"
ENTRY_KIND = "{entry_kind}"
RESUME_KERNEL_SLUG = "{resume_slug}"
PINNED_PACKAGES: list[str] = {pkgs_json}
SNAPSHOT_PACKAGES = (
    "torch",
    "torchvision",
    "torchaudio",
    "transformers",
    "accelerate",
    "datasets",
    "peft",
    "safetensors",
    "huggingface-hub",
    "tokenizers",
    "numpy",
    "scipy",
    "pandas",
    "pyyaml",
)
OUTPUT_DIR = Path(os.environ.get("AG_OUTPUT_DIR", "/kaggle/working"))
RECEIPT_PATH = OUTPUT_DIR / "{RECEIPT_FILENAME}"
{payload_const}


def _utc_now() -> str:
    return dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _install_pinned_packages(specs: list[str]) -> None:
    if not specs:
        return
    to_install: list[str] = []
    for spec in specs:
        if "==" in spec:
            name, ver = spec.split("==", 1)
            try:
                if importlib.metadata.version(name.strip()) == ver.strip():
                    continue
            except importlib.metadata.PackageNotFoundError:
                pass
        to_install.append(spec)
    if to_install:
        print(f"[ENV] Installing pinned packages: {{to_install}}", flush=True)
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "-q", *to_install]
        )


def _collect_packages_snapshot(extra_specs: list[str]) -> dict[str, str]:
    names = list(SNAPSHOT_PACKAGES)
    for spec in extra_specs:
        pkg = spec.split("==", 1)[0].split(">=", 1)[0].split("<=", 1)[0].strip()
        if pkg and pkg not in names:
            names.append(pkg)
    versions: dict[str, str] = {{}}
    for name in names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            continue
    return versions


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def _snapshot_files(root: Path) -> dict[str, tuple[int, int]]:
    snap: dict[str, tuple[int, int]] = {{}}
    for p in root.rglob("*"):
        if p.is_file() and p.name != RECEIPT_PATH.name:
            st = p.stat()
            snap[p.relative_to(root).as_posix()] = (st.st_size, st.st_mtime_ns)
    return snap


def _collect_outputs(
    root: Path, before: dict[str, tuple[int, int]]
) -> list[dict[str, Any]]:
    after = _snapshot_files(root)
    records: list[dict[str, Any]] = []
    for rel, meta in sorted(after.items()):
        if before.get(rel) == meta:
            continue
        fp = root / rel
        records.append(
            {{
                "path": rel,
                "size_bytes": meta[0],
                "sha256": _sha256_file(fp),
            }}
        )
    return records
{load_raw_block}

def _extract_bundle() -> Path:
    raw = _load_bundle_bytes()
    actual = hashlib.sha256(raw).hexdigest()
    if actual != BUNDLE_SHA256:
        raise RuntimeError(
            f"Bundle SHA-256 mismatch: expected {{BUNDLE_SHA256}}, got {{actual}}"
        )
    dest = Path(tempfile.gettempdir()) / f"ag_bundle_{{BUNDLE_SHA256[:12]}}"
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(raw), "r") as zf:
        for info in zf.infolist():
            norm = info.filename.replace("\\\\", "/")
            parts = [p for p in norm.split("/") if p]
            if norm.startswith("/") or ".." in parts:
                raise RuntimeError(f"Unsafe path in bundle: {{info.filename!r}}")
        zf.extractall(dest)
    return dest
{gpu_block}

def main() -> int:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    started_at = _utc_now()
    t0 = time.monotonic()
    before = _snapshot_files(OUTPUT_DIR.resolve())
    receipt: dict[str, Any] = {{
        "schema_version": 1,
        "job_slug": JOB_SLUG,
        "bundle_sha256": BUNDLE_SHA256,
        "entry": ENTRY,
        "resume_kernel_slug": RESUME_KERNEL_SLUG or None,
        "pinned_packages": PINNED_PACKAGES,
        "status": "error",
        "started_at_utc": started_at,
        "hardware": {{"python": platform.python_version()}},
        "packages": {{}},
        "outputs": [],
    }}
    try:
        receipt["hardware"] = _check_hardware()
        _install_pinned_packages(PINNED_PACKAGES)
        receipt["packages"] = _collect_packages_snapshot(PINNED_PACKAGES)
        extract_dir = _extract_bundle()
        if RESUME_KERNEL_SLUG:
            os.environ["AG_RESUME_KERNEL_SLUG"] = RESUME_KERNEL_SLUG
        sys.path.insert(0, str(extract_dir))
        if ENTRY_KIND == "callable":
            mod_name, func_name = ENTRY.split(":", 1)
            mod = importlib.import_module(mod_name)
            getattr(mod, func_name)()
        else:
            runpy.run_path(str(extract_dir / ENTRY), run_name="__main__")
        receipt["outputs"] = _collect_outputs(OUTPUT_DIR.resolve(), before)
        receipt["status"] = "ok"
        return 0
    except SystemExit as exc:
        code = exc.code
        if code in (None, 0):
            receipt["outputs"] = _collect_outputs(OUTPUT_DIR.resolve(), before)
            receipt["status"] = "ok"
            return 0
        receipt["status"] = "error"
        receipt["error_type"] = "SystemExit"
        receipt["error_message"] = str(code)
        receipt["traceback"] = traceback.format_exc()
        print(receipt["traceback"], file=sys.stderr, flush=True)
        return code if isinstance(code, int) else 1
    except BaseException as exc:
        receipt["status"] = "error"
        receipt["error_type"] = type(exc).__name__
        receipt["error_message"] = str(exc)
        receipt["traceback"] = traceback.format_exc()
        print(receipt["traceback"], file=sys.stderr, flush=True)
        return 1
    finally:
        receipt["finished_at_utc"] = _utc_now()
        receipt["duration_sec"] = round(time.monotonic() - t0, 3)
        RECEIPT_PATH.write_text(json.dumps(receipt, indent=2) + "\\n", encoding="utf-8")
        print(
            f"[RECEIPT] status={{receipt['status']}} -> {{RECEIPT_PATH}}",
            flush=True,
        )


if __name__ == "__main__":
    sys.exit(main())
'''
    if len(script.encode("utf-8")) > MAX_BUNDLE_SCRIPT_BYTES:
        raise GuardBlocked(
            f"Generated bundle runner exceeds {MAX_BUNDLE_SCRIPT_BYTES} bytes."
        )
    return script
