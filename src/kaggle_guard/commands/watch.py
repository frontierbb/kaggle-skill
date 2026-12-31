"""`watch` command: lightweight local background watcher (0 LLM tokens).

Polls `status` from the local machine every 2-3 minutes (default 150s) until a
terminal state (`COMPLETE`, `ERROR`, `CANCELLED`) is reached — working even when
the Kaggle kernel disables internet or is hard-killed by OOM/timeout.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

from kaggle_guard.backends import get_backend, parse_kernel_status
from kaggle_guard.commands.diagnose import classify_kaggle_logs, compact_progress_logs
from kaggle_guard.commands.kernel import verify_run_receipt
from kaggle_guard.config import (
    DEFAULT_DIAGNOSE_TAIL_LINES,
    EXIT_ERR,
    EXIT_KERNEL_FAILED,
    EXIT_OK,
    GuardBlocked,
    require_username,
)
from kaggle_guard.guards.policy import normalize_read_slug

MIN_WATCH_INTERVAL_SEC = 30
DEFAULT_WATCH_INTERVAL_SEC = 150
DEFAULT_WATCH_MAX_WAIT_SEC = 45000
DEFAULT_WATCH_MAX_ERRORS = 5
TERMINAL_STATES = frozenset({"COMPLETE", "ERROR", "CANCELLED"})


def _validate_webhook_url(url: str) -> str:
    parsed = urllib.parse.urlparse(url.strip())
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise GuardBlocked(
            f"Invalid --webhook URL {url!r}: must be an http:// or https:// URL."
        )
    return url.strip()


def send_webhook_notification(url: str, event: dict[str, Any]) -> bool:
    """POST a JSON completion/failure event to `url` (never contains secrets)."""
    body = json.dumps(event).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={
            "Content-Type": "application/json",
            "User-Agent": "kaggle-guard-watcher/1.2",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            status_code = int(getattr(resp, "status", 200))
            return 200 <= status_code < 300
    except (urllib.error.URLError, OSError, ValueError) as exc:
        print(f"[WARN] Webhook delivery failed: {exc}", file=sys.stderr, flush=True)
        return False


def send_desktop_notification(title: str, message: str) -> bool:
    """Send a best-effort native OS desktop notification without external deps."""
    system = platform.system()
    safe_title = title.replace('"', "'").replace("\n", " ")[:100]
    safe_msg = message.replace('"', "'").replace("\n", " ")[:220]
    try:
        if system == "Darwin" and shutil.which("osascript"):
            script = f'display notification "{safe_msg}" with title "{safe_title}"'
            res = subprocess.run(
                ["osascript", "-e", script], capture_output=True, check=False
            )
            return res.returncode == 0
        if system == "Linux" and shutil.which("notify-send"):
            res = subprocess.run(
                ["notify-send", safe_title, safe_msg],
                capture_output=True,
                check=False,
            )
            return res.returncode == 0
        if system == "Windows" and shutil.which("powershell"):
            ps_script = (
                "Add-Type -AssemblyName System.Windows.Forms; "
                "$n = New-Object System.Windows.Forms.NotifyIcon; "
                "$n.Icon = [System.Drawing.SystemIcons]::Information; "
                "$n.Visible = $true; "
                f"$n.ShowBalloonTip(5000, '{safe_title}', '{safe_msg}', "
                "[System.Windows.Forms.ToolTipIcon]::Info); "
                "Start-Sleep -Milliseconds 300; $n.Dispose()"
            )
            res = subprocess.run(
                ["powershell", "-NoProfile", "-Command", ps_script],
                capture_output=True,
                check=False,
            )
            return res.returncode == 0
    except OSError:
        return False
    return False


def _write_event_file(path: Path, event: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(event, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def watch_kernel(
    cfg: dict[str, Any],
    *,
    slug_arg: str,
    interval_sec: int = DEFAULT_WATCH_INTERVAL_SEC,
    max_wait_sec: int = DEFAULT_WATCH_MAX_WAIT_SEC,
    max_errors: int = DEFAULT_WATCH_MAX_ERRORS,
    desktop: bool = False,
    webhook_url: str | None = None,
    event_file: Path | None = None,
    auto_diagnose: bool = True,
    auto_output_dir: Path | None = None,
    json_output: bool = False,
    sleep_fn: Callable[[float], None] = time.sleep,
    clock_fn: Callable[[], float] = time.monotonic,
) -> tuple[int, dict[str, Any]]:
    """Poll kernel status until terminal state, then notify and optionally act."""
    if interval_sec < MIN_WATCH_INTERVAL_SEC:
        raise GuardBlocked(
            f"--interval must be >= {MIN_WATCH_INTERVAL_SEC}s to avoid rate-limiting "
            f"(got {interval_sec}s)."
        )
    if max_wait_sec < 1:
        raise GuardBlocked(f"--max-wait must be positive (got {max_wait_sec}s).")
    if max_errors < 1:
        raise GuardBlocked(f"--max-errors must be >= 1 (got {max_errors}).")

    validated_webhook = _validate_webhook_url(webhook_url) if webhook_url else None
    username = require_username(cfg)
    ref, slug = normalize_read_slug(slug_arg, username)
    backend = get_backend(cfg)

    started_at = clock_fn()
    polls = 0
    consecutive_errors = 0
    last_state = "UNKNOWN"
    last_raw = ""

    while True:
        polls += 1
        res = backend.kernel_status(ref)
        elapsed = round(clock_fn() - started_at, 2)
        if res.returncode != 0:
            consecutive_errors += 1
            last_raw = (res.stderr or res.stdout).strip()
            if not json_output:
                print(
                    f"[WATCH] poll={polls} elapsed={elapsed}s transient error "
                    f"({consecutive_errors}/{max_errors}): {last_raw}",
                    file=sys.stderr,
                    flush=True,
                )
            if consecutive_errors >= max_errors:
                event: dict[str, Any] = {
                    "id": ref,
                    "slug": slug,
                    "state": "WATCH_ERROR",
                    "ok": False,
                    "polls": polls,
                    "elapsed_sec": elapsed,
                    "finished_at_utc": dt.datetime.now(dt.UTC).strftime(
                        "%Y-%m-%dT%H:%M:%SZ"
                    ),
                    "error": (
                        f"Exceeded {max_errors} consecutive status errors: {last_raw}"
                    ),
                }
                if event_file is not None:
                    _write_event_file(event_file, event)
                return EXIT_ERR, event
        else:
            consecutive_errors = 0
            parsed = parse_kernel_status(res.stdout or res.stderr)
            last_state = parsed["state"]
            last_raw = parsed["raw"]
            if not json_output:
                print(
                    f"[WATCH] {slug} | state={last_state} | poll={polls} | "
                    f"elapsed={elapsed}s",
                    flush=True,
                )
            if last_state in TERMINAL_STATES:
                break

        if (clock_fn() - started_at) >= max_wait_sec:
            timeout_event: dict[str, Any] = {
                "id": ref,
                "slug": slug,
                "state": "WATCH_TIMEOUT",
                "last_seen_state": last_state,
                "ok": False,
                "polls": polls,
                "elapsed_sec": round(clock_fn() - started_at, 2),
                "finished_at_utc": dt.datetime.now(dt.UTC).strftime(
                    "%Y-%m-%dT%H:%M:%SZ"
                ),
                "error": f"Watcher reached --max-wait ({max_wait_sec}s).",
            }
            if event_file is not None:
                _write_event_file(event_file, timeout_event)
            return EXIT_ERR, timeout_event

        remaining_wait = max_wait_sec - (clock_fn() - started_at)
        sleep_fn(min(float(interval_sec), max(0.0, remaining_wait)))

    # Terminal state reached: COMPLETE, ERROR, or CANCELLED
    elapsed_final = round(clock_fn() - started_at, 2)
    diagnosis: dict[str, Any] | None = None
    output_verified: bool | None = None
    exit_code = EXIT_OK if last_state == "COMPLETE" else EXIT_KERNEL_FAILED

    if last_state in {"ERROR", "CANCELLED"} and auto_diagnose:
        logs_res = backend.kernel_logs(ref)
        if logs_res.returncode == 0:
            compacted, collapsed = compact_progress_logs(logs_res.stdout)
            diagnosis = classify_kaggle_logs(
                compacted,
                status_state=last_state,
                tail_lines=DEFAULT_DIAGNOSE_TAIL_LINES,
            )
            diagnosis["collapsed_progress_lines"] = collapsed

    if last_state == "COMPLETE" and auto_output_dir is not None:
        out_dir = auto_output_dir.resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        dl_res = backend.kernel_output(ref, out_dir)
        if dl_res.returncode != 0:
            output_verified = False
            exit_code = dl_res.returncode
        else:
            rc_ver = verify_run_receipt(out_dir, allow_failed=False)
            output_verified = rc_ver == EXIT_OK
            if not output_verified:
                exit_code = rc_ver

    event = {
        "id": ref,
        "slug": slug,
        "state": last_state,
        "raw": last_raw,
        "ok": exit_code == EXIT_OK,
        "polls": polls,
        "elapsed_sec": elapsed_final,
        "finished_at_utc": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "diagnosis": diagnosis,
        "output_dir": str(auto_output_dir.resolve()) if auto_output_dir else None,
        "output_verified": output_verified,
        "next_command": (
            f"kaggle-guard diagnose {slug} --json"
            if last_state in {"ERROR", "CANCELLED"}
            else f"kaggle-guard output {slug} --out <dir>"
        ),
    }

    if event_file is not None:
        _write_event_file(event_file, event)

    summary_code = (
        f" ({diagnosis['primary_code']})"
        if isinstance(diagnosis, dict) and diagnosis.get("primary_code")
        else ""
    )
    notify_title = f"Kaggle {last_state}: {slug}"
    notify_msg = f"State={last_state}{summary_code} after {elapsed_final}s."
    if desktop:
        event["desktop_notified"] = send_desktop_notification(notify_title, notify_msg)
    if validated_webhook:
        event["webhook_notified"] = send_webhook_notification(validated_webhook, event)

    return exit_code, event


def cmd_watch(args: argparse.Namespace, cfg: dict[str, Any]) -> int:
    """CLI handler for `kaggle-guard watch <slug>`."""
    try:
        rc, event = watch_kernel(
            cfg,
            slug_arg=args.slug,
            interval_sec=args.interval,
            max_wait_sec=args.max_wait,
            max_errors=args.max_errors,
            desktop=args.desktop,
            webhook_url=args.webhook,
            event_file=Path(args.event_file) if args.event_file else None,
            auto_diagnose=not args.no_diagnose,
            auto_output_dir=Path(args.auto_output) if args.auto_output else None,
            json_output=args.json,
        )
    except KeyboardInterrupt:
        print("\n[WATCH] Interrupted by user.", file=sys.stderr)
        return EXIT_ERR

    if args.json:
        print(json.dumps(event, indent=2))
    else:
        diag = event.get("diagnosis")
        diag_map = cast(dict[str, Any], diag) if isinstance(diag, dict) else {}
        code_str = (
            f" | code={diag_map['primary_code']}"
            if diag_map.get("primary_code")
            else ""
        )
        print(
            f"[WATCH DONE] {event['slug']} | state={event['state']}{code_str} "
            f"| polls={event['polls']} | elapsed={event['elapsed_sec']}s"
        )
        if event.get("next_command"):
            print(f"             Next: {event['next_command']}")
    return rc
