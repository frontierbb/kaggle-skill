"""`watch` command: zero-LLM-token background watcher with event-driven agent callbacks.

Polls `status` from the local machine every 2-3 minutes (default 150s) until a
terminal state (`COMPLETE`, `ERROR`, `CANCELLED`) is reached — working even when
the Kaggle kernel disables internet or is hard-killed by OOM/timeout.

With `--detach`, agents spawn the watcher in a detached background process and
exit their turn immediately (0 LLM tokens while waiting). On completion/failure,
the watcher auto-downloads/verifies outputs or runs structured `diagnose`, writes
an atomic `--event-file`, and wakes the agent via `--agent-callback`,
`--on-finish-cmd`, or `--webhook`.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import platform
import re
import shlex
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
DEFAULT_CALLBACK_TIMEOUT_SEC = 300
TERMINAL_STATES = frozenset({"COMPLETE", "ERROR", "CANCELLED"})

AGENT_CALLBACK_PRESETS: dict[str, tuple[str, ...]] = {
    "claude": ("claude", "-p"),
    "codex": ("codex", "exec"),
    "gemini": ("gemini", "-p"),
}

CALLBACK_SAFETY_PROMPT = (
    "Kaggle kernel {slug} finished with state={state} (ok={ok}, "
    "primary_code={primary_code}). Read event JSON at {event_file} "
    "(output_dir={output_dir}). Summarize verified results or prepare a fix "
    "from the structured diagnosis. SAFETY: Do NOT push a new Kaggle run "
    "automatically unless pre-approved by the user (e.g. 2-phase smoke->full "
    "via `kaggle-guard preflight --from-smoke` exiting 0)."
)


def _default_watch_dir() -> Path:
    override = os.environ.get("KAGGLE_WATCH_DIR", "").strip()
    if override:
        return Path(override).expanduser()
    return Path.home() / ".kaggle" / "antigravity_watch"


_PLACEHOLDER_RE = re.compile(r"\{([a-z_]+)\}")


def _validate_webhook_url(url: str) -> str:
    parsed = urllib.parse.urlparse(url.strip())
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise GuardBlocked(
            f"Invalid --webhook URL {url!r}: must be an http:// or https:// URL "
            "with a valid hostname."
        )
    return url.strip()


def _split_command_template(cmd: str) -> list[str]:
    """Split a command template into argv tokens safely on Windows and POSIX."""
    try:
        tokens = shlex.split(cmd, posix=(os.name != "nt"))
    except ValueError as exc:
        raise GuardBlocked(f"Invalid --on-finish-cmd syntax: {exc}") from exc
    if os.name == "nt":
        # `posix=False` preserves Windows backslashes but leaves outer quotes intact.
        cleaned: list[str] = []
        for tok in tokens:
            if len(tok) >= 2 and tok[0] == tok[-1] and tok[0] in {'"', "'"}:
                cleaned.append(tok[1:-1])
            else:
                cleaned.append(tok)
        return cleaned
    return tokens


def _validate_watch_options(
    *,
    interval_sec: int,
    max_wait_sec: int,
    max_errors: int,
    webhook_url: str | None,
    on_finish_cmd: str | None,
    agent_callback: str | None,
    callback_timeout_sec: int,
) -> tuple[str | None, str | None, str | None]:
    if interval_sec < MIN_WATCH_INTERVAL_SEC:
        raise GuardBlocked(
            f"--interval must be >= {MIN_WATCH_INTERVAL_SEC}s to avoid rate-limiting "
            f"(got {interval_sec}s)."
        )
    if max_wait_sec < 1:
        raise GuardBlocked(f"--max-wait must be positive (got {max_wait_sec}s).")
    if max_errors < 1:
        raise GuardBlocked(f"--max-errors must be >= 1 (got {max_errors}).")
    if callback_timeout_sec < 1:
        raise GuardBlocked(
            f"--callback-timeout must be positive (got {callback_timeout_sec}s)."
        )

    validated_webhook = _validate_webhook_url(webhook_url) if webhook_url else None
    clean_cmd = on_finish_cmd.strip() if on_finish_cmd else None
    clean_preset = agent_callback.strip().lower() if agent_callback else None

    if clean_cmd and clean_preset:
        raise GuardBlocked("Pass either --on-finish-cmd or --agent-callback, not both.")
    if clean_preset and clean_preset not in AGENT_CALLBACK_PRESETS:
        choices = ", ".join(sorted(AGENT_CALLBACK_PRESETS))
        raise GuardBlocked(
            f"Unknown --agent-callback {agent_callback!r} (allowed: {choices})."
        )
    if clean_cmd is not None:
        tokens = _split_command_template(clean_cmd)
        if not tokens:
            raise GuardBlocked("--on-finish-cmd must not be empty.")

    return validated_webhook, clean_cmd, clean_preset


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


def _event_placeholders(
    event: dict[str, Any], event_file: Path | None
) -> dict[str, str]:
    diag = event.get("diagnosis")
    diag_map = cast(dict[str, Any], diag) if isinstance(diag, dict) else {}
    return {
        "id": str(event.get("id") or ""),
        "slug": str(event.get("slug") or ""),
        "state": str(event.get("state") or ""),
        "ok": "true" if event.get("ok") else "false",
        "event_file": str(event_file.resolve()) if event_file else "",
        "output_dir": str(event.get("output_dir") or ""),
        "primary_code": str(diag_map.get("primary_code") or ""),
    }


def _expand_placeholders(text: str, ctx: dict[str, str]) -> str:
    """Expand `{key}` placeholders in a single pass to prevent double-substitution."""
    return _PLACEHOLDER_RE.sub(
        lambda m: ctx.get(m.group(1), m.group(0)),
        text,
    )


def build_callback_argv(
    event: dict[str, Any],
    *,
    event_file: Path | None,
    on_finish_cmd: str | None = None,
    agent_callback: str | None = None,
) -> list[str] | None:
    """Build a shell-free argv list for the finish callback with safe expansion."""
    ctx = _event_placeholders(event, event_file)
    if agent_callback:
        prefix = AGENT_CALLBACK_PRESETS[agent_callback]
        prompt = _expand_placeholders(CALLBACK_SAFETY_PROMPT, ctx)
        return [*prefix, prompt]
    if on_finish_cmd:
        raw_tokens = _split_command_template(on_finish_cmd)
        return [_expand_placeholders(token, ctx) for token in raw_tokens]
    return None


def run_finish_callback(
    argv: list[str],
    event: dict[str, Any],
    *,
    event_file: Path | None,
    cwd: Path | None = None,
    timeout_sec: int = DEFAULT_CALLBACK_TIMEOUT_SEC,
) -> dict[str, Any]:
    """Invoke a headless agent or user callback command without shell injection."""
    ctx = _event_placeholders(event, event_file)
    env = os.environ.copy()
    env.update(
        {
            "KAGGLE_WATCH_ID": ctx["id"],
            "KAGGLE_WATCH_SLUG": ctx["slug"],
            "KAGGLE_WATCH_STATE": ctx["state"],
            "KAGGLE_WATCH_OK": ctx["ok"],
            "KAGGLE_WATCH_EVENT_FILE": ctx["event_file"],
            "KAGGLE_WATCH_OUTPUT_DIR": ctx["output_dir"],
            "KAGGLE_WATCH_PRIMARY_CODE": ctx["primary_code"],
        }
    )
    resolved_argv = list(argv)
    if resolved_argv:
        # Resolve .cmd/.bat shims (e.g. npm-installed claude/codex/gemini) on Windows.
        found = shutil.which(resolved_argv[0])
        if found:
            resolved_argv[0] = found
    try:
        res = subprocess.run(
            resolved_argv,
            cwd=str(cwd) if cwd else None,
            env=env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_sec,
            check=False,
        )
        return {
            "ok": res.returncode == 0,
            "returncode": res.returncode,
            "command": resolved_argv,
            "stdout_tail": (res.stdout or "")[-400:].strip(),
            "stderr_tail": (res.stderr or "")[-400:].strip(),
            "error": None,
        }
    except subprocess.TimeoutExpired:
        return {
            "ok": False,
            "returncode": None,
            "command": resolved_argv,
            "stdout_tail": "",
            "stderr_tail": "",
            "error": f"Callback timed out after {timeout_sec}s.",
        }
    except OSError as exc:
        return {
            "ok": False,
            "returncode": None,
            "command": resolved_argv,
            "stdout_tail": "",
            "stderr_tail": "",
            "error": str(exc),
        }


def _dispatch_notifications_and_callback(
    event: dict[str, Any],
    *,
    event_file: Path | None,
    desktop: bool,
    webhook_url: str | None,
    on_finish_cmd: str | None,
    agent_callback: str | None,
    callback_cwd: Path | None,
    callback_timeout_sec: int,
) -> None:
    if event_file is not None:
        _write_event_file(event_file, event)

    diag = event.get("diagnosis")
    diag_map = cast(dict[str, Any], diag) if isinstance(diag, dict) else {}
    summary_code = (
        f" ({diag_map['primary_code']})" if diag_map.get("primary_code") else ""
    )
    notify_title = f"Kaggle {event['state']}: {event['slug']}"
    notify_msg = f"State={event['state']}{summary_code} after {event['elapsed_sec']}s."

    if desktop:
        event["desktop_notified"] = send_desktop_notification(notify_title, notify_msg)
    if webhook_url:
        event["webhook_notified"] = send_webhook_notification(webhook_url, event)

    cb_argv = build_callback_argv(
        event,
        event_file=event_file,
        on_finish_cmd=on_finish_cmd,
        agent_callback=agent_callback,
    )
    if cb_argv is not None:
        event["callback_result"] = run_finish_callback(
            cb_argv,
            event,
            event_file=event_file,
            cwd=callback_cwd,
            timeout_sec=callback_timeout_sec,
        )
        # Update the event file so post-mortem inspection sees callback_result.
        if event_file is not None:
            _write_event_file(event_file, event)


def spawn_detached_watcher(
    cfg: dict[str, Any],
    *,
    slug_arg: str,
    interval_sec: int = DEFAULT_WATCH_INTERVAL_SEC,
    max_wait_sec: int = DEFAULT_WATCH_MAX_WAIT_SEC,
    max_errors: int = DEFAULT_WATCH_MAX_ERRORS,
    desktop: bool = False,
    webhook_url: str | None = None,
    event_file: Path | None = None,
    log_file: Path | None = None,
    auto_diagnose: bool = True,
    auto_output_dir: Path | None = None,
    on_finish_cmd: str | None = None,
    agent_callback: str | None = None,
    callback_cwd: Path | None = None,
    callback_timeout_sec: int = DEFAULT_CALLBACK_TIMEOUT_SEC,
) -> tuple[int, dict[str, Any]]:
    """Spawn a detached background watcher process and return immediately."""
    validated_webhook, clean_cmd, clean_preset = _validate_watch_options(
        interval_sec=interval_sec,
        max_wait_sec=max_wait_sec,
        max_errors=max_errors,
        webhook_url=webhook_url,
        on_finish_cmd=on_finish_cmd,
        agent_callback=agent_callback,
        callback_timeout_sec=callback_timeout_sec,
    )
    username = require_username(cfg)
    ref, slug = normalize_read_slug(slug_arg, username)

    watch_dir = _default_watch_dir()
    resolved_event = (
        event_file.resolve()
        if event_file is not None
        else (watch_dir / f"{slug}.event.json").resolve()
    )
    resolved_log = (
        log_file.resolve()
        if log_file is not None
        else (watch_dir / f"{slug}.log").resolve()
    )
    effective_cwd = (callback_cwd or Path.cwd()).resolve()

    resolved_event.parent.mkdir(parents=True, exist_ok=True)
    resolved_log.parent.mkdir(parents=True, exist_ok=True)

    # Never pass --detach to the child process to prevent recursive spawning.
    cmd: list[str] = [
        sys.executable,
        "-m",
        "kaggle_guard.cli",
        "watch",
        slug,
        "--interval",
        str(interval_sec),
        "--max-wait",
        str(max_wait_sec),
        "--max-errors",
        str(max_errors),
        "--event-file",
        str(resolved_event),
        "--callback-cwd",
        str(effective_cwd),
        "--callback-timeout",
        str(callback_timeout_sec),
        "--json",
    ]
    if desktop:
        cmd.append("--desktop")
    if validated_webhook:
        cmd.extend(["--webhook", validated_webhook])
    if not auto_diagnose:
        cmd.append("--no-diagnose")
    if auto_output_dir is not None:
        cmd.extend(["--auto-output", str(auto_output_dir.resolve())])
    if clean_cmd:
        cmd.extend(["--on-finish-cmd", clean_cmd])
    if clean_preset:
        cmd.extend(["--agent-callback", clean_preset])

    popen_kwargs: dict[str, Any] = {
        "stdin": subprocess.DEVNULL,
        "cwd": str(effective_cwd),
        "close_fds": True,
    }
    if os.name == "nt":
        popen_kwargs["creationflags"] = (
            subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
        )
    else:
        popen_kwargs["start_new_session"] = True

    with resolved_log.open("a", encoding="utf-8") as log_fh:
        started_iso = dt.datetime.now(dt.UTC).isoformat()
        log_fh.write(f"\n=== detached watcher started {started_iso} ===\n")
        log_fh.flush()
        proc = subprocess.Popen(
            cmd,
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            **popen_kwargs,
        )

    payload: dict[str, Any] = {
        "detached": True,
        "pid": proc.pid,
        "id": ref,
        "slug": slug,
        "interval_sec": interval_sec,
        "max_wait_sec": max_wait_sec,
        "event_file": str(resolved_event),
        "log_file": str(resolved_log),
        "auto_output_dir": str(auto_output_dir.resolve()) if auto_output_dir else None,
        "callback": clean_preset or clean_cmd,
        "callback_cwd": str(effective_cwd),
        "webhook": validated_webhook,
        "desktop": desktop,
    }
    return EXIT_OK, payload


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
    on_finish_cmd: str | None = None,
    agent_callback: str | None = None,
    callback_cwd: Path | None = None,
    callback_timeout_sec: int = DEFAULT_CALLBACK_TIMEOUT_SEC,
    json_output: bool = False,
    sleep_fn: Callable[[float], None] = time.sleep,
    clock_fn: Callable[[], float] = time.monotonic,
) -> tuple[int, dict[str, Any]]:
    """Poll kernel status until terminal state, then notify and optionally act."""
    validated_webhook, clean_cmd, clean_preset = _validate_watch_options(
        interval_sec=interval_sec,
        max_wait_sec=max_wait_sec,
        max_errors=max_errors,
        webhook_url=webhook_url,
        on_finish_cmd=on_finish_cmd,
        agent_callback=agent_callback,
        callback_timeout_sec=callback_timeout_sec,
    )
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
                err_event: dict[str, Any] = {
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
                _dispatch_notifications_and_callback(
                    err_event,
                    event_file=event_file,
                    desktop=desktop,
                    webhook_url=validated_webhook,
                    on_finish_cmd=clean_cmd,
                    agent_callback=clean_preset,
                    callback_cwd=callback_cwd,
                    callback_timeout_sec=callback_timeout_sec,
                )
                return EXIT_ERR, err_event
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
            _dispatch_notifications_and_callback(
                timeout_event,
                event_file=event_file,
                desktop=desktop,
                webhook_url=validated_webhook,
                on_finish_cmd=clean_cmd,
                agent_callback=clean_preset,
                callback_cwd=callback_cwd,
                callback_timeout_sec=callback_timeout_sec,
            )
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

    event: dict[str, Any] = {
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

    _dispatch_notifications_and_callback(
        event,
        event_file=event_file,
        desktop=desktop,
        webhook_url=validated_webhook,
        on_finish_cmd=clean_cmd,
        agent_callback=clean_preset,
        callback_cwd=callback_cwd,
        callback_timeout_sec=callback_timeout_sec,
    )

    return exit_code, event


def cmd_watch(args: argparse.Namespace, cfg: dict[str, Any]) -> int:
    """CLI handler for `kaggle-guard watch <slug>`."""
    detach = bool(getattr(args, "detach", False))
    log_file = Path(args.log_file) if getattr(args, "log_file", None) else None
    event_file = Path(args.event_file) if args.event_file else None
    auto_output_dir = Path(args.auto_output) if args.auto_output else None
    on_finish_cmd = getattr(args, "on_finish_cmd", None)
    agent_callback = getattr(args, "agent_callback", None)
    callback_cwd = (
        Path(args.callback_cwd) if getattr(args, "callback_cwd", None) else None
    )
    callback_timeout = int(
        getattr(args, "callback_timeout", DEFAULT_CALLBACK_TIMEOUT_SEC)
    )

    if detach:
        rc, payload = spawn_detached_watcher(
            cfg,
            slug_arg=args.slug,
            interval_sec=args.interval,
            max_wait_sec=args.max_wait,
            max_errors=args.max_errors,
            desktop=args.desktop,
            webhook_url=args.webhook,
            event_file=event_file,
            log_file=log_file,
            auto_diagnose=not args.no_diagnose,
            auto_output_dir=auto_output_dir,
            on_finish_cmd=on_finish_cmd,
            agent_callback=agent_callback,
            callback_cwd=callback_cwd,
            callback_timeout_sec=callback_timeout,
        )
        if args.json:
            print(json.dumps(payload, indent=2))
        else:
            print(
                f"[WATCH DETACHED] {payload['slug']} | pid={payload['pid']} "
                f"| interval={payload['interval_sec']}s"
            )
            print(f"                 event_file: {payload['event_file']}")
            print(f"                 log_file:   {payload['log_file']}")
            if payload.get("callback"):
                print(f"                 callback:   {payload['callback']}")
        return rc

    try:
        rc, event = watch_kernel(
            cfg,
            slug_arg=args.slug,
            interval_sec=args.interval,
            max_wait_sec=args.max_wait,
            max_errors=args.max_errors,
            desktop=args.desktop,
            webhook_url=args.webhook,
            event_file=event_file,
            auto_diagnose=not args.no_diagnose,
            auto_output_dir=auto_output_dir,
            on_finish_cmd=on_finish_cmd,
            agent_callback=agent_callback,
            callback_cwd=callback_cwd,
            callback_timeout_sec=callback_timeout,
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
