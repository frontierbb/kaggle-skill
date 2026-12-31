"""Thin Model Context Protocol (MCP) stdio server wrapping `kaggle_guard` commands.

Uses only Python's standard library (JSON-RPC 2.0 over stdio) so it requires zero
extra runtime dependencies and runs cleanly via `uvx --from ... kaggle-guard-mcp`.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
from typing import Any, cast

from kaggle_guard import __version__
from kaggle_guard.commands.diagnose import cmd_diagnose
from kaggle_guard.commands.doctor import cmd_doctor
from kaggle_guard.commands.kernel import (
    cmd_output,
    cmd_push,
    cmd_status,
)
from kaggle_guard.commands.preflight import cmd_preflight
from kaggle_guard.commands.quota import cmd_quota
from kaggle_guard.commands.watch import (
    AGENT_CALLBACK_PRESETS,
    DEFAULT_CALLBACK_TIMEOUT_SEC,
    DEFAULT_WATCH_INTERVAL_SEC,
    DEFAULT_WATCH_MAX_ERRORS,
    DEFAULT_WATCH_MAX_WAIT_SEC,
    cmd_watch,
)
from kaggle_guard.config import (
    DEFAULT_DIAGNOSE_TAIL_LINES,
    DEFAULT_FULL_TIMEOUT_BUFFER,
    DEFAULT_MIN_FULL_TIMEOUT_SEC,
    DEFAULT_PROFILE_MAX_AGE_HOURS,
    DEFAULT_SMOKE_MAX_VRAM_PCT,
    EXIT_BLOCKED,
    EXIT_ERR,
    EXIT_OK,
    GuardBlocked,
    load_config,
)

MCP_PROTOCOL_VERSION = "2024-11-05"
SERVER_INFO = {
    "name": "kaggle-guard",
    "version": __version__,
}

TOOLS_SPEC: list[dict[str, Any]] = [
    {
        "name": "kaggle_doctor",
        "description": (
            "Inspect local OS/CPU/RAM/GPU/Python and compute Kaggle Dual T4 "
            "compatibility profile plus setup readiness."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "no_save": {
                    "type": "boolean",
                    "default": False,
                    "description": "Skip writing antigravity_host_profile.json.",
                },
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "kaggle_quota",
        "description": (
            "Fetch Kaggle weekly GPU/TPU quota and compare against the 2.0h "
            "minimum reserve floor."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
    },
    {
        "name": "kaggle_preflight",
        "description": (
            "Run host profile check, offline validation (metadata, secrets, "
            "symlinks, sibling imports, Dual T4 utilization), optional 2-phase "
            "smoke telemetry gate (--from-smoke), timeout-aware quota check, and "
            "dry-run push plan in one call."
        ),
        "inputSchema": {
            "type": "object",
            "required": ["project", "dir"],
            "properties": {
                "project": {"type": "string"},
                "dir": {"type": "string"},
                "timeout": {
                    "type": "integer",
                    "minimum": 60,
                    "maximum": 43200,
                    "default": 1200,
                },
                "from_smoke": {"type": "string"},
                "max_vram_pct": {"type": "number", "default": 85.0},
                "timeout_buffer": {"type": "number", "default": 1.35},
                "min_full_timeout": {"type": "integer", "default": 300},
                "cpu_only": {"type": "boolean", "default": False},
                "no_run": {"type": "boolean", "default": False},
                "allow_below_reserve": {"type": "boolean", "default": False},
                "refresh_host": {"type": "boolean", "default": False},
                "sources": {
                    "type": "array",
                    "items": {"type": "string"},
                    "default": [],
                },
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "kaggle_push",
        "description": (
            "Validate, enforce 2.0h timeout-aware quota reserve, and push a "
            "private Kaggle Dual T4 kernel. Requires user_approved=true unless "
            "dry_run=true."
        ),
        "inputSchema": {
            "type": "object",
            "required": ["project", "dir"],
            "properties": {
                "project": {"type": "string"},
                "dir": {"type": "string"},
                "timeout": {
                    "type": "integer",
                    "minimum": 60,
                    "maximum": 43200,
                    "default": 1200,
                },
                "purpose": {"type": "string", "default": ""},
                "sources": {
                    "type": "array",
                    "items": {"type": "string"},
                    "default": [],
                },
                "cpu_only": {"type": "boolean", "default": False},
                "no_run": {"type": "boolean", "default": False},
                "allow_below_reserve": {"type": "boolean", "default": False},
                "dry_run": {"type": "boolean", "default": False},
                "user_approved": {"type": "boolean", "default": False},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "kaggle_status",
        "description": (
            "Check execution status of an antigravity-* Kaggle kernel "
            "(returns error on ERROR/CANCELLED)."
        ),
        "inputSchema": {
            "type": "object",
            "required": ["slug"],
            "properties": {
                "slug": {"type": "string"},
                "with_quota": {"type": "boolean", "default": False},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "kaggle_diagnose",
        "description": (
            "Classify Kaggle kernel logs into structured error codes "
            "(CUDA_OOM, SM75_DTYPE_UNSUPPORTED, DISK_LIMIT_20GB, DEP_CONFLICT, ...) "
            "with actionable fix suggestions."
        ),
        "inputSchema": {
            "type": "object",
            "required": ["slug"],
            "properties": {
                "slug": {"type": "string"},
                "tail": {"type": "integer", "minimum": 0, "default": 25},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "kaggle_output",
        "description": (
            "Verify COMPLETE status, download outputs of an antigravity-* kernel, "
            "and verify _run_result.json SHA-256 integrity."
        ),
        "inputSchema": {
            "type": "object",
            "required": ["slug", "out_dir"],
            "properties": {
                "slug": {"type": "string"},
                "out_dir": {"type": "string"},
                "allow_failed": {"type": "boolean", "default": False},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "kaggle_watch_start",
        "description": (
            "Spawn a non-blocking detached local background watcher (0 LLM tokens "
            "while waiting) that polls Kaggle status, auto-downloads/verifies "
            "outputs or diagnoses errors, writes event_file, and triggers an "
            "optional headless agent callback or webhook."
        ),
        "inputSchema": {
            "type": "object",
            "required": ["slug"],
            "properties": {
                "slug": {"type": "string"},
                "interval": {
                    "type": "integer",
                    "minimum": 30,
                    "default": DEFAULT_WATCH_INTERVAL_SEC,
                },
                "max_wait": {
                    "type": "integer",
                    "minimum": 1,
                    "default": DEFAULT_WATCH_MAX_WAIT_SEC,
                },
                "max_errors": {
                    "type": "integer",
                    "minimum": 1,
                    "default": DEFAULT_WATCH_MAX_ERRORS,
                },
                "desktop": {"type": "boolean", "default": False},
                "webhook": {"type": "string"},
                "event_file": {"type": "string"},
                "log_file": {"type": "string"},
                "auto_output_dir": {"type": "string"},
                "no_diagnose": {"type": "boolean", "default": False},
                "on_finish_cmd": {"type": "string"},
                "agent_callback": {
                    "type": "string",
                    "enum": sorted(AGENT_CALLBACK_PRESETS),
                },
                "callback_cwd": {"type": "string"},
                "callback_timeout": {
                    "type": "integer",
                    "minimum": 1,
                    "default": DEFAULT_CALLBACK_TIMEOUT_SEC,
                },
            },
            "additionalProperties": False,
        },
    },
]


def _invoke_guard_handler(
    handler: Any, ns: argparse.Namespace
) -> tuple[int, dict[str, Any]]:
    buf_out = io.StringIO()
    buf_err = io.StringIO()
    cfg = load_config()
    with (
        contextlib.redirect_stdout(buf_out),
        contextlib.redirect_stderr(buf_err),
    ):
        try:
            rc = int(handler(ns, cfg))
        except GuardBlocked as exc:
            rc = EXIT_BLOCKED
            buf_err.write(f"[BLOCKED] {exc}\n")
        except Exception as exc:
            rc = EXIT_ERR
            buf_err.write(f"[ERROR] {exc}\n")

    stdout_text = buf_out.getvalue().strip()
    stderr_text = buf_err.getvalue().strip()
    parsed: Any = None
    if stdout_text:
        try:
            parsed = json.loads(stdout_text)
        except json.JSONDecodeError:
            parsed = None

    result: dict[str, Any] = {"exit_code": rc, "ok": rc == EXIT_OK}
    if parsed is not None:
        result["data"] = parsed
    elif stdout_text:
        result["stdout"] = stdout_text
    if stderr_text:
        result["stderr"] = stderr_text
    return rc, result


def _error_tool_result(message: str) -> dict[str, Any]:
    return {
        "isError": True,
        "content": [
            {
                "type": "text",
                "text": json.dumps(
                    {"exit_code": EXIT_BLOCKED, "ok": False, "error": message},
                    indent=2,
                ),
            }
        ],
    }


def call_mcp_tool(name: str, arguments: Any) -> dict[str, Any]:
    """Validate MCP tool arguments and dispatch to the shared `kaggle_guard` core."""
    if not isinstance(arguments, dict):
        return _error_tool_result("Tool arguments must be a JSON object.")
    args_map = cast(dict[str, Any], arguments)

    if name == "kaggle_doctor":
        ns = argparse.Namespace(json=True, no_save=bool(args_map.get("no_save", False)))
        rc, payload = _invoke_guard_handler(cmd_doctor, ns)
    elif name == "kaggle_quota":
        ns = argparse.Namespace(json=True)
        rc, payload = _invoke_guard_handler(cmd_quota, ns)
    elif name == "kaggle_preflight":
        if not args_map.get("project") or not args_map.get("dir"):
            return _error_tool_result("kaggle_preflight requires 'project' and 'dir'.")
        ns = argparse.Namespace(
            dir=str(args_map["dir"]),
            project=str(args_map["project"]),
            timeout=int(args_map.get("timeout", 1200)),
            cpu_only=bool(args_map.get("cpu_only", False)),
            no_run=bool(args_map.get("no_run", False)),
            allow_below_reserve=bool(args_map.get("allow_below_reserve", False)),
            refresh_host=bool(args_map.get("refresh_host", False)),
            max_profile_age_hours=DEFAULT_PROFILE_MAX_AGE_HOURS,
            from_smoke=args_map.get("from_smoke"),
            max_vram_pct=float(
                args_map.get("max_vram_pct", DEFAULT_SMOKE_MAX_VRAM_PCT)
            ),
            timeout_buffer=float(
                args_map.get("timeout_buffer", DEFAULT_FULL_TIMEOUT_BUFFER)
            ),
            min_full_timeout=int(
                args_map.get("min_full_timeout", DEFAULT_MIN_FULL_TIMEOUT_SEC)
            ),
            source=list(args_map.get("sources") or []),
            json=True,
        )
        rc, payload = _invoke_guard_handler(cmd_preflight, ns)
    elif name == "kaggle_push":
        if not args_map.get("project") or not args_map.get("dir"):
            return _error_tool_result("kaggle_push requires 'project' and 'dir'.")
        dry_run = bool(args_map.get("dry_run", False))
        user_approved = bool(args_map.get("user_approved", False))
        if not dry_run and not user_approved:
            return _error_tool_result(
                "Refusing to push without explicit user_approved=true. "
                "Run kaggle_preflight first, present the approval block to the user, "
                "and set user_approved=true only after confirmation."
            )
        ns = argparse.Namespace(
            dir=str(args_map["dir"]),
            project=str(args_map["project"]),
            timeout=int(args_map.get("timeout", 1200)),
            purpose=str(args_map.get("purpose", "")),
            source=list(args_map.get("sources") or []),
            cpu_only=bool(args_map.get("cpu_only", False)),
            no_run=bool(args_map.get("no_run", False)),
            allow_below_reserve=bool(args_map.get("allow_below_reserve", False)),
            dry_run=dry_run,
        )
        rc, payload = _invoke_guard_handler(cmd_push, ns)
    elif name == "kaggle_status":
        if not args_map.get("slug"):
            return _error_tool_result("kaggle_status requires 'slug'.")
        ns = argparse.Namespace(
            slug=str(args_map["slug"]),
            with_quota=bool(args_map.get("with_quota", False)),
            json=True,
        )
        rc, payload = _invoke_guard_handler(cmd_status, ns)
    elif name == "kaggle_diagnose":
        if not args_map.get("slug"):
            return _error_tool_result("kaggle_diagnose requires 'slug'.")
        ns = argparse.Namespace(
            slug=str(args_map["slug"]),
            tail=int(args_map.get("tail", DEFAULT_DIAGNOSE_TAIL_LINES)),
            json=True,
        )
        rc, payload = _invoke_guard_handler(cmd_diagnose, ns)
    elif name == "kaggle_output":
        if not args_map.get("slug") or not args_map.get("out_dir"):
            return _error_tool_result("kaggle_output requires 'slug' and 'out_dir'.")
        ns = argparse.Namespace(
            slug=str(args_map["slug"]),
            out=str(args_map["out_dir"]),
            allow_failed=bool(args_map.get("allow_failed", False)),
        )
        rc, payload = _invoke_guard_handler(cmd_output, ns)
    elif name == "kaggle_watch_start":
        if not args_map.get("slug"):
            return _error_tool_result("kaggle_watch_start requires 'slug'.")
        # Always detach inside MCP so the stdio server never blocks on a kernel run.
        ns = argparse.Namespace(
            slug=str(args_map["slug"]),
            interval=int(args_map.get("interval", DEFAULT_WATCH_INTERVAL_SEC)),
            max_wait=int(args_map.get("max_wait", DEFAULT_WATCH_MAX_WAIT_SEC)),
            max_errors=int(args_map.get("max_errors", DEFAULT_WATCH_MAX_ERRORS)),
            desktop=bool(args_map.get("desktop", False)),
            webhook=args_map.get("webhook"),
            event_file=args_map.get("event_file"),
            log_file=args_map.get("log_file"),
            no_diagnose=bool(args_map.get("no_diagnose", False)),
            auto_output=args_map.get("auto_output_dir"),
            detach=True,
            on_finish_cmd=args_map.get("on_finish_cmd"),
            agent_callback=args_map.get("agent_callback"),
            callback_cwd=args_map.get("callback_cwd"),
            callback_timeout=int(
                args_map.get("callback_timeout", DEFAULT_CALLBACK_TIMEOUT_SEC)
            ),
            json=True,
        )
        rc, payload = _invoke_guard_handler(cmd_watch, ns)
    else:
        return _error_tool_result(f"Unknown MCP tool: {name!r}")

    return {
        "isError": rc != EXIT_OK,
        "content": [{"type": "text", "text": json.dumps(payload, indent=2)}],
    }


def handle_jsonrpc_message(msg: dict[str, Any]) -> dict[str, Any] | None:
    """Process a single JSON-RPC 2.0 request/notification and return a response."""
    method = msg.get("method")
    req_id = msg.get("id")
    params_raw: Any = msg.get("params")
    params_map: dict[str, Any] = (
        cast(dict[str, Any], params_raw) if isinstance(params_raw, dict) else {}
    )

    if req_id is None:
        return None

    if method == "initialize":
        requested_ver: Any = params_map.get("protocolVersion")
        proto = (
            requested_ver
            if isinstance(requested_ver, str) and requested_ver
            else MCP_PROTOCOL_VERSION
        )
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": proto,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": SERVER_INFO,
            },
        }
    if method == "ping":
        return {"jsonrpc": "2.0", "id": req_id, "result": {}}
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS_SPEC}}
    if method == "tools/call":
        tool_name = params_map.get("name")
        if not isinstance(tool_name, str):
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {
                    "code": -32602,
                    "message": "tools/call requires string 'name' parameter.",
                },
            }
        tool_result = call_mcp_tool(tool_name, params_map.get("arguments") or {})
        return {"jsonrpc": "2.0", "id": req_id, "result": tool_result}

    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def serve_stdio(
    in_stream: io.TextIOBase | Any = None,
    out_stream: io.TextIOBase | Any = None,
) -> int:
    """Run the newline-delimited JSON-RPC 2.0 MCP server loop over stdio."""
    reader = in_stream if in_stream is not None else sys.stdin
    writer = out_stream if out_stream is not None else sys.stdout

    for raw_line in reader:
        line = raw_line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError as exc:
            err_resp = {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32700, "message": f"Parse error: {exc}"},
            }
            writer.write(json.dumps(err_resp) + "\n")
            writer.flush()
            continue

        if not isinstance(msg, dict):
            continue
        resp = handle_jsonrpc_message(cast(dict[str, Any], msg))
        if resp is not None:
            writer.write(json.dumps(resp) + "\n")
            writer.flush()
    return 0


def main() -> int:
    """Entrypoint for `kaggle-guard-mcp` console script."""
    return serve_stdio()


if __name__ == "__main__":
    sys.exit(main())
