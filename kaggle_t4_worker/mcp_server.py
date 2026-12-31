"""Thin Model Context Protocol (MCP) stdio server wrapping `kaggle_t4_worker.guard`.

Uses only Python's standard library (JSON-RPC 2.0 over stdio) so it requires zero
additional runtime dependencies and works across Antigravity, Gemini CLI, Claude Code,
and Cursor via `uvx --from ... kaggle-guard-mcp` or `kaggle-guard-mcp`.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
from typing import Any

from kaggle_t4_worker import __version__, guard

MCP_PROTOCOL_VERSION = "2024-11-05"
SERVER_INFO = {
    "name": "kaggle-t4-worker",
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
                "project": {
                    "type": "string",
                    "description": "Explicit lowercase project name (never workspace).",
                },
                "dir": {
                    "type": "string",
                    "description": "Path to job directory with kernel-metadata.json.",
                },
                "timeout": {
                    "type": "integer",
                    "minimum": 60,
                    "maximum": 43200,
                    "default": 1200,
                },
                "from_smoke": {
                    "type": "string",
                    "description": (
                        "Optional path to smoke _run_result.json for 2-phase "
                        "telemetry promotion gates."
                    ),
                },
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
                "user_approved": {
                    "type": "boolean",
                    "default": False,
                    "description": (
                        "Must be true after presenting preflight block and "
                        "receiving explicit user approval (ignored when dry_run=true)."
                    ),
                },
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
                "slug": {
                    "type": "string",
                    "description": "antigravity-* kernel slug or <user>/<slug>.",
                },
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
]


def _invoke_guard_handler(
    handler: Any, ns: argparse.Namespace
) -> tuple[int, dict[str, Any]]:
    """Run a `kaggle_t4_worker.guard` command handler with captured stdio."""
    buf_out = io.StringIO()
    buf_err = io.StringIO()
    cfg = guard.load_config()
    with (
        contextlib.redirect_stdout(buf_out),
        contextlib.redirect_stderr(buf_err),
    ):
        try:
            rc = int(handler(ns, cfg))
        except guard.GuardBlocked as exc:
            rc = guard.EXIT_BLOCKED
            buf_err.write(f"[BLOCKED] {exc}\n")
        except Exception as exc:
            rc = guard.EXIT_ERR
            buf_err.write(f"[ERROR] {exc}\n")

    stdout_text = buf_out.getvalue().strip()
    stderr_text = buf_err.getvalue().strip()
    parsed: Any = None
    if stdout_text:
        try:
            parsed = json.loads(stdout_text)
        except json.JSONDecodeError:
            parsed = None

    result: dict[str, Any] = {
        "exit_code": rc,
        "ok": rc == guard.EXIT_OK,
    }
    if parsed is not None:
        result["data"] = parsed
    elif stdout_text:
        result["stdout"] = stdout_text
    if stderr_text:
        result["stderr"] = stderr_text
    return rc, result


def call_mcp_tool(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """Validate MCP tool arguments and dispatch to the shared guard core."""
    if not isinstance(arguments, dict):
        return {
            "isError": True,
            "content": [
                {
                    "type": "text",
                    "text": json.dumps(
                        {"ok": False, "error": "Tool arguments must be a JSON object."}
                    ),
                }
            ],
        }

    if name == "kaggle_doctor":
        ns = argparse.Namespace(
            json=True,
            no_save=bool(arguments.get("no_save", False)),
        )
        rc, payload = _invoke_guard_handler(guard.cmd_doctor, ns)
    elif name == "kaggle_quota":
        ns = argparse.Namespace(json=True)
        rc, payload = _invoke_guard_handler(guard.cmd_quota, ns)
    elif name == "kaggle_preflight":
        if not arguments.get("project") or not arguments.get("dir"):
            return _error_tool_result("kaggle_preflight requires 'project' and 'dir'.")
        ns = argparse.Namespace(
            dir=str(arguments["dir"]),
            project=str(arguments["project"]),
            timeout=int(arguments.get("timeout", 1200)),
            cpu_only=bool(arguments.get("cpu_only", False)),
            no_run=bool(arguments.get("no_run", False)),
            allow_below_reserve=bool(arguments.get("allow_below_reserve", False)),
            refresh_host=bool(arguments.get("refresh_host", False)),
            max_profile_age_hours=guard.DEFAULT_PROFILE_MAX_AGE_HOURS,
            from_smoke=arguments.get("from_smoke"),
            max_vram_pct=float(
                arguments.get("max_vram_pct", guard.DEFAULT_SMOKE_MAX_VRAM_PCT)
            ),
            timeout_buffer=float(
                arguments.get("timeout_buffer", guard.DEFAULT_FULL_TIMEOUT_BUFFER)
            ),
            min_full_timeout=int(
                arguments.get("min_full_timeout", guard.DEFAULT_MIN_FULL_TIMEOUT_SEC)
            ),
            source=list(arguments.get("sources") or []),
            json=True,
        )
        rc, payload = _invoke_guard_handler(guard.cmd_preflight, ns)
    elif name == "kaggle_push":
        if not arguments.get("project") or not arguments.get("dir"):
            return _error_tool_result("kaggle_push requires 'project' and 'dir'.")
        dry_run = bool(arguments.get("dry_run", False))
        user_approved = bool(arguments.get("user_approved", False))
        if not dry_run and not user_approved:
            return _error_tool_result(
                "Refusing to push without explicit user_approved=true. "
                "Run kaggle_preflight first, present the approval block to the user, "
                "and set user_approved=true only after confirmation."
            )
        ns = argparse.Namespace(
            dir=str(arguments["dir"]),
            project=str(arguments["project"]),
            timeout=int(arguments.get("timeout", 1200)),
            purpose=str(arguments.get("purpose", "")),
            source=list(arguments.get("sources") or []),
            cpu_only=bool(arguments.get("cpu_only", False)),
            no_run=bool(arguments.get("no_run", False)),
            allow_below_reserve=bool(arguments.get("allow_below_reserve", False)),
            dry_run=dry_run,
        )
        rc, payload = _invoke_guard_handler(guard.cmd_push, ns)
    elif name == "kaggle_status":
        if not arguments.get("slug"):
            return _error_tool_result("kaggle_status requires 'slug'.")
        ns = argparse.Namespace(
            slug=str(arguments["slug"]),
            with_quota=bool(arguments.get("with_quota", False)),
            json=True,
        )
        rc, payload = _invoke_guard_handler(guard.cmd_status, ns)
    elif name == "kaggle_diagnose":
        if not arguments.get("slug"):
            return _error_tool_result("kaggle_diagnose requires 'slug'.")
        ns = argparse.Namespace(
            slug=str(arguments["slug"]),
            tail=int(arguments.get("tail", guard.DEFAULT_DIAGNOSE_TAIL_LINES)),
            json=True,
        )
        rc, payload = _invoke_guard_handler(guard.cmd_diagnose, ns)
    elif name == "kaggle_output":
        if not arguments.get("slug") or not arguments.get("out_dir"):
            return _error_tool_result("kaggle_output requires 'slug' and 'out_dir'.")
        ns = argparse.Namespace(
            slug=str(arguments["slug"]),
            out=str(arguments["out_dir"]),
            allow_failed=bool(arguments.get("allow_failed", False)),
        )
        rc, payload = _invoke_guard_handler(guard.cmd_output, ns)
    else:
        return _error_tool_result(f"Unknown MCP tool: {name!r}")

    return {
        "isError": rc != guard.EXIT_OK,
        "content": [{"type": "text", "text": json.dumps(payload, indent=2)}],
    }


def _error_tool_result(message: str) -> dict[str, Any]:
    return {
        "isError": True,
        "content": [
            {
                "type": "text",
                "text": json.dumps(
                    {
                        "exit_code": guard.EXIT_BLOCKED,
                        "ok": False,
                        "error": message,
                    },
                    indent=2,
                ),
            }
        ],
    }


def handle_jsonrpc_message(msg: dict[str, Any]) -> dict[str, Any] | None:
    """Process a single JSON-RPC 2.0 request/notification and return a response."""
    method = msg.get("method")
    req_id = msg.get("id")
    params = msg.get("params") or {}

    # Notifications have no `id` and must not receive a response.
    if req_id is None:
        return None

    if method == "initialize":
        requested_ver = (
            params.get("protocolVersion") if isinstance(params, dict) else None
        )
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
        if not isinstance(params, dict) or not isinstance(params.get("name"), str):
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {
                    "code": -32602,
                    "message": "tools/call requires string 'name' parameter.",
                },
            }
        tool_result = call_mcp_tool(params["name"], params.get("arguments") or {})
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
        resp = handle_jsonrpc_message(msg)
        if resp is not None:
            writer.write(json.dumps(resp) + "\n")
            writer.flush()
    return 0


def main() -> int:
    """Entrypoint for `kaggle-guard-mcp` console script."""
    return serve_stdio()


if __name__ == "__main__":
    sys.exit(main())
