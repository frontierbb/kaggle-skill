from __future__ import annotations

import hashlib
import io
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from kaggle_guard import mcp_server


def _decode_tool_result(resp: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
    result = resp["result"]
    is_err = bool(result["isError"])
    text = result["content"][0]["text"]
    return is_err, json.loads(text)


def test_mcp_lifecycle_and_tools_list() -> None:
    init_resp = mcp_server.handle_jsonrpc_message(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {"protocolVersion": "2024-11-05"},
        }
    )
    assert init_resp is not None
    assert init_resp["result"]["serverInfo"]["name"] == "kaggle-guard"
    assert init_resp["result"]["protocolVersion"] == "2024-11-05"

    # Notification must produce no response
    assert (
        mcp_server.handle_jsonrpc_message(
            {"jsonrpc": "2.0", "method": "notifications/initialized"}
        )
        is None
    )

    ping_resp = mcp_server.handle_jsonrpc_message(
        {"jsonrpc": "2.0", "id": 2, "method": "ping"}
    )
    assert ping_resp == {"jsonrpc": "2.0", "id": 2, "result": {}}

    list_resp = mcp_server.handle_jsonrpc_message(
        {"jsonrpc": "2.0", "id": 3, "method": "tools/list"}
    )
    assert list_resp is not None
    names = {t["name"] for t in list_resp["result"]["tools"]}
    assert {
        "kaggle_doctor",
        "kaggle_quota",
        "kaggle_preflight",
        "kaggle_push",
        "kaggle_status",
        "kaggle_diagnose",
        "kaggle_output",
        "kaggle_watch_start",
    }.issubset(names)

    unknown = mcp_server.handle_jsonrpc_message(
        {"jsonrpc": "2.0", "id": 4, "method": "nonexistent/method"}
    )
    assert unknown is not None
    assert unknown["error"]["code"] == -32601


def test_mcp_preflight_push_guard_status_diagnose_output(
    fake_env: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    venv_py = fake_env["root"] / "fake-venv" / "Scripts" / "python.exe"
    venv_py.parent.mkdir(parents=True, exist_ok=True)
    venv_py.write_text("", encoding="utf-8")
    doctor = fake_env["doctor"]
    monkeypatch.setattr(doctor, "detect_local_gpus", lambda: [])
    monkeypatch.setattr(doctor, "detect_ram_gb", lambda: 16.0)
    monkeypatch.setenv("KAGGLE_HOST_PROFILE", str(fake_env["root"] / "hp_mcp.json"))

    job_dir = fake_env["root"] / "job_mcp"
    assert (
        fake_env["run_cli"](
            ["init", "--project", "demo", "--job", "mcp1", "--dir", str(job_dir)]
        )
        == 0
    )

    # 1. preflight
    pf_resp = mcp_server.handle_jsonrpc_message(
        {
            "jsonrpc": "2.0",
            "id": 10,
            "method": "tools/call",
            "params": {
                "name": "kaggle_preflight",
                "arguments": {
                    "project": "demo",
                    "dir": str(job_dir),
                    "timeout": 600,
                },
            },
        }
    )
    assert pf_resp is not None
    is_err, pf_payload = _decode_tool_result(pf_resp)
    assert is_err is False
    assert pf_payload["ok"] is True
    assert pf_payload["data"]["target"]["id"] == "testuser/antigravity-demo-mcp1"

    # 2. push without user_approved=true -> BLOCKED
    push_blk = mcp_server.handle_jsonrpc_message(
        {
            "jsonrpc": "2.0",
            "id": 11,
            "method": "tools/call",
            "params": {
                "name": "kaggle_push",
                "arguments": {
                    "project": "demo",
                    "dir": str(job_dir),
                    "timeout": 600,
                },
            },
        }
    )
    assert push_blk is not None
    is_err_blk, blk_payload = _decode_tool_result(push_blk)
    assert is_err_blk is True
    assert "user_approved=true" in blk_payload["error"]

    # 3. push with user_approved=true -> succeeds
    push_ok = mcp_server.handle_jsonrpc_message(
        {
            "jsonrpc": "2.0",
            "id": 12,
            "method": "tools/call",
            "params": {
                "name": "kaggle_push",
                "arguments": {
                    "project": "demo",
                    "dir": str(job_dir),
                    "timeout": 600,
                    "user_approved": True,
                },
            },
        }
    )
    assert push_ok is not None
    is_err_ok, ok_payload = _decode_tool_result(push_ok)
    assert is_err_ok is False
    assert ok_payload["ok"] is True

    # 4. diagnose ERROR with CUDA_OOM -> structured error code & isError=True
    fake_env["set_state"](
        status_stdout=(
            'testuser/antigravity-demo-mcp1 has status "KernelWorkerStatus.ERROR"'
        ),
        logs_stdout="torch.cuda.OutOfMemoryError: CUDA out of memory\n",
    )
    diag_resp = mcp_server.handle_jsonrpc_message(
        {
            "jsonrpc": "2.0",
            "id": 13,
            "method": "tools/call",
            "params": {
                "name": "kaggle_diagnose",
                "arguments": {"slug": "antigravity-demo-mcp1"},
            },
        }
    )
    assert diag_resp is not None
    is_err_diag, diag_payload = _decode_tool_result(diag_resp)
    assert is_err_diag is True
    assert diag_payload["exit_code"] == 3
    assert diag_payload["data"]["primary_code"] == "CUDA_OOM"

    # 5. status + output with verified receipt
    src_out = fake_env["root"] / "mcp_remote_out"
    src_out.mkdir()
    artifact = src_out / "preds.json"
    artifact.write_text('{"ok": true}\n', encoding="utf-8")
    receipt = {
        "schema_version": 1,
        "status": "ok",
        "outputs": [
            {
                "path": "preds.json",
                "size_bytes": artifact.stat().st_size,
                "sha256": hashlib.sha256(artifact.read_bytes()).hexdigest(),
            }
        ],
    }
    (src_out / "_run_result.json").write_text(json.dumps(receipt), encoding="utf-8")
    fake_env["set_state"](
        status_stdout=(
            'testuser/antigravity-demo-mcp1 has status "KernelWorkerStatus.COMPLETE"'
        ),
        output_src_dir=str(src_out),
    )

    st_resp = mcp_server.handle_jsonrpc_message(
        {
            "jsonrpc": "2.0",
            "id": 14,
            "method": "tools/call",
            "params": {
                "name": "kaggle_status",
                "arguments": {"slug": "antigravity-demo-mcp1"},
            },
        }
    )
    assert st_resp is not None
    st_err, st_payload = _decode_tool_result(st_resp)
    assert st_err is False
    assert st_payload["data"]["state"] == "COMPLETE"

    out_dir = fake_env["root"] / "mcp_dl"
    out_resp = mcp_server.handle_jsonrpc_message(
        {
            "jsonrpc": "2.0",
            "id": 15,
            "method": "tools/call",
            "params": {
                "name": "kaggle_output",
                "arguments": {
                    "slug": "antigravity-demo-mcp1",
                    "out_dir": str(out_dir),
                },
            },
        }
    )
    assert out_resp is not None
    out_err, out_payload = _decode_tool_result(out_resp)
    assert out_err is False
    assert out_payload["ok"] is True


def test_mcp_serve_stdio_keeps_stdout_pure_jsonrpc(fake_env: dict[str, Any]) -> None:
    reqs = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {"name": "kaggle_quota", "arguments": {}},
        },
    ]
    in_buf = io.StringIO("\n".join(json.dumps(r) for r in reqs) + "\n")
    out_buf = io.StringIO()
    assert mcp_server.serve_stdio(in_buf, out_buf) == 0

    lines = [ln for ln in out_buf.getvalue().splitlines() if ln.strip()]
    assert len(lines) == 2
    r1 = json.loads(lines[0])
    r2 = json.loads(lines[1])
    assert r1["id"] == 1
    assert r2["id"] == 2
    is_err, q_payload = _decode_tool_result(r2)
    assert is_err is False
    assert q_payload["data"]["gpu_remaining_h"] == 10.0


def test_mcp_watch_start_spawns_detached_non_blocking(
    fake_env: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from kaggle_guard.commands import watch as watch_mod

    watch_dir = fake_env["root"] / "mcp_watch"
    monkeypatch.setenv("KAGGLE_WATCH_DIR", str(watch_dir))

    class _FakeProc:
        pid = 51515

    captured: dict[str, Any] = {}

    def fake_popen(cmd: list[str], **kwargs: Any) -> _FakeProc:
        captured["cmd"] = cmd
        return _FakeProc()

    monkeypatch.setattr(watch_mod.subprocess, "Popen", fake_popen)

    resp = mcp_server.handle_jsonrpc_message(
        {
            "jsonrpc": "2.0",
            "id": 99,
            "method": "tools/call",
            "params": {
                "name": "kaggle_watch_start",
                "arguments": {
                    "slug": "antigravity-demo-mcpw",
                    "interval": 120,
                    "agent_callback": "claude",
                    "auto_output_dir": str(fake_env["root"] / "mcp_w_out"),
                },
            },
        }
    )
    assert resp is not None
    is_err, payload = _decode_tool_result(resp)
    assert is_err is False
    assert payload["ok"] is True
    assert payload["data"]["detached"] is True
    assert payload["data"]["pid"] == 51515
    assert "--detach" not in captured["cmd"]
    assert "--agent-callback" in captured["cmd"]


def test_legacy_script_shim_works() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    shim = repo_root / "skills" / "kaggle-t4-worker" / "scripts" / "kaggle_guard.py"
    proc = subprocess.run(
        [sys.executable, str(shim), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "preflight" in proc.stdout
    assert "diagnose" in proc.stdout
