from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest


def _make_ready_venv(fake_env: dict[str, Any]) -> None:
    venv_py = fake_env["root"] / "fake-venv" / "Scripts" / "python.exe"
    venv_py.parent.mkdir(parents=True, exist_ok=True)
    venv_py.write_text("", encoding="utf-8")


def test_preflight_happy_path_and_profile_caching(
    fake_env: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _make_ready_venv(fake_env)
    guard = fake_env["guard"]
    monkeypatch.setattr(guard, "_detect_local_gpus", lambda: [])
    monkeypatch.setattr(guard, "_detect_ram_gb", lambda: 16.0)
    profile_path = fake_env["root"] / "host_profile.json"
    monkeypatch.setenv("KAGGLE_HOST_PROFILE", str(profile_path))

    job_dir = fake_env["root"] / "job_pf"
    assert (
        fake_env["run_cli"](
            ["init", "--project", "demo", "--job", "pf1", "--dir", str(job_dir)]
        )
        == 0
    )
    capsys.readouterr()

    # First call: profile missing -> auto-refreshes, validates, checks quota, dry-run
    rc = fake_env["run_cli"](
        [
            "preflight",
            "--project",
            "demo",
            "--dir",
            str(job_dir),
            "--timeout",
            "600",
            "--source",
            "hf:org/model@sha123",
            "--json",
        ]
    )
    assert rc == 0
    report = json.loads(capsys.readouterr().out)
    assert report["ok"] is True
    assert report["blocked_reasons"] == []
    assert report["host_profile_refreshed"] is True
    assert report["setup_ready"] is True
    assert report["target"]["id"] == "testuser/antigravity-demo-pf1"
    assert report["target"]["collection"] == "antigravity-demo"
    assert report["quota"]["gpu_remaining_h"] == 10.0
    assert report["quota"]["projected_remaining_h"] == 9.83
    assert "hf:org/model@sha123" in report["sources"]
    assert len(report["artifacts"]["code_sha256"]) == 64
    assert "--accelerator NvidiaTeslaT4" in report["dry_run_command"]
    assert profile_path.is_file()
    # Must NEVER invoke real push during preflight
    calls = fake_env["read_calls"]()
    assert all(c["args"][:2] != ["kernels", "push"] for c in calls)

    # Second call immediately after: uses cached profile (not refreshed)
    rc2 = fake_env["run_cli"](
        [
            "preflight",
            "--project",
            "demo",
            "--dir",
            str(job_dir),
            "--timeout",
            "600",
            "--json",
        ]
    )
    assert rc2 == 0
    report2 = json.loads(capsys.readouterr().out)
    assert report2["host_profile_refreshed"] is False

    # Stale profile -> auto-refreshes
    stale = json.loads(profile_path.read_text(encoding="utf-8"))
    stale["detected_at_utc"] = "2020-01-01T00:00:00Z"
    profile_path.write_text(json.dumps(stale), encoding="utf-8")
    rc3 = fake_env["run_cli"](
        [
            "preflight",
            "--project",
            "demo",
            "--dir",
            str(job_dir),
            "--timeout",
            "600",
            "--json",
        ]
    )
    assert rc3 == 0
    report3 = json.loads(capsys.readouterr().out)
    assert report3["host_profile_refreshed"] is True


def test_preflight_blocks_on_quota_and_returns_structured_json(
    fake_env: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _make_ready_venv(fake_env)
    guard = fake_env["guard"]
    monkeypatch.setattr(guard, "_detect_local_gpus", lambda: [])
    monkeypatch.setattr(guard, "_detect_ram_gb", lambda: 16.0)
    monkeypatch.setenv("KAGGLE_HOST_PROFILE", str(fake_env["root"] / "hp.json"))

    job_dir = fake_env["root"] / "job_pf_block"
    assert (
        fake_env["run_cli"](
            ["init", "--project", "demo", "--job", "pfb", "--dir", str(job_dir)]
        )
        == 0
    )
    fake_env["set_state"](
        quota_stdout=(
            "RESOURCE USED REMAINING TOTAL REFRESH\nGPU 27.5h 2.5h 30h 2026-12-31\n"
        )
    )
    capsys.readouterr()

    rc = fake_env["run_cli"](
        [
            "preflight",
            "--project",
            "demo",
            "--dir",
            str(job_dir),
            "--timeout",
            "3600",
            "--json",
        ]
    )
    assert rc == 2
    report = json.loads(capsys.readouterr().out)
    assert report["ok"] is False
    assert report["quota"]["below_reserve"] is True
    assert report["quota"]["requires_below_reserve_approval"] is True
    assert any("below reserve" in r for r in report["blocked_reasons"])


def test_preflight_cpu_only_skips_gpu_quota(
    fake_env: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _make_ready_venv(fake_env)
    guard = fake_env["guard"]
    monkeypatch.setattr(guard, "_detect_local_gpus", lambda: [])
    monkeypatch.setattr(guard, "_detect_ram_gb", lambda: 16.0)
    monkeypatch.setenv("KAGGLE_HOST_PROFILE", str(fake_env["root"] / "hp_cpu.json"))

    job_dir = Path(fake_env["root"]) / "job_pf_cpu"
    assert (
        fake_env["run_cli"](
            [
                "init",
                "--project",
                "demo",
                "--job",
                "pfcpu",
                "--dir",
                str(job_dir),
                "--cpu-only",
            ]
        )
        == 0
    )
    capsys.readouterr()

    rc = fake_env["run_cli"](
        [
            "preflight",
            "--project",
            "demo",
            "--dir",
            str(job_dir),
            "--timeout",
            "600",
            "--cpu-only",
            "--json",
        ]
    )
    assert rc == 0
    report = json.loads(capsys.readouterr().out)
    assert report["ok"] is True
    assert report["target"]["machine_shape"] == "CPU"
    assert report["quota"]["gpu_quota_required"] is False
    assert fake_env["read_calls"]() == []
