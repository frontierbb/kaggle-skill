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
    doctor = fake_env["doctor"]
    monkeypatch.setattr(doctor, "detect_local_gpus", lambda: [])
    monkeypatch.setattr(doctor, "detect_ram_gb", lambda: 16.0)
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
    doctor = fake_env["doctor"]
    monkeypatch.setattr(doctor, "detect_local_gpus", lambda: [])
    monkeypatch.setattr(doctor, "detect_ram_gb", lambda: 16.0)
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
    doctor = fake_env["doctor"]
    monkeypatch.setattr(doctor, "detect_local_gpus", lambda: [])
    monkeypatch.setattr(doctor, "detect_ram_gb", lambda: 16.0)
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


def test_preflight_from_smoke_passes_gates_and_auto_computes_timeout(
    fake_env: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _make_ready_venv(fake_env)
    doctor = fake_env["doctor"]
    monkeypatch.setattr(doctor, "detect_local_gpus", lambda: [])
    monkeypatch.setattr(doctor, "detect_ram_gb", lambda: 16.0)
    monkeypatch.setenv("KAGGLE_HOST_PROFILE", str(fake_env["root"] / "hp_smk.json"))

    job_dir = fake_env["root"] / "job_promo"
    assert (
        fake_env["run_cli"](
            ["init", "--project", "demo", "--job", "promo", "--dir", str(job_dir)]
        )
        == 0
    )
    smoke_receipt = fake_env["root"] / "smoke_result.json"
    smoke_receipt.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "status": "ok",
                "telemetry": {
                    "setup_sec": 30.0,
                    "workload_sec": 10.0,
                    "samples_processed": 10,
                    "full_samples": 1000,
                    "samples_per_sec": 1.0,
                    "estimated_full_sec": 1030.0,
                    "peak_vram_gb": 8.5,
                    "total_vram_gb": 14.56,
                    "peak_vram_pct": 58.38,
                },
            }
        ),
        encoding="utf-8",
    )
    capsys.readouterr()

    # 1030 * 1.35 = 1390.5 -> ceil 1391 -> rounded to 60s = 1440s
    rc = fake_env["run_cli"](
        [
            "preflight",
            "--project",
            "demo",
            "--dir",
            str(job_dir),
            "--from-smoke",
            str(smoke_receipt),
            "--json",
        ]
    )
    assert rc == 0
    report = json.loads(capsys.readouterr().out)
    assert report["ok"] is True
    assert report["promotion"]["gates_passed"] is True
    assert report["promotion"]["ready_to_promote"] is True
    assert report["promotion"]["recommended_timeout_sec"] == 1440
    assert report["target"]["timeout_sec"] == 1440
    assert "--timeout 1440" in report["dry_run_command"]


@pytest.mark.parametrize(
    ("receipt_patch", "quota_rem", "expected_substr"),
    [
        ({"status": "error"}, "10h", "did not succeed"),
        (
            {"telemetry": {"peak_vram_pct": 87.5, "estimated_full_sec": 600.0}},
            "10h",
            "85.00%",
        ),
        (
            {"telemetry": {"peak_vram_pct": 40.0, "estimated_full_sec": 40000.0}},
            "20h",
            "12.0h",
        ),
        (
            {"telemetry": {"peak_vram_pct": 40.0, "estimated_full_sec": 3600.0}},
            "2.5h",
            "below reserve",
        ),
    ],
)
def test_preflight_from_smoke_blocks_on_breached_gates(
    fake_env: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    receipt_patch: dict[str, Any],
    quota_rem: str,
    expected_substr: str,
) -> None:
    _make_ready_venv(fake_env)
    doctor = fake_env["doctor"]
    monkeypatch.setattr(doctor, "detect_local_gpus", lambda: [])
    monkeypatch.setattr(doctor, "detect_ram_gb", lambda: 16.0)
    monkeypatch.setenv("KAGGLE_HOST_PROFILE", str(fake_env["root"] / "hp_blk.json"))

    job_dir = fake_env["root"] / "job_promo_blk"
    assert (
        fake_env["run_cli"](
            ["init", "--project", "demo", "--job", "promoblk", "--dir", str(job_dir)]
        )
        == 0
    )
    fake_env["set_state"](
        quota_stdout=(
            "RESOURCE USED REMAINING TOTAL REFRESH\n"
            f"GPU 20h {quota_rem} 30h 2026-12-31\n"
        )
    )
    base: dict[str, Any] = {
        "schema_version": 1,
        "status": "ok",
        "telemetry": {
            "peak_vram_pct": 40.0,
            "estimated_full_sec": 600.0,
        },
    }
    base.update(receipt_patch)
    smoke_receipt = fake_env["root"] / "smoke_blk.json"
    smoke_receipt.write_text(json.dumps(base), encoding="utf-8")
    capsys.readouterr()

    rc = fake_env["run_cli"](
        [
            "preflight",
            "--project",
            "demo",
            "--dir",
            str(job_dir),
            "--from-smoke",
            str(smoke_receipt),
            "--json",
        ]
    )
    assert rc == 2
    report = json.loads(capsys.readouterr().out)
    assert report["ok"] is False
    assert report["promotion"]["ready_to_promote"] is False
    assert any(expected_substr in r for r in report["blocked_reasons"])


def test_cpu_template_writes_telemetry_receipt_locally(
    fake_env: dict[str, Any],
) -> None:
    import os
    import subprocess
    import sys

    job_dir = fake_env["root"] / "job_tpl_cpu"
    assert (
        fake_env["run_cli"](
            [
                "init",
                "--project",
                "demo",
                "--job",
                "tplcpu",
                "--dir",
                str(job_dir),
                "--cpu-only",
            ]
        )
        == 0
    )
    out_dir = fake_env["root"] / "tpl_out"
    env = os.environ.copy()
    env["AG_OUTPUT_DIR"] = str(out_dir)
    proc = subprocess.run(
        [sys.executable, str(job_dir / "run.py")],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    receipt = json.loads((out_dir / "_run_result.json").read_text(encoding="utf-8"))
    assert receipt["status"] == "ok"
    tel = receipt["telemetry"]
    assert tel["samples_processed"] == 8
    assert tel["full_samples"] == 1000
    assert tel["samples_per_sec"] > 0
    assert tel["estimated_full_sec"] > 0


def test_preflight_from_smoke_emits_session_plan_when_over_12h(
    fake_env: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    venv_py = fake_env["root"] / "fake-venv" / "Scripts" / "python.exe"
    venv_py.parent.mkdir(parents=True, exist_ok=True)
    venv_py.write_text("", encoding="utf-8")
    doctor = fake_env["doctor"]
    monkeypatch.setattr(doctor, "detect_local_gpus", lambda: [])
    monkeypatch.setattr(doctor, "detect_ram_gb", lambda: 16.0)
    monkeypatch.setenv("KAGGLE_HOST_PROFILE", str(fake_env["root"] / "hp_splan.json"))
    fake_env["set_state"](
        quota_stdout=(
            "GPU weekly quota: 5h used, 25h remaining (30h total), resets 2026-12-31"
        )
    )

    job_dir = fake_env["root"] / "job_splan"
    assert (
        fake_env["run_cli"](
            ["init", "--project", "demo", "--job", "splan1", "--dir", str(job_dir)]
        )
        == 0
    )
    # 25 hours estimated -> ceil(25.0 / 10.5) == 3 sessions
    smoke_receipt = fake_env["root"] / "smoke_over12.json"
    smoke_receipt.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "status": "ok",
                "telemetry": {
                    "peak_vram_pct": 52.0,
                    "estimated_full_sec": 90000.0,
                },
            }
        ),
        encoding="utf-8",
    )
    capsys.readouterr()

    rc = fake_env["run_cli"](
        [
            "preflight",
            "--project",
            "demo",
            "--dir",
            str(job_dir),
            "--from-smoke",
            str(smoke_receipt),
            "--json",
        ]
    )
    assert rc == 2
    report = json.loads(capsys.readouterr().out)
    assert report["ok"] is False
    plan = report["promotion"]["session_plan"]
    assert plan is not None
    assert plan["estimated_total_hours"] == 25.0
    assert plan["effective_hours_per_session"] == 10.5
    assert plan["estimated_sessions"] == 3
    assert 300 <= plan["recommended_timeout_per_session_sec"] <= 40800
    assert "--resume-from" in plan["resume_strategy"]
