from __future__ import annotations

import json
from typing import Any

import pytest


@pytest.mark.parametrize(
    ("log_text", "expected_code"),
    [
        (
            "Loading model...\n"
            "torch.cuda.OutOfMemoryError: CUDA out of memory. "
            "Tried to allocate 2.00 GiB\n",
            "CUDA_OOM",
        ),
        (
            "Initializing trainer...\n"
            "ValueError: BFloat16 is only supported on GPUs with compute "
            "capability of at least 8.0. Your Tesla T4 GPU has compute "
            "capability 7.5.\n",
            "SM75_DTYPE_UNSUPPORTED",
        ),
        (
            "RuntimeError: FlashAttention only supports Ampere GPUs or newer.\n",
            "SM75_DTYPE_UNSUPPORTED",
        ),
        (
            "Saving checkpoint to /kaggle/working/ckpt...\n"
            "OSError: [Errno 28] No space left on device\n",
            "DISK_LIMIT_20GB",
        ),
        (
            "ERROR: Cannot install transformers==4.49.0 and tokenizers==0.12.0 "
            "because these package versions have conflicting dependencies.\n"
            "ResolutionImpossible\n",
            "DEP_CONFLICT",
        ),
        (
            "Traceback:\nModuleNotFoundError: No module named 'my_local_helper'\n",
            "DEP_CONFLICT",
        ),
        (
            "RuntimeError: [ABORT] No CUDA GPU detected! Rules require Dual T4.\n",
            "HARDWARE_GUARD_ABORT",
        ),
        (
            "File 'run.py', line 12\nSyntaxError: invalid syntax\n",
            "SYNTAX_OR_NAME_ERROR",
        ),
        (
            "huggingface_hub.errors.GatedRepoError: 401 Client Error.\n",
            "AUTH_OR_NETWORK_ERROR",
        ),
        (
            "Processing shard 4...\nMemoryError: unable to allocate array\n",
            "CPU_RAM_OOM",
        ),
    ],
)
def test_diagnose_classifies_known_errors(
    fake_env: dict[str, Any],
    capsys: pytest.CaptureFixture[str],
    log_text: str,
    expected_code: str,
) -> None:
    fake_env["set_state"](
        status_stdout=(
            'testuser/antigravity-demo-job has status "KernelWorkerStatus.ERROR"'
        ),
        logs_stdout=log_text,
    )
    rc = fake_env["run_cli"](["diagnose", "antigravity-demo-job", "--json"])
    assert rc == 3
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is False
    assert payload["state"] == "ERROR"
    assert payload["primary_code"] == expected_code
    assert payload["findings"]
    assert payload["findings"][0]["code"] == expected_code
    assert payload["findings"][0]["evidence"]
    assert payload["findings"][0]["suggestions"]


def test_diagnose_cancelled_without_crash_classifies_timeout(
    fake_env: dict[str, Any],
    capsys: pytest.CaptureFixture[str],
) -> None:
    fake_env["set_state"](
        status_stdout=(
            "testuser/antigravity-demo-job has status "
            '"KernelWorkerStatus.CANCEL_ACKNOWLEDGED"'
        ),
        logs_stdout="Epoch 1/10...\nEpoch 2/10...\n",
    )
    rc = fake_env["run_cli"](["diagnose", "antigravity-demo-job", "--json"])
    assert rc == 3
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is False
    assert payload["primary_code"] == "TIMEOUT_OR_CANCELLED"


def test_diagnose_complete_with_pip_warning_stays_healthy(
    fake_env: dict[str, Any],
    capsys: pytest.CaptureFixture[str],
) -> None:
    fake_env["set_state"](
        status_stdout=(
            'testuser/antigravity-demo-job has status "KernelWorkerStatus.COMPLETE"'
        ),
        logs_stdout=(
            "ERROR: pip's dependency resolver does not currently take into "
            "account all the packages that are installed.\n"
            "[RECEIPT] status=ok\n"
        ),
    )
    rc = fake_env["run_cli"](["diagnose", "antigravity-demo-job", "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert payload["primary_code"] == "OK"
    assert payload["findings"] == []
    assert any(w["code"] == "DEP_CONFLICT" for w in payload["warnings"])


def test_diagnose_running_in_progress_vs_early_oom(
    fake_env: dict[str, Any],
    capsys: pytest.CaptureFixture[str],
) -> None:
    fake_env["set_state"](
        status_stdout=(
            'testuser/antigravity-demo-job has status "KernelWorkerStatus.RUNNING"'
        ),
        logs_stdout="[INFO] Installing packages...\n[INFO] Step 1/100\n",
    )
    rc_ok = fake_env["run_cli"](["diagnose", "antigravity-demo-job", "--json"])
    assert rc_ok == 0
    payload_ok = json.loads(capsys.readouterr().out)
    assert payload_ok["ok"] is True
    assert payload_ok["primary_code"] == "IN_PROGRESS"

    fake_env["set_state"](
        logs_stdout=(
            "[INFO] Step 1/100\ntorch.cuda.OutOfMemoryError: CUDA out of memory\n"
        ),
    )
    rc_oom = fake_env["run_cli"](["diagnose", "antigravity-demo-job", "--json"])
    assert rc_oom == 3
    payload_oom = json.loads(capsys.readouterr().out)
    assert payload_oom["ok"] is False
    assert payload_oom["primary_code"] == "CUDA_OOM"


def test_diagnose_unknown_error_includes_tail_excerpt(
    fake_env: dict[str, Any],
    capsys: pytest.CaptureFixture[str],
) -> None:
    lines = [f"log line {i}" for i in range(1, 51)]
    fake_env["set_state"](
        status_stdout=(
            'testuser/antigravity-demo-job has status "KernelWorkerStatus.ERROR"'
        ),
        logs_stdout="\n".join(lines) + "\n",
    )
    rc = fake_env["run_cli"](
        ["diagnose", "antigravity-demo-job", "--tail", "10", "--json"]
    )
    assert rc == 3
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is False
    assert payload["primary_code"] == "UNKNOWN_ERROR"
    assert len(payload["tail_excerpt"]) == 10
    assert payload["tail_excerpt"][-1] == "log line 50"


def test_diagnose_blocks_non_antigravity_slug(fake_env: dict[str, Any]) -> None:
    assert fake_env["run_cli"](["diagnose", "personal-notebook", "--json"]) == 2
    assert fake_env["read_calls"]() == []


def test_diagnose_human_readable_output(
    fake_env: dict[str, Any],
    capsys: pytest.CaptureFixture[str],
) -> None:
    fake_env["set_state"](
        status_stdout=(
            'testuser/antigravity-demo-job has status "KernelWorkerStatus.ERROR"'
        ),
        logs_stdout="OSError: [Errno 28] No space left on device\n",
    )
    rc = fake_env["run_cli"](["diagnose", "antigravity-demo-job"])
    assert rc == 3
    out = capsys.readouterr().out
    assert "code=DISK_LIMIT_20GB" in out
    assert "Suggested fixes:" in out


def test_monitoring_schedule_backoff_checkpoints(
    fake_env: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    doctor = fake_env["doctor"]
    kernel = fake_env["kernel"]

    short_sched = kernel.build_monitoring_schedule(timeout_sec=180)
    assert short_sched["early_check_sec"] == 90
    assert short_sched["checkpoints_sec"] == [90, 180]

    med_sched = kernel.build_monitoring_schedule(timeout_sec=600)
    assert med_sched["early_check_sec"] == 180
    assert med_sched["checkpoints_sec"] == [180, 600]

    long_sched = kernel.build_monitoring_schedule(timeout_sec=7200)
    assert long_sched["early_check_sec"] == 240
    assert long_sched["checkpoints_sec"] == [240, 1800, 7200]
    assert long_sched["followup_backoff_sec"] == 300

    # Also verify preflight --json includes monitoring_schedule
    venv_py = fake_env["root"] / "fake-venv" / "Scripts" / "python.exe"
    venv_py.parent.mkdir(parents=True, exist_ok=True)
    venv_py.write_text("", encoding="utf-8")
    monkeypatch.setattr(doctor, "detect_local_gpus", lambda: [])
    monkeypatch.setattr(doctor, "detect_ram_gb", lambda: 16.0)
    monkeypatch.setenv("KAGGLE_HOST_PROFILE", str(fake_env["root"] / "hp_sched.json"))

    job_dir = fake_env["root"] / "job_sched"
    assert (
        fake_env["run_cli"](
            ["init", "--project", "demo", "--job", "sched", "--dir", str(job_dir)]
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
            "7200",
            "--json",
        ]
    )
    assert rc == 0
    report = json.loads(capsys.readouterr().out)
    sched = report["monitoring_schedule"]
    assert sched["strategy"] == "early-gate-backoff"
    assert sched["early_check_sec"] == 240
    assert sched["checkpoints_sec"] == [240, 1800, 7200]
