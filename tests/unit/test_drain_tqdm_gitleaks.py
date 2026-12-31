from __future__ import annotations

import importlib.util
import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

from kaggle_guard.commands.diagnose import compact_progress_logs


def _load_template_module(name: str) -> Any:
    tpl_path = (
        Path(__file__).resolve().parents[2]
        / "src"
        / "kaggle_guard"
        / "templates"
        / name
    )
    spec = importlib.util.spec_from_file_location(name.removesuffix(".py"), tpl_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("tpl_name", ["job_gpu_t4.py", "job_gpu_dual_t4_ddp.py"])
def test_safe_drain_guard_wall_clock_and_signal(tpl_name: str, tmp_path: Path) -> None:
    mod = _load_template_module(tpl_name)
    # 1. Immediate signal triggers drain cleanly
    guard_sig = mod.SafeDrainGuard(max_wall_sec=42000, drain_margin_sec=300)
    assert guard_sig.should_drain() is False
    assert guard_sig.remaining_sec() > 40000
    guard_sig._on_signal(15, None)
    assert guard_sig.should_drain() is True
    assert guard_sig.reason() == "signal:15"

    # 2. Expired deadline triggers wall_clock_drain
    guard_exp = mod.SafeDrainGuard(max_wall_sec=10, drain_margin_sec=5)
    guard_exp.deadline = guard_exp.started_at - 1.0
    assert guard_exp.should_drain() is True
    assert "wall_clock_drain" in str(guard_exp.reason())

    if tpl_name == "job_gpu_t4.py":
        metrics: dict[str, Any] = {}
        produced = mod.run_workload(
            tmp_path, smoke_mode=True, metrics=metrics, drain=guard_exp
        )
        assert produced[0].is_file()
        data = json.loads(produced[0].read_text(encoding="utf-8"))
        assert data["drained_early"] is True
        assert data["samples"] == 0


def test_compact_progress_logs_and_cli_logs_and_diagnose(
    fake_env: dict[str, Any],
    capsys: pytest.CaptureFixture[str],
) -> None:
    noisy = (
        "[INFO] Starting download\n"
        "Downloading:   0%|          | 0/100\r"
        "Downloading:  50%|█████     | 50/100\r"
        "Downloading: 100%|██████████| 100/100\n"
        "Train:  10%|█         | 1/10 [00:01<00:09, 1.00it/s]\n"
        "Train:  20%|██        | 2/10 [00:02<00:08, 1.00it/s]\n"
        "Train:  30%|███       | 3/10 [00:03<00:07, 1.00it/s]\n"
        "torch.cuda.OutOfMemoryError: CUDA out of memory\n"
    )
    compacted, collapsed = compact_progress_logs(noisy)
    assert collapsed == 4
    lines = [ln for ln in compacted.splitlines() if ln.strip()]
    assert len(lines) == 4
    assert "100%|" in lines[1]
    assert "30%|" in lines[2]
    assert "CUDA out of memory" in lines[3]

    fake_env["set_state"](
        status_stdout=(
            'testuser/antigravity-demo-job has status "KernelWorkerStatus.ERROR"'
        ),
        logs_stdout=noisy,
    )
    # Default `logs` compacts progress bars
    assert fake_env["run_cli"](["logs", "antigravity-demo-job"]) == 0
    out_compact = capsys.readouterr().out
    assert "Collapsed 4 progress-bar redraw(s)" in out_compact
    assert "10%|" not in out_compact
    assert "30%|" in out_compact

    # `logs --raw` keeps uncompacted lines
    assert fake_env["run_cli"](["logs", "antigravity-demo-job", "--raw"]) == 0
    out_raw = capsys.readouterr().out
    assert "10%|" in out_raw

    # `diagnose --json` reports collapsed count and classifies CUDA_OOM cleanly
    assert fake_env["run_cli"](["diagnose", "antigravity-demo-job", "--json"]) == 3
    diag = json.loads(capsys.readouterr().out)
    assert diag["primary_code"] == "CUDA_OOM"
    assert diag["collapsed_progress_lines"] == 4


def test_optional_gitleaks_flag_and_env_integration(
    fake_env: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from kaggle_guard.guards import secrets as sec_mod

    job_dir = fake_env["root"] / "job_gl"
    assert (
        fake_env["run_cli"](
            ["init", "--project", "demo", "--job", "gl1", "--dir", str(job_dir)]
        )
        == 0
    )

    # 1. Explicit --gitleaks when binary missing -> BLOCKED (exit 2)
    monkeypatch.setattr(sec_mod.shutil, "which", lambda _name: None)
    assert (
        fake_env["run_cli"](
            ["validate", "--project", "demo", "--dir", str(job_dir), "--gitleaks"]
        )
        == 2
    )

    # 2. Explicit --gitleaks when binary returns 0 -> PASS (called once per dir)
    calls: list[list[str]] = []

    def fake_run_ok(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(sec_mod.shutil, "which", lambda _name: "/usr/bin/gitleaks")
    monkeypatch.setattr(sec_mod.subprocess, "run", fake_run_ok)
    assert (
        fake_env["run_cli"](
            ["validate", "--project", "demo", "--dir", str(job_dir), "--gitleaks"]
        )
        == 0
    )
    assert len(calls) == 1
    assert calls[0][1] == "detect"

    # 3. Mocked gitleaks returns 1 (leak found) via env var -> BLOCKED (exit 2)
    def fake_run_leak(
        cmd: list[str], **_kwargs: Any
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="leak found")

    monkeypatch.setenv("KAGGLE_GUARD_USE_GITLEAKS", "1")
    monkeypatch.setattr(sec_mod.subprocess, "run", fake_run_leak)
    assert (
        fake_env["run_cli"](["validate", "--project", "demo", "--dir", str(job_dir)])
        == 2
    )
