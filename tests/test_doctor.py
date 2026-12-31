from __future__ import annotations

import json
from typing import Any

import pytest


def test_doctor_profiles_ampere_gpu_and_saves_profile(
    fake_env: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    doctor = fake_env["doctor"]
    monkeypatch.setattr(
        doctor,
        "detect_local_gpus",
        lambda: [
            {
                "vendor": "nvidia",
                "name": "NVIDIA GeForce RTX 3060 Laptop GPU",
                "vram_gb": 6.0,
                "compute_cap": 8.6,
                "driver": "581.32",
            }
        ],
    )
    monkeypatch.setattr(doctor, "detect_ram_gb", lambda: 16.0)
    profile_path = fake_env["root"] / "host_profile.json"
    monkeypatch.setenv("KAGGLE_HOST_PROFILE", str(profile_path))

    rc = fake_env["run_cli"](["doctor", "--json"])
    assert rc == 0
    data = json.loads(capsys.readouterr().out)
    assert data["compatibility"]["local_tier"] == "nvidia-low-vram"
    assert data["compatibility"]["local_can_smoke_gpu"] is True
    assert data["compatibility"]["dtype_drift_risk"] is True
    assert data["compatibility"]["kaggle_recommended_dtype"] == "float16"
    assert data["compatibility"]["kaggle_recommended_attn"] == "sdpa"
    assert profile_path.is_file()


def test_doctor_profiles_cpu_only_machine(
    fake_env: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    doctor = fake_env["doctor"]
    monkeypatch.setattr(doctor, "detect_local_gpus", lambda: [])
    monkeypatch.setattr(doctor, "detect_ram_gb", lambda: 8.0)

    rc = fake_env["run_cli"](["doctor", "--json", "--no-save"])
    assert rc == 0
    data = json.loads(capsys.readouterr().out)
    assert data["compatibility"]["local_tier"] == "cpu-only"
    assert data["compatibility"]["local_can_smoke_gpu"] is False
    assert data["compatibility"]["recommended_smoke_location"] == "kaggle-short-timeout"
    assert data["compatibility"]["dtype_drift_risk"] is False


def test_placeholder_or_missing_username_blocks_commands(
    fake_env: dict[str, Any],
) -> None:
    fake_env["env_file"].write_text(
        "KAGGLE_USERNAME=<your-kaggle-username>\nKAGGLE_GPU_RESERVE_HOURS=2.0\n",
        encoding="utf-8",
    )
    rc = fake_env["run_cli"](
        [
            "init",
            "--project",
            "demo",
            "--job",
            "nouser",
            "--dir",
            str(fake_env["root"] / "j_nouser"),
        ]
    )
    assert rc == 2
