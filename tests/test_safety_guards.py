from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import yaml


def _init_job(
    fake_env: dict[str, Any],
    job_dir: Path,
    project: str = "demo",
    job: str = "run1",
    extra_args: list[str] | None = None,
) -> None:
    rc = fake_env["run_cli"](
        [
            "init",
            "--project",
            project,
            "--job",
            job,
            "--dir",
            str(job_dir),
            *(extra_args or []),
        ]
    )
    assert rc == 0


@pytest.mark.parametrize(
    ("flag", "field", "bad_ref"),
    [
        ("--kernel-source", "kernel_sources", "testuser/my-personal-notebook"),
        ("--dataset-source", "dataset_sources", "testuser/private-bank-data"),
        ("--model-source", "model_sources", "TestUser/secret-weights"),
    ],
)
def test_blocks_personal_sources_in_init_and_validate(
    fake_env: dict[str, Any],
    flag: str,
    field: str,
    bad_ref: str,
) -> None:
    job_dir = fake_env["root"] / "job"
    rc = fake_env["run_cli"](
        [
            "init",
            "--project",
            "demo",
            "--job",
            "src-check",
            "--dir",
            str(job_dir),
            flag,
            bad_ref,
        ]
    )
    assert rc == 2

    _init_job(fake_env, job_dir)
    meta_path = job_dir / "kernel-metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta[field] = [bad_ref]
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    assert (
        fake_env["run_cli"](["validate", "--project", "demo", "--dir", str(job_dir)])
        == 2
    )


def test_allows_antigravity_and_third_party_sources(fake_env: dict[str, Any]) -> None:
    job_dir = fake_env["root"] / "job-ok"
    _init_job(
        fake_env,
        job_dir,
        extra_args=[
            "--kernel-source",
            "testuser/antigravity-workspace-legacy",
            "--dataset-source",
            "testuser/antigravity-demo-data-sample",
            "--dataset-source",
            "publicorg/open-dataset",
            "--model-source",
            "google/gemma-2b",
        ],
    )
    assert (
        fake_env["run_cli"](["validate", "--project", "demo", "--dir", str(job_dir)])
        == 0
    )


def test_quota_reserve_accounts_for_timeout(fake_env: dict[str, Any]) -> None:
    job_dir = fake_env["root"] / "job-quota"
    _init_job(fake_env, job_dir)
    # 2.5h remaining - 1.0h timeout = 1.5h < 2.0h reserve -> BLOCKED
    fake_env["set_state"](
        quota_stdout=(
            "RESOURCE USED REMAINING TOTAL REFRESH\nGPU 27.5h 2.5h 30h 2026-12-31\n"
        )
    )
    rc = fake_env["run_cli"](
        ["push", "--project", "demo", "--dir", str(job_dir), "--timeout", "3600"]
    )
    assert rc == 2

    # Explicit user override allows it
    rc_override = fake_env["run_cli"](
        [
            "push",
            "--project",
            "demo",
            "--dir",
            str(job_dir),
            "--timeout",
            "3600",
            "--allow-below-reserve",
        ]
    )
    assert rc_override == 0

    # 3.5h remaining - 1.0h timeout = 2.5h >= 2.0h reserve -> ALLOWED
    fake_env["set_state"](
        quota_stdout=(
            "RESOURCE USED REMAINING TOTAL REFRESH\nGPU 26.5h 3.5h 30h 2026-12-31\n"
        )
    )
    assert (
        fake_env["run_cli"](
            ["push", "--project", "demo", "--dir", str(job_dir), "--timeout", "3600"]
        )
        == 0
    )


def test_exhausted_quota_cannot_be_overridden(fake_env: dict[str, Any]) -> None:
    job_dir = fake_env["root"] / "job-zero"
    _init_job(fake_env, job_dir)
    fake_env["set_state"](
        quota_stdout=(
            "RESOURCE USED REMAINING TOTAL REFRESH\nGPU 30h 0h 30h 2026-12-31\n"
        )
    )
    rc = fake_env["run_cli"](
        [
            "push",
            "--project",
            "demo",
            "--dir",
            str(job_dir),
            "--timeout",
            "600",
            "--allow-below-reserve",
        ]
    )
    assert rc == 2


def test_skip_quota_check_flag_is_removed(fake_env: dict[str, Any]) -> None:
    job_dir = fake_env["root"] / "job-skip"
    _init_job(fake_env, job_dir)
    with pytest.raises(SystemExit) as exc_info:
        fake_env["run_cli"](
            [
                "push",
                "--project",
                "demo",
                "--dir",
                str(job_dir),
                "--skip-quota-check",
            ]
        )
    assert exc_info.value.code == 2


@pytest.mark.parametrize("bad_val", ["0", "0.5", "1.99", "notanumber", "nan", "inf"])
def test_env_cannot_lower_or_break_reserve_floor(
    fake_env: dict[str, Any], monkeypatch: pytest.MonkeyPatch, bad_val: str
) -> None:
    monkeypatch.setenv("KAGGLE_GPU_RESERVE_HOURS", bad_val)
    with pytest.raises(fake_env["config"].GuardBlocked):
        fake_env["config"].load_config()


def test_env_can_raise_reserve_above_floor(
    fake_env: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("KAGGLE_GPU_RESERVE_HOURS", "5.0")
    cfg = fake_env["config"].load_config()
    assert cfg["reserve_hours"] == 5.0


@pytest.mark.parametrize(
    "argv",
    [
        ["init", "--job", "a"],
        ["validate", "--dir", "."],
        ["push", "--dir", "."],
        ["dataset-init", "--name", "d", "--dir", "."],
        ["dataset-create", "--dir", "."],
        ["dataset-version", "--dir", ".", "-m", "v2"],
        ["register", "--slug", "antigravity-demo-a"],
        ["bundle", "--job", "b", "--src", ".", "--entry", "main.py"],
    ],
)
def test_project_flag_is_mandatory(fake_env: dict[str, Any], argv: list[str]) -> None:
    with pytest.raises(SystemExit) as exc_info:
        fake_env["run_cli"](argv)
    assert exc_info.value.code == 2


def test_list_requires_project_or_all_antigravity(fake_env: dict[str, Any]) -> None:
    assert fake_env["run_cli"](["list"]) == 2
    assert fake_env["run_cli"](["list", "--all-antigravity"]) == 0


def test_cross_project_collision_is_blocked(fake_env: dict[str, Any]) -> None:
    job_dir = fake_env["root"] / "job-collision"
    _init_job(fake_env, job_dir, project="proj-v2", job="train")
    index_data = {
        "schema_version": 1,
        "username": "testuser",
        "collections": {
            "antigravity-proj": {
                "project": "proj",
                "notebooks": [{"slug": "antigravity-proj-v2-train"}],
                "datasets": [],
            }
        },
    }
    fake_env["index_file"].write_text(yaml.safe_dump(index_data), encoding="utf-8")
    assert (
        fake_env["run_cli"](["validate", "--project", "proj-v2", "--dir", str(job_dir)])
        == 2
    )


def test_cpu_only_forbids_machine_shape(fake_env: dict[str, Any]) -> None:
    job_dir = fake_env["root"] / "job-cpu"
    _init_job(fake_env, job_dir, extra_args=["--cpu-only"])
    assert (
        fake_env["run_cli"](
            ["validate", "--project", "demo", "--dir", str(job_dir), "--cpu-only"]
        )
        == 0
    )
    meta_path = job_dir / "kernel-metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["machine_shape"] = "NvidiaTeslaT4"
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    assert (
        fake_env["run_cli"](
            ["validate", "--project", "demo", "--dir", str(job_dir), "--cpu-only"]
        )
        == 2
    )


def test_tpu_and_public_kernel_are_blocked(fake_env: dict[str, Any]) -> None:
    job_dir = fake_env["root"] / "job-inv"
    _init_job(fake_env, job_dir)
    meta_path = job_dir / "kernel-metadata.json"
    base = json.loads(meta_path.read_text(encoding="utf-8"))

    tpu_meta = dict(base, enable_tpu=True)
    meta_path.write_text(json.dumps(tpu_meta), encoding="utf-8")
    assert (
        fake_env["run_cli"](["validate", "--project", "demo", "--dir", str(job_dir)])
        == 2
    )

    pub_meta = dict(base, is_private=False)
    meta_path.write_text(json.dumps(pub_meta), encoding="utf-8")
    assert (
        fake_env["run_cli"](["validate", "--project", "demo", "--dir", str(job_dir)])
        == 2
    )


def test_sibling_and_relative_imports_are_blocked(fake_env: dict[str, Any]) -> None:
    job_dir = fake_env["root"] / "job-imp"
    _init_job(fake_env, job_dir)
    (job_dir / "helper.py").write_text("VALUE = 1\n", encoding="utf-8")
    (job_dir / "run.py").write_text("import helper\n", encoding="utf-8")
    assert (
        fake_env["run_cli"](["validate", "--project", "demo", "--dir", str(job_dir)])
        == 2
    )

    (job_dir / "run.py").write_text("from . import helper\n", encoding="utf-8")
    assert (
        fake_env["run_cli"](["validate", "--project", "demo", "--dir", str(job_dir)])
        == 2
    )


def test_token_is_masked_in_stdout_and_stderr(
    fake_env: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    fake_env["set_state"](echo_token_stdout=True, echo_token_stderr=True)
    res = fake_env["cli_adapter"].run_kaggle_cli(
        fake_env["config"].load_config(), ["quota"], capture=False
    )
    captured = capsys.readouterr()
    assert fake_env["token"] not in captured.out
    assert fake_env["token"] not in captured.err
    assert fake_env["token"] not in res.stdout
    assert fake_env["token"] not in res.stderr
    assert "[REDACTED_KAGGLE_TOKEN]" in captured.out
    assert "[REDACTED_KAGGLE_TOKEN]" in captured.err
