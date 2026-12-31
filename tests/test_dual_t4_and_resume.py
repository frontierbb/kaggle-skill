from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest


def test_init_dual_t4_template_passes_without_multi_gpu_warning(
    fake_env: dict[str, Any],
    capsys: pytest.CaptureFixture[str],
) -> None:
    job_dir = fake_env["root"] / "job_dual"
    rc = fake_env["run_cli"](
        [
            "init",
            "--project",
            "demo",
            "--job",
            "dual1",
            "--template",
            "dual-t4",
            "--dir",
            str(job_dir),
        ]
    )
    assert rc == 0
    script = (job_dir / "run.py").read_text(encoding="utf-8")
    assert 'EXECUTION_MODE = "ddp"' in script
    assert 'device_map="balanced"' in script
    assert 'NCCL_P2P_DISABLE", "1"' in script
    capsys.readouterr()

    vrc = fake_env["run_cli"](["validate", "--project", "demo", "--dir", str(job_dir)])
    assert vrc == 0
    captured = capsys.readouterr()
    assert "[PASS]" in captured.out
    assert "50% of GPU" not in captured.err


def test_init_dual_t4_rejects_cpu_only(fake_env: dict[str, Any]) -> None:
    job_dir = fake_env["root"] / "job_dual_cpu"
    rc = fake_env["run_cli"](
        [
            "init",
            "--project",
            "demo",
            "--job",
            "dualcpu",
            "--template",
            "dual-t4",
            "--cpu-only",
            "--dir",
            str(job_dir),
        ]
    )
    assert rc == 2


def test_validate_and_preflight_warn_on_single_gpu_script_with_dual_t4(
    fake_env: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    job_dir = fake_env["root"] / "job_single"
    assert (
        fake_env["run_cli"](
            [
                "init",
                "--project",
                "demo",
                "--job",
                "single1",
                "--template",
                "gpu-t4",
                "--dir",
                str(job_dir),
            ]
        )
        == 0
    )
    capsys.readouterr()

    # Legacy single-GPU starter has no multi-GPU primitives -> warning
    vrc = fake_env["run_cli"](["validate", "--project", "demo", "--dir", str(job_dir)])
    assert vrc == 0
    captured = capsys.readouterr()
    assert "[WARN]" in captured.err
    assert "50% of GPU" in captured.err

    # Also surfaced in preflight --json warnings (still ok=True)
    venv_py = fake_env["root"] / "fake-venv" / "Scripts" / "python.exe"
    venv_py.parent.mkdir(parents=True, exist_ok=True)
    venv_py.write_text("", encoding="utf-8")
    doctor = fake_env["doctor"]
    monkeypatch.setattr(doctor, "detect_local_gpus", lambda: [])
    monkeypatch.setattr(doctor, "detect_ram_gb", lambda: 16.0)
    monkeypatch.setenv("KAGGLE_HOST_PROFILE", str(fake_env["root"] / "hp_warn.json"))

    prc = fake_env["run_cli"](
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
    assert prc == 0
    report = json.loads(capsys.readouterr().out)
    assert report["ok"] is True
    assert any("50% of GPU" in w for w in report["warnings"])

    # CPU-only job must NOT emit Dual T4 utilization warning
    cpu_dir = fake_env["root"] / "job_cpu_nowarn"
    assert (
        fake_env["run_cli"](
            [
                "init",
                "--project",
                "demo",
                "--job",
                "cpunw",
                "--cpu-only",
                "--dir",
                str(cpu_dir),
            ]
        )
        == 0
    )
    capsys.readouterr()
    assert (
        fake_env["run_cli"](
            ["validate", "--project", "demo", "--dir", str(cpu_dir), "--cpu-only"]
        )
        == 0
    )
    assert "50% of GPU" not in capsys.readouterr().err


def test_validate_inspects_bundled_zip_for_multi_gpu_usage(
    fake_env: dict[str, Any],
    capsys: pytest.CaptureFixture[str],
) -> None:
    src_ddp = fake_env["root"] / "src_ddp"
    src_ddp.mkdir()
    (src_ddp / "main.py").write_text(
        "from accelerate import Accelerator\nacc = Accelerator()\n",
        encoding="utf-8",
    )
    job_ddp = fake_env["root"] / "job_bundle_ddp"
    assert (
        fake_env["run_cli"](
            [
                "bundle",
                "--project",
                "demo",
                "--job",
                "bddp",
                "--src",
                str(src_ddp),
                "--entry",
                "main.py",
                "--dir",
                str(job_ddp),
            ]
        )
        == 0
    )
    capsys.readouterr()
    assert (
        fake_env["run_cli"](["validate", "--project", "demo", "--dir", str(job_ddp)])
        == 0
    )
    assert "50% of GPU" not in capsys.readouterr().err

    src_single = fake_env["root"] / "src_single"
    src_single.mkdir()
    (src_single / "main.py").write_text("print('single gpu')\n", encoding="utf-8")
    job_single = fake_env["root"] / "job_bundle_single"
    assert (
        fake_env["run_cli"](
            [
                "bundle",
                "--project",
                "demo",
                "--job",
                "bsingle",
                "--src",
                str(src_single),
                "--entry",
                "main.py",
                "--dir",
                str(job_single),
            ]
        )
        == 0
    )
    capsys.readouterr()
    assert (
        fake_env["run_cli"](["validate", "--project", "demo", "--dir", str(job_single)])
        == 0
    )
    assert "50% of GPU" in capsys.readouterr().err


def test_resume_from_mounts_kernel_source_and_blocks_invalid_or_self_mount(
    fake_env: dict[str, Any],
) -> None:
    # 1. Valid resume-from on init --template dual-t4
    job_s2 = fake_env["root"] / "job_s2"
    rc = fake_env["run_cli"](
        [
            "init",
            "--project",
            "demo",
            "--job",
            "train-s2",
            "--template",
            "dual-t4",
            "--resume-from",
            "antigravity-demo-train-s1",
            "--dir",
            str(job_s2),
        ]
    )
    assert rc == 0
    meta = json.loads((job_s2 / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert meta["kernel_sources"] == ["testuser/antigravity-demo-train-s1"]
    script = (job_s2 / "run.py").read_text(encoding="utf-8")
    assert 'RESUME_KERNEL_SLUG = "antigravity-demo-train-s1"' in script
    assert (
        fake_env["run_cli"](["validate", "--project", "demo", "--dir", str(job_s2)])
        == 0
    )

    # 2. Valid resume-from on bundle
    src = fake_env["root"] / "src_resume"
    src.mkdir()
    (src / "train.py").write_text("print('resume')\n", encoding="utf-8")
    job_bs2 = fake_env["root"] / "job_bundle_s2"
    rc_b = fake_env["run_cli"](
        [
            "bundle",
            "--project",
            "demo",
            "--job",
            "btrain-s2",
            "--src",
            str(src),
            "--entry",
            "train.py",
            "--resume-from",
            "antigravity-demo-btrain-s1",
            "--dir",
            str(job_bs2),
        ]
    )
    assert rc_b == 0
    bmeta = json.loads((job_bs2 / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert bmeta["kernel_sources"] == ["testuser/antigravity-demo-btrain-s1"]
    bscript = (job_bs2 / "run.py").read_text(encoding="utf-8")
    assert 'RESUME_KERNEL_SLUG = "antigravity-demo-btrain-s1"' in bscript

    # 3. Personal notebook resume-from -> BLOCKED (exit 2)
    assert (
        fake_env["run_cli"](
            [
                "init",
                "--project",
                "demo",
                "--job",
                "train-bad",
                "--resume-from",
                "my-personal-nb",
                "--dir",
                str(fake_env["root"] / "job_bad_resume"),
            ]
        )
        == 2
    )

    # 4. Self-mount resume-from -> BLOCKED (exit 2)
    assert (
        fake_env["run_cli"](
            [
                "init",
                "--project",
                "demo",
                "--job",
                "train-self",
                "--resume-from",
                "antigravity-demo-train-self",
                "--dir",
                str(fake_env["root"] / "job_self_resume"),
            ]
        )
        == 2
    )

    # 5. Manual self-mount in kernel-metadata.json -> validate BLOCKED (exit 2)
    meta["kernel_sources"] = [meta["id"]]
    (job_s2 / "kernel-metadata.json").write_text(json.dumps(meta), encoding="utf-8")
    assert (
        fake_env["run_cli"](["validate", "--project", "demo", "--dir", str(job_s2)])
        == 2
    )


def test_dual_t4_template_find_resume_checkpoint_picks_latest_step(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tpl_path = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "kaggle_guard"
        / "templates"
        / "job_gpu_dual_t4_ddp.py"
    )
    spec = importlib.util.spec_from_file_location("job_gpu_dual_t4_ddp", tpl_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    input_root = tmp_path / "kaggle_input"
    ckpt_root = input_root / "antigravity-demo-train-s1" / "checkpoints"
    (ckpt_root / "checkpoint-100").mkdir(parents=True)
    (ckpt_root / "checkpoint-500").mkdir(parents=True)
    (ckpt_root / "checkpoint-250").mkdir(parents=True)
    monkeypatch.setattr(mod, "INPUT_ROOT", input_root)

    chosen = mod._find_resume_checkpoint("antigravity-demo-train-s1")
    assert chosen == ckpt_root / "checkpoint-500"

    # Verify save_total_limit=1 pruning removes older checkpoints safely.
    mod._prune_old_checkpoints(ckpt_root, keep=1)
    remaining = sorted(p.name for p in ckpt_root.iterdir() if p.is_dir())
    assert remaining == ["checkpoint-500"]


def test_init_defaults_to_universal_dual_t4_with_modes_and_ddp_drain_sync(
    fake_env: dict[str, Any],
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Default init (no --template) scaffolds 2xT4 with SafeDrain + resume + /tmp cache.
    for mode in ("workers", "ddp", "balanced"):
        job_dir = fake_env["root"] / f"job_mode_{mode}"
        rc = fake_env["run_cli"](
            [
                "init",
                "--project",
                "demo",
                "--job",
                f"m-{mode}",
                "--mode",
                mode,
                "--dir",
                str(job_dir),
            ]
        )
        assert rc == 0
        script = (job_dir / "run.py").read_text(encoding="utf-8")
        assert f'EXECUTION_MODE = "{mode}"' in script
        assert "dist.broadcast(stop_flag, src=0)" in script
        assert "CUDA_VISIBLE_DEVICES" in script
        assert 'TORCH_HOME", "/tmp/torch_cache"' in script
        capsys.readouterr()
        assert (
            fake_env["run_cli"](
                ["validate", "--project", "demo", "--dir", str(job_dir)]
            )
            == 0
        )
        assert "50% of GPU" not in capsys.readouterr().err
