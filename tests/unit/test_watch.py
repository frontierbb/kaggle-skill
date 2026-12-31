from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from kaggle_guard.commands import watch as watch_mod
from kaggle_guard.config import GuardBlocked
from kaggle_guard.models import BackendResult


class _SequencedBackend:
    """Fake backend cycling through a sequence of status results for fast tests."""

    def __init__(
        self,
        statuses: list[BackendResult],
        *,
        logs_stdout: str = "",
        output_src_dir: Path | None = None,
    ) -> None:
        self._statuses = list(statuses)
        self._idx = 0
        self._logs_stdout = logs_stdout
        self._output_src_dir = output_src_dir

    def kernel_status(self, ref: str) -> BackendResult:
        res = self._statuses[min(self._idx, len(self._statuses) - 1)]
        self._idx += 1
        return res

    def kernel_logs(self, ref: str) -> BackendResult:
        return BackendResult(returncode=0, stdout=self._logs_stdout)

    def kernel_output(self, ref: str, out_dir: Path) -> BackendResult:
        import shutil

        if self._output_src_dir:
            out_dir.mkdir(parents=True, exist_ok=True)
            for item in self._output_src_dir.rglob("*"):
                if item.is_file():
                    dest = out_dir / item.relative_to(self._output_src_dir)
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(item, dest)
        return BackendResult(returncode=0, stdout="downloaded")


def test_watch_transitions_to_complete_with_auto_output_and_event_file(
    fake_env: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = fake_env["config"].load_config()
    src_out = fake_env["root"] / "watch_src"
    src_out.mkdir()
    res_file = src_out / "pred.json"
    res_file.write_text('{"score": 0.99}\n', encoding="utf-8")
    receipt = {
        "schema_version": 1,
        "status": "ok",
        "outputs": [
            {
                "path": "pred.json",
                "size_bytes": res_file.stat().st_size,
                "sha256": hashlib.sha256(res_file.read_bytes()).hexdigest(),
            }
        ],
    }
    (src_out / "_run_result.json").write_text(json.dumps(receipt), encoding="utf-8")

    fake_backend = _SequencedBackend(
        [
            BackendResult(0, 'testuser/antigravity-demo-w1 has status "QUEUED"'),
            BackendResult(0, 'testuser/antigravity-demo-w1 has status "RUNNING"'),
            BackendResult(
                0,
                'testuser/antigravity-demo-w1 has status "KernelWorkerStatus.COMPLETE"',
            ),
        ],
        output_src_dir=src_out,
    )
    monkeypatch.setattr(watch_mod, "get_backend", lambda _cfg: fake_backend)

    now = [0.0]
    sleeps: list[float] = []

    def fake_sleep(sec: float) -> None:
        sleeps.append(sec)
        now[0] += sec

    webhook_payloads: list[tuple[str, dict[str, Any]]] = []
    monkeypatch.setattr(
        watch_mod,
        "send_webhook_notification",
        lambda url, ev: webhook_payloads.append((url, ev)) or True,
    )
    desktop_calls: list[tuple[str, str]] = []
    monkeypatch.setattr(
        watch_mod,
        "send_desktop_notification",
        lambda title, msg: desktop_calls.append((title, msg)) or True,
    )

    event_file = fake_env["root"] / "events" / "w1.json"
    dl_dir = fake_env["root"] / "watch_dl"
    rc, event = watch_mod.watch_kernel(
        cfg,
        slug_arg="antigravity-demo-w1",
        interval_sec=120,
        desktop=True,
        webhook_url="https://hooks.example.com/notify",
        event_file=event_file,
        auto_output_dir=dl_dir,
        json_output=True,
        sleep_fn=fake_sleep,
        clock_fn=lambda: now[0],
    )
    assert rc == 0
    assert event["state"] == "COMPLETE"
    assert event["ok"] is True
    assert event["polls"] == 3
    assert sleeps == [120.0, 120.0]
    assert event["output_verified"] is True
    assert event["desktop_notified"] is True
    assert event["webhook_notified"] is True
    assert len(desktop_calls) == 1
    assert len(webhook_payloads) == 1
    assert webhook_payloads[0][0] == "https://hooks.example.com/notify"
    assert event_file.is_file()
    assert json.loads(event_file.read_text(encoding="utf-8"))["state"] == "COMPLETE"


def test_watch_auto_diagnoses_on_error_and_tolerates_transient_failure(
    fake_env: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = fake_env["config"].load_config()
    fake_backend = _SequencedBackend(
        [
            BackendResult(1, stderr="temporary network blip"),
            BackendResult(
                0,
                'testuser/antigravity-demo-w2 has status "KernelWorkerStatus.ERROR"',
            ),
        ],
        logs_stdout=(
            "Train: 10%|█| 1/10\rTrain: 50%|█████| 5/10\n"
            "torch.cuda.OutOfMemoryError: CUDA out of memory\n"
        ),
    )
    monkeypatch.setattr(watch_mod, "get_backend", lambda _cfg: fake_backend)
    now = [0.0]
    rc, event = watch_mod.watch_kernel(
        cfg,
        slug_arg="antigravity-demo-w2",
        interval_sec=60,
        max_errors=3,
        json_output=True,
        sleep_fn=lambda s: now.__setitem__(0, now[0] + s),
        clock_fn=lambda: now[0],
    )
    assert rc == 3
    assert event["state"] == "ERROR"
    assert event["ok"] is False
    assert event["diagnosis"]["primary_code"] == "CUDA_OOM"
    assert event["diagnosis"]["collapsed_progress_lines"] == 1


def test_watch_blocks_personal_slug_bad_interval_and_bad_webhook(
    fake_env: dict[str, Any],
) -> None:
    cfg = fake_env["config"].load_config()

    with pytest.raises(GuardBlocked, match="antigravity-"):
        watch_mod.watch_kernel(cfg, slug_arg="personal-notebook", interval_sec=60)

    with pytest.raises(GuardBlocked, match="--interval"):
        watch_mod.watch_kernel(cfg, slug_arg="antigravity-demo-w3", interval_sec=5)

    with pytest.raises(GuardBlocked, match="--webhook"):
        watch_mod.watch_kernel(
            cfg,
            slug_arg="antigravity-demo-w3",
            interval_sec=60,
            webhook_url="file:///etc/passwd",
        )
