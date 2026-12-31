from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import pytest

from kaggle_guard.backends.api_adapter import ApiBackend
from kaggle_guard.backends.base import KaggleBackend
from kaggle_guard.backends.cli_adapter import CliBackend


class _FakeKaggleSdk:
    """In-memory stub matching the KaggleApi SDK surface used by `ApiBackend`."""

    def __init__(self, output_src_dir: Path, token: str) -> None:
        self.output_src_dir = output_src_dir
        self.token = token
        self.calls: list[str] = []

    def quota_view_cli(self) -> None:
        self.calls.append("quota")
        print("RESOURCE USED REMAINING TOTAL REFRESH\nGPU 20h 10h 30h 2026-12-31")

    def kernels_push_cli(self, folder: str, **kwargs: Any) -> None:
        self.calls.append(f"push:{folder}:{kwargs.get('timeout')}")
        print("Kernel version 1 successfully pushed.")

    def kernels_list(self, mine: bool = True, page_size: int = 100) -> list[Any]:
        self.calls.append("list")
        return [
            {
                "ref": "testuser/antigravity-demo-job",
                "title": "antigravity-demo-job",
                "author": "testuser",
                "lastRunTime": "2026-12-31T00:00:00",
            }
        ]

    def kernels_status(self, ref: str) -> dict[str, str]:
        self.calls.append(f"status:{ref}")
        return {"status": "KernelWorkerStatus.COMPLETE"}

    def kernels_list_files_cli(self, ref: str) -> None:
        self.calls.append(f"files:{ref}")
        print("result.json")

    def kernels_logs_cli(self, ref: str) -> None:
        self.calls.append(f"logs:{ref}")
        print(f"[INFO] running with token={self.token}\n[RECEIPT] status=ok")

    def kernels_output(self, ref: str, path: str) -> None:
        self.calls.append(f"output:{ref}")
        dest = Path(path)
        dest.mkdir(parents=True, exist_ok=True)
        for item in self.output_src_dir.rglob("*"):
            if item.is_file():
                target = dest / item.relative_to(self.output_src_dir)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(item, target)

    def dataset_create_new(
        self,
        folder: str,
        *,
        public: bool = False,
        quiet: bool = False,
        dir_mode: str = "zip",
    ) -> None:
        assert public is False
        assert dir_mode == "zip"
        self.calls.append(f"ds_create:{folder}")
        print("Dataset created.")

    def dataset_create_version(
        self,
        folder: str,
        version_notes: str,
        *,
        quiet: bool = False,
        dir_mode: str = "zip",
    ) -> None:
        assert dir_mode == "zip"
        self.calls.append(f"ds_version:{folder}:{version_notes}")
        print("Dataset version created.")


@pytest.mark.parametrize("backend_kind", ["cli", "api"])
def test_backend_contract_for_cli_and_api_adapters(
    fake_env: dict[str, Any], backend_kind: str
) -> None:
    cfg = fake_env["config"].load_config()
    src_out = fake_env["root"] / f"out_src_{backend_kind}"
    src_out.mkdir()
    (src_out / "result.json").write_text('{"ok": true}\n', encoding="utf-8")

    fake_env["set_state"](
        list_stdout=(
            "ref,title,author,lastRunTime\n"
            "testuser/antigravity-demo-job,antigravity-demo-job,testuser,2026-12-31\n"
        ),
        logs_stdout=(
            f"[INFO] running with token={fake_env['token']}\n[RECEIPT] status=ok\n"
        ),
        output_src_dir=str(src_out),
    )

    backend: KaggleBackend
    if backend_kind == "cli":
        backend = CliBackend(cfg)
    else:
        backend = ApiBackend(
            cfg, api_client=_FakeKaggleSdk(src_out, token=fake_env["token"])
        )

    assert isinstance(backend, KaggleBackend)

    quota = backend.get_quota()
    assert quota.gpu_remaining_h == 10.0
    assert quota.gpu_total_h == 30.0

    push_res = backend.push_kernel(
        fake_env["root"], timeout=600, accelerator="NvidiaTeslaT4"
    )
    assert push_res.returncode == 0

    list_res = backend.list_kernels(page_size=20)
    assert list_res.returncode == 0
    assert "antigravity-demo-job" in list_res.stdout

    st_res = backend.kernel_status("testuser/antigravity-demo-job")
    assert st_res.returncode == 0
    assert "COMPLETE" in st_res.stdout

    logs_res = backend.kernel_logs("testuser/antigravity-demo-job")
    assert logs_res.returncode == 0
    # Token MUST be redacted by both CLI and API backends
    assert fake_env["token"] not in logs_res.stdout
    assert "[REDACTED_KAGGLE_TOKEN]" in logs_res.stdout

    dl_dir = fake_env["root"] / f"dl_{backend_kind}"
    out_res = backend.kernel_output("testuser/antigravity-demo-job", dl_dir)
    assert out_res.returncode == 0
    assert (dl_dir / "result.json").is_file()

    assert backend.dataset_create(fake_env["root"]).returncode == 0
    assert backend.dataset_version(fake_env["root"], "v2").returncode == 0


def test_get_backend_rejects_unknown_value(fake_env: dict[str, Any]) -> None:
    from kaggle_guard.backends import get_backend
    from kaggle_guard.config import GuardBlocked

    cfg = fake_env["config"].load_config()
    cfg["backend"] = "graphql"
    with pytest.raises(GuardBlocked, match="Unsupported KAGGLE_GUARD_BACKEND"):
        get_backend(cfg)


def test_api_backend_authenticates_only_once_across_calls(
    fake_env: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys
    import types

    auth_count = 0

    class _CountingApi:
        def authenticate(self) -> None:
            nonlocal auth_count
            auth_count += 1

        def quota_view_cli(self) -> None:
            print("RESOURCE USED REMAINING TOTAL REFRESH\nGPU 20h 10h 30h 2026-12-31")

        def kernels_status(self, ref: str) -> dict[str, str]:
            return {"status": "KernelWorkerStatus.COMPLETE"}

    fake_pkg = types.ModuleType("kaggle")
    fake_api_pkg = types.ModuleType("kaggle.api")
    fake_ext_mod = types.ModuleType("kaggle.api.kaggle_api_extended")
    fake_ext_mod.KaggleApi = _CountingApi  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "kaggle", fake_pkg)
    monkeypatch.setitem(sys.modules, "kaggle.api", fake_api_pkg)
    monkeypatch.setitem(sys.modules, "kaggle.api.kaggle_api_extended", fake_ext_mod)

    cfg = fake_env["config"].load_config()
    backend = ApiBackend(cfg)
    assert backend.get_quota().gpu_remaining_h == 10.0
    assert backend.get_quota().gpu_total_h == 30.0
    assert backend.kernel_status("testuser/antigravity-demo-job").returncode == 0
    assert auth_count == 1
