"""Direct Kaggle Python SDK adapter implementing `KaggleBackend`."""

from __future__ import annotations

import contextlib
import csv
import importlib
import io
import os
from pathlib import Path
from typing import Any, cast

from kaggle_guard.backends.base import BackendError, parse_quota_output
from kaggle_guard.config import GuardBlocked, read_active_token
from kaggle_guard.guards.secrets import redact_secret
from kaggle_guard.models import BackendResult, QuotaInfo


class ApiBackend:
    """`KaggleBackend` calling `kaggle.api.kaggle_api_extended.KaggleApi` directly."""

    def __init__(self, cfg: dict[str, Any], api_client: Any = None) -> None:
        self.cfg = cfg
        self._cached_client: Any = api_client
        self._cached_token: str | None = None

    def _get_client(self) -> tuple[Any, str]:
        if self._cached_client is not None and self._cached_token is not None:
            return self._cached_client, self._cached_token
        tok = read_active_token(self.cfg)
        if not tok:
            raise GuardBlocked(
                "Kaggle auth token missing. Place your KGAT_ token (UTF-8, no BOM) in "
                f"{self.cfg['token_file']} or set KAGGLE_API_TOKEN in environment."
            )
        self._cached_token = tok
        if self._cached_client is not None:
            return self._cached_client, tok

        os.environ["KAGGLE_API_TOKEN"] = tok
        try:
            ext_mod: Any = importlib.import_module("kaggle.api.kaggle_api_extended")
        except ImportError as exc:
            raise BackendError(
                "Kaggle Python SDK ('kaggle') is not installed in this environment."
            ) from exc
        api: Any = ext_mod.KaggleApi()
        api.authenticate()
        self._cached_client = api
        return api, tok

    def _call_captured(
        self, tok: str, fn: Any, *args: Any, **kwargs: Any
    ) -> BackendResult:
        buf_out = io.StringIO()
        buf_err = io.StringIO()
        try:
            with (
                contextlib.redirect_stdout(buf_out),
                contextlib.redirect_stderr(buf_err),
            ):
                ret = fn(*args, **kwargs)
        except Exception as exc:
            err_msg = redact_secret(str(exc), tok)
            return BackendResult(
                returncode=1,
                stdout=redact_secret(buf_out.getvalue(), tok),
                stderr=redact_secret(buf_err.getvalue() + err_msg, tok),
            )
        out = buf_out.getvalue()
        if not out and isinstance(ret, str):
            out = ret
        return BackendResult(
            returncode=0,
            stdout=redact_secret(out, tok),
            stderr=redact_secret(buf_err.getvalue(), tok),
        )

    def get_quota(self) -> QuotaInfo:
        """Fetch weekly GPU/TPU quota via KaggleApi."""
        client, tok = self._get_client()
        res = self._call_captured(tok, client.quota_view_cli)
        if res.returncode != 0:
            raise BackendError(f"KaggleApi quota_view failed: {res.stderr}")
        return parse_quota_output(res.stdout)

    def push_kernel(
        self,
        job_dir: Path,
        *,
        timeout: int,
        accelerator: str | None = None,
        no_run: bool = False,
    ) -> BackendResult:
        """Push a validated kernel directory via `KaggleApi.kernels_push_cli`."""
        client, tok = self._get_client()
        kwargs: dict[str, Any] = {"timeout": timeout}
        if accelerator:
            kwargs["accelerator"] = accelerator
        if no_run:
            kwargs["no_run"] = True
        return self._call_captured(tok, client.kernels_push_cli, str(job_dir), **kwargs)

    def list_kernels(self, *, page_size: int = 100) -> BackendResult:
        """List user's kernels and normalize to CSV output matching CLI contract."""
        client, tok = self._get_client()
        try:
            items = client.kernels_list(mine=True, page_size=page_size)
        except Exception as exc:
            return BackendResult(returncode=1, stderr=redact_secret(str(exc), tok))

        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(["ref", "title", "author", "lastRunTime"])
        for raw_item in cast(list[Any], items or []):
            if isinstance(raw_item, dict):
                item_map = cast(dict[str, Any], raw_item)
                ref = str(item_map.get("ref", ""))
                title = str(item_map.get("title", ""))
                author = str(item_map.get("author", ""))
                lrt = str(item_map.get("lastRunTime", ""))
            else:
                obj: object = raw_item
                ref = str(getattr(obj, "ref", ""))
                title = str(getattr(obj, "title", ""))
                author = str(getattr(obj, "author", ""))
                lrt = str(getattr(obj, "lastRunTime", ""))
            writer.writerow([ref, title, author, lrt])
        return BackendResult(returncode=0, stdout=buf.getvalue())

    def kernel_status(self, ref: str) -> BackendResult:
        """Fetch raw kernel status via `KaggleApi.kernels_status`."""
        client, tok = self._get_client()
        try:
            res = client.kernels_status(ref)
        except Exception as exc:
            return BackendResult(returncode=1, stderr=redact_secret(str(exc), tok))
        if isinstance(res, dict):
            res_map = cast(dict[str, Any], res)
            status_val = res_map.get("status", "UNKNOWN")
            return BackendResult(
                returncode=0,
                stdout=f'{ref} has status "{status_val}"',
            )
        status_attr = getattr(res, "status", None)
        text = (
            f'{ref} has status "{status_attr}"' if status_attr is not None else str(res)
        )
        return BackendResult(returncode=0, stdout=redact_secret(text, tok))

    def kernel_files(self, ref: str) -> BackendResult:
        """List kernel output files via `KaggleApi.kernels_list_files_cli`."""
        client, tok = self._get_client()
        return self._call_captured(tok, client.kernels_list_files_cli, ref)

    def kernel_logs(self, ref: str) -> BackendResult:
        """Fetch execution logs via `KaggleApi.kernels_logs_cli`."""
        client, tok = self._get_client()
        return self._call_captured(tok, client.kernels_logs_cli, ref)

    def kernel_output(self, ref: str, out_dir: Path) -> BackendResult:
        """Download kernel outputs into `out_dir` via `KaggleApi.kernels_output`."""
        client, tok = self._get_client()
        out_dir.mkdir(parents=True, exist_ok=True)
        return self._call_captured(tok, client.kernels_output, ref, path=str(out_dir))

    def dataset_create(self, ds_dir: Path) -> BackendResult:
        """Create a PRIVATE Kaggle dataset (`public=False`, `dir_mode='zip'`)."""
        client, tok = self._get_client()
        return self._call_captured(
            tok,
            client.dataset_create_new,
            str(ds_dir),
            public=False,
            quiet=False,
            dir_mode="zip",
        )

    def dataset_version(self, ds_dir: Path, message: str) -> BackendResult:
        """Create a new version of an existing PRIVATE dataset."""
        client, tok = self._get_client()
        return self._call_captured(
            tok,
            client.dataset_create_version,
            str(ds_dir),
            message,
            quiet=False,
            dir_mode="zip",
        )
