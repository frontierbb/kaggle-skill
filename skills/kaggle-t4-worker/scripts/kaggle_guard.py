#!/usr/bin/env python3
"""Backwards-compatible launcher delegating to `kaggle_t4_worker.guard`."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from kaggle_t4_worker.guard import main  # noqa: E402 - repo root must be on sys.path

if __name__ == "__main__":
    sys.exit(main())
