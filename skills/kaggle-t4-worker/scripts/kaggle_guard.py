#!/usr/bin/env python3
"""Thin backwards-compatible shim calling `kaggle_guard.cli:main()`."""

from __future__ import annotations

import sys
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parents[3] / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from kaggle_guard.cli import main  # noqa: E402 - src/ must be on sys.path

if __name__ == "__main__":
    sys.exit(main())
