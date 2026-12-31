"""Console entrypoint for `kaggle-guard` (`uvx` / `uv tool install`)."""

from __future__ import annotations

import sys

from kaggle_t4_worker.guard import main as guard_main


def main() -> int:
    """Run the `kaggle-guard` CLI and return its process exit code."""
    return guard_main()


if __name__ == "__main__":
    sys.exit(main())
