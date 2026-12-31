"""Collection & listing commands: list, register, index."""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
from typing import Any, cast

from kaggle_guard.backends import get_backend
from kaggle_guard.config import EXIT_OK, GuardBlocked, require_username
from kaggle_guard.guards.policy import normalize_read_slug, resolve_project
from kaggle_guard.state.repository import get_repository, record_notebook


def cmd_list(args: argparse.Namespace, cfg: dict[str, Any]) -> int:
    """List only Antigravity-owned Kaggle kernels (personal notebooks hidden)."""
    if not args.all_antigravity and not args.project:
        raise GuardBlocked("Pass --project <project-name> or --all-antigravity.")
    prefix = (
        "antigravity-"
        if args.all_antigravity
        else f"antigravity-{resolve_project(args.project)}-"
    )
    res = get_backend(cfg).list_kernels(page_size=args.page_size)
    if res.returncode != 0:
        print(res.stderr or res.stdout, file=sys.stderr)
        return res.returncode
    lines = res.stdout.splitlines()
    start = next((i for i, ln in enumerate(lines) if ln.startswith("ref,")), None)
    if start is None:
        print("[INFO] No Antigravity kernels found.")
        return EXIT_OK
    rows = list(csv.DictReader(io.StringIO("\n".join(lines[start:]))))
    kept: list[dict[str, str]] = []
    for r in rows:
        ref = r.get("ref") or ""
        slug = ref.split("/", 1)[-1] if "/" in ref else ref
        if not slug.startswith("antigravity-"):
            continue
        if slug.startswith(prefix) or (
            args.include_legacy and slug.startswith("antigravity-workspace-")
        ):
            kept.append({k: v or "" for k, v in r.items() if k is not None})
    if not kept:
        print(
            f"[INFO] No Kaggle kernels matching '{prefix}*' "
            "(personal notebooks are intentionally hidden)."
        )
        return EXIT_OK
    print(f"{'SLUG':<52} {'LAST_RUN':<20}")
    print("-" * 73)
    for r in kept:
        slug = r["ref"].split("/", 1)[-1]
        lrt = (r.get("lastRunTime") or "")[:19]
        print(f"{slug:<52} {lrt:<20}")
    print(
        f"\nShowing {len(kept)} Antigravity kernel(s) "
        "(personal notebooks hidden by guard)."
    )
    return EXIT_OK


def cmd_register(args: argparse.Namespace, cfg: dict[str, Any]) -> int:
    """Register an existing Antigravity kernel in SQLite Virtual Collections."""
    project = resolve_project(args.project)
    username = require_username(cfg)
    _, slug = normalize_read_slug(args.slug, username)
    if not args.legacy and not slug.startswith(f"antigravity-{project}-"):
        raise GuardBlocked(
            f"Slug '{slug}' does not start with 'antigravity-{project}-'. "
            "Pass --legacy to record a legacy antigravity-workspace-* kernel."
        )
    coll = record_notebook(
        cfg,
        project=project,
        slug=slug,
        local_dir=args.local_dir or "",
        purpose=args.purpose or "",
        sources=args.source or [],
        legacy=args.legacy,
    )
    print(
        f"[REGISTERED] {slug} -> collection 'antigravity-{project}' "
        f"({len(coll['notebooks'])} notebook(s))"
    )
    return EXIT_OK


def cmd_index(args: argparse.Namespace, cfg: dict[str, Any]) -> int:
    """Display the Virtual Collections index and Kaggle Web UI pin URLs."""
    proj = resolve_project(args.project) if args.project else None
    data = get_repository(cfg).export_collections_dict(
        username=str(cfg.get("username", "")), project=proj
    )
    colls: dict[str, dict[str, Any]] = cast(
        dict[str, dict[str, Any]], data.get("collections") or {}
    )
    if args.json:
        print(
            json.dumps(
                {
                    "state_db": str(cfg["state_db"]),
                    "index_file": str(cfg["index_file"]),
                    "collections": colls,
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        return EXIT_OK
    print(f"Virtual Collections DB: {cfg['state_db']}")
    if not colls:
        print("  (empty)")
        return EXIT_OK
    for cname, cinfo in colls.items():
        nbs: list[dict[str, Any]] = cast(
            list[dict[str, Any]], cinfo.get("notebooks") or []
        )
        dss: list[dict[str, Any]] = cast(
            list[dict[str, Any]], cinfo.get("datasets") or []
        )
        print(f"\n[{cname}] ({len(nbs)} notebook(s), {len(dss)} dataset(s))")
        print(f"  Search/Pin URL: {cinfo.get('kaggle_search_url')}")
        for nb in nbs:
            tag = " [LEGACY]" if nb.get("legacy") else ""
            print(f"  - NB: {nb['slug']}{tag} | {nb.get('purpose') or '(no note)'}")
            print(f"        {nb['url']}")
        for ds in dss:
            print(f"  - DS: {ds['slug']} | {ds.get('purpose') or '(no note)'}")
    return EXIT_OK
