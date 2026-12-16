"""Verification of the entries produced by a pipeline run.

The GitHub Actions workflow calls this after ``process_changes.py`` so that
a run which produced an empty or truncated guide page fails loudly instead
of shipping broken content to the site.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional, Tuple

from . import config
from .store import guide_path_from_url


def find_problem_entries(
    data_path: Path,
    guide_paths: List[str],
    min_bytes: int = config.MIN_GUIDE_BYTES,
    guide_root: Optional[Path] = None,
) -> List[Tuple[str, int, str]]:
    """Return the entries whose guide page is missing or too small.

    Only the entries whose guide page was produced by this run are checked,
    so a stale broken entry from an earlier run does not block the
    workflow forever.

    ``guide_root`` overrides where the guide pages live. The pipeline
    resolves them against its own repository root, but a CI checkout
    keeps the guide repository in a subdirectory, so the path recorded in
    the manifest has to be resolved against that subdirectory instead.
    """
    with data_path.open("r", encoding="utf-8") as handle:
        entries = json.load(handle)

    # The manifest holds absolute paths of the files written by this run.
    produced = {Path(p).resolve() for p in guide_paths}

    problems: List[Tuple[str, int, str]] = []
    for entry in entries:
        url = entry.get("guide_markdown") or ""
        guide_path = guide_path_from_url(url)
        if guide_path is None:
            continue
        if guide_root is not None:
            # The URL is relative to the guide repository root.
            relative = guide_path.relative_to(config.SUMMARY_ROOT)
            guide_path = guide_root / relative
        resolved = guide_path.resolve()
        if resolved not in produced:
            continue
        size = resolved.stat().st_size if resolved.exists() else 0
        if size < min_bytes:
            problems.append((entry.get("name") or "", size, str(resolved)))

    return problems


def main(argv: List[str] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate the guide pages produced by a pipeline run."
    )
    parser.add_argument("--data", required=True, help="Path to data.json")
    parser.add_argument("--manifest", required=True, help="Path to .last_run.json")
    parser.add_argument(
        "--min-bytes",
        type=int,
        default=config.MIN_GUIDE_BYTES,
        help="Minimum acceptable guide page size in bytes.",
    )
    parser.add_argument(
        "--guide-root",
        default=None,
        help=(
            "Directory holding the guide pages. Defaults to the guide "
            "repository root; a CI checkout passes the subdirectory the "
            "repository was checked out into."
        ),
    )
    args = parser.parse_args(argv)

    manifest_path = Path(args.manifest)
    if not manifest_path.exists():
        print(
            f"ERROR: {manifest_path} not found — did the pipeline run?",
            file=sys.stderr,
        )
        return 1

    with manifest_path.open(encoding="utf-8") as handle:
        manifest = json.load(handle)
    guide_paths = manifest.get("guide_paths") or []

    if not guide_paths:
        print("OK: no new entries produced this run; nothing to validate.")
        return 0

    problems = find_problem_entries(
        Path(args.data),
        guide_paths,
        min_bytes=args.min_bytes,
        guide_root=Path(args.guide_root) if args.guide_root else None,
    )
    if problems:
        noun = "entry" if len(problems) == 1 else "entries"
        print(
            f"ERROR: {len(problems)} new {noun} have an empty or missing guide page:",
            file=sys.stderr,
        )
        for name, size, path in problems:
            print(f"  - {name}: guide={size}B ({path})", file=sys.stderr)
        return 1

    noun = "entry" if len(guide_paths) == 1 else "entries"
    print(f"OK: all {len(guide_paths)} new {noun} have guide>={args.min_bytes}B")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
