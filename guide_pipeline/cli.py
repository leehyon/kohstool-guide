"""Command line interface of the guide pipeline."""

import argparse
import os
from pathlib import Path

from . import config
from .models import RunOptions
from .pipeline import get_default_collection_readme_path, process_tools


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract tool links and generate tool guides."
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--backfill",
        action="store_true",
        help="Rebuild README and monthly indexes without ingesting new tools.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run the pipeline without writing changes to disk.",
    )
    parser.add_argument(
        "--no-archive",
        action="store_true",
        help="Skip submission to Wayback Machine.",
    )
    parser.add_argument(
        "--collection-readme",
        type=str,
        default=str(get_default_collection_readme_path().as_posix()),
        help=(
            "Path to the README.md that contains the tool link list "
            "(default auto-detected: ../kohstool/README.md)."
        ),
    )
    parser.add_argument(
        "--max-new",
        type=int,
        default=1,
        help="Process up to N new tools or attempt up to N broken entries (default: 1).",
    )
    parser.add_argument(
        "--heuristic",
        action="store_true",
        help="Generate guide/tags/platform without calling the LLM (use heuristics).",
    )
    parser.add_argument(
        "--no-fetch",
        action="store_true",
        help="Skip fetching page text via Jina Reader (guide generated from name/url only).",
    )
    mode_group.add_argument(
        "--retry-broken",
        action="store_true",
        help=(
            "Re-fetch and re-generate entries whose guide markdown file is "
            "missing or below MIN_GUIDE_BYTES. Use --max-new to control how "
            "many broken entries to retry per run."
        ),
    )
    args = parser.parse_args(argv)

    env_dry_run = os.getenv("TOOL_GUIDE_DRY_RUN", "").lower() in ("1", "true", "yes")
    if env_dry_run:
        args.dry_run = True

    return args


def main(argv=None) -> None:
    config.configure_logging()
    args = parse_args(argv)
    options = RunOptions(
        backfill=args.backfill,
        dry_run=args.dry_run,
        archive=not args.no_archive,
        collection_readme_path=Path(args.collection_readme),
        max_new=max(0, int(args.max_new)),
        heuristic=bool(args.heuristic),
        fetch=not bool(args.no_fetch),
        retry_broken=bool(args.retry_broken),
    )
    process_tools(options)
