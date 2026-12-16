#!/usr/bin/env python3
"""Rename a catalogue entry and its guide page.

Used to disambiguate two tools that share a name (e.g. two different
products both called "fresh"). The upstream README is the source of truth
for the display name, so it is updated too.

Usage: python rename_entry.py --url <url> --new-name <name> [--readme <path>]
"""

import argparse
import json
import re
import sys
from pathlib import Path

from guide_pipeline import config
from guide_pipeline.markdown import rewrite_guide_name_in_markdown
from guide_pipeline.normalize import canonicalize_tool_name
from guide_pipeline.store import (
    build_guide_markdown_blob_url,
    get_guide_file_path,
    guide_filename_for,
    load_entries,
    save_entries,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True, help="URL of the entry to rename")
    parser.add_argument("--new-name", required=True, help="New display name")
    parser.add_argument(
        "--readme", help="Path to the collection README to update as well"
    )
    args = parser.parse_args()

    new_name = canonicalize_tool_name(args.new_name)
    if not new_name:
        print("--new-name normalizes to an empty name", file=sys.stderr)
        return 1

    entries = load_entries()
    matches = [e for e in entries if e.url.strip().lower() == args.url.strip().lower()]
    if len(matches) != 1:
        print(f"expected exactly one entry for {args.url}, found {len(matches)}", file=sys.stderr)
        return 1

    entry = matches[0]
    old_name = entry.name
    if old_name == new_name:
        print(f"'{old_name}' already has that name; nothing to do")
        return 0

    # The guide page file follows the name, so it is renamed alongside.
    old_path = get_guide_file_path(
        name=entry.name,
        timestamp=entry.timestamp,
        month=entry.month,
        guide_filename=entry.guide_filename,
    )
    new_filename = guide_filename_for(new_name, entry.timestamp)
    new_path = get_guide_file_path(
        name=new_name,
        timestamp=entry.timestamp,
        month=entry.month,
        guide_filename=new_filename,
    )

    if not old_path.exists():
        print(f"guide page not found: {old_path}", file=sys.stderr)
        return 1
    if new_path.exists():
        print(f"target guide page already exists: {new_path}", file=sys.stderr)
        return 1

    old_path.rename(new_path)
    rewrite_guide_name_in_markdown(new_path, old_name=old_name, new_name=new_name)

    entry.name = new_name
    entry.guide_markdown = build_guide_markdown_blob_url(entry)

    save_entries(entries)
    print(f"renamed '{old_name}' -> '{new_name}'")
    print(f"  guide page: {old_path.name} -> {new_path.name}")
    print(f"  url: {entry.guide_markdown}")

    if args.readme:
        readme_path = Path(args.readme)
        text = readme_path.read_text(encoding="utf-8")
        lines = text.split("\n")
        changed = 0
        for index, line in enumerate(lines):
            if args.url not in line:
                continue
            # Replace only the link text, keeping the URL and any
            # trailing description untouched.
            match = re.search(r"\[([^\]]*)\]\(", line)
            if not match:
                print(f"could not parse the link on line {index + 1}", file=sys.stderr)
                return 1
            start, end = match.span(1)
            lines[index] = line[:start] + new_name + line[end:]
            changed += 1
        if changed != 1:
            print(f"expected 1 README line for {args.url}, found {changed}", file=sys.stderr)
            return 1
        readme_path.write_text("\n".join(lines), encoding="utf-8")
        print(f"  readme: {readme_path} updated")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
