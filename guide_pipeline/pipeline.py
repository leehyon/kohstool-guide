"""Orchestration of a pipeline run."""

import hashlib
import json
import logging
import re
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

from . import config
from .indexes import (
    build_root_readme,
    collect_tldrs,
    group_entries_by_month,
    write_monthly_indexes,
)
from .markdown import build_guide_markdown
from .models import IngestionResult, RunOptions, ToolGuideEntry
from .normalize import (
    canonicalize_tool_name,
    normalize_categories,
    normalize_http_url,
    normalize_platforms,
    normalize_tags,
    normalize_url_for_match,
)
from .sources import (
    generate_tool_guide_with_options,
    get_text_content,
    requests,
    submit_to_wayback_machine,
    _get_wayback_queue,
)
from .store import (
    build_guide_markdown_blob_url,
    get_guide_file_path,
    hydrate_entry_cached_fields_from_file,
    is_permanently_skipped,
    load_entries,
    load_skipped,
    migrate_entry_name_and_file,
    record_skip,
    repair_guide_metadata,
    save_entries,
    save_skipped,
    write_text_file,
)


# -- collection README -------------------------------------------------------
def get_default_collection_readme_path() -> Path:
    candidates = [
        config.REPO_ROOT / config.TOOL_REPO_NAME / "README.md",
        config.REPO_ROOT.parent / config.TOOL_REPO_NAME / "README.md",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def read_tool_collection_lines(collection_readme_path: Path) -> List[str]:
    if not collection_readme_path.exists():
        logging.warning(
            "'%s' not found; skipping new tool ingestion.",
            collection_readme_path,
        )
        return []
    with collection_readme_path.open("r", encoding="utf-8") as handle:
        return handle.readlines()


def extract_tool_links(lines: Iterable[str]) -> List[Tuple[str, str]]:
    """Extract (name, url) pairs from the collection README.

    Supported format: ``- [Name](URL)``.
    """
    results: List[Tuple[str, str]] = []
    seen: set[Tuple[str, str]] = set()

    started = False
    for line in lines:
        stripped = line.strip()
        # Tool links appear as a list at the top, followed by an "About"
        # section. Once we hit a heading after starting to collect links,
        # stop to avoid pulling unrelated links.
        if started and re.match(r"^#{1,6}\s+", stripped):
            break

        match = re.search(r"-\s*\[(.*?)\]\((.*?)\)", line)
        if not match:
            continue
        name, url = match.groups()
        name = canonicalize_tool_name(name)
        url = normalize_url_for_match(url)
        if not name or not url:
            continue
        started = True
        pair = (name, url)
        if pair in seen:
            continue
        seen.add(pair)
        results.append(pair)

    return results


def find_next_tool_to_process(
    tool_pairs: Iterable[Tuple[str, str]],
    processed_urls: Iterable[str],
    skipped_urls: Optional[Iterable[str]] = None,
) -> Optional[Tuple[str, str]]:
    """Return the first link that still needs a guide.

    Links that failed repeatedly are skipped so a single unreachable URL
    does not block every tool behind it.
    """
    processed = {normalize_url_for_match(url) for url in processed_urls}
    skipped = {normalize_url_for_match(url) for url in (skipped_urls or [])}
    for name, url in tool_pairs:
        normalized_url = normalize_url_for_match(url)
        if normalized_url in processed:
            continue
        if normalized_url in skipped:
            continue
        return name, normalized_url
    return None


# -- ingestion ---------------------------------------------------------------
def assign_unique_guide_path(
    result: IngestionResult, entries: Iterable[ToolGuideEntry]
) -> None:
    """Give a guide page a file name that does not collide with an existing one."""
    occupied = {
        str(
            get_guide_file_path(
                name=entry.name, timestamp=entry.timestamp, month=entry.month,
                guide_filename=entry.guide_filename,
            )
        ).casefold()
        for entry in entries
    }
    original = result.guide_path
    if str(original).casefold() not in occupied and not original.exists():
        return

    suffix = hashlib.sha256(result.entry.url.encode("utf-8")).hexdigest()[:12]
    attempt = 0
    while True:
        extra = f"-{attempt}" if attempt else ""
        filename = f"{original.stem}-{suffix}{extra}{original.suffix}"
        candidate = original.with_name(filename)
        if str(candidate).casefold() not in occupied and not candidate.exists():
            result.entry.guide_filename = filename
            result.guide_path = candidate
            result.entry.guide_markdown = build_guide_markdown_blob_url(result.entry)
            logging.info("Guide filename collision; using %s", candidate)
            return
        attempt += 1


def ingest_tool(
    name: str,
    url: str,
    archive: bool,
    heuristic: bool,
    fetch: bool,
) -> IngestionResult:
    """Fetch a page and build its guide page."""
    name = canonicalize_tool_name(name)
    url = normalize_http_url(url)

    # Wayback submission is network-bound and independent of guide generation.
    # Queue it to a single daemon worker so slow archive.org responses do not
    # block ingestion or process shutdown.
    if archive:
        try:
            _get_wayback_queue().put_nowait(url)
        except Exception as error:  # noqa: BLE001
            logging.warning("Failed to schedule wayback submission: %s", error)

    page_text = ""
    if fetch:
        try:
            page_text = get_text_content(url)
        except Exception as error:  # noqa: BLE001
            # When fetch was requested, a fetch failure must abort ingestion.
            # Falling back to empty page_text silently produces a near-empty
            # TL;DR / guide (the LLM call hallucinates from name+url alone)
            # and ships a broken entry to data.json + downstream tools repo.
            # Re-raise so the workflow fails loudly and the next run can retry.
            raise RuntimeError(
                f"Aborting ingestion of {name}: failed to fetch page content "
                f"for {url}: {error}"
            ) from error

        # Defensive fail-fast: even if a future refactor accidentally
        # swallows fetch exceptions and returns empty content, never continue
        # to AI generation with blank page_text.
        if not (page_text or "").strip():
            raise RuntimeError(
                f"Aborting ingestion of {name}: empty page content fetched for {url}"
            )

    guide = generate_tool_guide_with_options(
        name, url, page_text, heuristic=heuristic
    )

    timestamp = int(datetime.now(timezone.utc).timestamp())
    month = datetime.fromtimestamp(timestamp, tz=timezone.utc).strftime("%Y%m")

    entry = ToolGuideEntry(
        month=month,
        name=name,
        url=url,
        timestamp=timestamp,
        tags=normalize_tags(guide.tags, max_count=5),
        categories=normalize_categories(guide.categories, max_count=3),
        platform=normalize_platforms(guide.platform),
        tldr=(guide.tldr or "").strip(),
        scenarios=list(guide.scenarios),
    )
    guide_path = get_guide_file_path(name=name, timestamp=timestamp, month=month)
    markdown = build_guide_markdown(
        name=name,
        url=url,
        tldr=guide.tldr,
        scenarios=guide.scenarios,
        pain_points=guide.pain_points,
        design_principles=guide.design_principles,
        categories=guide.categories,
        similar_tools=guide.similar_tools,
        tags=normalize_tags(guide.tags, max_count=5),
        platform=normalize_platforms(guide.platform),
    )

    entry.guide_markdown = build_guide_markdown_blob_url(entry)
    return IngestionResult(
        entry=entry, guide_markdown=markdown, guide_path=guide_path, tldr=guide.tldr
    )


def retry_entry(entry: ToolGuideEntry) -> IngestionResult:
    """Re-fetch an existing guide without writing until the retry batch succeeds."""
    page_text = get_text_content(entry.url)
    guide = generate_tool_guide_with_options(
        entry.name, entry.url, page_text, heuristic=False
    )
    guide_path = get_guide_file_path(
        name=entry.name, timestamp=entry.timestamp, month=entry.month,
        guide_filename=entry.guide_filename,
    )
    markdown = build_guide_markdown(
        name=entry.name,
        url=entry.url,
        tldr=guide.tldr,
        scenarios=guide.scenarios,
        pain_points=guide.pain_points,
        design_principles=guide.design_principles,
        categories=guide.categories,
        similar_tools=guide.similar_tools,
        tags=normalize_tags(guide.tags, max_count=5),
        platform=normalize_platforms(guide.platform),
    )
    updated = replace(
        entry,
        tags=normalize_tags(guide.tags, max_count=5),
        categories=normalize_categories(guide.categories, max_count=3),
        platform=normalize_platforms(guide.platform),
        tldr=(guide.tldr or "").strip(),
        scenarios=list(guide.scenarios),
    )
    updated.guide_markdown = build_guide_markdown_blob_url(updated)
    return IngestionResult(updated, markdown, guide_path, updated.tldr)


# -- run manifest ------------------------------------------------------------
def write_last_run_manifest(guide_paths: Iterable[Path]) -> None:
    """Record the guide files this run produced.

    The workflow validation step reads this to gate only on fresh entries,
    so stale broken entries from earlier runs do not block the workflow.
    Writing it even when the list is empty lets the validator distinguish
    "no new entries this run" (an empty list) from "manifest missing" (the
    file does not exist).
    """
    paths = [str(p) for p in guide_paths]
    payload = {
        "written_at": int(datetime.now(timezone.utc).timestamp()),
        "guide_paths": paths,
    }
    serialized = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    write_text_file(config.LAST_RUN_MANIFEST_PATH, serialized, dry_run=False)
    logging.info(
        "Wrote last-run manifest with %d guide path(s) to %s",
        len(paths),
        config.LAST_RUN_MANIFEST_PATH,
    )


# -- the run -----------------------------------------------------------------
def process_tools(options: RunOptions) -> None:
    """Run the pipeline once."""
    backfill = options.backfill
    dry_run = options.dry_run
    archive = options.archive
    collection_readme_path = options.collection_readme_path
    max_new = options.max_new
    heuristic = options.heuristic
    fetch = options.fetch
    retry_broken = options.retry_broken

    try:
        same_readme = (
            collection_readme_path.resolve() == config.SUMMARY_README_PATH.resolve()
        )
    except Exception:  # noqa: BLE001
        same_readme = collection_readme_path == config.SUMMARY_README_PATH

    if same_readme and not (dry_run or backfill):
        raise ValueError(
            "collection README path points to the same file as output README.md. "
            "Refusing to overwrite the source list. Use --dry-run/--backfill or point "
            "--collection-readme to a different file (e.g. ../kohstool/README.md)."
        )

    logging.info("Collection README: %s", collection_readme_path)

    entries = load_entries()
    skipped = load_skipped()

    migrated_any = False
    repaired_any = False
    hydrated_any = False
    for entry in entries:
        if migrate_entry_name_and_file(entry, dry_run=dry_run):
            migrated_any = True

        # Even if names are already canonical, keep guide markdown titles consistent.
        if repair_guide_metadata(entry, dry_run=dry_run):
            repaired_any = True

        # Hydrate cached fields (tldr/guide_markdown) from disk so data.json can be
        # used for downstream processing without re-reading guide files.
        if hydrate_entry_cached_fields_from_file(entry, dry_run=dry_run):
            hydrated_any = True

    processed_urls = [entry.url for entry in entries]

    overrides: Dict[tuple, str] = {}

    tool_lines = read_tool_collection_lines(collection_readme_path)
    tool_pairs = extract_tool_links(tool_lines)

    # Paths of guide markdown files written in this run. Initialized outside
    # the ingestion branch so write_last_run_manifest can always be called
    # even when no new tools were processed (backfill / dry-run / etc.).
    new_guide_paths: List[Path] = []
    if backfill:
        logging.info(
            "Backfill mode enabled; rebuilding indexes from existing data only."
        )
    elif dry_run:
        logging.info(
            "Dry-run mode enabled; will detect next tool but skip network calls and writes."
        )

        next_tool = find_next_tool_to_process(
            tool_pairs, processed_urls, skipped.keys()
        )
        if next_tool:
            name, url = next_tool
            logging.info(
                "Dry-run: next tool to process would be: %s (%s)",
                name,
                normalize_http_url(url),
            )
        else:
            logging.info("Dry-run: no new tools to process.")
    elif retry_broken:
        logging.info("Retry-broken mode enabled; re-fetching entries with empty guides.")
        from .store import find_broken_entries

        broken = find_broken_entries(entries, min_bytes=config.MIN_GUIDE_BYTES)
        if not broken:
            logging.info("No broken entries found; nothing to retry.")
        else:
            logging.info(
                "Found %d broken entr%s.",
                len(broken),
                "y" if len(broken) == 1 else "ies",
            )
            retried: List[Tuple[ToolGuideEntry, IngestionResult]] = []
            failures = []
            for entry in broken[:max_new]:
                logging.info("Retrying %s (%s)...", entry.name, entry.url)
                try:
                    retried.append((entry, retry_entry(entry)))
                except Exception as error:  # noqa: BLE001
                    failures.append(entry.name)
                    logging.error(
                        "Retry failed for %s: %s",
                        entry.name,
                        error,
                    )
            if failures:
                raise RuntimeError(
                    f"Failed to retry {len(failures)} broken entries: "
                    + ", ".join(failures)
                )
            for entry, result in retried:
                write_text_file(result.guide_path, result.guide_markdown)
                entry.tags = result.entry.tags
                entry.categories = result.entry.categories
                entry.platform = result.entry.platform
                entry.tldr = result.entry.tldr
                entry.guide_markdown = result.entry.guide_markdown
                entry.scenarios = result.entry.scenarios
                overrides[entry.identity()] = entry.tldr
                new_guide_paths.append(result.guide_path)
            if retried:
                logging.info(
                    "Retried %d broken entr%s.",
                    len(retried),
                    "y" if len(retried) == 1 else "ies",
                )
    elif requests is None:
        logging.warning(
            "requests dependency missing; cannot ingest new tools. "
            "Run with --backfill or install dependencies."
        )
    else:
        processed_count = 0
        while processed_count < max_new:
            next_tool = find_next_tool_to_process(
                tool_pairs, processed_urls, skipped.keys()
            )
            if not next_tool:
                break

            name, url = next_tool
            logging.info("Processing new tool: %s", name)
            try:
                ingestion_result = ingest_tool(
                    name,
                    url,
                    archive=archive,
                    heuristic=heuristic,
                    fetch=fetch,
                )
            except Exception as error:  # noqa: BLE001
                # A single unreachable link must not block the tools behind
                # it: record the failure and move on. The link is retried on
                # the next run until it fails often enough to be skipped.
                record_skip(skipped, url, name, str(error))
                logging.error(
                    "Ingestion failed for %s (%s): %s",
                    name,
                    url,
                    error,
                )
                processed_urls.append(url)
                continue

            assign_unique_guide_path(ingestion_result, entries)
            entries.append(ingestion_result.entry)
            processed_urls.append(ingestion_result.entry.url)
            processed_count += 1

            if dry_run:
                logging.info(
                    "Dry-run: skipping writes for %s", ingestion_result.guide_path
                )
            else:
                write_text_file(
                    ingestion_result.guide_path,
                    ingestion_result.guide_markdown,
                    dry_run=False,
                )
                new_guide_paths.append(ingestion_result.guide_path)

            # Ensure cached fields reflect what was written.
            ingestion_result.entry.guide_markdown = build_guide_markdown_blob_url(
                ingestion_result.entry
            )
            ingestion_result.entry.tldr = (ingestion_result.tldr or "").strip()

            overrides[ingestion_result.entry.identity()] = ingestion_result.tldr

        if processed_count == 0:
            logging.info("No new tools to process.")
        else:
            logging.info("Processed %d new tool(s).", processed_count)

    # Record the guide files written in this run so downstream workflow
    # validation can check only the freshly produced entries instead of
    # being blocked by stale broken entries from earlier buggy runs.
    # Always write — even when new_guide_paths is empty — so the validator
    # can distinguish "no new entries this run" from "missing file".
    if not dry_run:
        write_last_run_manifest(new_guide_paths)
        if skipped:
            save_skipped(skipped)

    if hydrated_any and not dry_run:
        logging.info("Cached TL;DR/guide markdown hydrated into entries.")

    save_entries(entries, dry_run=dry_run)

    grouped = group_entries_by_month(entries)
    tldr_lookup = collect_tldrs(entries, overrides=overrides)

    write_monthly_indexes(grouped, tldr_lookup, dry_run=dry_run)

    readme_content = build_root_readme(entries, grouped, tldr_lookup)
    write_text_file(config.SUMMARY_README_PATH, readme_content, dry_run=dry_run)

    # all_guide.md has been removed; delete legacy file if present.
    if config.ALL_GUIDE_PATH.exists():
        if dry_run:
            logging.info("Dry-run: would delete legacy %s", config.ALL_GUIDE_PATH)
        else:
            try:
                config.ALL_GUIDE_PATH.unlink()
            except Exception as error:  # noqa: BLE001
                logging.warning(
                    "Failed to delete legacy %s: %s", config.ALL_GUIDE_PATH, error
                )

    if (migrated_any or repaired_any) and not dry_run:
        logging.info("Guide name repair completed; indexes regenerated.")

    if dry_run:
        logging.info("Dry-run complete; no files were written.")
