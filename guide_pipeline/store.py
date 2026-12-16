"""Persistence of the catalogue: data.json, guide files and guide URLs.

Two representations of a guide page exist and must not be confused:

- the **file path** on disk, whose name may contain non-ASCII characters
  (e.g. ``2026-05-11-小遥账单.md``);
- the **URL** that points at the file in the guide repository, whose path
  is percent-encoded (e.g. ``2026-05-11-%E5%B0%8F%E9%81%A5...md``).

Both are derived from the same entry, so they can never drift apart.
"""

import json
import logging
import os
import re
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Iterable, List, Optional, Tuple
from urllib.parse import quote, unquote

from . import config
from .markdown import (
    extract_tldr_from_markdown,
    repair_guide_markdown_file,
    split_guide_sections,
)
from .models import ToolGuideEntry
from .normalize import (
    canonicalize_tool_name,
    normalize_categories,
    normalize_http_url,
    normalize_platforms,
    normalize_tags,
    normalize_url_for_match,
    slugify,
)


# -- guide repository location ----------------------------------------------
def _read_git_remote_origin_url(repo_root: Path) -> Optional[str]:
    config_path = repo_root / ".git" / "config"
    if not config_path.exists():
        return None

    try:
        content = config_path.read_text(encoding="utf-8", errors="ignore")
    except Exception:  # noqa: BLE001
        return None

    in_origin = False
    for raw_line in content.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or line.startswith(";"):
            continue
        if line.startswith("[") and line.endswith("]"):
            in_origin = line.lower() == '[remote "origin"]'
            continue
        if in_origin and line.lower().startswith("url") and "=" in line:
            return line.split("=", 1)[1].strip()
    return None


def _parse_github_owner_repo(remote_url: str) -> Optional[str]:
    if not remote_url:
        return None
    url = remote_url.strip()

    # git@github.com:owner/repo.git
    if url.startswith("git@github.com:"):
        slug = url.split(":", 1)[1].strip()
        if slug.endswith(".git"):
            slug = slug[:-4]
        return slug if "/" in slug else None

    # https://github.com/owner/repo(.git)
    if re.match(r"^https?://github\.com/", url, flags=re.IGNORECASE):
        slug = re.sub(r"^https?://github\.com/", "", url, flags=re.IGNORECASE).strip(
            "/"
        )
        if slug.endswith(".git"):
            slug = slug[:-4]
        parts = slug.split("/")
        if len(parts) >= 2:
            return "/".join(parts[:2])
        return None

    return None


@lru_cache(maxsize=1)
def _get_guide_repo_slug() -> Optional[str]:
    env_slug = os.getenv("GUIDE_GITHUB_REPO", "").strip()
    if env_slug:
        parsed = _parse_github_owner_repo(env_slug)
        return parsed or env_slug

    origin = _read_git_remote_origin_url(config.REPO_ROOT)
    return _parse_github_owner_repo(origin or "")


@lru_cache(maxsize=1)
def _get_guide_repo_ref() -> str:
    return os.getenv("GUIDE_GITHUB_REF", "main").strip() or "main"


# -- guide file paths --------------------------------------------------------
def guide_filename_for(name: str, timestamp: int, guide_filename: str = "") -> str:
    """Return the file name of a guide page, without any directory part."""
    if guide_filename:
        if (
            not isinstance(guide_filename, str)
            or "/" in guide_filename
            or "\\" in guide_filename
            or not guide_filename.endswith(".md")
            or guide_filename in (".", "..")
        ):
            raise ValueError(f"Invalid guide filename: {guide_filename!r}")
        return guide_filename

    date_str = datetime.fromtimestamp(timestamp, tz=timezone.utc).strftime("%Y-%m-%d")
    return f"{date_str}-{slugify(name)}.md"


def get_guide_file_path(
    name: str,
    timestamp: int,
    month: Optional[str] = None,
    in_readme_md: bool = False,
    guide_filename: str = "",
) -> Path:
    """Return the path of a guide page.

    With ``in_readme_md=True`` the returned path is relative to the
    repository root and percent-encoded, so it can be used as a link.
    Otherwise it is the absolute path of the file on disk.
    """
    filename = guide_filename_for(name, timestamp, guide_filename)
    if month is None:
        month = datetime.fromtimestamp(timestamp, tz=timezone.utc).strftime("%Y%m")

    if in_readme_md:
        return Path(month) / quote(filename)
    return config.SUMMARY_ROOT / month / filename


def guide_path_from_url(url: str) -> Optional[Path]:
    """Resolve a guide blob URL back to the file path on disk.

    The URL path is percent-encoded; the file on disk is not.
    """
    if not url:
        return None
    match = re.search(r"/blob/[^/]+/(.+)$", url)
    if not match:
        return None
    relative = unquote(match.group(1))
    return config.SUMMARY_ROOT / relative


def build_guide_markdown_blob_url(entry: ToolGuideEntry) -> str:
    """Build the GitHub blob URL for the guide page of an entry.

    Returns an empty string when the repository cannot be identified,
    for instance outside a git checkout, so a caller never replaces a
    stored URL with a bare relative path.
    """
    rel_path = get_guide_file_path(
        name=entry.name,
        timestamp=entry.timestamp,
        month=entry.month,
        in_readme_md=True,
        guide_filename=entry.guide_filename,
    ).as_posix()

    repo_slug = _get_guide_repo_slug()
    if not repo_slug:
        logging.warning(
            "Could not detect GitHub repo slug for guide; set GUIDE_GITHUB_REPO=owner/repo."
        )
        return ""
    ref = _get_guide_repo_ref()
    return f"https://github.com/{repo_slug}/blob/{ref}/{rel_path}"


def _replace_guide_path(url: str, rel_path: str) -> str:
    """Return the given blob URL with its path replaced."""
    match = re.match(r"^(https?://github\.com/[^/]+/[^/]+/blob/[^/]+)/.*$", url)
    if not match:
        return ""
    return f"{match.group(1)}/{rel_path}"


def refresh_guide_markdown_url(entry: ToolGuideEntry) -> bool:
    """Point the entry at its guide page. Returns True when it changed.

    When the repository cannot be identified the origin of the URL that
    is already stored is reused, so a run outside a git checkout still
    updates the path instead of downgrading the URL to a bare relative
    path.
    """
    rel_path = get_guide_file_path(
        name=entry.name,
        timestamp=entry.timestamp,
        month=entry.month,
        in_readme_md=True,
        guide_filename=entry.guide_filename,
    ).as_posix()

    repo_slug = _get_guide_repo_slug()
    if repo_slug:
        url = f"https://github.com/{repo_slug}/blob/{_get_guide_repo_ref()}/{rel_path}"
    else:
        url = _replace_guide_path(entry.guide_markdown or "", rel_path)

    if not url or url == (entry.guide_markdown or ""):
        return False
    entry.guide_markdown = url
    return True


def normalize_guide_markdown_url(value: str) -> str:
    """Normalize a cached guide_markdown value.

    - Drops older cached full markdown content.
    - Keeps full blob URLs.
    - Upgrades repo-relative paths to full blob URLs when possible.
    """
    if not isinstance(value, str):
        return ""
    text = value.strip()
    if not text:
        return ""

    # Legacy: stored markdown content.
    if "\n" in text or text.lstrip().startswith("# "):
        return ""

    if re.match(r"^https?://github\.com/[^/]+/[^/]+/blob/[^/]+/.+", text):
        return text

    # Treat it as a repo-relative path.
    repo_slug = _get_guide_repo_slug()
    if not repo_slug:
        return text
    ref = _get_guide_repo_ref()
    rel_path = text.lstrip("/")
    return f"https://github.com/{repo_slug}/blob/{ref}/{rel_path}"


# -- data.json ---------------------------------------------------------------
def load_entries() -> List[ToolGuideEntry]:
    """Read the catalogue from data.json."""
    data_path = config.DATA_PATH
    if not data_path.exists():
        logging.info(
            "No data.json found at %s, starting with empty dataset.", data_path
        )
        return []

    with data_path.open("r", encoding="utf-8") as handle:
        raw_entries = json.load(handle)

    entries: List[ToolGuideEntry] = []
    for payload in raw_entries:
        entry = ToolGuideEntry.from_dict(payload)
        entry.name = canonicalize_tool_name(entry.name)
        entry.url = normalize_url_for_match(entry.url)
        entry.tags = normalize_tags(entry.tags, max_count=5)
        entry.categories = normalize_categories(entry.categories, max_count=3)
        entry.platform = normalize_platforms(entry.platform)
        entries.append(entry)
    return entries


def save_entries(entries: Iterable[ToolGuideEntry], dry_run: bool = False) -> None:
    """Write the catalogue back to data.json."""
    normalized_entries: List[ToolGuideEntry] = []
    for entry in entries:
        entry.name = canonicalize_tool_name(entry.name)
        entry.tags = normalize_tags(entry.tags, max_count=5)
        entry.categories = normalize_categories(entry.categories, max_count=3)
        entry.platform = normalize_platforms(entry.platform)
        entry.tldr = (entry.tldr or "").strip()
        entry.guide_markdown = normalize_guide_markdown_url(entry.guide_markdown or "")
        normalized_entries.append(entry)

    payload = [entry.to_dict() for entry in normalized_entries]
    if dry_run:
        logging.info(
            "Dry-run: would write %s with %d entries.", config.DATA_PATH, len(payload)
        )
        return
    serialized = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    write_text_file(config.DATA_PATH, serialized, dry_run=False)


def write_text_file(path: Path, content: str, dry_run: bool = False) -> None:
    """Write a file, skipping the write when the content is unchanged."""
    if dry_run:
        logging.info(
            "Dry-run: would write %s (%d bytes)", path, len(content.encode("utf-8"))
        )
        return

    # Avoid unnecessary disk writes when content is unchanged.
    if path.exists():
        try:
            existing = path.read_text(encoding="utf-8")
            if existing == content:
                return
        except Exception:  # noqa: BLE001
            pass

    ensure_directory(path.parent, dry_run=False)
    with path.open("w", encoding="utf-8") as handle:
        handle.write(content)


def ensure_directory(path: Path, dry_run: bool = False) -> None:
    if dry_run:
        logging.info("Dry-run: would ensure directory %s", path)
        return
    path.mkdir(parents=True, exist_ok=True)


# -- entry maintenance -------------------------------------------------------
def hydrate_entry_cached_fields_from_file(
    entry: ToolGuideEntry, dry_run: bool = False
) -> bool:
    """Fill in the cached fields of an entry from its guide page.

    The TL;DR and the application scenarios are read back from the guide
    page so that data.json stays the single source of truth for the site.
    Returns True if the entry changed.
    """
    guide_path = get_guide_file_path(
        name=entry.name,
        timestamp=entry.timestamp,
        month=entry.month,
        in_readme_md=False,
        guide_filename=entry.guide_filename,
    )
    if not guide_path.exists():
        return False

    changed = False

    if refresh_guide_markdown_url(entry):
        changed = True

    # TL;DR extraction is relatively expensive (file read + parsing). Only
    # hydrate from disk when it is missing in the cached entry.
    if not (entry.tldr or "").strip():
        extracted_tldr = extract_tldr_from_markdown(str(guide_path))
        extracted_tldr = (extracted_tldr or "").strip()
        if extracted_tldr and extracted_tldr != (entry.tldr or ""):
            entry.tldr = extracted_tldr
            changed = True

    # The scenarios power the site's keyword search. They are stored in
    # data.json so the site never has to fetch the guide pages itself.
    if not entry.scenarios:
        _, scenarios = split_guide_sections(
            guide_path.read_text(encoding="utf-8")
        )
        if scenarios:
            entry.scenarios = scenarios
            changed = True

    if changed and dry_run:
        logging.info(
            "Dry-run: would update cached tldr/guide_markdown for %s", entry.name
        )

    return changed


def find_existing_guide_by_url(month: str, url: str, timestamp: int) -> Optional[Path]:
    """Locate an existing guide page by matching its URL line.

    Used for migration when tool names change (and thus file names change).
    """
    month_dir = config.SUMMARY_ROOT / month
    if not month_dir.exists():
        return None

    date_str = datetime.fromtimestamp(timestamp, tz=timezone.utc).strftime("%Y-%m-%d")
    candidates = list(month_dir.glob(f"{date_str}-*.md"))

    normalized = normalize_http_url(url)
    for candidate in candidates:
        if candidate.name == "monthly-index.md":
            continue
        try:
            with candidate.open("r", encoding="utf-8") as handle:
                # Only need the header area.
                head = handle.read(4096)
        except Exception:  # noqa: BLE001
            continue
        if f"- URL: {normalized}" in head:
            return candidate

    return None


def migrate_entry_name_and_file(entry: ToolGuideEntry, dry_run: bool = False) -> bool:
    """Rename a guide page when the canonical tool name changes.

    Returns True if any migration was performed for the entry.
    """
    from .markdown import rewrite_guide_name_in_markdown

    canonical = canonicalize_tool_name(entry.name)
    if not canonical or canonical == entry.name:
        return False

    old_name = entry.name
    entry.name = canonical

    new_path = get_guide_file_path(
        name=entry.name,
        timestamp=entry.timestamp,
        month=entry.month,
        in_readme_md=False,
    )

    # If the file already exists under the new name, no need to rename.
    if new_path.exists():
        rewrite_guide_name_in_markdown(
            new_path, old_name=old_name, new_name=entry.name, dry_run=dry_run
        )
        logging.info(
            "Migrated name '%s' -> '%s' (file already in place)", old_name, entry.name
        )
        return True

    existing = find_existing_guide_by_url(entry.month, entry.url, entry.timestamp)
    if existing is None:
        logging.warning(
            "Migrated name '%s' -> '%s' but could not locate existing guide file for url=%s",
            old_name,
            entry.name,
            entry.url,
        )
        return True

    if dry_run:
        logging.info("Dry-run: would rename %s -> %s", existing, new_path)
        return True

    ensure_directory(new_path.parent, dry_run=False)
    existing.rename(new_path)
    logging.info("Renamed guide file %s -> %s", existing.name, new_path.name)
    rewrite_guide_name_in_markdown(
        new_path, old_name=old_name, new_name=entry.name, dry_run=False
    )
    return True


def repair_guide_metadata(
    entry: ToolGuideEntry, dry_run: bool = False
) -> bool:
    """Repair the metadata header of the guide page of an entry."""
    guide_path = get_guide_file_path(
        name=entry.name,
        timestamp=entry.timestamp,
        month=entry.month,
        in_readme_md=False,
        guide_filename=entry.guide_filename,
    )
    if not guide_path.exists():
        return False
    return repair_guide_markdown_file(
        guide_path,
        tool_name=entry.name,
        categories=entry.categories,
        platforms=entry.platform,
        dry_run=dry_run,
    )


def find_broken_entries(
    entries: Iterable[ToolGuideEntry],
    min_bytes: int = config.MIN_GUIDE_BYTES,
) -> List[ToolGuideEntry]:
    """Return entries whose guide page is missing or too small.

    "Too small" means the file is below `min_bytes` bytes — typically a sign
    that the original fetch failed and the LLM call hallucinated a
    near-empty guide from the tool name + URL alone. Used by --retry-broken
    to find candidates that need re-ingestion. Entries are returned in the
    same order they appeared in `entries` so retries are deterministic.
    """
    broken: List[ToolGuideEntry] = []
    for entry in entries:
        guide_path = get_guide_file_path(
            name=entry.name, timestamp=entry.timestamp, month=entry.month,
            guide_filename=entry.guide_filename,
        )
        size = guide_path.stat().st_size if guide_path.exists() else 0
        if size < min_bytes:
            logging.info(
                "Broken entry detected: %s -> %s (%dB)",
                entry.name,
                guide_path,
                size,
            )
            broken.append(entry)
    return broken


# -- skipped links ------------------------------------------------------------
def load_skipped() -> dict:
    """Read the record of links that could not be processed."""
    path = config.SKIPPED_PATH
    if not path.exists():
        return {}
    try:
        with path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except Exception:  # noqa: BLE001
        logging.warning("Could not read %s; starting with an empty record.", path)
        return {}
    return payload if isinstance(payload, dict) else {}


def save_skipped(skipped: dict) -> None:
    """Write the record of links that could not be processed."""
    serialized = json.dumps(skipped, indent=2, ensure_ascii=False, sort_keys=True) + "\n"
    write_text_file(config.SKIPPED_PATH, serialized, dry_run=False)


def record_skip(skipped: dict, url: str, name: str, reason: str) -> bool:
    """Record a failed link and return True when it should be skipped for good."""
    entry = skipped.get(url) or {"name": name, "attempts": 0}
    entry["attempts"] = int(entry.get("attempts", 0)) + 1
    entry["name"] = name
    entry["reason"] = reason
    entry["last_attempt_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    skipped[url] = entry
    if int(entry["attempts"]) >= config.MAX_SKIP_ATTEMPTS:
        logging.warning(
            "Skipping %s permanently after %d failed attempts (%s)",
            name,
            entry["attempts"],
            reason,
        )
        return True
    logging.warning(
        "Link %s failed (attempt %d/%d): %s",
        name,
        entry["attempts"],
        config.MAX_SKIP_ATTEMPTS,
        reason,
    )
    return False


def is_permanently_skipped(skipped: dict, url: str) -> bool:
    """Return True when a link has already failed too many times."""
    entry = skipped.get(url)
    if not entry:
        return False
    return int(entry.get("attempts", 0)) >= config.MAX_SKIP_ATTEMPTS
