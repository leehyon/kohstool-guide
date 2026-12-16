"""Normalization of tool names, URLs, tags, categories and platforms.

Every value that ends up in ``data.json`` passes through this module, so
the vocabulary of the catalogue stays closed and predictable.
"""

import re
from typing import Iterable, List, Tuple

from . import config


def slugify(text: str) -> str:
    """Turn a display name into a filesystem-safe slug.

    Non-ASCII characters are preserved: guide pages for Chinese tool names
    keep a readable name, and the guide URLs percent-encode them.
    """
    invalid_fs_chars: str = '/\\:*?"<>|'
    return re.sub(
        r"[" + re.escape(invalid_fs_chars) + r"\s]+", "-", text.lower()
    ).strip("-")


def canonicalize_tool_name(raw_name: str) -> str:
    """Normalize a tool display name to a short tool name.

    Examples:
    - "MrRSS - Modern Cross-platform RSS Reader" -> "MrRSS"
    - "mgunyho/tere: Terminal file explorer" -> "tere"
    - "owner/repo" -> "repo"
    """
    name = (raw_name or "").strip()
    if not name:
        return name

    # Common patterns: "Name - Description" or "Name — Description"
    for sep in (" - ", " — ", " – "):
        if sep in name:
            name = name.split(sep, 1)[0].strip()
            break

    # Repo style: "owner/repo: something"
    if ":" in name:
        name = name.split(":", 1)[0].strip()

    # Repo style: "owner/repo" -> "repo"
    if "/" in name:
        name = name.rsplit("/", 1)[-1].strip()

    # Remove trailing parenthetical qualifiers: "Foo (Beta)" -> "Foo"
    name = re.sub(r"\s*\([^)]*\)\s*$", "", name).strip()
    return name


def normalize_http_url(url: str) -> str:
    url = url.strip()
    if not url:
        raise ValueError("URL is empty")
    if re.match(r"^https?://", url, flags=re.IGNORECASE):
        return url
    return f"https://{url}"


def normalize_url_for_match(url: str) -> str:
    """Best-effort URL normalization for de-duplication/matching."""
    try:
        return normalize_http_url(url)
    except Exception:  # noqa: BLE001
        return (url or "").strip()


def normalize_categories(categories: Iterable[str], max_count: int = 3) -> List[str]:
    """Keep only known categories, deduplicated, in canonical order."""
    cleaned: List[str] = []
    seen: set[str] = set()
    canonical_by_lower = {choice.lower(): choice for choice in config.CATEGORY_CHOICES}
    aliases = {
        "knowledge": "Knowledge Management",
        "knowledge base": "Knowledge Management",
        "note-taking": "Knowledge Management",
        "notes": "Knowledge Management",
        "rss": "Reading & Information",
        "reader": "Reading & Information",
        "reading": "Reading & Information",
        "text expansion": "Text Input & Writing",
        "text expander": "Text Input & Writing",
        "writing": "Text Input & Writing",
        "terminal": "Developer Tools",
        "cli": "Developer Tools",
        "dev": "Developer Tools",
        "developer": "Developer Tools",
        "file manager": "File Management",
        "files": "File Management",
        "system": "System & Automation",
        "automation": "System & Automation",
        "chat": "Communication",
        "messaging": "Communication",
        "media": "Media & Creativity",
        "design": "Media & Creativity",
        "security": "Security & Privacy",
        "privacy": "Security & Privacy",
        "data": "Data & Analytics",
        "analytics": "Data & Analytics",
    }

    for item in categories:
        if not isinstance(item, str):
            continue
        value = item.strip()
        if not value:
            continue
        key = value.lower()
        canonical = canonical_by_lower.get(key) or canonical_by_lower.get(
            aliases.get(key, "").lower()
        )
        if not canonical:
            continue
        if canonical in seen:
            continue
        seen.add(canonical)
        cleaned.append(canonical)

    # Stable ordering, capped.
    ordered = [choice for choice in config.CATEGORY_CHOICES if choice in seen]
    return ordered[:max_count]


def _canonicalize_tag(tag: str) -> str:
    return "".join(ch.lower() for ch in tag if ch.isalnum())


def _is_similar(a: str, b: str, threshold: float = 0.8) -> bool:
    if not a or not b:
        return False
    len_a, len_b = len(a), len(b)
    if abs(len_a - len_b) > 2:
        return False
    a, b = (a, b) if len_a <= len_b else (b, a)
    len_b = len(a)
    matches = sum(1 for i in range(len(a)) if a[i] == b[i])
    return matches / len_b >= threshold


def normalize_tags(tags: Iterable[str], max_count: int = 5) -> List[str]:
    """Deduplicate near-identical tags and cap the list."""
    cleaned: List[str] = []
    seen_normalized: List[str] = []
    for tag in tags:
        if not isinstance(tag, str):
            continue
        value = tag.strip()
        if not value:
            continue
        normalized = _canonicalize_tag(value)
        is_duplicate = False
        for seen in seen_normalized:
            if _is_similar(normalized, seen):
                is_duplicate = True
                break
        if is_duplicate:
            continue
        seen_normalized.append(normalized)
        cleaned.append(value)
        if len(cleaned) >= max_count:
            break
    return cleaned


def normalize_platforms(platforms: Iterable[str]) -> List[str]:
    """Map platform names onto the closed vocabulary.

    Aliases such as "macOS" or "win" are folded onto their canonical
    spelling, and values outside the vocabulary are dropped so the site's
    platform facet only ever lists known platforms.

    The original order is preserved. Sorting by the vocabulary order would
    rewrite the array of every entry whenever the catalogue is reloaded,
    which turns an incremental update into a full-file rewrite. The site
    sorts its own facets by frequency, so the stored order carries no
    meaning for it.
    """
    cleaned: List[str] = []
    seen: set[str] = set()
    for platform in platforms:
        if not isinstance(platform, str):
            continue
        value = platform.strip()
        if not value:
            continue
        canonical = config.PLATFORM_ALIASES.get(value.lower())
        if not canonical:
            continue
        if canonical in seen:
            continue
        seen.add(canonical)
        cleaned.append(canonical)
    return cleaned
