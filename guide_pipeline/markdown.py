"""Construction, parsing and repair of the guide markdown pages."""

import logging
import re
from typing import List, Optional, Tuple

from . import config
from .normalize import normalize_categories, normalize_platforms

try:
    import mistune
except ImportError:  # pragma: no cover
    mistune = None  # type: ignore[assignment]


def build_guide_markdown(
    name: str,
    url: str,
    tldr: str,
    scenarios: List[str],
    pain_points: List[str],
    design_principles: List[str],
    categories: List[str],
    similar_tools: List[str],
    tags: List[str],
    platform: List[str],
) -> str:
    """Render a complete guide page."""
    from .normalize import normalize_http_url

    tag_line = f"- Tags: {', '.join(tags)}\n" if tags else ""
    normalized_categories = normalize_categories(categories, max_count=3)
    categories_line = (
        f"- Categories: {', '.join(normalized_categories)}\n"
        if normalized_categories
        else ""
    )
    platform_line = f"- Platform: {', '.join(platform)}\n" if platform else ""

    scenario_lines = (
        "\n".join(f"- {item}" for item in scenarios) if scenarios else "- _暂无_"
    )
    pain_lines = (
        "\n".join(f"- {item}" for item in pain_points) if pain_points else "- _暂无_"
    )
    principle_lines = (
        "\n".join(f"- {item}" for item in design_principles)
        if design_principles
        else "- _暂无_"
    )
    similar_lines = (
        "\n".join(f"- {item}" for item in similar_tools)
        if similar_tools
        else "- _暂无_"
    )

    return (
        f"# {name}\n"
        f"- URL: {normalize_http_url(url)}\n"
        f"- Added: {config.CURRENT_DATE_AND_TIME}\n"
        f"{tag_line}"
        f"{categories_line}"
        f"{platform_line}"
        "\n"
        "## TL;DR\n"
        f"{tldr}\n\n"
        "## 应用场景\n"
        f"{scenario_lines}\n\n"
        "## 用户痛点\n"
        f"{pain_lines}\n\n"
        "## 设计理念\n"
        f"{principle_lines}\n\n"
        "## 类似软件\n"
        f"{similar_lines}\n"
    )


def extract_tldr_from_markdown(file_path: str) -> str:
    """Read the TL;DR section out of a guide page."""

    def extract_tldr_with_regex(content: str) -> str:
        match = re.search(r"##\s*TL;DR\s+(.*?)\n##\s", content, re.DOTALL)
        if not match:
            match = re.search(r"##\s*TL;DR\s+(.*)", content, re.DOTALL)
        if not match:
            return ""
        extracted = match.group(1).strip()
        return re.sub(r"\s+", " ", extracted)

    try:
        with open(file_path, "r", encoding="utf-8") as handle:
            content = handle.read()
    except Exception as error:  # noqa: BLE001
        logging.warning("Could not read TL;DR from %s: %s", file_path, error)
        return ""

    if not content:
        return ""

    # Fast path: most guides follow a predictable structure and regex extraction
    # is much cheaper than building a full AST.
    fast = extract_tldr_with_regex(content)
    if fast:
        return fast

    if mistune is None:
        return ""

    try:
        markdown = _get_mistune_markdown_parser()
        if markdown is None:
            return ""
        ast = markdown(content)
    except Exception as error:  # noqa: BLE001
        logging.warning(
            "Mistune parsing failed for %s: %s. Falling back to regex parser.",
            file_path,
            error,
        )
        return extract_tldr_with_regex(content)

    tldr_content: List[str] = []
    found_tldr = False

    for token in ast:
        if token["type"] == "heading" and token.get("attrs", {}).get("level") == 2:
            if "TL;DR" in str(token.get("children", [])):
                found_tldr = True
                continue
            if found_tldr:
                break
        elif found_tldr and token["type"] == "paragraph":

            def extract_text(children):
                parts: List[str] = []
                for child in children:
                    if child["type"] == "text":
                        parts.append(child["raw"])
                    elif "children" in child:
                        parts.extend(extract_text(child["children"]))
                return parts

            text_parts = extract_text(token.get("children", []))
            tldr_content.append("".join(text_parts))

    if not tldr_content:
        return extract_tldr_with_regex(content)

    return "\n".join(tldr_content).strip()


def _get_mistune_markdown_parser():
    if mistune is None:
        return None
    try:
        return mistune.create_markdown(renderer=None)
    except Exception:  # noqa: BLE001
        return None


def _strip_name_prefix(line: str, name: str) -> str:
    """Remove a legacy "{name}:" / "{name}：" prefix from a TL;DR line."""
    for sep in ("：", ":"):
        prefix = f"{name}{sep}"
        if line.strip().startswith(prefix):
            leading_ws_match = re.match(r"^(\s*)", line)
            leading_ws = leading_ws_match.group(1) if leading_ws_match else ""
            rest = line.strip()[len(prefix) :].lstrip()
            return f"{leading_ws}{rest}" if rest else leading_ws
    return line


def repair_guide_markdown_file(
    path,
    tool_name: str,
    categories: List[str],
    platforms: List[str],
    dry_run: bool = False,
) -> bool:
    """Repair the metadata header of a guide page in a single pass.

    Fixes the H1 title, strips a legacy name prefix from the TL;DR, and
    rewrites the Categories and Platform lines so they match the catalogue
    entry.
    """
    normalized_categories = normalize_categories(categories, max_count=3)
    normalized_platforms = normalize_platforms(platforms)
    try:
        content = path.read_text(encoding="utf-8")
    except Exception:  # noqa: BLE001
        return False
    if not content:
        return False

    original = content
    lines = content.splitlines()

    # Title
    if lines and lines[0].startswith("# "):
        if lines[0] != f"# {tool_name}":
            lines[0] = f"# {tool_name}"

    # TL;DR prefix stripping (first non-empty line under TL;DR)
    new_lines: List[str] = []
    in_tldr = False
    tldr_fixed = False
    for line in lines:
        stripped = line.strip()
        if stripped.lower() == "## tl;dr":
            in_tldr = True
            new_lines.append(line)
            continue
        if in_tldr:
            if stripped.startswith("## ") and stripped.lower() != "## tl;dr":
                in_tldr = False
                new_lines.append(line)
                continue
            if not tldr_fixed and stripped:
                new_lines.append(_strip_name_prefix(line, tool_name))
                tldr_fixed = True
                continue

        new_lines.append(line)

    lines = new_lines

    # Categories: update if present, else insert (only if we have categories)
    categories_line_index: Optional[int] = None
    for index, line in enumerate(lines[:40]):
        if line.startswith("- Categories:"):
            categories_line_index = index
            break

    if categories_line_index is not None:
        new_line = (
            "- Categories: " + ", ".join(normalized_categories)
            if normalized_categories
            else "- Categories:"
        )
        if lines[categories_line_index] != new_line:
            lines[categories_line_index] = new_line
    elif normalized_categories:
        insert_at: Optional[int] = None
        for index, line in enumerate(lines[:40]):
            if line.startswith("- Tags:"):
                insert_at = index + 1
                break
        if insert_at is None:
            for index, line in enumerate(lines[:40]):
                if line.startswith("- Added:"):
                    insert_at = index + 1
                    break
        if insert_at is None:
            for index, line in enumerate(lines[:40]):
                if line.startswith("- URL:"):
                    insert_at = index + 1
                    break
        if insert_at is not None:
            lines.insert(insert_at, "- Categories: " + ", ".join(normalized_categories))

    # Platform: update existing line only (keep behavior consistent)
    for index, line in enumerate(lines[:40]):
        if line.startswith("- Platform:"):
            new_line = (
                "- Platform: " + ", ".join(normalized_platforms)
                if normalized_platforms
                else "- Platform:"
            )
            if line != new_line:
                lines[index] = new_line
            break

    updated = "\n".join(lines) + ("\n" if original.endswith("\n") else "")
    if updated == original:
        return False
    if dry_run:
        logging.info("Dry-run: would repair guide metadata in %s", path)
        return True
    path.write_text(updated, encoding="utf-8")
    return True


def rewrite_guide_name_in_markdown(
    path, old_name: str, new_name: str, dry_run: bool = False
) -> bool:
    """Rewrite a guide page so its H1 title and TL;DR match a new name."""
    try:
        content = path.read_text(encoding="utf-8")
    except Exception:  # noqa: BLE001
        return False

    if not content:
        return False

    original = content
    lines = content.splitlines()
    if lines and lines[0].startswith("# "):
        lines[0] = f"# {new_name}"

    # Strip legacy TL;DR prefixes like "OldName：" or "NewName:".
    new_lines: List[str] = []
    in_tldr = False
    tldr_stripped = False
    names = [name for name in (old_name, new_name) if name]

    for line in lines:
        stripped = line.strip()
        if stripped.lower() == "## tl;dr":
            in_tldr = True
            new_lines.append(line)
            continue
        if in_tldr:
            if stripped.startswith("## ") and stripped.lower() != "## tl;dr":
                in_tldr = False
                new_lines.append(line)
                continue
            if not tldr_stripped and stripped:
                for name in names:
                    for sep in ("：", ":"):
                        if stripped.startswith(f"{name}{sep}"):
                            new_lines.append(_strip_name_prefix(line, name))
                            break
                    else:
                        continue
                    break
                else:
                    new_lines.append(line)
                tldr_stripped = True
                continue

        new_lines.append(line)

    content = "\n".join(new_lines) + ("\n" if original.endswith("\n") else "")

    if content == original:
        return False
    if dry_run:
        logging.info("Dry-run: would rewrite guide title/TL;DR in %s", path)
        return True
    path.write_text(content, encoding="utf-8")
    return True


def split_guide_sections(markdown: str) -> Tuple[str, List[str]]:
    """Return the TL;DR and the list of application scenarios of a page.

    Used by the search index builder, which needs the scenarios of a tool
    to score it against a natural-language query.
    """
    tldr_match = re.search(r"##\s*TL;DR\s*\n+([^\n#]+)", markdown, re.IGNORECASE)
    tldr = tldr_match.group(1).strip() if tldr_match else ""

    scenarios: List[str] = []
    in_scenarios = False
    for line in markdown.split("\n"):
        if re.match(r"^##\s+(应用场景|使用场景|场景)", line):
            in_scenarios = True
            continue
        if in_scenarios:
            if re.match(r"^##\s+", line):
                break
            match = re.match(r"^[-*]\s+(.+)$", line)
            if match:
                scenarios.append(match.group(1).strip())

    return tldr, scenarios
