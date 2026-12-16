"""Generation of the guide repository README and the monthly indexes."""

from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

from . import config
from .models import ToolGuideEntry
from .store import ensure_directory, get_guide_file_path, write_text_file


def format_month(month: str) -> str:
    try:
        return datetime.strptime(month, "%Y%m").strftime("%Y-%m")
    except ValueError:
        return month


def render_entry_lines(entry: ToolGuideEntry, link: str, tldr: str) -> List[str]:
    date_str = datetime.fromtimestamp(entry.timestamp, tz=timezone.utc).strftime(
        "%Y-%m-%d"
    )
    lines = [f"({date_str}) [{entry.name}]({link})"]
    if tldr:
        lines.append(f"- {tldr}")
    if entry.tags:
        lines.append(f"- Tags: {', '.join(entry.tags)}")
    if entry.categories:
        lines.append(f"- Categories: {', '.join(entry.categories)}")
    if entry.platform:
        lines.append(f"- Platform: {', '.join(entry.platform)}")
    return lines


def build_monthly_index_markdown(
    month: str,
    entries: List[ToolGuideEntry],
    tldr_lookup: Dict[tuple, str],
) -> str:
    lines: List[str] = [f"# {format_month(month)} Tool Guide Index", ""]
    for entry in entries:
        link = get_guide_file_path(
            name=entry.name,
            timestamp=entry.timestamp,
            month=entry.month,
            in_readme_md=True,
            guide_filename=entry.guide_filename,
        ).name
        lines.extend(
            render_entry_lines(entry, link, tldr_lookup.get(entry.identity(), ""))
        )
        lines.append("")
    return "\n".join(lines).strip() + "\n"


def _strip_name_prefix_from_tldr(tldr: str, name: str) -> str:
    text = (tldr or "").strip()
    if not text:
        return ""
    for sep in ("：", ":"):
        prefix = f"{name}{sep}"
        if text.startswith(prefix):
            return text[len(prefix) :].strip()
    return text


def build_root_readme(
    entries: List[ToolGuideEntry],
    grouped: Dict[str, List[ToolGuideEntry]],
    tldr_lookup: Dict[tuple, str],
) -> str:
    prefix = (
        "# Tool Guide\n"
        "自动读取 [kohstool](https://github.com/leehyon/kohstool) 仓库中的工具链接，"
        "通过 Jina Reader 获取网页文本内容，再借助 AI 生成总结。\n"
    )

    lines: List[str] = [prefix.rstrip(), ""]

    sorted_entries = sorted(entries, key=lambda e: e.timestamp, reverse=True)
    if sorted_entries:
        for entry in sorted_entries:
            link = get_guide_file_path(
                name=entry.name,
                timestamp=entry.timestamp,
                month=entry.month,
                in_readme_md=True,
                guide_filename=entry.guide_filename,
            ).as_posix()
            tldr = _strip_name_prefix_from_tldr(
                tldr_lookup.get(entry.identity(), ""),
                entry.name,
            )
            if tldr:
                lines.append(f"- [{entry.name}]({link}) - {tldr}")
            else:
                lines.append(f"- [{entry.name}]({link})")
    else:
        lines.append("- _No guides available yet._")

    lines.append("")
    lines.append("## Monthly Archive")
    lines.append("")

    sorted_months = sorted(grouped.keys(), reverse=True)
    if sorted_months:
        for month in sorted_months:
            link = Path(month, "monthly-index.md").as_posix()
            lines.append(
                f"- [{format_month(month)}]({link}) ({len(grouped[month])} entries)"
            )
    else:
        lines.append("- _Archive will appear after the first guide._")

    return "\n".join(lines).strip() + "\n"


def group_entries_by_month(
    entries: List[ToolGuideEntry],
) -> Dict[str, List[ToolGuideEntry]]:
    grouped: Dict[str, List[ToolGuideEntry]] = {}
    for entry in entries:
        grouped.setdefault(entry.month, []).append(entry)
    for month in grouped:
        grouped[month].sort(key=lambda e: e.timestamp, reverse=True)
    return grouped


def collect_tldrs(
    entries: List[ToolGuideEntry],
    overrides: Optional[Dict[tuple, str]] = None,
) -> Dict[tuple, str]:
    from .markdown import extract_tldr_from_markdown

    overrides = overrides or {}
    lookup: Dict[tuple, str] = {}
    for entry in entries:
        key = entry.identity()
        if key in overrides:
            lookup[key] = overrides[key]
            continue
        if (entry.tldr or "").strip():
            lookup[key] = entry.tldr.strip()
            continue
        guide_path = get_guide_file_path(
            name=entry.name,
            timestamp=entry.timestamp,
            month=entry.month,
            in_readme_md=False,
            guide_filename=entry.guide_filename,
        )
        lookup[key] = extract_tldr_from_markdown(str(guide_path))
    return lookup


def write_monthly_indexes(
    grouped: Dict[str, List[ToolGuideEntry]],
    tldr_lookup: Dict[tuple, str],
    dry_run: bool = False,
) -> None:
    for month in sorted(grouped.keys(), reverse=True):
        month_dir = config.SUMMARY_ROOT / month
        if not month_dir.exists():
            ensure_directory(month_dir, dry_run=dry_run)
        content = build_monthly_index_markdown(month, grouped[month], tldr_lookup)
        write_text_file(month_dir / "monthly-index.md", content, dry_run=dry_run)
