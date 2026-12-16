"""Dataclasses shared across the pipeline."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Tuple


@dataclass
class ToolGuideEntry:
    """One tool in the catalogue, as stored in ``data.json``."""

    month: str  # yyyyMM
    name: str
    url: str
    timestamp: int  # unix timestamp
    tags: List[str] = field(default_factory=list)
    categories: List[str] = field(default_factory=list)
    platform: List[str] = field(default_factory=list)
    # Cached fields for downstream processing convenience.
    tldr: str = ""
    # NOTE: Despite the name, this stores a full GitHub blob URL to the guide markdown file.
    guide_markdown: str = ""
    # Set only when the default date/name filename collides with another guide.
    guide_filename: str = ""
    # The application scenarios of the tool. They are stored here so the
    # site can match a free-text description against them without fetching
    # the guide pages one by one.
    scenarios: List[str] = field(default_factory=list)

    def identity(self) -> Tuple[str, str, int, str]:
        return (self.month, self.name, self.timestamp, self.url)

    def to_dict(self) -> dict:
        payload = {
            "month": self.month,
            "name": self.name,
            "url": self.url,
            "timestamp": self.timestamp,
            "tags": list(self.tags),
            "categories": list(self.categories),
            "Platform": list(self.platform),
            "tldr": self.tldr,
            "guide_markdown": self.guide_markdown,
        }
        if self.scenarios:
            payload["scenarios"] = list(self.scenarios)
        if self.guide_filename:
            payload["guide_filename"] = self.guide_filename
        return payload

    @staticmethod
    def from_dict(payload: dict) -> "ToolGuideEntry":
        from .store import normalize_guide_markdown_url

        guide_markdown = normalize_guide_markdown_url(
            payload.get("guide_markdown") or payload.get("guideMarkdown") or ""
        )
        return ToolGuideEntry(
            month=payload["month"],
            name=payload["name"],
            url=payload["url"],
            timestamp=payload["timestamp"],
            tags=payload.get("tags") or [],
            categories=payload.get("categories") or [],
            platform=payload.get("platform") or payload.get("Platform") or [],
            tldr=(payload.get("tldr") or "").strip(),
            guide_markdown=guide_markdown,
            guide_filename=payload.get("guide_filename") or "",
            scenarios=payload.get("scenarios") or [],
        )


@dataclass
class ToolGuideContent:
    """The AI generated content of a single guide page."""

    tldr: str
    scenarios: List[str]
    pain_points: List[str]
    design_principles: List[str]
    categories: List[str]
    similar_tools: List[str]
    tags: List[str]
    platform: List[str]


@dataclass
class RunOptions:
    """Options for a single pipeline run."""

    backfill: bool
    dry_run: bool
    archive: bool
    collection_readme_path: Path
    max_new: int
    heuristic: bool
    fetch: bool
    retry_broken: bool = False


@dataclass
class IngestionResult:
    """The result of ingesting one tool."""

    entry: ToolGuideEntry
    guide_markdown: str
    guide_path: Path
    tldr: str
