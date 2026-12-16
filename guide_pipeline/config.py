"""Static configuration, vocabulary and filesystem locations.

Paths are resolved from the repository layout at import time, but every
module reads them through this module at call time so that tests can patch
``config.<name>`` and have the change take effect.
"""

import logging
from datetime import datetime, timezone
from pathlib import Path

# -- repositories ------------------------------------------------------------
TOOL_REPO_NAME: str = "kohstool"
GUIDE_REPO_NAME: str = "kohstool-guide"

# -- content limits ----------------------------------------------------------
MAX_CONTENT_LENGTH: int = 32 * 1024  # 32KB
MIN_CONTENT_LENGTH: int = 200

# Minimum acceptable guide markdown file size on disk, in bytes. Entries
# whose guide file is smaller than this are treated as "broken" (likely
# produced by a fetch failure) and become candidates for --retry-broken.
# The workflow validation step imports this value, so the script and the
# workflow always agree on what "empty" means.
MIN_GUIDE_BYTES: int = 500

# -- networking --------------------------------------------------------------
FETCH_MAX_RETRIES: int = 3
FETCH_HTTP_CONNECT_TIMEOUT_SECONDS: int = 5
FETCH_HTTP_READ_TIMEOUT_SECONDS: int = 30
# Preflight adds extra network round-trips. Keep disabled by default for speed.
FETCH_ENABLE_PREFLIGHT: bool = False

OPENAI_MAX_RETRIES: int = 3
OPENAI_HTTP_CONNECT_TIMEOUT_SECONDS: int = 5
OPENAI_HTTP_READ_TIMEOUT_SECONDS: int = 30

# -- vocabulary --------------------------------------------------------------
CATEGORY_CHOICES: list[str] = [
    "Knowledge Management",
    "Reading & Information",
    "Text Input & Writing",
    "Developer Tools",
    "File Management",
    "System & Automation",
    "Communication",
    "Media & Creativity",
    "Security & Privacy",
    "Data & Analytics",
]

# The platform vocabulary is closed: the model is asked to pick from this
# set, and normalization maps aliases onto it. Values outside the set are
# dropped instead of leaking into the site's platform facet.
PLATFORM_CHOICES: list[str] = [
    "Mac",
    "Windows",
    "Linux",
    "iOS",
    "Android",
    "Web",
    "Browser Extension",
    "Docker",
    "CLI",
    "Node.js",
    "BSD",
    "FreeBSD",
    "OpenBSD",
    "NetBSD",
]

PLATFORM_ALIASES: dict[str, str] = {
    "macos": "Mac",
    "os x": "Mac",
    "osx": "Mac",
    "mac": "Mac",
    "win": "Windows",
    "win32": "Windows",
    "win10": "Windows",
    "win11": "Windows",
    "windows": "Windows",
    "linux": "Linux",
    "ios": "iOS",
    "iphone": "iOS",
    "ipad": "iOS",
    "android": "Android",
    "web": "Web",
    "browser": "Web",
    "saas": "Web",
    "web app": "Web",
    "browser extension": "Browser Extension",
    "chrome extension": "Browser Extension",
    "firefox addon": "Browser Extension",
    "firefox add-on": "Browser Extension",
    "docker": "Docker",
    "cli": "CLI",
    "command line": "CLI",
    "node.js": "Node.js",
    "nodejs": "Node.js",
    "node": "Node.js",
    "bsd": "BSD",
    "freebsd": "FreeBSD",
    "openbsd": "OpenBSD",
    "netbsd": "NetBSD",
}

# -- runtime -----------------------------------------------------------------
#: Root of the kohstool-guide checkout. Derived from this file so the layout
#: is independent of the current working directory.
REPO_ROOT: Path = Path(__file__).resolve().parent.parent

SUMMARY_ROOT: Path = REPO_ROOT
DATA_PATH: Path = SUMMARY_ROOT / "data.json"
SUMMARY_README_PATH: Path = SUMMARY_ROOT / "README.md"
ALL_GUIDE_PATH: Path = SUMMARY_ROOT / "all_guide.md"

#: Manifest of the guide files produced by the most recent run. The workflow
#: validation step reads it to gate only on fresh entries, so stale broken
#: entries from earlier runs do not block the workflow forever.
LAST_RUN_MANIFEST_PATH: Path = SUMMARY_ROOT / ".last_run.json"

#: Links that could not be processed. Persisted so a permanently broken
#: URL does not block the queue: the pipeline skips it after
#: ``MAX_SKIP_ATTEMPTS`` failed attempts and keeps going.
SKIPPED_PATH: Path = SUMMARY_ROOT / "skipped.json"
MAX_SKIP_ATTEMPTS: int = 3

#: Timestamp shown on newly generated guide pages.
CURRENT_DATE_AND_TIME: str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def configure_logging() -> None:
    """Set up the logging format shared by every entry point."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(filename)s:%(lineno)d - %(funcName)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
