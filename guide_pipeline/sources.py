"""Fetching page content and generating guide content with an LLM."""

import json
import logging
import os
import queue
import re
import threading
import time
from functools import lru_cache, wraps
from html import unescape
from typing import List, Optional, Tuple

from . import config
from .models import ToolGuideContent
from .normalize import (
    normalize_categories,
    normalize_http_url,
    normalize_platforms,
    normalize_tags,
)

try:
    import requests
except ImportError:  # pragma: no cover
    requests = None  # type: ignore[assignment]

try:
    from waybackpy import WaybackMachineSaveAPI
except ImportError:  # pragma: no cover
    WaybackMachineSaveAPI = None  # type: ignore[assignment]


@lru_cache(maxsize=1)
def _get_requests_session():
    """Return a shared requests.Session for connection pooling."""
    if requests is None:
        return None
    try:
        return requests.Session()
    except Exception:  # noqa: BLE001
        return None


def log_execution_time(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        logging.info("Entering %s", func.__name__)
        start_time = time.time()
        result = func(*args, **kwargs)
        elapsed_time = time.time() - start_time
        logging.info(
            "Exiting %s - Elapsed time: %.4f seconds", func.__name__, elapsed_time
        )
        return result

    return wrapper


# -- Wayback Machine ---------------------------------------------------------
# Module-level daemon worker for wayback submissions.
# Using a single daemon consumer keeps archive.org load gentle while
# ensuring pending submissions do not block process exit.
_wayback_worker_lock = threading.Lock()
_wayback_queue: Optional[queue.Queue[str]] = None


def _wayback_worker_loop(work_queue: queue.Queue[str]) -> None:
    while True:
        url = work_queue.get()
        try:
            submit_to_wayback_machine(url)
        finally:
            work_queue.task_done()


def _get_wayback_queue() -> queue.Queue[str]:
    global _wayback_queue
    if _wayback_queue is None:
        with _wayback_worker_lock:
            if _wayback_queue is None:
                _wayback_queue = queue.Queue()
                worker = threading.Thread(
                    target=_wayback_worker_loop,
                    args=(_wayback_queue,),
                    name="wayback-worker",
                    daemon=True,
                )
                worker.start()
    return _wayback_queue


@log_execution_time
def submit_to_wayback_machine(url: str) -> None:
    if WaybackMachineSaveAPI is None:
        logging.info(
            "WaybackMachineSaveAPI not available; skipping submission for %s.", url
        )
        return

    user_agent = (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/129.0.0.0 Safari/537.36"
    )
    try:
        save_api = WaybackMachineSaveAPI(url, user_agent)
        wayback_url = save_api.save()
        logging.info("Wayback Saved: %s", wayback_url)
    except Exception as error:  # noqa: BLE001
        logging.warning("submit to wayback machine failed, skipping, url=%s", url)
        logging.exception(error)


# -- page content ------------------------------------------------------------
def preflight_check_url(url: str) -> Tuple[Optional[int], Optional[str]]:
    if requests is None:
        return None, "requests package not available"

    session = _get_requests_session()
    if session is None:
        return None, "requests session not available"

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/129.0.0.0 Safari/537.36"
        )
    }
    timeout = (
        config.FETCH_HTTP_CONNECT_TIMEOUT_SECONDS,
        config.FETCH_HTTP_READ_TIMEOUT_SECONDS,
    )
    try:
        response = session.head(
            url, allow_redirects=True, headers=headers, timeout=timeout
        )
        status = response.status_code
        if status in (403, 405):
            response = session.get(
                url, allow_redirects=True, headers=headers, timeout=timeout, stream=True
            )
            status = response.status_code
            response.close()
        return status, None
    except requests.RequestException as error:
        return None, str(error)


def _extract_text_from_html(html_content: str) -> str:
    """Best-effort HTML to text extraction without extra dependencies."""
    if not html_content:
        return ""

    # Drop non-content blocks first.
    text = re.sub(r"<script\b[^>]*>.*?</script>", " ", html_content, flags=re.I | re.S)
    text = re.sub(r"<style\b[^>]*>.*?</style>", " ", text, flags=re.I | re.S)
    text = re.sub(r"<noscript\b[^>]*>.*?</noscript>", " ", text, flags=re.I | re.S)

    # Preserve rough structure for better downstream summarization.
    text = re.sub(r"</(p|div|section|article|li|h[1-6]|tr|td|br)>", "\n", text, flags=re.I)
    text = re.sub(r"<[^>]+>", " ", text)
    text = unescape(text)
    text = re.sub(r"\r\n?", "\n", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def _fetch_origin_content_fallback(
    url: str,
    session,
    headers: dict,
    timeout: Tuple[int, int],
) -> str:
    """Fallback fetch path when Jina is unavailable or blocked (e.g. HTTP 403)."""
    response = session.get(
        url,
        headers=headers,
        timeout=timeout,
        allow_redirects=True,
    )
    if response.status_code >= 400:
        raise RuntimeError(f"Origin fetch failed (HTTP {response.status_code})")

    content_type = (response.headers.get("content-type") or "").lower()
    body = response.text or ""
    if "text/html" in content_type or "<html" in body.lower():
        return _extract_text_from_html(body)
    return body.strip()


@log_execution_time
def get_text_content(url: str) -> str:
    """Fetch the readable text of a page.

    Jina Reader is tried first because it renders JavaScript pages and
    strips navigation chrome; the origin page is the fallback.
    """
    if requests is None:
        raise RuntimeError("requests package not available; cannot fetch content.")

    session = _get_requests_session()
    if session is None:
        raise RuntimeError("requests session not available; cannot fetch content.")

    url = normalize_http_url(url)
    if config.FETCH_ENABLE_PREFLIGHT:
        status_code, preflight_error = preflight_check_url(url)
        if preflight_error:
            logging.warning("Preflight check failed for %s: %s", url, preflight_error)
        elif (
            status_code is not None
            and status_code >= 400
            and status_code not in (401, 403, 429)
        ):
            logging.warning(
                "Origin URL returned HTTP %d for %s; content fetch may fail.",
                status_code,
                url,
            )

    jina_url = f"https://r.jina.ai/{url}"
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/129.0.0.0 Safari/537.36"
        )
    }
    timeout = (
        config.FETCH_HTTP_CONNECT_TIMEOUT_SECONDS,
        config.FETCH_HTTP_READ_TIMEOUT_SECONDS,
    )

    last_error_message = "unknown error"
    for attempt in range(config.FETCH_MAX_RETRIES):
        try:
            response = session.get(jina_url, headers=headers, timeout=timeout)
            if response.status_code >= 400:
                status = response.status_code
                error_msg = (
                    f"Jina fetch failed (HTTP {status}) - "
                    f"attempt {attempt + 1}/{config.FETCH_MAX_RETRIES}"
                )
                last_error_message = error_msg
                logging.warning(error_msg)
                # Keep the retry contract consistent for every failed Jina
                # response, including access-denied responses such as 403.
                if attempt < config.FETCH_MAX_RETRIES - 1:
                    wait_time = 2**attempt
                    logging.info("Retrying in %d seconds...", wait_time)
                    time.sleep(wait_time)
                    continue
                break

            content = response.text.strip()
            if len(content) < config.MIN_CONTENT_LENGTH:
                error_msg = (
                    f"Content too short ({len(content)} chars, minimum "
                    f"{config.MIN_CONTENT_LENGTH}) - "
                    f"attempt {attempt + 1}/{config.FETCH_MAX_RETRIES}"
                )
                last_error_message = error_msg
                logging.warning(error_msg)
                if attempt < config.FETCH_MAX_RETRIES - 1:
                    wait_time = 2**attempt
                    logging.info("Retrying in %d seconds...", wait_time)
                    time.sleep(wait_time)
                    continue
                break

            if len(content) > config.MAX_CONTENT_LENGTH:
                logging.warning(
                    "Content length (%d) exceeds maximum (%d), truncating...",
                    len(content),
                    config.MAX_CONTENT_LENGTH,
                )
                content = content[: config.MAX_CONTENT_LENGTH]

            logging.info(
                "Successfully fetched content with %d characters", len(content)
            )
            return content
        except requests.RequestException as error:
            last_error_message = str(error)
            logging.warning(
                "Request failed (attempt %d/%d): %s",
                attempt + 1,
                config.FETCH_MAX_RETRIES,
                error,
            )
            if attempt < config.FETCH_MAX_RETRIES - 1:
                wait_time = 2**attempt
                logging.info("Retrying in %d seconds...", wait_time)
                time.sleep(wait_time)

    # Fallback path: fetch from origin directly and extract readable text.
    # This salvages runs where Jina is blocked by target site policy (e.g. 403).
    try:
        logging.info("Jina fetch failed; falling back to direct origin fetch for %s", url)
        fallback_content = _fetch_origin_content_fallback(url, session, headers, timeout)
        if len(fallback_content) < config.MIN_CONTENT_LENGTH:
            raise RuntimeError(
                f"Origin content too short ({len(fallback_content)} chars, "
                f"minimum {config.MIN_CONTENT_LENGTH})"
            )
        if len(fallback_content) > config.MAX_CONTENT_LENGTH:
            logging.warning(
                "Fallback content length (%d) exceeds maximum (%d), truncating...",
                len(fallback_content),
                config.MAX_CONTENT_LENGTH,
            )
            fallback_content = fallback_content[: config.MAX_CONTENT_LENGTH]
        logging.info(
            "Fallback origin fetch succeeded with %d characters", len(fallback_content)
        )
        return fallback_content
    except Exception as fallback_error:  # noqa: BLE001
        raise Exception(
            "All content-fetch strategies failed. "
            f"Jina last error: {last_error_message}; "
            f"origin fallback error: {fallback_error}"
        ) from fallback_error


# -- LLM ---------------------------------------------------------------------
@log_execution_time
def call_openai_api(prompt: str, content: str) -> str:
    """Send a prompt to an OpenAI-compatible chat completions endpoint."""
    if requests is None:
        raise RuntimeError("requests package not available; cannot call OpenAI API.")

    session = _get_requests_session()
    if session is None:
        raise RuntimeError("requests session not available; cannot call OpenAI API.")

    api_key = os.environ.get("LLM_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "LLM_API_KEY is not set. Set it in your environment before running, "
            "or run with --dry-run/--backfill."
        )

    model: str = os.environ.get("LLM_MODEL", "").strip() or "gpt-4o-mini"
    headers: dict = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    data: dict = {
        "model": model,
        "messages": [
            {"role": "system", "content": prompt},
            {"role": "user", "content": content},
        ],
    }
    api_endpoint: str = (
        os.environ.get("LLM_API_ENDPOINT", "").strip()
        or "https://api.openai.com/v1/chat/completions"
    )

    logging.info("Calling OpenAI API with model: %s", model)
    logging.info("API endpoint: %s", api_endpoint)

    timeout = (
        config.OPENAI_HTTP_CONNECT_TIMEOUT_SECONDS,
        config.OPENAI_HTTP_READ_TIMEOUT_SECONDS,
    )
    last_error_message = "unknown error"

    for attempt in range(config.OPENAI_MAX_RETRIES):
        try:
            response = session.post(
                api_endpoint,
                headers=headers,
                data=json.dumps(data),
                timeout=timeout,
            )
            logging.info(
                "Response status code: %d (attempt %d/%d)",
                response.status_code,
                attempt + 1,
                config.OPENAI_MAX_RETRIES,
            )

            try:
                response_json = response.json()
            except ValueError:
                response_json = {"raw": (response.text or "")[:500]}

            if response.status_code == 200:
                if "choices" not in response_json:
                    raise Exception("Response does not contain 'choices' field")
                return response_json["choices"][0]["message"]["content"]

            last_error_message = f"HTTP {response.status_code}: {response_json}"
            should_retry = response.status_code in (429, 500, 502, 503, 504)
            if should_retry and attempt < config.OPENAI_MAX_RETRIES - 1:
                wait_time = 2**attempt
                logging.warning(
                    "OpenAI API request failed with status %d; retrying in %d seconds...",
                    response.status_code,
                    wait_time,
                )
                time.sleep(wait_time)
                continue

            logging.error(
                "OpenAI API request failed with status %d", response.status_code
            )
            logging.error("Error response: %s", response_json)
            break
        except requests.RequestException as error:
            last_error_message = str(error)
            logging.warning(
                "OpenAI request failed (attempt %d/%d): %s",
                attempt + 1,
                config.OPENAI_MAX_RETRIES,
                error,
            )
            if attempt < config.OPENAI_MAX_RETRIES - 1:
                wait_time = 2**attempt
                logging.info("Retrying in %d seconds...", wait_time)
                time.sleep(wait_time)

    raise Exception(f"OpenAI API request failed after retries: {last_error_message}")


def _extract_first_json_object(text: str) -> str:
    """Extract first top-level JSON object from a model response."""
    start = text.find("{")
    if start == -1:
        raise ValueError("No JSON object found in response")

    depth = 0
    in_string = False
    escape = False
    for index in range(start, len(text)):
        char = text[index]
        if in_string:
            if escape:
                escape = False
            elif char == "\\":
                escape = True
            elif char == '"':
                in_string = False
            continue

        if char == '"':
            in_string = True
            continue
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[start : index + 1]

    raise ValueError("Unterminated JSON object in response")


def _clean_list(items: list) -> List[str]:
    cleaned: List[str] = []
    for item in items:
        if not isinstance(item, str):
            continue
        value = item.strip()
        if not value:
            continue
        cleaned.append(value)
    return cleaned


GUIDE_PROMPT = """
你是一个中文软件工具指南编写助手。
你将得到：工具名称、工具官网 URL、以及网页正文文本（可能不完整）。

任务：生成一份结构化的工具 guide 信息，并从内容中推断分类标签与支持平台；同时补充该工具解决的用户痛点与其设计理念（产品思路）。

输出要求：
- 只输出一个 JSON 对象（不要 Markdown/不要解释/不要代码块）。
- JSON 字段必须严格为：tldr, scenarios, pain_points, design_principles, categories, similar_tools, tags, platform。
- tldr：简体中文，不超过 100 个字；中英字符间要有空格；开头不要包含工具名称；结尾不要加标点。
- scenarios：数组，3-7 条，每条为简体中文的“应用场景/用途”短句。
- pain_points：数组，2-6 条，每条为简体中文的“用户痛点/问题”短句，描述用户在没有该工具时的困难。
- design_principles：数组，1-4 条，每条为简体中文短语/短句，概括该工具的核心设计理念（例如“双向链接”“块编辑”“离线优先”“键盘优先”等）。
- categories：数组，从以下集合中选择（可多选，建议 1-3 个）：Knowledge Management, Reading & Information, Text Input & Writing, Developer Tools, File Management, System & Automation, Communication, Media & Creativity, Security & Privacy, Data & Analytics。
- similar_tools：数组，3-7 个同类软件名称（可中英文混排）。
- tags：数组，2-6 个标签，使用英文 Title Case 短语（例如 Note-taking, Free, Knowledge Base）。
- platform：数组，从以下集合中选择：Mac, Windows, Linux, iOS, Android, Web, Browser Extension, Docker, CLI, Node.js, BSD, FreeBSD, OpenBSD, NetBSD。
- 如果无法确定某字段，给空数组或空字符串，但仍要保留字段。
""".strip()


@log_execution_time
def generate_tool_guide(name: str, url: str, page_text: str) -> ToolGuideContent:
    """Generate the structured content of a guide page with the LLM."""
    user_content = (
        f"Tool Name: {name}\nURL: {normalize_http_url(url)}\n\nPage Text:\n{page_text}"
    )
    raw = call_openai_api(GUIDE_PROMPT, user_content)
    extracted = _extract_first_json_object(raw)
    payload = json.loads(extracted)

    return ToolGuideContent(
        tldr=(payload.get("tldr") or "").strip(),
        scenarios=_clean_list(payload.get("scenarios") or []),
        pain_points=_clean_list(payload.get("pain_points") or []),
        design_principles=_clean_list(payload.get("design_principles") or []),
        categories=normalize_categories(
            _clean_list(payload.get("categories") or []), max_count=3
        ),
        similar_tools=_clean_list(payload.get("similar_tools") or []),
        tags=normalize_tags(_clean_list(payload.get("tags") or []), max_count=5),
        platform=normalize_platforms(_clean_list(payload.get("platform") or [])),
    )


def _detect_platforms(text: str) -> List[str]:
    """Guess the platform list from page text, used by the heuristic path."""
    lowered = text.lower()
    platforms: List[str] = []
    if any(token in lowered for token in ("windows", "win32", "win 10", "win 11")):
        platforms.append("Windows")
    if any(token in lowered for token in ("macos", "os x", "mac")):
        platforms.append("Mac")
    if "linux" in lowered:
        platforms.append("Linux")
    if any(token in lowered for token in ("ios", "iphone", "ipad")):
        platforms.append("iOS")
    if "android" in lowered:
        platforms.append("Android")
    if any(
        token in lowered
        for token in (
            "browser extension",
            "chrome extension",
            "firefox addon",
            "firefox add-on",
        )
    ):
        platforms.append("Browser Extension")
    if any(
        token in lowered for token in ("web", "saas", "in your browser", "browser-based")
    ):
        platforms.append("Web")
    if not platforms:
        platforms.append("Web")
    return normalize_platforms(platforms)


def _heuristic_tags_and_category(
    name: str, url: str, page_text: str
) -> Tuple[List[str], str]:
    haystack = f"{name}\n{url}\n{page_text}".lower()
    if "rss" in haystack:
        return ["RSS Reader", "Cross-platform"], "rss"
    if any(
        token in haystack
        for token in (
            "text expander",
            "snippet",
            "autocomplete",
            "autohotkey",
            "expanso",
        )
    ):
        return ["Productivity", "Text Expansion"], "text-expander"
    if any(
        token in haystack
        for token in (
            "terminal file explorer",
            "tui",
            "terminal",
            "file manager",
            "cli",
        )
    ):
        return ["Terminal", "File Manager"], "terminal-file"
    if any(
        token in haystack
        for token in ("note", "note-taking", "knowledge base", "zettelkasten")
    ):
        return ["Note-taking", "Knowledge Base"], "notes"
    return ["Software", "Tool"], "generic"


def heuristic_tool_guide(name: str, url: str, page_text: str) -> ToolGuideContent:
    """Build a guide without calling the LLM.

    Used for local dry runs and as the fallback when no API key is
    configured.
    """
    tags, category = _heuristic_tags_and_category(name, url, page_text)
    platforms = _detect_platforms(f"{name}\n{url}\n{page_text}")

    if category == "rss":
        scenarios = [
            "跨平台订阅与阅读 RSS 源",
            "集中管理资讯来源，减少信息噪音",
            "离线阅读与稍后读",
        ]
        pain_points = [
            "信息源分散，难以统一订阅与跟踪",
            "社交/算法推荐造成信息噪音与注意力消耗",
            "想离线或稍后读但缺少合适工具",
        ]
        design_principles = [
            "以订阅源为中心的聚合阅读",
            "离线优先与阅读队列",
        ]
        categories = ["Reading & Information"]
        similar_tools = [
            "NetNewsWire",
            "Reeder",
            "Fluent Reader",
            "Inoreader",
            "Feedly",
        ]
    elif category == "text-expander":
        scenarios = [
            "用短缩写快速展开常用文本",
            "统一管理模板、签名与代码片段",
            "提升重复输入场景的效率",
        ]
        pain_points = [
            "重复输入耗时且容易出错",
            "常用片段散落在各处，难维护与复用",
            "跨应用复用内容不顺畅",
        ]
        design_principles = [
            "缩写触发 → 模板展开的工作流",
            "可配置的变量/占位符与表单化输入",
        ]
        categories = ["Text Input & Writing", "System & Automation"]
        similar_tools = [
            "TextExpander",
            "aText",
            "AutoHotkey",
            "PhraseExpress",
            "Alfred Snippets",
        ]
    elif category == "terminal-file":
        scenarios = [
            "在终端中快速浏览与定位文件",
            "键盘驱动的文件管理与跳转",
            "配合 git/grep/fzf 提升开发效率",
        ]
        pain_points = [
            "文件查找与跳转成本高，鼠标操作打断思路",
            "在远程/无 GUI 环境下管理文件不便",
            "需要更快的键盘驱动工作流",
        ]
        design_principles = [
            "键盘优先的交互与快捷键体系",
            "与终端生态（grep/fzf/git）可组合",
        ]
        categories = ["Developer Tools", "File Management"]
        similar_tools = ["ranger", "nnn", "lf", "fzf", "broot"]
    elif category == "notes":
        scenarios = [
            "个人知识管理与笔记沉淀",
            "将资料按主题链接与组织",
            "写作与研究的长期积累",
        ]
        pain_points = [
            "笔记零散难检索，知识无法沉淀与复用",
            "主题之间缺少连接，难形成知识网络",
            "写作/研究需要长期、可演进的结构",
        ]
        design_principles = [
            "双向链接与知识图谱",
            "以块/页面为单位的可重组内容",
        ]
        categories = ["Knowledge Management"]
        similar_tools = ["Obsidian", "Notion", "Logseq", "Roam Research", "Joplin"]
    else:
        scenarios = [
            "记录与管理工作/学习中的常见需求",
            "提升信息获取与整理效率",
            "作为某类任务的辅助工具",
        ]
        pain_points = [
            "缺少趁手工具导致流程低效",
            "信息/任务分散，难以统一管理",
        ]
        design_principles = [
            "围绕核心任务的最小闭环",
            "可组合/可扩展的工作流",
        ]
        categories = ["System & Automation"]
        similar_tools = ["Notion", "Obsidian", "Raycast", "Alfred", "PowerToys"]

    # Keep TL;DR <= 100 chars (roughly). We keep it short.
    # Do NOT include tool name in TL;DR.
    tldr = f"一款用于 {tags[0]} 的工具，适合提升日常效率。"
    if len(tldr) > 100:
        tldr = tldr[:100]

    def _uniq(items: List[str], limit: int) -> List[str]:
        seen: set[str] = set()
        out: List[str] = []
        for item in items:
            if item in seen:
                continue
            seen.add(item)
            out.append(item)
            if len(out) >= limit:
                break
        return out

    return ToolGuideContent(
        tldr=tldr,
        scenarios=_uniq(scenarios, 7),
        pain_points=_uniq(pain_points, 7),
        design_principles=_uniq(design_principles, 7),
        categories=normalize_categories(categories, max_count=3),
        similar_tools=_uniq(similar_tools, 7),
        tags=_uniq(tags, 5),
        platform=_uniq(platforms, 7),
    )


def generate_tool_guide_with_options(
    name: str,
    url: str,
    page_text: str,
    heuristic: bool,
) -> ToolGuideContent:
    """Generate guide content, falling back to heuristics when no key is set."""
    if heuristic:
        return heuristic_tool_guide(name, url, page_text)

    api_key = os.environ.get("LLM_API_KEY", "").strip()
    if not api_key:
        logging.warning(
            "LLM_API_KEY not set; falling back to heuristic guide generation."
        )
        return heuristic_tool_guide(name, url, page_text)

    return generate_tool_guide(name, url, page_text)
