"""Playwright-based autonomous browser worker with LLM action loop and screenshot capture."""

from __future__ import annotations

import asyncio
import csv
import json
import re
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Literal
from urllib.parse import urljoin, urlparse

from bs4 import BeautifulSoup
from playwright.sync_api import Page, sync_playwright
from pydantic import BaseModel, Field

from .llm_client import LLMClient, LLMConfig, LLMError
from .planner import ResearchPlan

DEFAULT_VIEWPORT = {"width": 1280, "height": 800}
MAX_PAGE_TEXT_CHARS = 5500
MAX_LINKS_FOR_LLM = 45


class KeyValuePair(BaseModel):
    """Explicit key/value pair for schema-strict structured extraction."""

    key: str = Field(description="Field name in snake_case.")
    value: str = Field(description="Extracted string value.")


class ExtractedEntry(BaseModel):
    """Structured item extracted from a webpage."""

    name: str = Field(default="", description="Primary entity or item name.")
    website: str = Field(default="", description="Official website or target URL.")
    description: str = Field(default="", description="Concise factual summary.")
    category: str = Field(default="", description="Optional category or sector.")
    location: str = Field(default="", description="Optional city or country.")
    attributes: list[KeyValuePair] = Field(
        default_factory=list,
        description="Additional key-value fields if requested by the output schema.",
    )


class BrowserAction(BaseModel):
    """Next action chosen by the LLM inside the browser control loop."""

    action: Literal["navigate", "click", "scroll", "extract", "back", "finish"] = Field(
        description="Browser operation to execute next."
    )
    url: str | None = Field(default=None, description="Target http/https URL when action is 'navigate'.")
    link_text: str | None = Field(default=None, description="Visible link text when action is 'click'.")
    selector: str | None = Field(default=None, description="Optional CSS selector when action is 'click'.")
    reasoning: str = Field(description="Brief explanation of why this action moves the task forward.")
    extracted_items: list[ExtractedEntry] = Field(
        default_factory=list,
        description="Any new structured items found on the current page.",
    )


class StepRecord(BaseModel):
    """Recorded telemetry and screenshot metadata for a single agent step."""

    step_index: int
    action: str
    url: str
    page_title: str
    reasoning: str
    extracted_count: int
    screenshot_filename: str | None = None
    screenshot_url: str | None = None
    timestamp: str


class ResearchRunResult(BaseModel):
    """Final output payload produced by a browser research run."""

    run_id: str
    goal: str
    status: Literal["completed", "failed", "stopped"]
    plan: ResearchPlan
    steps: list[StepRecord] = Field(default_factory=list)
    records: list[dict[str, Any]] = Field(default_factory=list)
    csv_path: str | None = None
    json_path: str | None = None
    error: str | None = None


WORKER_SYSTEM_PROMPT = """You are an autonomous web research browser agent.
At each step you receive:
- The user's high-level research goal
- Required output fields
- Your current URL, page title, clean extracted text, and numbered hyperlinks
- How many unique records you have already collected

Decide the single best next action and extract any relevant items visible on the CURRENT page.
Return strictly valid JSON matching the schema.

Rules:
1. Only extract facts directly visible in the current page text or links. Never fabricate URLs or descriptions.
2. Put newly discovered entities into `extracted_items` during `extract`, `navigate`, `click`, `scroll`, or `finish`.
3. Use `navigate` with an exact `url` from the links or search URLs, `click` with an exact `link_text`, `scroll` to reveal more content, `back` to return to search results, or `finish` once enough records are gathered or remaining pages are exhausted.
4. Avoid repeating the exact same URL or action endlessly.
"""


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _is_safe_http_url(url: str | None) -> bool:
    if not url:
        return False
    parsed = urlparse(url.strip())
    return parsed.scheme in {"http", "https"} and bool(parsed.netloc)


def extract_page_snapshot(html: str, current_url: str, page_title: str) -> dict[str, Any]:
    """Extract clean readable text and resolved deduplicated links from raw HTML."""
    soup = BeautifulSoup(html or "", "html.parser")

    for tag in soup(["script", "style", "noscript", "svg", "template"]):
        tag.decompose()

    raw_text = soup.get_text(separator="\n")
    lines = [re.sub(r"\s+", " ", line).strip() for line in raw_text.splitlines()]
    clean_lines = [line for line in lines if line]
    clean_text = "\n".join(clean_lines)
    if len(clean_text) > MAX_PAGE_TEXT_CHARS:
        clean_text = clean_text[:MAX_PAGE_TEXT_CHARS] + "\n...[truncated]"

    links: list[dict[str, Any]] = []
    seen_hrefs: set[str] = set()
    for anchor in soup.find_all("a", href=True):
        href_raw = (anchor.get("href") or "").strip()
        if not href_raw or href_raw.startswith(("#", "javascript:", "mailto:", "tel:")):
            continue
        resolved = urljoin(current_url, href_raw)
        if not _is_safe_http_url(resolved) or resolved in seen_hrefs:
            continue
        label = re.sub(r"\s+", " ", anchor.get_text(" ", strip=True))
        if not label:
            label = resolved
        seen_hrefs.add(resolved)
        links.append(
            {
                "index": len(links) + 1,
                "text": label[:120],
                "href": resolved,
            }
        )
        if len(links) >= MAX_LINKS_FOR_LLM:
            break

    return {
        "url": current_url,
        "title": page_title or "(untitled)",
        "text": clean_text,
        "links": links,
    }


def _extract_dom_records(html: str, current_url: str) -> list[dict[str, Any]]:
    """Deterministically parse semantic `[data-record]`, table rows, or article cards."""
    soup = BeautifulSoup(html or "", "html.parser")
    results: list[dict[str, Any]] = []

    record_nodes = soup.select("[data-record]")
    for node in record_nodes:
        name_el = node.select_one("[data-field='name'], h2, h3, .record-name")
        site_el = node.select_one("[data-field='website'], a[href]")
        desc_el = node.select_one("[data-field='description'], p, .record-description")
        cat_el = node.select_one("[data-field='category']")
        loc_el = node.select_one("[data-field='location']")

        name = name_el.get_text(" ", strip=True) if name_el else ""
        website = ""
        if site_el:
            href = (site_el.get("href") or "").strip()
            website = urljoin(current_url, href) if href else site_el.get_text(" ", strip=True)
        description = desc_el.get_text(" ", strip=True) if desc_el else ""
        category = cat_el.get_text(" ", strip=True) if cat_el else ""
        location = loc_el.get_text(" ", strip=True) if loc_el else ""

        if name:
            results.append(
                {
                    "name": name,
                    "website": website,
                    "description": description,
                    "category": category,
                    "location": location,
                    "source_url": current_url,
                }
            )

    if results:
        return results

    for table in soup.find_all("table"):
        headers = [th.get_text(" ", strip=True).lower().replace(" ", "_") for th in table.find_all("th")]
        for row in table.find_all("tr"):
            cells = row.find_all("td")
            if not cells:
                continue
            item: dict[str, Any] = {"source_url": current_url}
            for idx, cell in enumerate(cells):
                key = headers[idx] if idx < len(headers) and headers[idx] else f"col_{idx + 1}"
                link = cell.find("a", href=True)
                if link and key in {"website", "url", "link"}:
                    item[key] = urljoin(current_url, link["href"])
                else:
                    item[key] = cell.get_text(" ", strip=True)
            if any(v for k, v in item.items() if k != "source_url"):
                results.append(item)

    return results


def _normalize_extracted_items(
    raw_items: list[Any],
    current_url: str,
) -> list[dict[str, Any]]:
    """Convert ExtractedEntry objects or raw dicts into flat dictionaries."""
    normalized: list[dict[str, Any]] = []
    for entry in raw_items:
        if isinstance(entry, ExtractedEntry):
            row: dict[str, Any] = {}
            if entry.name:
                row["name"] = entry.name.strip()
            if entry.website:
                row["website"] = entry.website.strip()
            if entry.description:
                row["description"] = entry.description.strip()
            if entry.category:
                row["category"] = entry.category.strip()
            if entry.location:
                row["location"] = entry.location.strip()
            for kv in entry.attributes:
                if kv.key.strip():
                    row[kv.key.strip()] = kv.value.strip()
            row["source_url"] = current_url
            if any(v for k, v in row.items() if k != "source_url"):
                normalized.append(row)
        elif isinstance(entry, dict):
            row = {str(k): v for k, v in entry.items() if v not in (None, "")}
            row.setdefault("source_url", current_url)
            if any(v for k, v in row.items() if k != "source_url"):
                normalized.append(row)
    return normalized


def _deduplicate_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Merge and deduplicate records using normalized website/url/name keys."""
    deduped: list[dict[str, Any]] = []
    seen: set[str] = set()
    for row in records:
        key_val = (
            str(row.get("name") or row.get("title") or "").strip().lower()
            or str(row.get("website") or row.get("url") or "").strip().lower()
        )
        if not key_val:
            key_val = json.dumps(row, sort_keys=True)
        if key_val in seen:
            continue
        seen.add(key_val)
        deduped.append(row)
    return deduped


def write_reports(
    records: list[dict[str, Any]],
    output_fields: list[str],
    output_dir: Path,
    goal: str,
) -> tuple[Path, Path]:
    """Write extracted records to report.csv and report.json."""
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "report.csv"
    json_path = output_dir / "report.json"

    fieldnames: list[str] = list(output_fields)
    for row in records:
        for key in row.keys():
            if key not in fieldnames:
                fieldnames.append(key)
    if not fieldnames:
        fieldnames = ["name", "website", "description", "source_url"]

    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in records:
            writer.writerow({field: row.get(field, "") for field in fieldnames})

    payload = {
        "goal": goal,
        "generated_at": _utc_now_iso(),
        "total_records": len(records),
        "fields": fieldnames,
        "records": records,
    }
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return csv_path, json_path


class BrowserWorker:
    """Autonomous Playwright browser worker executing a planned research mission."""

    def __init__(
        self,
        llm_client: LLMClient | None = None,
        config: LLMConfig | None = None,
        headless: bool = True,
        max_steps: int = 8,
        output_root: Path | None = None,
    ) -> None:
        self.llm_client = llm_client or LLMClient(config=config)
        self.headless = headless
        self.max_steps = max(1, min(max_steps, 30))
        self.output_root = output_root or Path("outputs")

    async def run(
        self,
        plan: ResearchPlan,
        run_id: str | None = None,
        dry_run: bool = False,
        log_callback: Callable[[dict[str, Any]], None] | None = None,
        stop_event: threading.Event | None = None,
    ) -> ResearchRunResult:
        """Execute the research plan asynchronously using a dedicated Playwright thread."""
        resolved_run_id = run_id or uuid.uuid4().hex[:12]
        return await asyncio.to_thread(
            self._run_sync,
            plan,
            resolved_run_id,
            dry_run,
            log_callback,
            stop_event,
        )

    def _emit(
        self,
        callback: Callable[[dict[str, Any]], None] | None,
        level: str,
        message: str,
        **extra: Any,
    ) -> None:
        if callback is None:
            return
        event = {
            "timestamp": _utc_now_iso(),
            "level": level,
            "message": message,
            **extra,
        }
        callback(event)

    def _run_sync(
        self,
        plan: ResearchPlan,
        run_id: str,
        dry_run: bool,
        log_callback: Callable[[dict[str, Any]], None] | None,
        stop_event: threading.Event | None,
    ) -> ResearchRunResult:
        run_dir = self.output_root / run_id
        screenshots_dir = run_dir / "screenshots"
        screenshots_dir.mkdir(parents=True, exist_ok=True)

        steps: list[StepRecord] = []
        collected_records: list[dict[str, Any]] = []
        visited_urls: set[str] = set()
        seed_queue = [url for url in plan.seed_urls if _is_safe_http_url(url)]
        status: Literal["completed", "failed", "stopped"] = "completed"
        error_msg: str | None = None

        if not seed_queue:
            raise ValueError("ResearchPlan does not contain any valid HTTP/HTTPS seed URLs.")

        self._emit(
            log_callback,
            "info",
            f"Launching Chromium browser (headless={self.headless}, mode={'dry_run' if dry_run else self.llm_client.config.provider})",
        )

        try:
            with sync_playwright() as p:
                browser = p.chromium.launch(headless=self.headless)
                context = browser.new_context(
                    viewport=DEFAULT_VIEWPORT,
                    user_agent=(
                        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                        "AppleWebKit/537.36 (KHTML, like Gecko) "
                        "Chrome/132.0.0.0 Safari/537.36"
                    ),
                )
                page = context.new_page()

                initial_url = seed_queue.pop(0)
                self._emit(log_callback, "nav", f"Navigating to initial URL: {initial_url}")
                self._safe_goto(page, initial_url, log_callback)

                for step_idx in range(1, self.max_steps + 1):
                    if stop_event and stop_event.is_set():
                        status = "stopped"
                        self._emit(log_callback, "warn", "Stop requested; concluding browser loop gracefully.")
                        break

                    current_url = page.url
                    visited_urls.add(current_url)
                    html = page.content()
                    title = page.title()
                    snapshot = extract_page_snapshot(html, current_url, title)

                    if dry_run:
                        action = self._decide_dry_run_action(
                            html=html,
                            snapshot=snapshot,
                            visited_urls=visited_urls,
                            step_idx=step_idx,
                        )
                    else:
                        action = self._decide_llm_action(
                            plan=plan,
                            snapshot=snapshot,
                            step_idx=step_idx,
                            collected_records=collected_records,
                            seed_queue=seed_queue,
                        )

                    new_rows = _normalize_extracted_items(action.extracted_items, current_url)
                    if new_rows:
                        before_count = len(collected_records)
                        collected_records = _deduplicate_records(collected_records + new_rows)
                        added = len(collected_records) - before_count
                        if added > 0:
                            self._emit(
                                log_callback,
                                "extract",
                                f"Extracted {added} new record(s) (total {len(collected_records)})",
                                records=collected_records,
                            )

                    screenshot_name = f"step_{step_idx:02d}_{action.action}.png"
                    screenshot_file = screenshots_dir / screenshot_name
                    page.screenshot(path=str(screenshot_file), full_page=False)
                    screenshot_url = f"/api/runs/{run_id}/screenshots/{screenshot_name}"

                    record = StepRecord(
                        step_index=step_idx,
                        action=action.action,
                        url=current_url,
                        page_title=snapshot["title"],
                        reasoning=action.reasoning,
                        extracted_count=len(collected_records),
                        screenshot_filename=screenshot_name,
                        screenshot_url=screenshot_url,
                        timestamp=_utc_now_iso(),
                    )
                    steps.append(record)

                    self._emit(
                        log_callback,
                        "step",
                        f"Step {step_idx} [{action.action.upper()}]: {action.reasoning}",
                        step=record.model_dump(),
                        screenshot_url=screenshot_url,
                    )

                    if action.action == "finish":
                        self._emit(log_callback, "done", "Agent marked research mission complete.")
                        break

                    if step_idx == self.max_steps:
                        self._emit(log_callback, "info", f"Reached max steps ({self.max_steps}). Finalizing report.")
                        break

                    self._execute_browser_action(
                        page=page,
                        action=action,
                        snapshot=snapshot,
                        seed_queue=seed_queue,
                        log_callback=log_callback,
                    )

                context.close()
                browser.close()
        except Exception as exc:  # noqa: BLE001
            status = "failed"
            error_msg = str(exc)
            self._emit(log_callback, "error", f"Worker error: {error_msg}")

        collected_records = _deduplicate_records(collected_records)
        csv_path, json_path = write_reports(
            records=collected_records,
            output_fields=plan.output_fields,
            output_dir=run_dir,
            goal=plan.goal,
        )
        self._emit(
            log_callback,
            "report",
            f"Saved {len(collected_records)} records to CSV and JSON.",
            total_records=len(collected_records),
            csv_url=f"/api/runs/{run_id}/download/csv",
            json_url=f"/api/runs/{run_id}/download/json",
        )

        return ResearchRunResult(
            run_id=run_id,
            goal=plan.goal,
            status=status,
            plan=plan,
            steps=steps,
            records=collected_records,
            csv_path=str(csv_path),
            json_path=str(json_path),
            error=error_msg,
        )

    def _safe_goto(
        self,
        page: Page,
        url: str,
        log_callback: Callable[[dict[str, Any]], None] | None,
    ) -> None:
        if not _is_safe_http_url(url):
            self._emit(log_callback, "warn", f"Skipped unsafe URL: {url}")
            return
        try:
            page.goto(url, wait_until="domcontentloaded", timeout=25000)
            page.wait_for_timeout(400)
        except Exception as exc:  # noqa: BLE001
            self._emit(log_callback, "warn", f"Navigation warning for {url}: {exc}")

    def _decide_dry_run_action(
        self,
        html: str,
        snapshot: dict[str, Any],
        visited_urls: set[str],
        step_idx: int,
    ) -> BrowserAction:
        """Deterministic Playwright-driven loop for dry-run verification."""
        dom_rows = _extract_dom_records(html, snapshot["url"])
        extracted = [
            ExtractedEntry(
                name=str(row.get("name", "")),
                website=str(row.get("website", "")),
                description=str(row.get("description", "")),
                category=str(row.get("category", "")),
                location=str(row.get("location", "")),
            )
            for row in dom_rows
        ]

        next_link: dict[str, Any] | None = None
        for link in snapshot["links"]:
            text_lower = link["text"].lower()
            href = link["href"]
            if href in visited_urls:
                continue
            if any(token in text_lower for token in ("next", "page 2", "more", "continue")):
                next_link = link
                break

        if next_link and step_idx < self.max_steps:
            return BrowserAction(
                action="navigate",
                url=next_link["href"],
                link_text=next_link["text"],
                reasoning=f"Extracted {len(extracted)} item(s) from current page and navigating to '{next_link['text']}'.",
                extracted_items=extracted,
            )

        return BrowserAction(
            action="finish",
            reasoning=f"Extracted {len(extracted)} item(s) and completed dry-run page traversal.",
            extracted_items=extracted,
        )

    def _decide_llm_action(
        self,
        plan: ResearchPlan,
        snapshot: dict[str, Any],
        step_idx: int,
        collected_records: list[dict[str, Any]],
        seed_queue: list[str],
    ) -> BrowserAction:
        """Query the configured LLM to choose the next Playwright action."""
        formatted_links = "\n".join(
            f"[{item['index']}] {item['text']} -> {item['href']}" for item in snapshot["links"]
        )
        sample_names = [str(r.get("name") or r.get("title") or "") for r in collected_records[:15]]
        user_prompt = (
            f"Goal: {plan.goal}\n"
            f"Target Fields: {', '.join(plan.output_fields)}\n"
            f"Step: {step_idx} of {self.max_steps}\n"
            f"Collected Count: {len(collected_records)} | Existing Names: {sample_names}\n"
            f"Remaining Seed URLs: {seed_queue}\n"
            f"Current URL: {snapshot['url']}\n"
            f"Page Title: {snapshot['title']}\n\n"
            f"=== CLEAN PAGE TEXT ===\n{snapshot['text']}\n\n"
            f"=== LINKS ===\n{formatted_links or '(none)'}\n\n"
            "Choose the next BrowserAction JSON now."
        )

        try:
            raw = self.llm_client.generate_json_sync(
                system_prompt=WORKER_SYSTEM_PROMPT,
                user_prompt=user_prompt,
                schema=BrowserAction.model_json_schema(),
            )
            return BrowserAction.model_validate(raw)
        except LLMError:
            raise
        except Exception as exc:  # noqa: BLE001
            return BrowserAction(
                action="finish",
                reasoning=f"Stopping after action schema fallback: {exc}",
                extracted_items=[],
            )

    def _execute_browser_action(
        self,
        page: Page,
        action: BrowserAction,
        snapshot: dict[str, Any],
        seed_queue: list[str],
        log_callback: Callable[[dict[str, Any]], None] | None,
    ) -> None:
        if action.action == "navigate":
            target = action.url or (seed_queue.pop(0) if seed_queue else None)
            if target:
                self._emit(log_callback, "nav", f"Navigating to {target}")
                self._safe_goto(page, target, log_callback)
            return

        if action.action == "click":
            if action.selector:
                try:
                    page.locator(action.selector).first.click(timeout=8000)
                    page.wait_for_load_state("domcontentloaded", timeout=10000)
                    return
                except Exception as exc:  # noqa: BLE001
                    self._emit(log_callback, "warn", f"Selector click failed ({action.selector}): {exc}")

            if action.link_text:
                target_lower = action.link_text.strip().lower()
                matched = next(
                    (
                        item["href"]
                        for item in snapshot["links"]
                        if target_lower in item["text"].lower()
                    ),
                    None,
                )
                if matched:
                    self._emit(log_callback, "nav", f"Following matched link: {matched}")
                    self._safe_goto(page, matched, log_callback)
                    return

                try:
                    page.get_by_text(action.link_text, exact=False).first.click(timeout=6000)
                    page.wait_for_load_state("domcontentloaded", timeout=10000)
                    return
                except Exception as exc:  # noqa: BLE001
                    self._emit(log_callback, "warn", f"Link click fallback failed: {exc}")
            return

        if action.action == "scroll":
            page.mouse.wheel(0, 900)
            page.wait_for_timeout(500)
            return

        if action.action == "back":
            try:
                page.go_back(wait_until="domcontentloaded", timeout=12000)
            except Exception as exc:  # noqa: BLE001
                self._emit(log_callback, "warn", f"Back navigation skipped: {exc}")
            return

        if action.action == "extract" and seed_queue:
            next_seed = seed_queue.pop(0)
            self._emit(log_callback, "nav", f"Advancing to next seed URL: {next_seed}")
            self._safe_goto(page, next_seed, log_callback)
