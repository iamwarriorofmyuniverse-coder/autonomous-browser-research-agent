"""FastAPI backend for the Autonomous Browser Research Agent."""

from __future__ import annotations

import asyncio
import json
import os
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from agent.browser_worker import BrowserWorker
from agent.llm_client import (
    LLMClient,
    LLMConfig,
    pick_installed_ollama_model,
    probe_ollama_health,
)
from agent.planner import ResearchPlan, ResearchPlanner

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
OUTPUTS_DIR = BASE_DIR / "outputs"
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class RunRequest(BaseModel):
    """Payload to start a new autonomous browser research task."""

    goal: str = Field(min_length=3, description="High-level research task description.")
    start_url: str | None = Field(default=None, description="Optional starting HTTP/HTTPS URL.")
    provider: Literal["ollama", "gemini"] | None = Field(
        default=None,
        description="LLM provider override ('ollama' or 'gemini').",
    )
    model: str | None = Field(default=None, description="Optional LLM model override.")
    headless: bool | None = Field(
        default=None,
        description="Run Playwright Chromium headlessly (true) or visible (false).",
    )
    max_steps: int = Field(default=8, ge=1, le=25, description="Maximum browser action loop steps.")
    dry_run: bool = Field(
        default=False,
        description="Use deterministic local/fixture Playwright execution without calling a live LLM.",
    )
    wait: bool = Field(
        default=False,
        description="If true, await run completion before returning the HTTP response.",
    )


@dataclass
class RunState:
    """In-memory execution state and event log buffer for a single run."""

    run_id: str
    goal: str
    provider: str
    model: str
    headless: bool
    dry_run: bool
    max_steps: int
    status: str = "queued"
    created_at: str = field(default_factory=_utc_now_iso)
    completed_at: str | None = None
    plan: ResearchPlan | None = None
    logs: list[dict[str, Any]] = field(default_factory=list)
    steps: list[dict[str, Any]] = field(default_factory=list)
    records: list[dict[str, Any]] = field(default_factory=list)
    csv_path: str | None = None
    json_path: str | None = None
    error: str | None = None
    stop_event: threading.Event = field(default_factory=threading.Event)
    subscribers: list[asyncio.Queue[dict[str, Any]]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize run state for API responses."""
        return {
            "run_id": self.run_id,
            "goal": self.goal,
            "provider": self.provider,
            "model": self.model,
            "headless": self.headless,
            "dry_run": self.dry_run,
            "max_steps": self.max_steps,
            "status": self.status,
            "created_at": self.created_at,
            "completed_at": self.completed_at,
            "plan": self.plan.model_dump() if self.plan else None,
            "logs": self.logs,
            "steps": self.steps,
            "records": self.records,
            "total_records": len(self.records),
            "csv_url": f"/api/runs/{self.run_id}/download/csv" if self.csv_path else None,
            "json_url": f"/api/runs/{self.run_id}/download/json" if self.json_path else None,
            "error": self.error,
        }


RUNS: dict[str, RunState] = {}
RUN_TASKS: dict[str, asyncio.Task[None]] = {}

app = FastAPI(
    title="Autonomous Browser Research Agent",
    description="Playwright + FastAPI + Ollama/Gemini autonomous web research agent",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def _push_event(run: RunState, loop: asyncio.AbstractEventLoop, event: dict[str, Any]) -> None:
    """Thread-safe helper to append an event log and broadcast to SSE subscribers."""
    run.logs.append(event)
    if "step" in event and isinstance(event["step"], dict):
        run.steps.append(event["step"])
    if "records" in event and isinstance(event["records"], list):
        run.records = event["records"]

    for queue in list(run.subscribers):
        loop.call_soon_threadsafe(queue.put_nowait, event)


async def _execute_run(
    run: RunState,
    config: LLMConfig,
    start_url: str | None,
    app_base_url: str,
) -> None:
    """Run planning and Playwright browser execution for a run."""
    loop = asyncio.get_running_loop()

    def emit(level: str, message: str, **extra: Any) -> None:
        _push_event(
            run,
            loop,
            {
                "timestamp": _utc_now_iso(),
                "level": level,
                "message": message,
                **extra,
            },
        )

    try:
        run.status = "planning"
        emit("plan", f"Generating step-by-step plan ({'dry_run' if run.dry_run else config.provider}:{config.active_model})...")

        prev_app_url = os.environ.get("APP_BASE_URL")
        os.environ["APP_BASE_URL"] = app_base_url
        try:
            llm_client = LLMClient(config=config)
            planner = ResearchPlanner(llm_client=llm_client)
            plan = await planner.create_plan(
                goal=run.goal,
                start_url=start_url,
                dry_run=run.dry_run,
            )
        finally:
            if prev_app_url is None:
                os.environ.pop("APP_BASE_URL", None)
            else:
                os.environ["APP_BASE_URL"] = prev_app_url

        run.plan = plan
        emit(
            "plan",
            f"Plan ready with {len(plan.steps)} step(s) and {len(plan.seed_urls)} seed URL(s).",
            plan=plan.model_dump(),
        )

        run.status = "running"
        worker = BrowserWorker(
            llm_client=llm_client,
            headless=run.headless,
            max_steps=run.max_steps,
            output_root=OUTPUTS_DIR,
        )

        def worker_callback(event: dict[str, Any]) -> None:
            _push_event(run, loop, event)

        result = await worker.run(
            plan=plan,
            run_id=run.run_id,
            dry_run=run.dry_run,
            log_callback=worker_callback,
            stop_event=run.stop_event,
        )

        run.steps = [step.model_dump() for step in result.steps]
        run.records = result.records
        run.csv_path = result.csv_path
        run.json_path = result.json_path
        run.status = result.status
        run.error = result.error
        run.completed_at = _utc_now_iso()

        emit(
            "status",
            f"Run finished with status '{run.status}' ({len(run.records)} records).",
            run_status=run.status,
            total_records=len(run.records),
            csv_url=f"/api/runs/{run.run_id}/download/csv" if run.csv_path else None,
            json_url=f"/api/runs/{run.run_id}/download/json" if run.json_path else None,
        )
    except Exception as exc:  # noqa: BLE001
        run.status = "failed"
        run.error = str(exc)
        run.completed_at = _utc_now_iso()
        emit("error", f"Run failed: {exc}", run_status="failed", error=str(exc))
    finally:
        for queue in list(run.subscribers):
            loop.call_soon_threadsafe(queue.put_nowait, {"type": "__eof__"})


@app.get("/", response_class=HTMLResponse)
async def index() -> FileResponse:
    """Serve the dark-mode single-page research console."""
    index_file = STATIC_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="Frontend static/index.html not found.")
    return FileResponse(index_file)


@app.get("/health")
async def health() -> JSONResponse:
    """Return service health, default LLM settings, Ollama status, and Playwright readiness."""
    cfg = LLMConfig.from_env()
    ollama_status = await probe_ollama_health(cfg.ollama_base_url)
    recommended_ollama = pick_installed_ollama_model(
        ollama_status.get("chat_models", []),
        preferred=cfg.ollama_model,
    )

    playwright_ready = True
    try:
        import playwright  # noqa: F401
    except ImportError:
        playwright_ready = False

    resolved_default = (
        recommended_ollama if cfg.provider == "ollama" else cfg.active_model
    )

    return JSONResponse(
        {
            "status": "ok",
            "default_provider": cfg.provider,
            "default_model": resolved_default,
            "ollama_default_model": recommended_ollama,
            "recommended_ollama_model": recommended_ollama,
            "gemini_model": cfg.gemini_model,
            "gemini_configured": bool(cfg.gemini_api_key),
            "ollama": ollama_status,
            "playwright_ready": playwright_ready,
            "headless_default": os.getenv("BROWSER_HEADLESS", "true").lower() not in {"0", "false", "no"},
        }
    )


@app.post("/api/runs")
async def create_run(payload: RunRequest, request: Request) -> JSONResponse:
    """Create and launch a new autonomous browser research run."""
    cfg = LLMConfig.from_env(provider_override=payload.provider, model_override=payload.model)
    if not payload.dry_run and cfg.provider == "ollama" and not payload.model and not os.getenv("OLLAMA_MODEL"):
        ollama_status = await probe_ollama_health(cfg.ollama_base_url)
        cfg.ollama_model = pick_installed_ollama_model(
            ollama_status.get("chat_models", []),
            preferred=cfg.ollama_model,
        )
    default_headless = os.getenv("BROWSER_HEADLESS", "true").strip().lower() not in {"0", "false", "no"}
    headless = default_headless if payload.headless is None else payload.headless

    run_id = uuid.uuid4().hex[:12]
    run = RunState(
        run_id=run_id,
        goal=payload.goal.strip(),
        provider="dry_run" if payload.dry_run else cfg.provider,
        model="deterministic-fixture" if payload.dry_run else cfg.active_model,
        headless=headless,
        dry_run=payload.dry_run,
        max_steps=payload.max_steps,
    )
    RUNS[run_id] = run

    app_base_url = os.getenv("APP_BASE_URL") or str(request.base_url).rstrip("/")
    task = asyncio.create_task(
        _execute_run(
            run=run,
            config=cfg,
            start_url=payload.start_url,
            app_base_url=app_base_url,
        )
    )
    RUN_TASKS[run_id] = task

    if payload.wait:
        await task
        return JSONResponse(run.to_dict(), status_code=200)

    return JSONResponse(run.to_dict(), status_code=202)


@app.get("/api/runs")
async def list_runs() -> JSONResponse:
    """Return all recorded runs sorted newest first."""
    items = [run.to_dict() for run in reversed(list(RUNS.values()))]
    return JSONResponse({"runs": items})


@app.get("/api/runs/{run_id}")
async def get_run(run_id: str) -> JSONResponse:
    """Return full status, logs, steps, screenshots, and extracted rows for a run."""
    run = RUNS.get(run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Run not found.")
    return JSONResponse(run.to_dict())


@app.post("/api/runs/{run_id}/stop")
async def stop_run(run_id: str) -> JSONResponse:
    """Signal an active research run to stop gracefully."""
    run = RUNS.get(run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Run not found.")
    run.stop_event.set()
    return JSONResponse({"run_id": run_id, "stop_requested": True})


@app.get("/api/runs/{run_id}/events")
async def stream_run_events(run_id: str) -> StreamingResponse:
    """Stream live execution logs and step screenshots via Server-Sent Events (SSE)."""
    run = RUNS.get(run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Run not found.")

    queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
    snapshot_logs = list(run.logs)
    is_finished = run.status in {"completed", "failed", "stopped"}
    if not is_finished:
        run.subscribers.append(queue)

    async def event_generator():
        try:
            for item in snapshot_logs:
                yield f"data: {json.dumps(item)}\n\n"
            if is_finished:
                return
            while True:
                event = await queue.get()
                if event.get("type") == "__eof__":
                    break
                yield f"data: {json.dumps(event)}\n\n"
        finally:
            if queue in run.subscribers:
                run.subscribers.remove(queue)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/api/runs/{run_id}/screenshots/{filename}")
async def get_screenshot(run_id: str, filename: str) -> FileResponse:
    """Serve a captured step screenshot PNG safely."""
    if "/" in filename or "\\" in filename or ".." in filename or not filename.endswith(".png"):
        raise HTTPException(status_code=400, detail="Invalid screenshot filename.")
    path = (OUTPUTS_DIR / run_id / "screenshots" / filename).resolve()
    expected_parent = (OUTPUTS_DIR / run_id / "screenshots").resolve()
    if path.parent != expected_parent or not path.exists():
        raise HTTPException(status_code=404, detail="Screenshot not found.")
    return FileResponse(path, media_type="image/png")


@app.get("/api/runs/{run_id}/download/{fmt}")
async def download_report(run_id: str, fmt: Literal["csv", "json"]) -> FileResponse:
    """Download the generated CSV or JSON report for a completed run."""
    run = RUNS.get(run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Run not found.")

    file_path_str = run.csv_path if fmt == "csv" else run.json_path
    if not file_path_str:
        raise HTTPException(status_code=404, detail=f"{fmt.upper()} report not generated yet.")

    file_path = Path(file_path_str)
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="Report file missing on disk.")

    media_type = "text/csv; charset=utf-8" if fmt == "csv" else "application/json"
    return FileResponse(
        file_path,
        media_type=media_type,
        filename=f"research_{run_id}.{fmt}",
    )


DEMO_STARTUPS_PAGE_1 = [
    {
        "name": "Sarvam AI",
        "website": "https://www.sarvam.ai",
        "description": "Full-stack sovereign generative AI and multilingual voice/LLM platform for India.",
        "category": "Foundation Models",
        "location": "Bengaluru",
    },
    {
        "name": "Krutrim",
        "website": "https://www.olakrutrim.com",
        "description": "Indian AI cloud, silicon, and multilingual foundational language models.",
        "category": "AI Cloud & LLMs",
        "location": "Bengaluru",
    },
    {
        "name": "Neysa",
        "website": "https://neysa.ai",
        "description": "AI acceleration cloud and managed generative AI infrastructure platform.",
        "category": "AI Infrastructure",
        "location": "Mumbai",
    },
    {
        "name": "Gnani.ai",
        "website": "https://www.gnani.ai",
        "description": "Conversational voice AI agents and speech-to-speech enterprise automation.",
        "category": "Voice AI",
        "location": "Bengaluru",
    },
    {
        "name": "Qure.ai",
        "website": "https://www.qure.ai",
        "description": "Medical imaging deep learning for automated radiology and diagnostic screening.",
        "category": "Healthcare AI",
        "location": "Mumbai",
    },
]

DEMO_STARTUPS_PAGE_2 = [
    {
        "name": "Yellow.ai",
        "website": "https://yellow.ai",
        "description": "Enterprise dynamic AI agents automating customer service across voice and chat.",
        "category": "Enterprise Agents",
        "location": "Bengaluru",
    },
    {
        "name": "Soket AI Labs",
        "website": "https://soket.ai",
        "description": "Open-source foundation models and Indic multimodal AI research.",
        "category": "Foundation Models",
        "location": "Gurugram",
    },
    {
        "name": "Composio",
        "website": "https://composio.dev",
        "description": "Tool-calling integration platform connecting AI agents to 250+ apps and APIs.",
        "category": "Agent Tooling",
        "location": "Bengaluru",
    },
    {
        "name": "Mad Street Den",
        "website": "https://www.madstreetden.com",
        "description": "Enterprise computer vision and retail intelligence AI suite (Vue.ai).",
        "category": "Retail & Vision AI",
        "location": "Chennai",
    },
    {
        "name": "Uniphore",
        "website": "https://www.uniphore.com",
        "description": "Zero-data-cloud enterprise AI platform combining conversational, knowledge, and emotion AI.",
        "category": "Enterprise AI",
        "location": "Chennai",
    },
]


def _render_demo_page(title: str, subtitle: str, items: list[dict[str, str]], next_href: str | None, next_label: str | None) -> str:
    cards = "\n".join(
        f"""
        <article data-record="true" style="background:#111827;border:1px solid #1f2937;border-radius:12px;padding:16px;margin-bottom:12px;">
          <h2 data-field="name" style="margin:0 0 6px 0;color:#f8fafc;font-size:18px;">{item['name']}</h2>
          <p data-field="description" style="margin:0 0 8px 0;color:#cbd5e1;font-size:14px;">{item['description']}</p>
          <div style="display:flex;gap:16px;font-size:13px;color:#94a3b8;">
            <a data-field="website" href="{item['website']}" style="color:#38bdf8;">{item['website']}</a>
            <span data-field="category">{item['category']}</span>
            <span data-field="location">{item['location']}</span>
          </div>
        </article>
        """
        for item in items
    )
    next_link_html = (
        f'<a data-next-page="true" href="{next_href}" style="display:inline-block;margin-top:16px;padding:10px 18px;background:#0ea5e9;color:#082f49;font-weight:700;border-radius:8px;text-decoration:none;">{next_label}</a>'
        if next_href and next_label
        else '<span style="display:inline-block;margin-top:16px;color:#34d399;font-weight:600;">End of Directory</span>'
    )
    return f"""<!DOCTYPE html>
<html lang="en">
<head><meta charset="utf-8"><title>{title}</title></head>
<body style="margin:0;padding:32px;background:#030712;color:#e2e8f0;font-family:system-ui,sans-serif;">
  <main style="max-width:860px;margin:0 auto;">
    <h1 style="margin:0 0 6px 0;font-size:26px;">{title}</h1>
    <p style="margin:0 0 24px 0;color:#94a3b8;">{subtitle}</p>
    {cards}
    {next_link_html}
  </main>
</body>
</html>"""


@app.get("/demo/startups", response_class=HTMLResponse)
async def demo_startups_page_1() -> HTMLResponse:
    """Built-in demo fixture page 1 for Playwright dry-run verification."""
    html = _render_demo_page(
        title="Top AI Startups in India — Directory (Page 1 of 2)",
        subtitle="Local fixture directory used for deterministic Playwright navigation, screenshot capture, and extraction verification.",
        items=DEMO_STARTUPS_PAGE_1,
        next_href="/demo/startups/page2",
        next_label="Next Page (Page 2)",
    )
    return HTMLResponse(html)


@app.get("/demo/startups/page2", response_class=HTMLResponse)
async def demo_startups_page_2() -> HTMLResponse:
    """Built-in demo fixture page 2 for Playwright dry-run verification."""
    html = _render_demo_page(
        title="Top AI Startups in India — Directory (Page 2 of 2)",
        subtitle="Continued local directory entries (6–10) for multi-page Playwright verification.",
        items=DEMO_STARTUPS_PAGE_2,
        next_href=None,
        next_label=None,
    )
    return HTMLResponse(html)
